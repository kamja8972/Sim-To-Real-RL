"""Execution model (M4): the trading twin of the paper's actuator model.

Pipeline (paper: real data -> actuator NN -> simulation):
  1. Collect: run L1 fill model over randomized scenarios -> synthetic "real" fill logs.
  2. Learn: features at fill time -> slip ticks (f32), MLP 3x32 SoftSign (paper Table S.1).
  3. Evaluate: MAE / std / p95 / temporal-lag correlation (paper Table S.2 format).
  4. Export: ONNX + manifest -> L2 fill plugin in BOTH engines.

Features (8, fixed order — engine_spec E5-L2):
    f0 qty_over_adv20      f1 log1p_qty        f2 ret5             f3 ret20
    f4 vol5_over_vol20     f5 spread_bp        f6 vol_mult         f7 slip_ticks
"""
from __future__ import annotations

import json
import math
import os
import time

import numpy as np

FEATURES = ["qty_over_adv20", "log1p_qty", "ret5", "ret20",
            "vol5_over_vol20", "spread_bp", "vol_mult", "slip_ticks"]
NF = len(FEATURES)


def features_at_fill(bars: dict[str, list], fill_bar: int, qty: int,
                     inst: dict, vol_mult: float, slip_ticks: float) -> list[float]:
    """Feature vector at fill time. fill_bar = bar index where order fills."""
    c = bars["close"]
    v = bars["volume"]
    t = fill_bar
    lo20 = max(0, t - 20)
    adv = sum(v[lo20:t + 1]) / max(1, t + 1 - lo20)
    qty_over_adv = qty / adv if adv > 0 else 0.0

    def ret(k: int) -> float:
        j = t - k
        if j < 0 or c[j] <= 0:
            return 0.0
        return math.log(c[t] / c[j])

    def vmean(k: int) -> float:
        lo = max(0, t - k)
        return sum(v[lo:t + 1]) / max(1, t + 1 - lo)

    v5, v20m = vmean(5), vmean(20)
    vratio = v5 / v20m if v20m > 0 else 0.0
    bb = bars["best_bid"][t]; ba = bars["best_ask"][t]
    spread_bp = (ba - bb) / c[t] * 10000.0 if c[t] > 0 and ba > bb else 0.0
    return [qty_over_adv, math.log1p(qty), ret(5), ret(20), vratio,
            spread_bp, vol_mult, slip_ticks]


def collect_training_data(config_path: str, rand_path: str, n_episodes: int = 60,
                          seed: int = 900) -> tuple[np.ndarray, np.ndarray, dict]:
    """Run L1 episodes; extract (features, slip_ticks_label) per fill."""
    from qtresearch.engine_ref.config import SimConfig, Randomization
    from qtresearch.engine_ref.engine import EpisodeRunner
    from qtresearch.dataio import io as dio
    from qtresearch.engine_ref.runner import resolve_data_dir, find_repo_root

    repo = find_repo_root(config_path)
    sim = SimConfig.from_file(config_path)
    rand = Randomization.from_file(rand_path).raw
    data_dir = resolve_data_dir(sim, repo)
    bars = dio.load_bars(data_dir, sim.instrument_id)
    inst = dio.load_instruments(data_dir)[0]

    X: list[list[float]] = []
    Y: list[float] = []
    # temporary L1-mode runner: reuse engine by monkeypatching fill model is complex;
    # instead run full episodes in L1 mode via a direct runner loop.
    sim_l1 = SimConfig.from_file(config_path)
    sim_l1.fill_model = "L1"
    slip_scen = rand["slippage_ticks"]
    for ep in range(n_episodes):
        ep_id = seed + ep
        r = EpisodeRunner(bars, inst, sim_l1, rand, seed, ep_id)
        a = 0.0
        while not r.done:
            obs = r.begin_bar()
            # deterministic pseudo-policy: gentle sine to generate two-sided flow
            a = 0.8 * math.sin(2 * math.pi * obs["t"] / 97.0)
            r.end_bar(a)
        res = r.result()
        # pair fills with feature context: recompute using trades + order send info
        for tr in res.trades:
            # find fill bar: ts_fill belongs to bar j (ts_j <= ts_fill < ts_j + dur)
            j = next((k for k in range(1, len(bars["ts"])) if bars["ts"][k] > tr["ts_fill"] - 1), len(bars["ts"]) - 1)
            j = min(j, len(bars["ts"]) - 1)
            # base price = open of fill bar; label slip = |px_fill - base| signed-agnostic (abs, adverse)
            base = bars["open"][j]
            slip = abs(tr["px_filled"] - base)
            # scenario values: recover deterministically by re-deriving rng stream (approx:
            # use episode-level draw reproduction)
            vol_mult, slip_t = _replay_scenario(rng_seed=seed, episode_id=ep_id, rand=rand)
            f = features_at_fill(bars, j, tr["qty_filled"], inst, vol_mult, slip_t)
            X.append(f)
            Y.append(float(slip))
    return np.array(X, dtype=np.float32), np.array(Y, dtype=np.float32), {
        "n_samples": len(Y), "n_episodes": n_episodes}


def _replay_scenario(rng_seed: int, episode_id: int, rand: dict) -> tuple[float, float]:
    from qtresearch.rng import SplitMix64, derive_episode_seed
    rng = SplitMix64(derive_episode_seed(rng_seed, episode_id))
    from qtresearch.engine_ref.engine import _scenario_draws
    sc = _scenario_draws(rand, rng)
    return float(sc.get("vol_mult", 1.0)), float(sc.get("slip_ticks", 1.0))


def blend_synthetic(live_X, live_Y, syn_X, syn_Y,
                    synthetic_weight: float = 0.25):
    r"""Mixes a synthetic pretraining set into the live training window.

    Live rows keep weight 1.0; synthetic rows get `synthetic_weight` (relative).
    Returns (X, Y, w). Blend into the TRAIN split only - the holdout/gate must
    stay live-only so the promotion gate stays comparable across versions.
    """
    syn_X = np.asarray(syn_X, dtype=np.float32)
    syn_Y = np.asarray(syn_Y, dtype=np.float32)
    X = np.vstack([np.asarray(live_X, dtype=np.float32), syn_X])
    Y = np.concatenate([np.asarray(live_Y, dtype=np.float32), syn_Y])
    w = np.concatenate([np.ones(len(np.asarray(live_Y))),
                        np.full(len(syn_Y), float(synthetic_weight))])
    return X, Y, w


def train_exec_model(X: np.ndarray, Y: np.ndarray, out_dir: str,
                     epochs: int = 300, lr: float = 1e-3,
                     w: np.ndarray | None = None,
                     meta: dict | None = None) -> dict:
    import torch
    import torch.nn as nn

    torch.manual_seed(0)
    model = nn.Sequential(
        nn.Linear(NF, 32), nn.Softsign(),
        nn.Linear(32, 32), nn.Softsign(),
        nn.Linear(32, 1),
    )
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    Xt = torch.tensor(X, dtype=torch.float32)
    Yt = torch.tensor(Y.reshape(-1, 1), dtype=torch.float32)
    Wt = None
    if w is not None:
        wn = np.asarray(w, dtype=np.float64)
        assert len(wn) == len(X) and (wn > 0).all(), "weights must be positive, len == len(X)"
        wn = wn / wn.mean()  # normalize so the loss scale (and lr) stays stable
        Wt = torch.tensor(wn, dtype=torch.float32).reshape(-1, 1)
    n = len(X)
    idx = np.random.default_rng(0).permutation(n)
    n_val = max(1, int(n * 0.2))
    val_idx, tr_idx = idx[:n_val], idx[n_val:]
    for ep in range(epochs):
        model.train()
        perm = tr_idx[np.random.default_rng(ep).permutation(len(tr_idx))]
        for i in range(0, len(perm), 256):
            b = perm[i:i + 256]
            pred = model(Xt[b])
            if Wt is None:
                loss = nn.functional.mse_loss(pred, Yt[b])
            else:
                loss = (Wt[b] * (pred - Yt[b]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    with torch.no_grad():
        pred_all = model(Xt).numpy().reshape(-1)
    err = np.abs(pred_all - Y)
    te = err[val_idx]
    # temporal lag check: corr(pred, Y) as proxy for capturing delay structure
    corr = float(np.corrcoef(pred_all, Y)[0, 1]) if n > 2 else 0.0
    stats = {
        "n": n, "n_train": int(len(tr_idx)), "n_val": int(n_val),
        "mae_all": float(err.mean()), "mae_val": float(te.mean()),
        "std_val": float(te.std()), "p95_val": float(np.percentile(te, 95)),
        "max_val": float(te.max()), "pred_label_corr": corr,
    }
    os.makedirs(out_dir, exist_ok=True)
    dummy = torch.zeros(1, NF, dtype=torch.float32)
    onnx_path = os.path.join(out_dir, "exec_model.onnx")
    # 4c-3: dynamic batch axis - one ORT run per batch instead of per-row loops
    torch.onnx.export(model, dummy, onnx_path, input_names=["obs"],
                      output_names=["slip"], opset_version=15,
                      dynamic_axes={"obs": {0: "batch"}, "slip": {0: "batch"}})
    import hashlib
    with open(onnx_path, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()
    manifest = {
        "schema_version": 1,
        "exec_model_id": os.path.basename(out_dir.rstrip("/\\")),
        "feature_list": FEATURES,
        "onnx": {"file": "exec_model.onnx", "sha256": sha},
        "output": "slip_ticks_f32",
        "training": dict(meta) if meta else {},
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    with open(os.path.join(out_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    with open(os.path.join(out_dir, "train_stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    return stats
