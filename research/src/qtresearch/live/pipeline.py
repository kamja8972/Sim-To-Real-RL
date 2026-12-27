"""Live sync pipeline (Phase 4c-2): fetch fills -> collect -> retrain -> validate -> deploy.

Deployment layout under `deploy_dir`:
    state.json     {"version": int, "last_sync_ts": int, "history": ["v1", ...]}
    v<N>/          immutable model versions (exec_model.onnx + manifest.json)
    current/       promoted files (atomic-ish swap via staging rename)

Promotion gate: the staged model must beat (or match within `tolerance`) the
currently deployed model on a holdout slice of the newest fills (MAE).
`live-rollback` reverts current/ to the previous version in history.
"""
from __future__ import annotations

import csv
import json
import math
import os
import shutil

import numpy as np
import pyarrow.parquet as pq

from qtresearch.live.drift import feature_diagnostics, summarize


def _config_probe(config_path: str, fill_gap_ns: int) -> tuple[int, list[int]]:
    """Bar-anchored probe for stateless brokers (paper): (anchor_ts, px_path).

    px_path[k] = open of the bar that fill k lands on (anchor + k*gap), so fill
    labels |px_filled - bar_open| track the slip instead of a price walk.
    """
    from qtresearch.dataio import io as dio
    from qtresearch.engine_ref.config import SimConfig
    from qtresearch.engine_ref.runner import find_repo_root
    repo = find_repo_root(config_path)
    sim = SimConfig.from_file(config_path)
    data_dir = sim.data_dir if os.path.isabs(sim.data_dir) else os.path.join(repo, sim.data_dir)
    bars = dio.load_bars(data_dir, sim.instrument_id)
    ts = bars["ts"]
    anchor_idx = min(30, len(ts) - 1)
    if len(ts) >= 2:
        bar_dur = min(ts[i] - ts[i - 1] for i in range(1, len(ts)))
    else:
        bar_dur = 60 * 10 ** 9
    step = max(1, fill_gap_ns // bar_dur)
    n = len(ts)
    px_path = [bars["open"][min(anchor_idx + k * step, n - 1)]
               for k in range((n - anchor_idx) // step + 1)]
    return ts[anchor_idx], px_path


def load_state(deploy_dir: str) -> dict:
    p = os.path.join(deploy_dir, "state.json")
    if os.path.exists(p):
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    return {"version": 0, "last_sync_ts": 0, "history": []}


def save_state(deploy_dir: str, state: dict) -> None:
    os.makedirs(deploy_dir, exist_ok=True)
    p = os.path.join(deploy_dir, "state.json")
    tmp = p + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2, sort_keys=True)
    os.replace(tmp, p)


def _log_to_xy(log_rows: list[dict], config_path: str) -> tuple[np.ndarray, np.ndarray]:
    """Fill-log rows -> (features, labels) at fill bar (shared ingest converter)."""
    from qtresearch.dataio import io as dio
    from qtresearch.engine_ref.config import SimConfig
    from qtresearch.engine_ref.runner import find_repo_root
    from qtresearch.execmodel.ingest import log_rows_to_xy

    repo = find_repo_root(config_path)
    sim = SimConfig.from_file(config_path)
    data_dir = sim.data_dir if os.path.isabs(sim.data_dir) else os.path.join(repo, sim.data_dir)
    bars = dio.load_bars(data_dir, sim.instrument_id)
    inst = dio.load_instruments(data_dir)[0]
    return log_rows_to_xy(log_rows, bars, inst, sim)


def _mae(model_dir: str, X: np.ndarray, Y: np.ndarray) -> float:
    import onnxruntime as ort
    p = os.path.join(model_dir, "exec_model.onnx")
    if not os.path.isfile(p):
        p = model_dir  # caller passed the onnx file path directly
    sess = ort.InferenceSession(p, providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    Xb = X.reshape(-1, 8).astype(np.float32)
    # 4c-3: dynamic-batch models infer in ONE run; legacy fixed (1, 8) models
    # fall back to the per-row loop.
    if isinstance(inp.shape[0], int) and inp.shape[0] == 1:
        preds = [float(sess.run(None, {inp.name: r.reshape(1, -1)})[0].reshape(-1)[0])
                 for r in Xb]
        pred = np.array(preds, dtype=np.float64)
    else:
        pred = sess.run(None, {inp.name: Xb})[0].reshape(-1).astype(np.float64)
    return float(np.mean(np.abs(pred - Y)))


def _write_fills_csv(path: str, fills: list[dict]) -> None:
    cols = ["order_id", "ts_send", "ts_fill", "side", "qty_requested",
            "qty_filled", "px_requested", "px_filled", "fee"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, lineterminator="\n")
        w.writeheader()
        for r in fills:
            w.writerow({k: r[k] for k in cols})


def _deploy_files(src_dir: str, dst_dir: str) -> None:
    """Copy model files src -> dst via a temp dir + rename (atomic-ish swap)."""
    tmp = dst_dir + ".tmp"
    if os.path.exists(tmp):
        shutil.rmtree(tmp)
    shutil.copytree(src_dir, tmp)
    old = dst_dir + ".old"
    if os.path.exists(old):
        shutil.rmtree(old)
    if os.path.exists(dst_dir):
        os.rename(dst_dir, old)
    os.rename(tmp, dst_dir)
    if os.path.exists(old):
        shutil.rmtree(old)


def sync_and_deploy(repo: str, config_path: str, log_path: str, deploy_dir: str,
                    broker_factory, min_fills: int = 32, epochs: int = 300,
                    tolerance: float = 0.05, holdout_frac: float = 0.2,
                    batch_fills: int = 100, window: int = 0,
                    max_rejections: int = 2, drift_threshold: float = 1.5,
                    psi_threshold: float = 0.25, psi_gate: bool = False,
                    synthetic_npz: str | None = None,
                    synthetic_weight: float = 0.25,
                    fill_gap_ns: int = 300_000_000_000) -> dict:
    """One live-sync cycle: fetch -> collect -> retrain -> gate -> promote.

    Returns a report dict with status: no_new_fills | not_enough_fills |
    promoted | rejected | auto_rolled_back.

    4c-5: `window > 0` trains on the newest `window` fills only (rolling window);
    drift = current model's holdout MAE vs its promotion-time baseline; the gate
    auto-rolls back when drift is detected or `max_rejections` rejections stack up.
    B2: per-feature PSI/CUSUM diagnostics are always computed and written to
    drift_report.json; with `psi_gate=True` a feature-level shift (PSI above
    `psi_threshold` or a CUSUM breach) also triggers the auto-rollback.
    v2: when `synthetic_npz` exists it blends a saved synthetic pretraining set
    (X/Y npz) into the TRAIN split with relative weight `synthetic_weight`
    (live rows keep 1.0); the holdout/gate stays live-only. Training
    provenance (n_live_train/n_synthetic) lands in the exec manifest.
    """
    from qtresearch.execmodel.ingest import collect_fills
    from qtresearch.execmodel.model import train_exec_model

    state = load_state(deploy_dir)
    anchor_ts, px_path = _config_probe(config_path, fill_gap_ns)
    broker = broker_factory(anchor_ts, px_path)
    fills = broker.fetch_fills(int(state.get("last_sync_ts", 0)), batch_fills)
    if not fills:
        return {"status": "no_new_fills", "version": state["version"]}

    tmp_csv = os.path.join(deploy_dir, "_incoming.csv")
    os.makedirs(deploy_dir, exist_ok=True)
    _write_fills_csv(tmp_csv, fills)
    collect_fills(tmp_csv, log_path, source="live")
    os.remove(tmp_csv)

    new_last_sync = max(r["ts_fill"] for r in fills)
    log_rows = pq.read_table(log_path).to_pylist()
    if len(log_rows) < min_fills:
        state["last_sync_ts"] = int(new_last_sync)
        save_state(deploy_dir, state)
        return {"status": "not_enough_fills", "n_fills": len(log_rows),
                "min_fills": min_fills, "version": state["version"]}

    # 4c-5: rolling training window (window > 0 trains only on the newest fills)
    train_rows = log_rows
    if window and len(log_rows) > window:
        train_rows = log_rows[-window:]
    X, Y = _log_to_xy(train_rows, config_path)
    holdout_n = max(8, int(len(Y) * holdout_frac))
    holdout_n = min(holdout_n, len(Y) - 8)
    X_tr, Y_tr = X[:-holdout_n], Y[:-holdout_n]
    X_ho, Y_ho = X[-holdout_n:], Y[-holdout_n:]

    # B2: per-feature drift diagnostics (PSI + CUSUM): newest fills vs prior
    # fills. Always computed and written to drift_report.json; affects the
    # rollback decision only when `psi_gate` is enabled.
    n_cur = min(len(fills), len(X))
    diag_rows = feature_diagnostics(X[:-n_cur], X[-n_cur:]) if n_cur > 0 else []
    psi_summ = summarize(diag_rows)
    psi_shift = (psi_summ["psi_max"] > psi_threshold
                 or bool(psi_summ["cusum_features"]))
    with open(os.path.join(deploy_dir, "drift_report.json"), "w",
              encoding="utf-8") as f:
        json.dump({"n_ref": max(0, len(X) - n_cur), "n_cur": int(n_cur),
                   **psi_summ, "features": diag_rows}, f, indent=2,
                  sort_keys=True)

    staging = os.path.join(deploy_dir, "staging")
    if os.path.exists(staging):
        shutil.rmtree(staging)
    # v2: optional synthetic pretraining blend (TRAIN side only; holdout stays live)
    blend_w = None
    n_syn = 0
    if synthetic_npz and os.path.exists(synthetic_npz):
        from qtresearch.execmodel.model import blend_synthetic
        z = np.load(synthetic_npz)
        if len(z["Y"]) > 0:
            X_tr, Y_tr, blend_w = blend_synthetic(X_tr, Y_tr, z["X"], z["Y"],
                                                  synthetic_weight)
            n_syn = int(len(z["Y"]))
    stats = train_exec_model(X_tr, Y_tr, staging, epochs=epochs, w=blend_w,
                             meta={"n_live_train": int(len(Y_tr)) - n_syn,
                                   "n_synthetic": n_syn,
                                   "synthetic_weight": float(synthetic_weight),
                                   "epochs": int(epochs)} if n_syn else None)
    mae_staged = _mae(staging, X_ho, Y_ho)

    current = os.path.join(deploy_dir, "current")
    mae_current = None
    drift_ratio = None
    drift_detected = False
    if os.path.exists(os.path.join(current, "exec_model.onnx")):
        mae_current = _mae(current, X_ho, Y_ho)
        baseline = state.get("baseline_mae")
        if baseline:
            drift_ratio = mae_current / float(baseline)
            drift_detected = drift_ratio > drift_threshold
        gate = mae_current * (1.0 + tolerance)
        if mae_staged > gate:
            rej = int(state.get("consecutive_rejections", 0)) + 1
            state["consecutive_rejections"] = rej
            state["last_sync_ts"] = int(new_last_sync)
            save_state(deploy_dir, state)
            psi_gate_on = bool(psi_gate) and psi_shift
            info = {"mae_staged": mae_staged, "mae_current": mae_current,
                    "drift_ratio": drift_ratio, "drift_detected": drift_detected,
                    "consecutive_rejections": rej,
                    "psi_max": psi_summ["psi_max"], "psi_shift": psi_shift,
                    "psi_gate": bool(psi_gate),
                    "drift_features": psi_summ["shifted_features"]
                                      + psi_summ["cusum_features"]}
            should_rollback = drift_detected or psi_gate_on or rej >= max_rejections
            hist = list(state.get("history", []))
            if should_rollback and len(hist) >= 2:
                if drift_detected and psi_gate_on:
                    reason = "mae+psi_drift"
                elif psi_gate_on:
                    reason = "psi_drift"
                else:
                    reason = ("drift_detected" if drift_detected
                              else "consecutive_rejections")
                rb = rollback(deploy_dir)
                st2 = load_state(deploy_dir)
                st2["consecutive_rejections"] = 0
                st2["last_sync_ts"] = int(new_last_sync)
                save_state(deploy_dir, st2)
                return {"status": "auto_rolled_back", "reason": reason,
                        "rollback": rb, "version": st2["version"], **info}
            return {"status": "rejected", "version": state["version"],
                    "gate": gate, "reason": "holdout MAE worse than tolerance", **info}

    new_version = int(state.get("version", 0)) + 1
    ver_dir = os.path.join(deploy_dir, f"v{new_version}")
    if os.path.exists(ver_dir):
        shutil.rmtree(ver_dir)
    shutil.copytree(staging, ver_dir)
    with open(os.path.join(ver_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump({
            "version": new_version,
            "trained_on_fills": int(len(Y_tr)),
            "holdout_fills": int(len(Y_ho)),
            "mae_holdout": mae_staged,
            "mae_previous": mae_current,
            "epochs": stats.get("epochs", epochs),
        }, f, indent=2, sort_keys=True)
    _deploy_files(staging, current)
    shutil.rmtree(staging, ignore_errors=True)

    state["version"] = new_version
    state["last_sync_ts"] = int(new_last_sync)
    state["baseline_mae"] = mae_staged
    state["consecutive_rejections"] = 0
    hist = list(state.get("history", []))
    hist.append(f"v{new_version}")
    state["history"] = hist[-32:]
    save_state(deploy_dir, state)
    return {"status": "promoted", "version": new_version,
            "mae_staged": mae_staged, "mae_current": mae_current,
            "n_train": int(len(Y_tr)) - n_syn,
            "n_synthetic": n_syn,
            "synthetic_weight": float(synthetic_weight),
            "n_fills_total": len(log_rows),
            "psi_max": psi_summ["psi_max"],
            "drift_features": psi_summ["shifted_features"]
                              + psi_summ["cusum_features"]}


def rollback(deploy_dir: str) -> dict:
    """Revert current/ to the previous version in history (4c-2 auto-rollback hook)."""
    state = load_state(deploy_dir)
    hist = list(state.get("history", []))
    if len(hist) < 2:
        return {"status": "no_rollback_available", "version": state.get("version", 0)}
    prev = hist[-2]
    prev_dir = os.path.join(deploy_dir, prev)
    if not os.path.isdir(prev_dir):
        return {"status": "missing_version_dir", "version": prev}
    _deploy_files(prev_dir, os.path.join(deploy_dir, "current"))
    state["history"] = hist[:-1]
    state["version"] = int(prev[1:])
    save_state(deploy_dir, state)
    return {"status": "rolled_back", "version": state["version"], "from": hist[-1], "to": prev}
