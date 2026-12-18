"""D4: policy distillation via behavior cloning.

Teacher = composite policy (base + risk_off with dd-switching, §E10) driven through
the verified reference engine. Student = single MLP regressing teacher actions (MSE).
Distilled student exports as a standard ONNX policy bundle (T3-verifiable).

Paper tie-in: "the individual skills could be distilled into a single policy"
(Discussion) — this implements that step at v2 scope.
"""
from __future__ import annotations

import hashlib
import json
import os
import time

import numpy as np

from qtresearch.envs.sim_env import FEATURES, compute_features_v2


def collect_teacher_trajectories(base_dir: str, risk_off_dir: str, config_path: str,
                                 episodes: int = 8, switch_dd_bp: int = 50,
                                 seed: int = 4242) -> tuple[np.ndarray, np.ndarray]:
    """Rolls the composite teacher through the engine; returns (X obs, Y actions)."""
    import onnxruntime as ort
    from qtresearch.dataio import io as dio
    from qtresearch.engine_ref.config import SimConfig, Manifest
    from qtresearch.engine_ref.engine import EpisodeRunner, value_per_lot
    from qtresearch.engine_ref.runner import resolve_data_dir, find_repo_root

    repo = find_repo_root(config_path)
    sim = SimConfig.from_file(config_path)
    sim.switch_dd_bp = switch_dd_bp
    rand = None
    data_dir = resolve_data_dir(sim, repo)
    bars = dio.load_bars(data_dir, sim.instrument_id)
    inst = dio.load_instruments(data_dir)[0]
    vpl_unit = inst["tick_size"] * inst["lot_size"] * inst["contract_size"]

    def load_onnx_actor(d):
        man = Manifest.from_file(os.path.join(d, "manifest.json")).raw
        sess = ort.InferenceSession(os.path.join(d, man["onnx"]["file"]),
                                    providers=["CPUExecutionProvider"])
        feats = man["feature_list"]
        mean = np.array(man["normalization"]["mean"], dtype=np.float32)
        std = np.array(man["normalization"]["std"], dtype=np.float32)
        return sess, feats, mean, std

    base_sess, feats, mean, std = load_onnx_actor(base_dir)
    ro_sess, _, _, _ = load_onnx_actor(risk_off_dir)
    mode = {"m": "base"}
    prev_action = {"v": 0.0}

    def onnx_act(sess, t, position, equity):
        f = compute_features_v2(bars, t, position, vpl_unit * int(bars["close"][t]),
                                equity, sim.initial_cash_minor, prev_action["v"])
        x = np.array([f[k] for k in feats], dtype=np.float32)
        x = (x - mean) / std
        out = sess.run(None, {sess.get_inputs()[0].name: x.reshape(1, -1)})[0]
        a = float(np.asarray(out).reshape(-1)[0])
        return max(-1.0, min(1.0, a))

    X_all, Y_all = [], []
    for ep in range(episodes):
        ep_id = seed + ep
        sim.episode_seed_used = seed
        sim.episode_id_used = ep_id
        r = EpisodeRunner(bars, inst, sim, None, seed, ep_id)
        mode["m"] = "base"
        prev_action["v"] = 0.0
        while not r.done:
            obs = r.begin_bar()
            t = int(obs["t"])
            a = onnx_act(base_sess if mode["m"] == "base" else ro_sess,
                         t, obs["position"], obs["equity"])
            prev_action["v"] = a
            # record student input: v2 features WITH prev_action = current a (teacher's own)
            f = compute_features_v2(bars, t, obs["position"], vpl_unit * int(obs["close_tick"]),
                                    obs["equity"], sim.initial_cash_minor, prev_action["v"])
            X_all.append([f[k] for k in FEATURES])
            Y_all.append(a)
            r.end_bar(a)
            if hasattr(r, "dd_now_bp"):
                mode["m"] = "risk_off" if r.dd_now_bp > sim.switch_dd_bp else "base"
    return np.array(X_all, dtype=np.float32), np.array(Y_all, dtype=np.float32)


def distill(X: np.ndarray, Y: np.ndarray, out_dir: str, epochs: int = 200,
            v_max_minor: int = 5_000_000) -> dict:
    """Behavior-clones a single MLP student from teacher (obs, action) pairs."""
    import torch
    import torch.nn as nn

    torch.manual_seed(0)
    dim = X.shape[1]
    student = nn.Sequential(nn.Linear(dim, 64), nn.Tanh(), nn.Linear(64, 1), nn.Tanh())
    opt = torch.optim.Adam(student.parameters(), lr=1e-3)
    Xt = torch.tensor(X, dtype=torch.float32)
    Yt = torch.tensor(Y.reshape(-1, 1), dtype=torch.float32)
    for ep in range(epochs):
        pred = student(Xt)
        loss = nn.functional.mse_loss(pred, Yt)
        opt.zero_grad(); loss.backward(); opt.step()
    student.eval()
    with torch.no_grad():
        err = (student(Xt).numpy().reshape(-1) - Y)
    mae = float(np.abs(err).mean())

    os.makedirs(out_dir, exist_ok=True)
    onnx_path = os.path.join(out_dir, "policy.onnx")
    dummy = torch.zeros(1, dim, dtype=torch.float32)
    torch.onnx.export(student, dummy, onnx_path, input_names=["obs"],
                      output_names=["action"], opset_version=15)
    with open(onnx_path, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()
    manifest = {
        "schema_version": 1,
        "policy_id": os.path.basename(os.path.normpath(out_dir)),
        "feature_list": FEATURES,
        "history_length": 0,
        "history_stride": 1,
        "normalization": {"mean": [0.0] * dim, "std": [1.0] * dim},
        "action_space": {"dim": 1, "min": -1.0, "max": 1.0},
        "action_quantization": {"v_max_minor": v_max_minor},
        "onnx": {"file": "policy.onnx", "sha256": sha},
        "framework": "torch-distill",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    with open(os.path.join(out_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return {"n_samples": len(Y), "mae_teacher_vs_student": mae, "dim": dim}
