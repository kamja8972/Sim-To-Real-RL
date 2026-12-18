"""PPO training + ONNX export per §R3/R5 (M2).

Training: SB3 PPO, MLP 2x128 tanh (paper-scale small nets), curriculum ramp on
turnover/action-rate penalties, per-episode domain randomization.
Export: deterministic-mean actor -> policy.onnx + manifest.json (schema v1).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time

import numpy as np
import torch

from qtresearch.envs import Sim2RealEnv, FEATURES

EXPORT_VERSION = 1


def train(config_path: str, rand_path: str | None, total_timesteps: int,
          out_dir: str, seed: int = 42, curriculum_total_iters: int = 40,
          lr: float = 3e-4) -> dict:
    from stable_baselines3 import PPO
    from stable_baselines3.common.monitor import Monitor

    env = Sim2RealEnv(config_path, rand_path=rand_path, base_seed=seed,
                      episode_offset=seed * 1_000_003)
    env = Monitor(env)
    model = PPO(
        "MlpPolicy", env,
        policy_kwargs=dict(net_arch=[128, 128], activation_fn=torch.nn.Tanh),
        learning_rate=lr, n_steps=1024, batch_size=4096, n_epochs=4,
        gamma=0.99, gae_lambda=0.95, clip_range=0.2, ent_coef=0.0,
        seed=seed, verbose=0,
    )
    # curriculum: ramp fraction over training (paper-style: balance first, track later)
    t0 = time.time()
    iters = max(1, total_timesteps // 1024)
    for it in range(iters):
        frac = it / iters
        env_train = env.env_ref if hasattr(env, "env_ref") else env
        # Monitor wraps env: reach inner Sim2RealEnv
        inner = env
        while hasattr(inner, "env"):
            inner = inner.env
        inner.set_iter_fraction(frac)
        model.learn(total_timesteps=1024, reset_num_timesteps=False, progress_bar=False)
    dt = time.time() - t0

    # quick evaluation (deterministic actions)
    eval_env = Sim2RealEnv(config_path, rand_path=rand_path, base_seed=seed + 777,
                           episode_offset=555_000)
    obs, _ = eval_env.reset()
    done = False
    total_r = 0.0
    steps = 0
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, r, term, trunc, info = eval_env.step(action)
        total_r += r
        steps += 1
        done = term or trunc
    stats = {"train_seconds": round(dt, 1), "eval_steps": steps,
             "eval_total_reward": round(total_r, 4),
             "eval_final_equity": info.get("equity"),
             "eval_terminated_reason": info.get("terminated_reason")}
    os.makedirs(out_dir, exist_ok=True)
    model.save(os.path.join(out_dir, "ppo_model"))
    with open(os.path.join(out_dir, "train_stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    return stats


def export_onnx(model_dir: str, out_dir: str, config_path: str) -> str:
    """Export deterministic-mean actor to ONNX + manifest.json. Returns model dir."""
    from stable_baselines3 import PPO
    from qtresearch.engine_ref.config import SimConfig

    model = PPO.load(os.path.join(model_dir, "ppo_model"))
    policy = model.policy

    class Actor(torch.nn.Module):
        def __init__(self, pol):
            super().__init__()
            self.latent_pi = pol.mlp_extractor.policy_net
            self.action_net = pol.action_net

        def forward(self, obs: torch.Tensor) -> torch.Tensor:
            return self.action_net(self.latent_pi(obs))

    actor = Actor(policy).eval()
    dummy = torch.zeros(1, len(FEATURES), dtype=torch.float32)
    os.makedirs(out_dir, exist_ok=True)
    onnx_path = os.path.join(out_dir, "policy.onnx")
    torch.onnx.export(actor, dummy, onnx_path, input_names=["obs"],
                      output_names=["action"], dynamic_axes={"obs": {0: "batch"}},
                      opset_version=15)

    sim = SimConfig.from_file(config_path)
    with open(onnx_path, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()
    manifest = {
        "schema_version": EXPORT_VERSION,
        "policy_id": os.path.basename(out_dir.rstrip("/\\")),
        "feature_list": FEATURES,
        "history_length": 0,
        "history_stride": 1,
        "normalization": {"mean": [0.0] * len(FEATURES), "std": [1.0] * len(FEATURES)},
        "action_space": {"dim": 1, "min": -1.0, "max": 1.0},
        "action_quantization": {"v_max_minor": sim.v_max_minor},
        "onnx": {"file": "policy.onnx", "sha256": sha},
        "framework": f"torch-{torch.__version__}/sb3",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    with open(os.path.join(out_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return out_dir


def eval_onnx(model_dir: str, config_path: str, rand_path: str | None = None,
              seed: int = 999) -> dict:
    """Evaluate an exported ONNX policy through the engine (Python side)."""
    import onnxruntime as ort
    from qtresearch.engine_ref.config import SimConfig, Randomization, Manifest
    from qtresearch.engine_ref.engine import run_episode, value_per_lot
    from qtresearch.envs.sim_env import compute_features
    from qtresearch.dataio import io as dio
    from qtresearch.engine_ref.runner import resolve_data_dir, find_repo_root

    repo = find_repo_root(config_path)
    sim = SimConfig.from_file(config_path)
    rand = Randomization.from_file(rand_path).raw if rand_path else None
    data_dir = resolve_data_dir(sim, repo)
    bars = dio.load_bars(data_dir, sim.instrument_id)
    inst = dio.load_instruments(data_dir)[0]
    manifest = Manifest.from_file(os.path.join(model_dir, "manifest.json")).raw
    sess = ort.InferenceSession(os.path.join(model_dir, manifest["onnx"]["file"]),
                                providers=["CPUExecutionProvider"])
    feats = manifest["feature_list"]
    mean = np.array(manifest["normalization"]["mean"], dtype=np.float32)
    std = np.array(manifest["normalization"]["std"], dtype=np.float32)
    actions_log: list[float] = []
    obs_log: list[list[float]] = []

    def policy(obs: dict) -> float:
        t = int(obs["t"])
        f = compute_features(bars, t, obs["position"],
                             value_per_lot(int(obs["close_tick"]), inst),
                             obs["equity"], obs["initial_cash"], obs.get("prev_action", 0.0))
        x = np.array([f[k] for k in feats], dtype=np.float32)
        x = (x - mean) / std
        obs_log.append([float(v) for v in x])
        out = sess.run(None, {sess.get_inputs()[0].name: x.reshape(1, -1)})[0]
        a = float(np.asarray(out).reshape(-1)[0])
        actions_log.append(a)
        return max(-1.0, min(1.0, a))

    res = run_episode(bars, inst, sim, rand, policy, seed, 0)
    return {"summary": res.summary, "n_actions": len(actions_log),
            "first5_actions": [round(a, 4) for a in actions_log[:5]],
            "obs": {"rows": len(obs_log), "dim": len(feats), "data": obs_log},
            "actions": actions_log}
