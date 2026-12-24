"""Multi-asset HRL (engine_spec E16, v1.5): one shared router, per-asset routing.

E15's skill router is reused unchanged (7 regime features -> K skills). E16
adds the multi-asset layer on top of the verified MultiAssetRunner (E14):
deployment routes each asset independently through the SAME router (batched
(N, 7) inference, row-wise argmax); the account-level drawdown is shared.
Upper-level training applies the chosen skill to ALL assets (account reward =
interval delta-equity minus a turnover penalty), so the router learns
regime->skill quality on the shared account. v1.5 is Python-only; the Rust
mirror and a golden case are deferred to a follow-up.
"""
from __future__ import annotations

import hashlib
import json
import os
import time

import gymnasium as gym
import numpy as np

from qtresearch.dataio import io as dio
from qtresearch.engine_ref.config import SimConfig
from qtresearch.engine_ref.engine import value_per_lot
from qtresearch.engine_ref.engine_multi import MultiAssetRunner
from qtresearch.engine_ref.runner import resolve_data_dir, find_repo_root
from qtresearch.policies.hrl import (DEFAULT_INTERVAL, REGIME_FEATURES,
                                     SKILL_NAMES, make_skill)


def _asset_view(obs: dict, i: int) -> dict:
    """Single-asset view of a multi obs (skills read t / close_tick)."""
    return {"t": obs["t"], "close_tick": float(obs["closes"][i])}


def regime_vector_multi(bars_list: list[dict], t: int, obs: dict,
                        inst_list: list[dict], initial_cash: int,
                        prev_actions: list[float]) -> list[list[float]]:
    """Per-asset E15 regime vectors; dd_norm is the shared account drawdown."""
    from qtresearch.envs.sim_env import compute_features
    out = []
    for i, (bars, inst) in enumerate(zip(bars_list, inst_list)):
        close_i = int(obs["closes"][i])
        vpl = value_per_lot(close_i, inst)
        f = compute_features(bars, t, int(obs["positions"][i]), vpl,
                             int(obs["equity"]), initial_cash,
                             float(prev_actions[i]))
        out.append([f["log_ret_1"], f["log_ret_5"], f["log_ret_20"], f["vol_20"],
                    f["pos_frac"], f["unreal_bp"], float(obs["dd_now_bp"]) / 1000.0])
    return out


# ---- E16.1 deployment policy (shared router, per-asset skill) ----
class MultiHierarchicalPolicy:
    """Loads router.onnx once; routes each asset every `decision_interval` bars."""

    def __init__(self, router_dir: str, bars_list: list[dict],
                 inst_list: list[dict], sim,
                 decision_interval: int | None = None):
        import onnxruntime as ort
        with open(os.path.join(router_dir, "manifest.json"), encoding="utf-8") as f:
            m = json.load(f)
        self.skills = list(m["skills"])
        self.interval = int(decision_interval or m.get("decision_interval",
                                                       DEFAULT_INTERVAL))
        self.sess = ort.InferenceSession(
            os.path.join(router_dir, m["router"]["file"]),
            providers=["CPUExecutionProvider"])
        self.bars_list = bars_list
        self.inst_list = inst_list
        self.sim = sim
        self.n = len(bars_list)
        self.first_closes = [b["close"][0] for b in bars_list]
        self.active = None
        self.prev_actions = [0.0] * self.n

    def reset(self) -> None:
        self.active = None
        self.prev_actions = [0.0] * self.n

    def __call__(self, obs: dict) -> list[float]:
        t = int(obs["t"])
        if t == 0:
            self.reset()
        if self.active is None or t % self.interval == 0:
            vecs = regime_vector_multi(self.bars_list, t, obs, self.inst_list,
                                       self.sim.initial_cash_minor,
                                       self.prev_actions)
            x = np.array(vecs, dtype=np.float32).reshape(self.n, -1)
            logits = self.sess.run(None, {self.sess.get_inputs()[0].name: x})[0]
            idxs = np.argmax(np.asarray(logits).reshape(self.n, -1), axis=1)
            self.active = [make_skill(self.skills[int(j)], _asset_view(obs, i),
                                      self.first_closes[i])
                           for i, j in enumerate(idxs)]
        a_vec = [float(self.active[i](_asset_view(obs, i))) for i in range(self.n)]
        self.prev_actions = list(a_vec)
        return a_vec


# ---- E16.2 upper-level training env (account reward) ----
class UpperLevelEnvMulti(gym.Env):
    """Gymnasium env wrapping MultiAssetRunner at decision granularity.

    action = skill index (Discrete(K)), applied to ALL assets for `interval`
    bars; observation = mean of the per-asset regime vectors (7, same layout
    as E15); reward = account interval delta-equity (bp/100) minus a turnover
    penalty on |sum dq|.
    """

    metadata = {"render_modes": []}

    def __init__(self, config_path: str, decision_interval: int = DEFAULT_INTERVAL,
                 base_seed: int = 42, episode_offset: int = 0,
                 turnover_penalty: float = 0.01):
        self.config_path = config_path
        self.interval = int(decision_interval)
        self.base_seed = int(base_seed)
        self.episode_offset = int(episode_offset)
        self.turnover_penalty = float(turnover_penalty)
        repo = find_repo_root(config_path)
        self.sim = SimConfig.from_file(config_path)
        data_dir = resolve_data_dir(self.sim, repo)
        ids = list(self.sim.instruments)
        by_id = {inst["instrument_id"]: inst for inst in dio.load_instruments(data_dir)}
        self.inst_list = [by_id[i] for i in ids]
        self.bars_list = [dio.load_bars(data_dir, i) for i in ids]
        self.first_closes = [b["close"][0] for b in self.bars_list]
        self.action_space = gym.spaces.Discrete(len(SKILL_NAMES))
        self.observation_space = gym.spaces.Box(
            -np.inf, np.inf, shape=(len(REGIME_FEATURES),), dtype=np.float32)

    def _mean_regime_obs(self) -> np.ndarray:
        vecs = regime_vector_multi(self.bars_list, int(self.obs["t"]), self.obs,
                                   self.inst_list, self.sim.initial_cash_minor,
                                   self.prev_actions)
        return np.mean(np.array(vecs, dtype=np.float64), axis=0).astype(np.float32)

    def reset(self, *, seed=None, options=None):
        self._ep = getattr(self, "_ep", 0) + 1
        ep_id = self.base_seed * 1_000_003 + self.episode_offset + self._ep
        self.runner = MultiAssetRunner(self.bars_list, self.inst_list, self.sim,
                                       None, self.base_seed, ep_id)
        self.obs = self.runner.begin_bar()
        self.prev_actions = [0.0] * self.runner.n_assets
        self._eq_prev = int(self.obs["equity"])
        return self._mean_regime_obs(), {}

    def step(self, action):
        idx = int(action)
        skills = [make_skill(SKILL_NAMES[idx], _asset_view(self.obs, i),
                             self.first_closes[i])
                  for i in range(self.runner.n_assets)]
        total_dq = 0
        for _ in range(self.interval):
            if self.runner.done:
                break
            a_vec = [float(s(_asset_view(self.obs, i)))
                     for i, s in enumerate(skills)]
            info = self.runner.end_bar(a_vec)
            total_dq += int(info["dq_exec"])
            if self.runner.done:
                break
            self.obs = self.runner.begin_bar()
        eq_now = (self.runner.equity_curve[-1][1]
                  if self.runner.equity_curve else self.sim.initial_cash_minor)
        reward = (eq_now - self._eq_prev) / max(1, self.sim.initial_cash_minor) * 100.0
        reward -= self.turnover_penalty * abs(total_dq)
        self._eq_prev = eq_now
        term = self.runner.terminated_reason in ("bankruptcy", "max_drawdown")
        trunc = (not term) and self.runner.t >= self.runner.n - 1
        return self._mean_regime_obs(), float(reward), term, trunc, {"skill": SKILL_NAMES[idx]}


# ---- E16.3 upper training + router export ----
def train_upper_multi(config_path: str, total_timesteps: int, out_dir: str,
                      seed: int = 42,
                      decision_interval: int = DEFAULT_INTERVAL) -> dict:
    from stable_baselines3 import PPO
    from stable_baselines3.common.monitor import Monitor
    import torch

    env = Monitor(UpperLevelEnvMulti(config_path,
                                     decision_interval=decision_interval,
                                     base_seed=seed))
    model = PPO("MlpPolicy", env,
                policy_kwargs=dict(net_arch=[64, 64], activation_fn=torch.nn.Tanh),
                n_steps=512, batch_size=256, n_epochs=4, verbose=0, seed=seed)
    model.learn(total_timesteps=total_timesteps)
    os.makedirs(out_dir, exist_ok=True)
    model.save(os.path.join(out_dir, "upper_ppo"))

    pol = model.policy
    router = torch.nn.Sequential(pol.mlp_extractor.policy_net, pol.action_net).eval()
    dummy = torch.zeros(1, len(REGIME_FEATURES), dtype=torch.float32)
    onnx_path = os.path.join(out_dir, "router.onnx")
    torch.onnx.export(router, dummy, onnx_path, input_names=["regime"],
                      output_names=["logits"], opset_version=15,
                      dynamic_axes={"regime": {0: "batch"}, "logits": {0: "batch"}})
    with open(onnx_path, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()
    manifest = {
        "schema_version": 1,
        "type": "hrl-multi",
        "skills": SKILL_NAMES,
        "decision_interval": decision_interval,
        "feature_list": REGIME_FEATURES,
        "router": {"file": "router.onnx", "sha256": sha},
        "timesteps": total_timesteps,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    with open(os.path.join(out_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return {"timesteps": total_timesteps, "decision_interval": decision_interval,
            "skills": SKILL_NAMES, "type": "hrl-multi", "router_sha256": sha}
