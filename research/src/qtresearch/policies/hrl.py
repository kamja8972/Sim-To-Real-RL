"""Hierarchical RL (engine_spec E15, v1.4): regime router + deterministic skills.

Upper level: SB3 PPO over a Discrete(K) skill index, observing 7 regime
features (envs.sim_env.compute_features + dd_norm), re-deciding every
`decision_interval` bars (deterministic argmax over router.onnx logits).
Lower level: deterministic skills (sine/chase/flat), fresh instance per
decision (option-reset semantics). v1.4 is Python-only; the Rust mirror and
a golden case are deferred to a follow-up.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import time

import gymnasium as gym
import numpy as np

from qtresearch.dataio import io as dio
from qtresearch.engine_ref.config import SimConfig
from qtresearch.engine_ref.engine import EpisodeRunner, value_per_lot
from qtresearch.engine_ref.runner import resolve_data_dir, find_repo_root

SKILL_NAMES = ["sine", "chase", "flat"]
REGIME_FEATURES = ["log_ret_1", "log_ret_5", "log_ret_20", "vol_20",
                   "pos_frac", "unreal_bp", "dd_norm"]
DEFAULT_INTERVAL = 20


# ---- E15.1 deterministic skills (fresh instance per decision) ----
class SineSkill:
    """a = amplitude * sin(2*pi*t/period) with an internal bar counter."""

    def __init__(self, period: float = 200.0, amplitude: float = 0.6):
        self.period = float(period)
        self.amplitude = float(amplitude)

    def __call__(self, obs: dict) -> float:
        a = self.amplitude * math.sin(2 * math.pi * float(obs["t"]) / self.period)
        return max(-1.0, min(1.0, a))


class ChaseSkill:
    """Mean reversion: a = tanh((ref - close) / (0.01 * ref))."""

    def __init__(self, ref_close: float):
        self.ref = float(ref_close)

    def __call__(self, obs: dict) -> float:
        ref = self.ref
        if ref <= 0:
            return 0.0
        a = math.tanh((ref - float(obs["close_tick"])) / (0.01 * ref))
        return max(-1.0, min(1.0, a))


class FlatSkill:
    """No position: a = 0."""

    def __call__(self, obs: dict) -> float:
        return 0.0


def make_skill(name: str, obs: dict, first_close: float):
    if name == "sine":
        return SineSkill()
    if name == "chase":
        return ChaseSkill(first_close)
    if name == "flat":
        return FlatSkill()
    raise ValueError(f"unknown skill: {name}")


# ---- E15.2 regime features (7, fixed order) ----
def regime_vector(bars: dict, t: int, obs: dict, inst: dict,
                  initial_cash: int, prev_action: float) -> list[float]:
    from qtresearch.envs.sim_env import compute_features
    vpl = value_per_lot(int(obs["close_tick"]), inst)
    f = compute_features(bars, t, int(obs["position"]), vpl,
                         int(obs["equity"]), initial_cash, float(prev_action))
    return [f["log_ret_1"], f["log_ret_5"], f["log_ret_20"], f["vol_20"],
            f["pos_frac"], f["unreal_bp"], float(obs["dd_now_bp"]) / 1000.0]


# ---- E15.3 upper-level training env ----
class UpperLevelEnv(gym.Env):
    """Gymnasium env wrapping the verified EpisodeRunner at decision granularity.

    action = skill index (Discrete(K)); the chosen skill drives `interval` bars;
    reward = interval delta-equity (bp/100) minus a turnover penalty.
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
        self.bars = dio.load_bars(data_dir, self.sim.instrument_id)
        self.inst = dio.load_instruments(data_dir)[0]
        self.first_close = self.bars["close"][0]
        self.action_space = gym.spaces.Discrete(len(SKILL_NAMES))
        self.observation_space = gym.spaces.Box(
            -np.inf, np.inf, shape=(len(REGIME_FEATURES),), dtype=np.float32)

    def _regime_obs(self) -> np.ndarray:
        obs = self.obs
        vec = regime_vector(self.bars, int(obs["t"]), obs, self.inst,
                            self.sim.initial_cash_minor, self.prev_action)
        return np.array(vec, dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        self._ep = getattr(self, "_ep", 0) + 1
        ep_id = self.base_seed * 1_000_003 + self.episode_offset + self._ep
        self.runner = EpisodeRunner(self.bars, self.inst, self.sim, None,
                                    self.base_seed, ep_id)
        self.obs = self.runner.begin_bar()
        self.prev_action = 0.0
        self._eq_prev = int(self.obs["equity"])
        return self._regime_obs(), {}

    def step(self, action):
        idx = int(action)
        skill = make_skill(SKILL_NAMES[idx], self.obs, self.first_close)
        total_dq = 0
        for _ in range(self.interval):
            if self.runner.done:
                break
            a = float(skill(self.obs))
            info = self.runner.end_bar(a)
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
        return self._regime_obs(), float(reward), term, trunc, {"skill": SKILL_NAMES[idx]}


# ---- E15.3 upper training + router export ----
def train_upper(config_path: str, total_timesteps: int, out_dir: str,
                seed: int = 42, decision_interval: int = DEFAULT_INTERVAL) -> dict:
    from stable_baselines3 import PPO
    from stable_baselines3.common.monitor import Monitor
    import torch

    env = Monitor(UpperLevelEnv(config_path, decision_interval=decision_interval,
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
            "skills": SKILL_NAMES, "router_sha256": sha}


# ---- E15 evaluation policy (engine_ref PolicyFn) ----
class HierarchicalPolicy:
    """Loads router.onnx; argmax selects a skill every `decision_interval` bars."""

    def __init__(self, router_dir: str, bars: dict, inst: dict, sim,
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
        self.bars = bars
        self.inst = inst
        self.sim = sim
        self.first_close = bars["close"][0]
        self.active = None
        self.prev_action = 0.0

    def reset(self) -> None:
        self.active = None
        self.prev_action = 0.0

    def __call__(self, obs: dict) -> float:
        t = int(obs["t"])
        if t == 0:
            self.reset()
        if self.active is None or t % self.interval == 0:
            vec = regime_vector(self.bars, t, obs, self.inst,
                                self.sim.initial_cash_minor, self.prev_action)
            x = np.array(vec, dtype=np.float32).reshape(1, -1)
            logits = self.sess.run(None, {self.sess.get_inputs()[0].name: x})[0].reshape(-1)
            idx = int(np.argmax(logits))
            self.active = make_skill(self.skills[idx], obs, self.first_close)
        a = float(self.active(obs))
        self.prev_action = a
        return a
