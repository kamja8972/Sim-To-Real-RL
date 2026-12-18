"""Gymnasium environment driving the SAME verified EpisodeRunner as run_episode.

One gym step == one engine bar (engine_spec §E3):
  reset() -> begin_bar() at bar 0 -> obs_0
  step(a) -> end_bar(a) [order+risk+metrics at bar t] -> begin_bar() [fills at t+1] -> obs_{t+1}

Reward (per step): dEquity/V_max - fee/V_max - c2*|dq_exec|/q_unit - c3*|a - a_prev|
  c2/c3 follow a linear curriculum (paper's ramp: balance first, track later).
Terminal penalty on bankruptcy/max_drawdown exit.
"""
from __future__ import annotations

import math
from typing import Any

import gymnasium as gym
import numpy as np

from qtresearch.dataio import io as dio
from qtresearch.engine_ref.config import SimConfig, Randomization
from qtresearch.engine_ref.engine import EpisodeRunner, value_per_lot
from qtresearch.engine_ref.runner import resolve_data_dir, find_repo_root

FEATURES = ["log_ret_1", "log_ret_5", "log_ret_20", "vol_20",
            "pos_frac", "unreal_bp", "prev_action"]
# D5: v2 feature set adds order-book features (spread, depth imbalance).
FEATURES_V2 = FEATURES + ["spread_bp", "depth_imbalance"]
DEFAULT_CURRICULUM = {"c2_start": 0.0, "c2_end": 0.5, "c3_start": 0.0, "c3_end": 0.5}


def compute_features(bars: dict[str, list], t: int, position: int, vpl: int,
                     equity: int, initial_cash: int, prev_action: float) -> dict[str, float]:
    c = bars["close"]
    def logret(k: int) -> float:
        j = t - k
        if j < 0 or c[j] <= 0 or c[t] <= 0:
            return 0.0
        return math.log(c[t] / c[j])
    lo = max(1, t - 19)
    rets = [math.log(c[i] / c[i - 1]) for i in range(lo, t + 1) if c[i - 1] > 0 and c[i] > 0]
    vol20 = float(np.std(rets)) if len(rets) > 1 else 0.0
    return {
        "log_ret_1": logret(1), "log_ret_5": logret(5), "log_ret_20": logret(20),
        "vol_20": vol20,
        "pos_frac": (position * vpl) / max(1, initial_cash),
        "unreal_bp": (equity - initial_cash) / max(1, initial_cash) * 10000.0,
        "prev_action": prev_action,
    }


def compute_features_v2(bars: dict[str, list], t: int, position: int, vpl: int,
                        equity: int, initial_cash: int, prev_action: float) -> dict[str, float]:
    """v1 features + order-book features (D5): spread_bp, depth_imbalance."""
    base = compute_features(bars, t, position, vpl, equity, initial_cash, prev_action)
    c = bars["close"]; bb = bars["best_bid"]; ba = bars["best_ask"]
    bs = bars["bid_size"]; asz = bars["ask_size"]
    spread_bp = (ba[t] - bb[t]) / c[t] * 10000.0 if c[t] > 0 and ba[t] > bb[t] else 0.0
    total = bs[t] + asz[t]
    imb = (bs[t] - asz[t]) / total if total > 0 else 0.0
    base["spread_bp"] = spread_bp
    base["depth_imbalance"] = imb
    return base


class Sim2RealEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, config_path: str, rand_path: str | None = None,
                 base_seed: int = 42, episode_offset: int = 0,
                 curriculum: dict | None = None, iter_frac: float = 0.0,
                 reward_dd_penalty: float = 10.0,
                 feature_set: str = "v1",
                 history_length: int = 0, history_stride: int = 3):
        super().__init__()
        self.config_path = config_path
        self.rand_path = rand_path
        self.base_seed = base_seed
        self.episode_offset = episode_offset
        self.episode_counter = 0
        self.curriculum = dict(DEFAULT_CURRICULUM)
        if curriculum:
            self.curriculum.update(curriculum)
        self.iter_frac = iter_frac
        self.reward_dd_penalty = reward_dd_penalty
        # D5/D1: feature set + history window (D1: paper-style 30-step x stride 3)
        self.feature_set = feature_set
        self.feat_names = list(FEATURES_V2) if feature_set == "v2" else list(FEATURES)
        self.history_length = int(history_length)
        self.history_stride = max(1, int(history_stride))
        self._hist_buffer: list[np.ndarray] = []
        self._repo = find_repo_root(config_path)
        self.sim = SimConfig.from_file(config_path)
        self.rand = Randomization.from_file(rand_path).raw if rand_path else None
        data_dir = resolve_data_dir(self.sim, self._repo)
        self.bars = dio.load_bars(data_dir, self.sim.instrument_id)
        self.inst = dio.load_instruments(data_dir)[0]
        self._obs_dim = len(self.feat_names) * (self.history_length if self.history_length > 0 else 1)
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf,
                                                shape=(self._obs_dim,), dtype=np.float32)
        self._runner: EpisodeRunner | None = None
        self._prev_action = 0.0
        self._last_action = 0.0

    def set_iter_fraction(self, frac: float) -> None:
        self.iter_frac = min(1.0, max(0.0, frac))

    def _curriculum_coefs(self) -> tuple[float, float]:
        c = self.curriculum
        ramp = self.iter_frac
        c2 = c["c2_start"] + (c["c2_end"] - c["c2_start"]) * ramp
        c3 = c["c3_start"] + (c["c3_end"] - c["c3_start"]) * ramp
        return c2, c3

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        sim = self.sim
        sim.episode_seed_used = self.base_seed
        ep_id = self.episode_offset + self.episode_counter
        self.episode_counter += 1
        sim.episode_id_used = ep_id
        self._runner = EpisodeRunner(self.bars, self.inst, sim, self.rand,
                                     self.base_seed, ep_id)
        self._prev_action = 0.0
        self._last_action = 0.0
        self._hist_buffer = []
        obs = self._obs_at_current_bar()
        return obs, {"episode_id": ep_id}

    def _obs_at_current_bar(self) -> np.ndarray:
        r = self._runner
        compute = compute_features_v2 if self.feature_set == "v2" else compute_features
        feats = compute(self.bars, r.t, r.position,
                        value_per_lot(r.cl[r.t], self.inst),
                        r.equity_at(r.cl[r.t]), self.sim.initial_cash_minor,
                        self._prev_action)
        x = np.array([feats[k] for k in self.feat_names], dtype=np.float32)
        if self.history_length <= 0:
            return x
        # D1: sliding window over feature frames, sparsely sampled by stride,
        # front-padded with the first frame until the buffer fills (paper-style).
        self._hist_buffer.append(x)
        stride = self.history_stride
        if stride > 1:
            window = self._hist_buffer[-self.history_length::stride]
        else:
            window = self._hist_buffer[-self.history_length:]
        while len(window) < self.history_length:
            window.insert(0, window[0] if window else x)
        return np.concatenate(window, dtype=np.float32)

    def step(self, action):
        r = self._runner
        a = float(np.clip(np.asarray(action).reshape(-1)[0], -1.0, 1.0))
        equity_before = r.equity_at(r.cl[r.t]) if r.t >= 0 else self.sim.initial_cash_minor

        r.end_bar(a)            # order + risk + metrics at bar t (action from obs_t)
        fee_t = r.last_fee
        dq_exec = r.last_dq_exec
        terminated_reason = r.terminated_reason
        bar_advanced = False
        if r.terminated_reason is None and r.t < r.n - 1:
            r.begin_bar()       # fills at bar t+1 -> obs_{t+1}
            bar_advanced = True

        equity_after = r.equity_at(r.cl[r.t])
        v_max = self.sim.v_max_minor
        reward = (equity_after - equity_before) / v_max
        reward -= fee_t / v_max
        c2, c3 = self._curriculum_coefs()
        q_unit = max(1.0, v_max / max(1, value_per_lot(r.cl[r.t], self.inst)))
        reward -= c2 * abs(dq_exec) / q_unit
        reward -= c3 * abs(a - self._prev_action)
        self._prev_action = a
        self._last_action = a

        terminated = terminated_reason in ("bankruptcy", "max_drawdown")
        if terminated:
            reward -= self.reward_dd_penalty
        truncated = (r.t >= r.n - 1) and not terminated
        obs = self._obs_at_current_bar()
        info = {"equity": equity_after, "bar": r.t, "terminated_reason": terminated_reason}
        return obs, float(reward), terminated, truncated, info

    def render(self):
        if self._runner is not None:
            r = self._runner
            print(f"bar={r.t} pos={r.position} cash={r.cash} eq={r.equity_at(r.cl[r.t])}")
