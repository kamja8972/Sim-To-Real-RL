"""Policies consumed by the reference engine. Deterministic given inputs.

- DummySine: action = amp * sin(2*pi*t/period)          (parity workhorse)
- DummyChase: action = tanh((ref - close)/(0.01*ref))   (price-dependent dummy)
- OnnxPolicy: ONNX Runtime inference per manifest       (T3 / trained policies)
- Composite:  base/risk_off switching at dd threshold   (engine_spec E10)
"""
from __future__ import annotations

import math
import os
from typing import Callable

import numpy as np

from qtresearch.engine_ref.config import Manifest

PolicyFn = Callable[[dict], float]


class DummySine:
    def __init__(self, period: int = 200, amplitude: float = 0.6) -> None:
        self.period = max(1, int(period))
        self.amplitude = float(amplitude)
        self.t = 0

    def __call__(self, obs: dict) -> float:
        a = self.amplitude * math.sin(2.0 * math.pi * self.t / self.period)
        self.t += 1
        return max(-1.0, min(1.0, a))


class DummyChase:
    def __init__(self, ref_price: float) -> None:
        self.ref = float(ref_price)

    def __call__(self, obs: dict) -> float:
        c = float(obs["close_tick"])
        return max(-1.0, min(1.0, math.tanh((self.ref - c) / (0.01 * self.ref))))


class OnnxPolicy:
    """Loads policy.onnx + manifest.json; input = manifest feature_list order.

    Feature resolution per name: raw engine obs keys (close_tick, t, position, ...)
    first, then computed features via compute_features(bars, ...) — identical math
    to the env wrapper and to engine-ort (Rust) so both sides stay bit-equal.
    """

    def __init__(self, model_dir: str, bars: dict | None = None,
                 inst: dict | None = None, initial_cash: int = 0) -> None:
        import onnxruntime as ort
        self.manifest = Manifest.from_file(os.path.join(model_dir, "manifest.json"))
        self.sess = ort.InferenceSession(os.path.join(model_dir, self.manifest.raw["onnx"]["file"]),
                                         providers=["CPUExecutionProvider"])
        m = self.manifest.raw
        self.features = m["feature_list"]
        self.hist_len = int(m["history_length"])
        self.hist_stride = int(m["history_stride"])
        self.mean = np.array(m["normalization"]["mean"], dtype=np.float32)
        self.std = np.array(m["normalization"]["std"], dtype=np.float32)
        self.history: list[np.ndarray] = []
        self.bars = bars
        self.inst = inst
        self.initial_cash = initial_cash
        self._prev_action = 0.0
        self._computed_cache: dict | None = None

    def reset(self) -> None:
        self.history = []
        self._prev_action = 0.0
        self._computed_cache = None

    def _features(self, obs: dict) -> np.ndarray:
        from qtresearch.envs.sim_env import compute_features
        computed: dict[str, float] = {}
        if self.bars is not None and self.inst is not None:
            t = int(obs["t"])
            vpl = (int(obs["close_tick"]) * self.inst["tick_size"]
                   * self.inst["lot_size"] * self.inst["contract_size"])
            computed = compute_features(self.bars, t, obs.get("position", 0), vpl,
                                        obs.get("equity", 0), obs.get("initial_cash", self.initial_cash),
                                        self._prev_action)
        merged = dict(computed)
        merged.update({k: float(v) for k, v in obs.items()})
        vals = [float(merged[name]) for name in self.features]
        return np.asarray(vals, dtype=np.float32)

    def __call__(self, obs: dict) -> float:
        x = self._features(obs)
        x = (x - self.mean) / self.std
        self.history.append(x)
        if self.hist_len > 0:
            window = self.history[-self.hist_len::self.hist_stride] if self.hist_stride > 1 \
                else self.history[-self.hist_len:]
            if len(window) < self.hist_len:
                while len(window) < self.hist_len:
                    window.insert(0, window[0] if window else np.zeros_like(x))
            arr = np.concatenate(window).astype(np.float32)
        else:
            arr = x
        out = self.sess.run(None, {self.sess.get_inputs()[0].name: arr.reshape(1, -1)})[0]
        a = float(np.asarray(out).reshape(-1)[0])
        a = max(-1.0, min(1.0, a))
        self._prev_action = a
        return a


class Composite:
    def __init__(self, base: PolicyFn, risk_off: PolicyFn) -> None:
        self.base = base
        self.risk_off = risk_off
        self.mode = "base"

    def set_mode(self, mode: str) -> None:
        self.mode = mode

    def __call__(self, obs: dict) -> float:
        return self.risk_off(obs) if self.mode == "risk_off" else self.base(obs)


def build_policy(sim, first_close: float, bars: dict | None = None,
                 inst: dict | None = None) -> tuple[PolicyFn | None, object]:
    """Returns (policy_fn, controller). bars/inst enable computed features (onnx/composite)."""
    t = sim.policy_type
    if t == "none":
        return None, None
    if t == "dummy_sine":
        p = DummySine(**{k: v for k, v in sim.policy_params.items()
                         if k in ("period", "amplitude")})
        return p, p
    if t == "dummy_chase":
        p = DummyChase(first_close)
        return p, p
    if t == "onnx":
        pol = OnnxPolicy(sim.policy_path, bars=bars, inst=inst,
                         initial_cash=sim.initial_cash_minor)
        return pol, pol
    if t == "composite":
        base = OnnxPolicy(sim.policy_path, bars=bars, inst=inst,
                          initial_cash=sim.initial_cash_minor)
        ro = OnnxPolicy(sim.policy_path_risk_off, bars=bars, inst=inst,
                        initial_cash=sim.initial_cash_minor)
        c = Composite(base, ro)
        return c, c
    if t == "hrl":
        from qtresearch.policies.hrl import HierarchicalPolicy
        pol = HierarchicalPolicy(sim.policy_path, bars=bars, inst=inst, sim=sim)
        return pol, pol
    raise ValueError(f"unknown policy type: {t}")


class DummySineMulti:
    """E14.3 vector policy: a_i = amplitude * sin(2*pi*t/period + i*pi/N).

    Deterministic per-asset sine with a uniform phase split across N assets,
    producing two-sided flow in every instrument simultaneously.
    """

    def __init__(self, params: dict, n_assets: int):
        import math
        self._math = math
        self.period = float(params.get("period", 200))
        self.amplitude = float(params.get("amplitude", 0.6))
        self.n = int(n_assets)

    def __call__(self, obs) -> list[float]:
        t = float(obs["t"])
        m = self._math
        return [self.amplitude * m.sin(2 * m.pi * t / self.period + i * m.pi / self.n)
                for i in range(self.n)]
