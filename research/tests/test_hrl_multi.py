"""B3/E16 multi-asset HRL tests: per-asset routing, N=1 equivalence, train+sim."""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))), "research", "src"))

import numpy as np  # noqa: E402

from qtresearch.dataio import io as dio  # noqa: E402
from qtresearch.dataio.generate import write_multi_dataset  # noqa: E402
from qtresearch.engine_ref.config import SimConfig  # noqa: E402
from qtresearch.engine_ref.engine import EpisodeRunner  # noqa: E402
from qtresearch.engine_ref.engine_multi import MultiAssetRunner  # noqa: E402
from qtresearch.engine_ref.runner import run_from_config  # noqa: E402
from qtresearch.policies.hrl import SKILL_NAMES, HierarchicalPolicy  # noqa: E402
from qtresearch.policies.hrl_multi import (  # noqa: E402
    MultiHierarchicalPolicy, UpperLevelEnvMulti, regime_vector_multi,
    train_upper_multi)

REPO = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))  # repo/research/tests -> repo

CFG = os.path.join(REPO, "configs", "sim_l0_tiny.toml")
ROUTER = os.path.join(REPO, "models", "hrl_router")  # committed golden case14 router
DATA = os.path.join(REPO, "data", "multi2")          # E14 test dataset
WORK = os.path.join(REPO, "engine", "target", "tmp_hrl_multi")  # gitignored

SPECS = [
    {"instrument_id": 1, "seed": 11, "price0": 1_500_000, "symbol": "SIM/USD"},
    {"instrument_id": 2, "seed": 99, "price0": 900_000, "symbol": "ALT/USD"},
]


def _multi_setup():
    write_multi_dataset(DATA, 4, SPECS)
    bars_list = [dio.load_bars(DATA, i) for i in (1, 2)]
    inst_list = dio.load_instruments(DATA)
    cfg = SimConfig.from_file(CFG)
    return bars_list, inst_list, cfg


def _write_cfg(path: str, policy_type: str, policy_path: str = None,
               data_rel: str = "data/multi2") -> str:
    toml = f"""schema_version = 1

[data]
dir = "{data_rel}"

[episode]
initial_cash_minor = 10_000_000
instruments = [1, 2]

[risk]
v_max_minor = 3_000_000
max_leverage = 2.0
max_position_lots = 0
daily_loss_limit_minor = 200_000
max_drawdown_bp = 3_000

[execution]
fill_model = "L0"
latency_ns = 0
slippage_ticks = 1.0
slippage_noise_std = 0.0
impact_lambda = 0.0
gap_prob = 0.0
gap_max_ticks = 0

[policy]
type = "{policy_type}"
"""
    if policy_path:
        toml += f'path = "{policy_path}"\n'
    toml += """
[metrics]
bars_per_year = 98_280
"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(toml)
    return path


class _StubSession:
    """Duck-typed ORT session returning fixed logits (routing tests)."""

    def __init__(self, logits):
        self._logits = np.asarray(logits, dtype=np.float32)
        self.inp = type("In", (), {"name": "regime"})()

    def get_inputs(self):
        return [self.inp]

    def run(self, _outputs, feeds):
        return [self._logits]


def _always_sine_router(out_dir: str) -> str:
    """Crafted router whose argmax is always skill 0 (sine) - deterministic."""
    import hashlib

    import torch

    from qtresearch.policies.hrl import REGIME_FEATURES

    lin = torch.nn.Linear(7, len(SKILL_NAMES))
    with torch.no_grad():
        lin.weight.zero_()
        lin.bias.copy_(torch.tensor([100.0] + [0.0] * (len(SKILL_NAMES) - 1)))
    os.makedirs(out_dir, exist_ok=True)
    onnx_path = os.path.join(out_dir, "router.onnx")
    torch.onnx.export(lin.eval(), torch.zeros(1, 7), onnx_path,
                      input_names=["regime"], output_names=["logits"],
                      opset_version=15,
                      dynamic_axes={"regime": {0: "batch"},
                                    "logits": {0: "batch"}})
    with open(onnx_path, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()
    manifest = {"schema_version": 1, "type": "hrl-multi", "skills": SKILL_NAMES,
                "decision_interval": 20, "feature_list": REGIME_FEATURES,
                "router": {"file": "router.onnx", "sha256": sha},
                "timesteps": 0, "created_at": "test"}
    with open(os.path.join(out_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return out_dir


def test_regime_vector_multi_per_asset():
    bars_list, inst_list, cfg = _multi_setup()
    runner = MultiAssetRunner(bars_list, inst_list, cfg, None, 42, 0)
    obs = runner.begin_bar()
    runner.end_bar([0.1, -0.2])
    obs = runner.begin_bar()
    vecs = regime_vector_multi(bars_list, int(obs["t"]), obs, inst_list,
                               cfg.initial_cash_minor, [0.1, -0.2])
    assert len(vecs) == 2 and all(len(v) == 7 for v in vecs)
    assert vecs[0][6] == vecs[1][6]  # dd_norm = shared account drawdown


def test_multi_policy_routes_per_asset():
    bars_list, inst_list, cfg = _multi_setup()
    pol = MultiHierarchicalPolicy(ROUTER, bars_list, inst_list, cfg)
    # asset 0 -> sine (idx 0), asset 1 -> flat (idx 2)
    pol.sess = _StubSession([[10.0, 0.0, 0.0], [0.0, 0.0, 10.0]])
    obs = {"t": 0.0, "cash": 9_000_000, "equity": 10_000_000,
           "initial_cash": 10_000_000, "dd_now_bp": 0.0, "flat_for_day": False,
           "positions": [0, 0], "closes": [1_500_000.0, 900_000.0],
           "volumes": [100.0, 100.0]}
    assert pol(obs)[1] == 0.0                       # flat
    for t in (1.0, 2.0, 3.0):                        # active skills persist
        a = pol(dict(obs, t=t))
        assert a[0] != 0.0                           # sine fires
        assert a[1] == 0.0
    # new decision at t=20 swaps the routes (fresh skill instances)
    pol.sess = _StubSession([[0.0, 0.0, 10.0], [10.0, 0.0, 0.0]])
    a20 = pol(dict(obs, t=20.0))
    assert a20[0] == 0.0 and a20[1] != 0.0


def test_n1_equivalence_multi_vs_single_hrl():
    """E16.4: same router, N=1 multi run == single-asset E15 run."""
    write_multi_dataset(DATA, 4, [SPECS[0]])
    bars = dio.load_bars(DATA, 1)
    inst = dio.load_instruments(DATA)[0]
    cfg = SimConfig.from_file(CFG)

    pol = HierarchicalPolicy(ROUTER, bars, inst, cfg)
    r1 = EpisodeRunner(bars, inst, cfg, None, 42, 0)
    while not r1.done:
        o = r1.begin_bar()
        r1.end_bar(pol(o))
    res1 = r1.result()

    mpol = MultiHierarchicalPolicy(ROUTER, [bars], [inst], cfg)
    rm = MultiAssetRunner([bars], [inst], cfg, None, 42, 0)
    while not rm.done:
        o = rm.begin_bar()
        rm.end_bar(mpol(o))
    resm = rm.result()

    assert res1.summary == resm.summary
    trades_m = [{k: v for k, v in tr.items() if k != "instrument_id"}
                for tr in resm.trades]
    assert trades_m == res1.trades
    orders_m = [{k: v for k, v in o.items() if k != "instrument_id"}
                for o in resm.orders]
    assert orders_m == res1.orders


def test_upper_env_multi_smoke():
    data_dir = os.path.join(WORK, "data")
    write_multi_dataset(data_dir, 4, SPECS)
    cfg = _write_cfg(os.path.join(WORK, "smoke.toml"), "none",
                     data_rel="engine/target/tmp_hrl_multi/data")
    env = UpperLevelEnvMulti(cfg, decision_interval=20, base_seed=42)
    obs, info = env.reset(seed=123)
    assert obs.shape == (7,)
    assert env.action_space.n == len(SKILL_NAMES)
    for _ in range(3):
        obs, reward, term, trunc, info = env.step(0)
        assert obs.shape == (7,)
        assert isinstance(reward, float)


def test_train_upper_multi_end_to_end(tmp_path):
    out_dir = str(tmp_path / "hrl_multi_v1")
    data_dir = os.path.join(WORK, "data")
    write_multi_dataset(data_dir, 4, SPECS)
    data_rel = "engine/target/tmp_hrl_multi/data"
    cfg_train = _write_cfg(os.path.join(WORK, "train.toml"), "none",
                           data_rel=data_rel)
    stats = train_upper_multi(cfg_train, total_timesteps=512, out_dir=out_dir,
                              seed=42, decision_interval=20)
    assert stats["type"] == "hrl-multi"
    man = json.load(open(os.path.join(out_dir, "manifest.json"),
                         encoding="utf-8"))
    assert man["type"] == "hrl-multi" and man["skills"] == SKILL_NAMES

    # (a) train -> deploy loop with the PPO-trained router: completes,
    # survives, deterministic (undertrained-router trading behavior is not
    # asserted - the N=1 equivalence test covers routed trading).
    path_toml = out_dir.replace("\\", "/")
    cfg_sim = _write_cfg(os.path.join(WORK, "sim.toml"), "hrl-multi",
                         policy_path=path_toml, data_rel=data_rel)
    res_a = run_from_config(cfg_sim, None, 42, 0)
    assert res_a.summary["survived"], res_a.summary
    res_a2 = run_from_config(cfg_sim, None, 42, 0)
    assert res_a2.summary == res_a.summary

    # (b) crafted always-sine router: per-asset routing semantics with trades
    sine_dir = str(tmp_path / "router_sine")
    _always_sine_router(sine_dir)
    cfg_sine = _write_cfg(os.path.join(WORK, "sim_sine.toml"), "hrl-multi",
                          policy_path=sine_dir.replace("\\", "/"),
                          data_rel=data_rel)
    res = run_from_config(cfg_sine, None, 42, 0)
    assert res.summary["survived"], res.summary
    ids = {tr["instrument_id"] for tr in res.trades}
    assert ids == {1, 2}
