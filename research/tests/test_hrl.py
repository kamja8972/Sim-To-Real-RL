"""Phase 4c-4 hierarchical RL tests: skills, upper env, train + end-to-end hrl."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))), "research", "src"))

from qtresearch.engine_ref.config import SimConfig  # noqa: E402
from qtresearch.policies.hrl import (  # noqa: E402
    REGIME_FEATURES, SKILL_NAMES, FlatSkill, UpperLevelEnv, make_skill,
    train_upper)

REPO = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))  # repo/research/tests -> repo

CFG = os.path.join(REPO, "configs", "sim_l0_tiny.toml")

_OBS = {"t": 10.0, "close_tick": 1_500_000.0, "position": 2, "cash": 9_000_000,
        "equity": 10_001_000, "initial_cash": 10_000_000, "dd_now_bp": 15.0,
        "flat_for_day": False, "volume": 100.0}


def test_skills_deterministic_and_flat():
    a1 = make_skill("sine", _OBS, 1_500_000)
    a2 = make_skill("sine", _OBS, 1_500_000)
    vals1 = [a1(_OBS) for _ in range(3)]
    vals2 = [a2(_OBS) for _ in range(3)]
    assert vals1 == vals2
    assert all(-1.0 <= v <= 1.0 for v in vals1)
    assert make_skill("flat", _OBS, 1_500_000)(_OBS) == 0.0
    c = make_skill("chase", _OBS, 1_500_000)
    v = c(_OBS)
    assert -1.0 <= v <= 1.0


def test_upper_env_smoke():
    import numpy as np
    env = UpperLevelEnv(CFG, decision_interval=20, base_seed=42)
    obs, info = env.reset(seed=123)
    assert obs.shape == (len(REGIME_FEATURES),)
    assert env.action_space.n == len(SKILL_NAMES)
    for _ in range(3):
        obs, reward, term, trunc, info = env.step(0)
        assert obs.shape == (7,)
        assert isinstance(reward, float)
    assert not term and not trunc


def test_train_upper_and_hrl_end_to_end(tmp_path):
    """train_upper -> router.onnx -> policy type hrl runs an episode, deterministically."""
    out_dir = str(tmp_path / "hrl_v1")
    stats = train_upper(CFG, total_timesteps=1024, out_dir=out_dir,
                        seed=42, decision_interval=20)
    assert os.path.isfile(os.path.join(out_dir, "router.onnx"))
    assert os.path.isfile(os.path.join(out_dir, "manifest.json"))
    assert stats["skills"] == SKILL_NAMES

    sim_toml = f"""schema_version = 1

[data]
dir = "data/tiny"

[episode]
initial_cash_minor = 10_000_000
instrument_id = 1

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
type = "hrl"
path = "{out_dir}"

[metrics]
bars_per_year = 98_280
"""
    # find_repo_root walks up for specs/ - keep the config under the repo tree
    # (engine/target is gitignored).
    cfg_dir = os.path.join(REPO, "engine", "target", "tmp_hrl_test")
    os.makedirs(cfg_dir, exist_ok=True)
    cfg_path = os.path.join(cfg_dir, "sim_hrl.toml")
    # TOML basic strings treat backslashes as escapes - use forward slashes
    path_toml = out_dir.replace("\\", "/")
    sim_toml = sim_toml.replace(out_dir, path_toml)
    with open(cfg_path, "w", encoding="utf-8") as f:
        f.write(sim_toml)

    from qtresearch.engine_ref.runner import run_from_config
    r1 = run_from_config(cfg_path, None, 999, 0)
    r2 = run_from_config(cfg_path, None, 999, 0)
    assert r1.summary["n_bars"] > 0
    assert r1.summary == r2.summary
    assert r1.trades == r2.trades
