"""Generate golden parity cases (T2): inputs -> expected outputs (Python reference).

Each case: specs/parity/<case>/sim.toml [+ randomization.toml]
           specs/parity/<case>/expected/{trades.csv,orders.csv,summary.json,equity.csv}
"""
from __future__ import annotations

import json
import os
import shutil
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))), "research", "src"))

from qtresearch.engine_ref import runner as R  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def make_case(name: str, sim_toml: str, rand_toml: str | None, seed: int) -> None:
    case_dir = os.path.join(REPO, "specs", "parity", name)
    os.makedirs(os.path.join(case_dir, "expected"), exist_ok=True)
    with open(os.path.join(case_dir, "sim.toml"), "w", encoding="utf-8") as f:
        f.write(sim_toml)
    if rand_toml:
        with open(os.path.join(case_dir, "randomization.toml"), "w", encoding="utf-8") as f:
            f.write(rand_toml)
    rand_path = os.path.join(case_dir, "randomization.toml") if rand_toml else None
    res = R.run_from_config(os.path.join(case_dir, "sim.toml"), rand_path, seed, 0)
    exp = os.path.join(case_dir, "expected")
    if res.trades and "instrument_id" in res.trades[0]:
        # E14 multi-asset case: instrument_id-prefixed CSVs (E14.4)
        R.dio.write_trades_csv_multi(os.path.join(exp, "trades.csv"), res.trades)
        R.dio.write_orders_csv_multi(os.path.join(exp, "orders.csv"), res.orders)
    else:
        R.dio.write_trades_csv(os.path.join(exp, "trades.csv"), res.trades)
        R.dio.write_orders_csv(os.path.join(exp, "orders.csv"), res.orders)
    R.dio.write_summary_json(os.path.join(exp, "summary.json"), res.summary)
    R.dio.write_equity_csv(os.path.join(exp, "equity.csv"), res.equity)
    # case meta for harnesses
    meta = {"seed": seed, "randomization": bool(rand_toml),
            "n_trades": len(res.trades), "n_orders": len(res.orders),
            "terminated": res.summary["terminated_reason"]}
    with open(os.path.join(case_dir, "case_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"{name}: trades={len(res.trades)} orders={len(res.orders)} "
          f"term={res.summary['terminated_reason']} dd={res.summary['max_drawdown_bp']:.1f}bp")


BASE_TAIL = """
[metrics]
bars_per_year = 98_280
"""

def sim_toml(data_dir, cash, vmax, lev, maxpos, dll, ddbp, fm, lat, slip, noise, imp, gp, gmt, ptype, pparams=""):
    return f"""schema_version = 1

[data]
dir = "{data_dir}"

[episode]
initial_cash_minor = {cash}
instrument_id = 1

[risk]
v_max_minor = {vmax}
max_leverage = {lev}
max_position_lots = {maxpos}
daily_loss_limit_minor = {dll}
max_drawdown_bp = {ddbp}

[execution]
fill_model = "{fm}"
latency_ns = {lat}
slippage_ticks = {slip}
slippage_noise_std = {noise}
impact_lambda = {imp}
gap_prob = {gp}
gap_max_ticks = {gmt}

[policy]
type = "{ptype}"
{pparams}

[metrics]
bars_per_year = 98_280
"""

RAND_TOML = open(os.path.join(REPO, "configs", "randomization.toml"), encoding="utf-8").read()

MULTI_SIM_TOML = """schema_version = 1

[data]
dir = "data/multi2"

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
type = "dummy_sine_multi"

[metrics]
bars_per_year = 98_280
"""

HRL_SIM_TOML = """schema_version = 1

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
path = "models/hrl_router"

[metrics]
bars_per_year = 98_280
"""

MULTI_HRL_SIM_TOML = """schema_version = 1

[data]
dir = "data/multi2"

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
type = "hrl-multi"
path = "models/hrl_router"

[metrics]
bars_per_year = 98_280
"""

cases = [
    ("case1_l0_sine",
     sim_toml("data/tiny", 10_000_000, 5_000_000, 2.0, 0, 200_000, 3_000,
              "L0", 0, 1.0, 0.0, 0.0, 0.0, 0, "dummy_sine", '[policy.params]\nperiod = 200\namplitude = 0.6'),
     None, 42),
    ("case2_l0_chase",
     sim_toml("data/tiny", 10_000_000, 8_000_000, 2.0, 0, 0, 0,
              "L0", 0, 1.0, 0.0, 0.0, 0.0, 0, "dummy_chase", ""),
     None, 7),
    ("case3_l1_rand_chase",
     sim_toml("data/tiny", 10_000_000, 5_000_000, 1.5, 3, 150_000, 1_500,
              "L1", 50_000_000, 2.0, 0.5, 0.001, 0.01, 20, "dummy_chase", ""),
     RAND_TOML, 123),
    ("case4_l0_rand_risk",
     sim_toml("data/tiny", 10_000_000, 20_000_000, 1.0, 2, 60_000, 0,
              "L0", 0, 1.0, 0.3, 0.0, 0.0, 0, "dummy_sine", '[policy.params]\nperiod = 60\namplitude = 1.0'),
     RAND_TOML, 5),
    ("case5_l0_dd_stop",
     sim_toml("data/tiny", 10_000_000, 20_000_000, 2.0, 0, 0, 80,
              "L0", 0, 1.0, 0.0, 0.0, 0.0, 0, "dummy_sine", '[policy.params]\nperiod = 40\namplitude = 1.0'),
     None, 9),
    ("case6_l2_execmodel",
     '''schema_version = 1

[data]
dir = "data/tiny"

[episode]
initial_cash_minor = 10000000
instrument_id = 1

[risk]
v_max_minor = 5000000
max_leverage = 1.5
max_position_lots = 0
daily_loss_limit_minor = 150000
max_drawdown_bp = 1500

[execution]
fill_model = "L2"
latency_ns = 0
slippage_ticks = 1.0
slippage_noise_std = 0.0
impact_lambda = 0.0
gap_prob = 0.0
gap_max_ticks = 0
exec_model_path = "models/exec_v1"

[policy]
type = "dummy_chase"

[metrics]
bars_per_year = 98_280
''',
     None, 321),
    ("case7_composite_ddswitch",
     '''schema_version = 1

[data]
dir = "data/tiny"

[episode]
initial_cash_minor = 10000000
instrument_id = 1

[risk]
v_max_minor = 5000000
max_leverage = 1.5
max_position_lots = 0
daily_loss_limit_minor = 150000
max_drawdown_bp = 1500

[execution]
fill_model = "L0"
latency_ns = 0
slippage_ticks = 1.0
slippage_noise_std = 0.0
impact_lambda = 0.0
gap_prob = 0.0
gap_max_ticks = 0

[policy]
type = "composite"
path = "models/dummy_base"
path_risk_off = "models/dummy_risk_off"
switch_dd_bp = 1

[metrics]
bars_per_year = 98_280
''',
     None, 77),
    ("case8_daily_loss_flat",
     '''schema_version = 1

[data]
dir = "data/tiny"

[episode]
initial_cash_minor = 10000000
instrument_id = 1

[risk]
v_max_minor = 5000000
max_leverage = 1.5
max_position_lots = 0
daily_loss_limit_minor = 30000
max_drawdown_bp = 0

[execution]
fill_model = "L0"
latency_ns = 0
slippage_ticks = 1.0
slippage_noise_std = 0.0
impact_lambda = 0.0
gap_prob = 0.0
gap_max_ticks = 0

[policy]
type = "dummy_sine"

[policy.params]
period = 30
amplitude = 1.0

[metrics]
bars_per_year = 98_280
''',
     None, 13),
    ("case9_gap_events",
     '''schema_version = 1

[data]
dir = "data/tiny"

[episode]
initial_cash_minor = 10000000
instrument_id = 1

[risk]
v_max_minor = 5000000
max_leverage = 1.5
max_position_lots = 0
daily_loss_limit_minor = 150000
max_drawdown_bp = 1500

[execution]
fill_model = "L0"
latency_ns = 0
slippage_ticks = 1.0
slippage_noise_std = 0.0
impact_lambda = 0.0
gap_prob = 0.5
gap_max_ticks = 10

[policy]
type = "dummy_chase"

[metrics]
bars_per_year = 98_280
''',
     None, 321),
    ("case10_bankruptcy",
     '''schema_version = 1

[data]
dir = "data/gap"

[episode]
initial_cash_minor = 10000000
instrument_id = 1

[risk]
v_max_minor = 20000000
max_leverage = 5.0
max_position_lots = 0
daily_loss_limit_minor = 0
max_drawdown_bp = 0

[execution]
fill_model = "L0"
latency_ns = 0
slippage_ticks = 1.0
slippage_noise_std = 0.0
impact_lambda = 0.0
gap_prob = 0.0
gap_max_ticks = 0

[policy]
type = "dummy_chase"

[metrics]
bars_per_year = 98_280
''',
     None, 0),
    ("case11_partial_fills",
     '''schema_version = 1

[data]
dir = "data/tiny"

[episode]
initial_cash_minor = 10000000
instrument_id = 1

[risk]
v_max_minor = 200000000
max_leverage = 50.0
max_position_lots = 0
daily_loss_limit_minor = 0
max_drawdown_bp = 0

[execution]
fill_model = "L0"
latency_ns = 0
slippage_ticks = 1.0
slippage_noise_std = 0.0
impact_lambda = 0.0
gap_prob = 0.0
gap_max_ticks = 0
participation_rate = 0.01

[policy]
type = "dummy_chase"

[metrics]
bars_per_year = 98_280
''',
     None, 21),
    ("case12_limit_orders",
     '''schema_version = 1

[data]
dir = "data/tiny"

[episode]
initial_cash_minor = 10000000
instrument_id = 1

[risk]
v_max_minor = 200000000
max_leverage = 50.0
max_position_lots = 0
daily_loss_limit_minor = 0
max_drawdown_bp = 0

[execution]
fill_model = "L0"
order_type = "limit"
limit_offset_ticks = 100
participation_rate = 0.5
latency_ns = 0
slippage_ticks = 0.0
slippage_noise_std = 0.0
impact_lambda = 0.0
gap_prob = 0.0
gap_max_ticks = 0

[policy]
type = "dummy_chase"

[metrics]
bars_per_year = 98_280
''',
     None, 21),
    ("case13_multi2_shared_account", MULTI_SIM_TOML, None, 42),
    ("case14_hrl_router", HRL_SIM_TOML, None, 42),
    ("case15_multi_hrl", MULTI_HRL_SIM_TOML, None, 42),
]

if __name__ == "__main__":
    # E14 case13 prerequisite: idempotent multi dataset (aligned ts grid, deterministic).
    from qtresearch.dataio.generate import write_multi_dataset
    write_multi_dataset(os.path.join(REPO, "data", "multi2"), 4, [
        {"instrument_id": 1, "seed": 11, "price0": 1_500_000, "symbol": "SIM/USD"},
        {"instrument_id": 2, "seed": 99, "price0": 900_000, "symbol": "ALT/USD"},
    ])
    for name, toml, rand, seed in cases:
        make_case(name, toml, rand, seed)
