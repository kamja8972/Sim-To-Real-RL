"""E14 multi-asset engine tests: N=1 equivalence with single mode + N=2 smoke."""
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))), "research", "src"))

from qtresearch.dataio import io as dio  # noqa: E402
from qtresearch.dataio.generate import write_multi_dataset  # noqa: E402
from qtresearch.engine_ref.config import SimConfig  # noqa: E402
from qtresearch.engine_ref.engine import EpisodeRunner  # noqa: E402
from qtresearch.engine_ref.engine_multi import MultiAssetRunner  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))  # repo/research/tests -> repo


def _act(t: float) -> float:
    return 0.5 * math.sin(2 * math.pi * t / 97)


def _strip_multi(res):
    trades = [{k: v for k, v in tr.items() if k != "instrument_id"} for tr in res.trades]
    orders = [{k: v for k, v in o.items() if k != "instrument_id"} for o in res.orders]
    return trades, orders


def test_n1_equivalent_to_single():
    """E14 contract: a 1-asset multi run is byte-identical to single-asset mode."""
    cfg = SimConfig.from_file(os.path.join(REPO, "configs", "sim_l0_tiny.toml"))
    data_dir = os.path.join(REPO, "data", "tiny")
    bars = dio.load_bars(data_dir, cfg.instrument_id)
    inst = dio.load_instruments(data_dir)[0]

    r1 = EpisodeRunner(bars, inst, cfg, None, 42, 0)
    while not r1.done:
        r1.begin_bar()
        r1.end_bar(_act(r1.t))
    res1 = r1.result()

    rm = MultiAssetRunner([bars], [inst], cfg, None, 42, 0)
    while not rm.done:
        rm.begin_bar()
        rm.end_bar([_act(rm.t)])
    resm = rm.result()

    assert res1.summary == resm.summary
    assert res1.equity == resm.equity
    trades_m, orders_m = _strip_multi(resm)
    assert trades_m == res1.trades
    assert orders_m == res1.orders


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


def test_n2_multi_smoke():
    """E14: two assets in one shared account; trades tagged with instrument_id."""
    data_dir = os.path.join(REPO, "data", "multi2")
    write_multi_dataset(data_dir, 4, [
        {"instrument_id": 1, "seed": 11, "price0": 1_500_000, "symbol": "SIM/USD"},
        {"instrument_id": 2, "seed": 99, "price0": 900_000, "symbol": "ALT/USD"},
    ])
    cfg_path = os.path.join(REPO, "configs", "sim_multi2.toml")
    with open(cfg_path, "w", encoding="utf-8") as f:
        f.write(MULTI_SIM_TOML)

    from qtresearch.engine_ref.runner import run_from_config
    res = run_from_config(cfg_path, None, 42, 0)

    assert res.summary["n_trades"] > 30
    assert res.summary["survived"]
    ids = {tr["instrument_id"] for tr in res.trades}
    assert ids == {1, 2}, ids
    # both assets actually traded
    per_asset = {i: sum(1 for tr in res.trades if tr["instrument_id"] == i) for i in (1, 2)}
    assert all(v > 10 for v in per_asset.values()), per_asset
