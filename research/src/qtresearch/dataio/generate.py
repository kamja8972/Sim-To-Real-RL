"""Sample dataset generator per data_spec D4. Deterministic given seed.

Outputs instruments.parquet + bars_<id>.parquet under data/<name>/.
Price process: regime-switching GBM on integer ticks. All randomness via spec RNG.
"""
from __future__ import annotations

import datetime as dt
import math
import os

import pyarrow as pa
import pyarrow.parquet as pq

from qtresearch.rng import SplitMix64, TWO_POW_M53

BAR_SECONDS = 60
BARS_PER_DAY = 390
DAY_START_NS = int(dt.datetime(2026, 1, 5, 9, 30, tzinfo=dt.timezone.utc).timestamp()) * 10**9

REGIMES = [0.6, 1.0, 1.6]
SWITCH_PROB = 0.02
ANNUAL_DRIFT = 0.05
VOL_BASE = 0.20

INSTRUMENT_SCHEMA = pa.schema([
    ("instrument_id", pa.int32()),
    ("symbol", pa.string()),
    ("tick_size", pa.int64()),
    ("lot_size", pa.int64()),
    ("contract_size", pa.int64()),
    ("fee_rate_bps", pa.int32()),
])

BARS_SCHEMA = pa.schema([
    ("ts", pa.int64()), ("open", pa.int64()), ("high", pa.int64()),
    ("low", pa.int64()), ("close", pa.int64()), ("volume", pa.int64()),
    ("best_bid", pa.int64()), ("best_ask", pa.int64()),
    ("bid_size", pa.int64()), ("ask_size", pa.int64()),
])


def _round_half_up(x: float) -> int:
    return int(math.floor(x + 0.5))


def _trading_day_starts(n_days: int) -> list[int]:
    day = dt.date(2026, 1, 5)  # Monday
    starts: list[int] = []
    while len(starts) < n_days:
        if day.weekday() < 5:
            ts = int(dt.datetime(day.year, day.month, day.day, 9, 30, tzinfo=dt.timezone.utc).timestamp())
            starts.append(ts * 10**9)
        day += dt.timedelta(days=1)
    return starts


def generate_bars(seed: int, n_days: int, price0: int = 1_500_000,
                  gap_mode: bool = False) -> list[dict]:
    """Deterministic bars. gap_mode: open = prev_close x (1+g) with discrete gaps
    {+2%, +1%, -1%, -2%} at prob 0.2 each (else 0) — v1.1, for cash-limit paths."""
    rng = SplitMix64(seed)
    bars: list[dict] = []
    prev_close = price0
    regime = 1.0
    bars_per_year = 252 * BARS_PER_DAY
    drift = ANNUAL_DRIFT / bars_per_year
    day_starts = _trading_day_starts(n_days)
    for d, day0 in enumerate(day_starts):
        for m in range(BARS_PER_DAY):
            ts = day0 + m * BAR_SECONDS * 10**9
            if rng.next_f64() < SWITCH_PROB:
                regime = REGIMES[rng.choice_index(len(REGIMES))]
            if gap_mode:
                # discrete open gap: one uniform draw -> 5 buckets (spec D4)
                u = rng.next_f64()
                gsz = 0.02 if u < 0.2 else 0.01 if u < 0.4 else -0.01 if u < 0.6 else -0.02 if u < 0.8 else 0.0
                prev_close = max(1, int(math.floor(prev_close * (1.0 + gsz) + 0.5)))
            z = rng.next_gauss()
            ret = drift + VOL_BASE * regime * z / math.sqrt(bars_per_year)
            px = _round_half_up(prev_close * math.exp(ret))
            if px < 1:
                px = 1
            open_px = prev_close
            # z2 from next 2 uniforms (Box-Muller z1)
            u1 = rng.next_f64()
            u2 = rng.next_f64()
            if u1 < TWO_POW_M53:
                u1 = TWO_POW_M53
            z2 = math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)
            volume = 100 + _round_half_up(400.0 * abs(z2))
            u3 = rng.next_f64()
            u4 = rng.next_f64()
            vol_noise = 1.0 + regime
            high = max(open_px, px) + _round_half_up(3.0 * u3 * vol_noise) + 1
            low = max(1, min(open_px, px) - _round_half_up(3.0 * u4 * vol_noise) - 1)
            bars.append({
                "ts": ts, "open": open_px, "high": high, "low": low,
                "close": px, "volume": max(1, volume),
                "best_bid": px - 1, "best_ask": px + 1,
                "bid_size": max(1, volume // 10), "ask_size": max(1, volume // 10),
            })
            prev_close = px
    return bars


def write_dataset(out_dir: str, seed: int, n_days: int, instrument_id: int = 1,
                  symbol: str = "SIM/USD", price0: int = 1_500_000,
                  gap_mode: bool = False) -> str:
    os.makedirs(out_dir, exist_ok=True)
    inst = pa.table({
        "instrument_id": pa.array([instrument_id], pa.int32()),
        "symbol": pa.array([symbol], pa.string()),
        "tick_size": pa.array([1], pa.int64()),
        "lot_size": pa.array([1], pa.int64()),
        "contract_size": pa.array([1], pa.int64()),
        "fee_rate_bps": pa.array([2], pa.int32()),
    }, schema=INSTRUMENT_SCHEMA)
    pq.write_table(inst, os.path.join(out_dir, "instruments.parquet"), compression="snappy")
    bars = generate_bars(seed, n_days, price0=price0, gap_mode=gap_mode)
    cols = {name: pa.array([b[name] for b in bars], pa.int64()) for f in BARS_SCHEMA for name in (f.name,)}
    tbl = pa.table(cols, schema=BARS_SCHEMA)
    pq.write_table(tbl, os.path.join(out_dir, f"bars_{instrument_id}.parquet"), compression="snappy")
    return out_dir


DATASETS = {"tiny": (1, 1), "standard": (2, 25), "stress": (3, 200)}
GAP_DATASET = ("gap", 4, 1)  # (name, seed, days) - gap_mode, price0=150_000

if __name__ == "__main__":
    import sys
    base = sys.argv[1] if len(sys.argv) > 1 else "data"
    for name, (seed, days) in DATASETS.items():
        p = write_dataset(os.path.join(base, name), seed, days)
        print("wrote", p)
    name, seed, days = GAP_DATASET
    p = write_dataset(os.path.join(base, name), seed, days, price0=150_000, gap_mode=True)
    print("wrote", p)


def write_multi_dataset(out_dir: str, n_days: int, instrument_specs: list[dict]) -> str:
    """E14.1: N instruments in one directory (aligned ts grid).

    instrument_specs: [{"instrument_id": int, "seed": int, "price0": int, "symbol": str}, ...]
    Writes instruments.parquet (N rows) + bars_<id>.parquet per instrument.
    """
    os.makedirs(out_dir, exist_ok=True)
    inst = pa.table({
        "instrument_id": pa.array([s["instrument_id"] for s in instrument_specs], pa.int32()),
        "symbol": pa.array([s["symbol"] for s in instrument_specs], pa.string()),
        "tick_size": pa.array([1] * len(instrument_specs), pa.int64()),
        "lot_size": pa.array([1] * len(instrument_specs), pa.int64()),
        "contract_size": pa.array([1] * len(instrument_specs), pa.int64()),
        "fee_rate_bps": pa.array([2] * len(instrument_specs), pa.int32()),
    }, schema=INSTRUMENT_SCHEMA)
    pq.write_table(inst, os.path.join(out_dir, "instruments.parquet"), compression="snappy")
    for s in instrument_specs:
        bars = generate_bars(s["seed"], n_days, price0=s["price0"])
        cols = {name: pa.array([b[name] for b in bars], pa.int64())
                for f in BARS_SCHEMA for name in (f.name,)}
        tbl = pa.table(cols, schema=BARS_SCHEMA)
        pq.write_table(tbl, os.path.join(out_dir, f"bars_{s['instrument_id']}.parquet"),
                       compression="snappy")
    return out_dir
