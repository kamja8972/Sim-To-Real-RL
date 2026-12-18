"""D6: live fill-log ingestion + one-command execution-model retraining.

collect: append engine-format fills.csv rows into a growing fills_log.parquet.
retrain: train the execution model from REAL fills (features at fill bar,
         label = |px_filled - open[fill_bar]|) instead of synthetic L1 data.
"""
from __future__ import annotations

import csv
import os

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

FILL_LOG_SCHEMA = pa.schema([
    ("order_id", pa.int64()), ("ts_send", pa.int64()), ("ts_fill", pa.int64()),
    ("side", pa.string()), ("qty_requested", pa.int64()), ("qty_filled", pa.int64()),
    ("px_requested", pa.int64()), ("px_filled", pa.int64()), ("fee", pa.int64()),
    ("source", pa.string()),
])


def collect_fills(fills_csv: str, log_path: str, source: str = "live") -> int:
    """Appends fills.csv rows (engine E11 format) to the cumulative log. Returns appended count."""
    appended = 0
    new_rows = []
    with open(fills_csv, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            new_rows.append({
                "order_id": int(row["order_id"]),
                "ts_send": int(row["ts_send"]),
                "ts_fill": int(row["ts_fill"]),
                "side": row["side"],
                "qty_requested": int(row["qty_requested"]),
                "qty_filled": int(row["qty_filled"]),
                "px_requested": int(row["px_requested"]),
                "px_filled": int(row["px_filled"]),
                "fee": int(row["fee"]),
                "source": source,
            })
    existing = []
    if os.path.exists(log_path):
        existing = pq.read_table(log_path).to_pylist()
    existing.extend(new_rows)
    appended = len(new_rows)
    tbl = pa.table({
        "order_id": pa.array([r["order_id"] for r in existing], pa.int64()),
        "ts_send": pa.array([r["ts_send"] for r in existing], pa.int64()),
        "ts_fill": pa.array([r["ts_fill"] for r in existing], pa.int64()),
        "side": pa.array([r["side"] for r in existing], pa.string()),
        "qty_requested": pa.array([r["qty_requested"] for r in existing], pa.int64()),
        "qty_filled": pa.array([r["qty_filled"] for r in existing], pa.int64()),
        "px_requested": pa.array([r["px_requested"] for r in existing], pa.int64()),
        "px_filled": pa.array([r["px_filled"] for r in existing], pa.int64()),
        "fee": pa.array([r["fee"] for r in existing], pa.int64()),
        "source": pa.array([r["source"] for r in existing], pa.string()),
    }, schema=FILL_LOG_SCHEMA)
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    pq.write_table(tbl, log_path, compression="snappy")
    return appended


def train_from_fill_log(log_path: str, config_path: str, out_dir: str,
                        epochs: int = 300) -> dict:
    """Trains the execution model from a real fill log (D6 retrain loop).

    Requires the bars of the instrument to map ts_fill -> fill bar (features at
    fill time per engine_spec E5-L2)."""
    from qtresearch.dataio import io as dio
    from qtresearch.engine_ref.config import SimConfig
    from qtresearch.engine_ref.runner import find_repo_root
    from qtresearch.execmodel.model import features_at_fill, train_exec_model

    repo = find_repo_root(config_path)
    sim = SimConfig.from_file(config_path)
    data_dir = sim.data_dir if os.path.isabs(sim.data_dir) else os.path.join(repo, sim.data_dir)
    bars = dio.load_bars(data_dir, sim.instrument_id)
    inst = dio.load_instruments(data_dir)[0]

    log = pq.read_table(log_path).to_pylist()
    X, Y = [], []
    for row in log:
        # fill bar = first bar with ts >= ts_fill... bars ts are starts; find last ts <= ts_fill
        j = 0
        for k, ts in enumerate(bars["ts"]):
            if ts <= row["ts_fill"]:
                j = k
            else:
                break
        base = bars["open"][j]
        slip = abs(row["px_filled"] - base)
        f = features_at_fill(bars, j, row["qty_filled"], inst, 1.0, float(sim.slippage_ticks))
        X.append(f)
        Y.append(float(slip))
    if len(Y) < 32:
        raise ValueError(f"too few real fills to retrain: {len(Y)} (need >= 32)")
    return train_exec_model(np.array(X, dtype=np.float32), np.array(Y, dtype=np.float32),
                            out_dir, epochs=epochs)
