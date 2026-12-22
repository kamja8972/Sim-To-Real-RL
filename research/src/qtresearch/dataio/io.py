"""Parquet/CSV/JSON I/O per data_spec D1-D2 and engine_spec E11."""
from __future__ import annotations

import csv
import json
import os

import pyarrow as pa
import pyarrow.parquet as pq

from qtresearch.dataio.generate import INSTRUMENT_SCHEMA, BARS_SCHEMA

TRADE_CSV_FIELDS = ["order_id","ts_send","ts_fill","side","qty_requested","qty_filled",
                    "px_requested","px_filled","fee","liquidity"]
ORDER_CSV_FIELDS = ["order_id","ts_send","side","qty_requested","px_requested","status","reason"]


def load_instruments(data_dir: str) -> list[dict]:
    tbl = pq.read_table(os.path.join(data_dir, "instruments.parquet"), memory_map=True)
    _check_schema(tbl, INSTRUMENT_SCHEMA, "instruments")
    return tbl.to_pylist()


def load_bars(data_dir: str, instrument_id: int) -> dict[str, list]:
    """Returns column-major dict of int lists (engine-friendly)."""
    tbl = pq.read_table(os.path.join(data_dir, f"bars_{instrument_id}.parquet"), memory_map=True)
    _check_schema(tbl, BARS_SCHEMA, f"bars_{instrument_id}")
    cols = {f.name: tbl[f.name].to_pylist() for f in BARS_SCHEMA}
    _validate_invariants(cols)
    return cols


def _check_schema(tbl: pa.Table, schema: pa.Schema, label: str) -> None:
    # Some pyarrow versions (<=22) restore an unnamed index-style column from the
    # ARROW:schema metadata on read. Unnamed columns are ignored by spec (data_spec D2).
    names = [f.name for f in tbl.schema if f.name]
    if names != [f.name for f in schema]:
        raise ValueError(f"{label}: column names mismatch: {names}")
    for field in schema:
        if tbl.schema.field(field.name).type != field.type:
            raise ValueError(f"{label}: type mismatch for {field.name}: "
                             f"{tbl.schema.field(field.name).type} != {field.type}")


def _validate_invariants(c: dict[str, list]) -> None:
    n = len(c["ts"])
    for i in range(1, n):
        if c["ts"][i] <= c["ts"][i - 1]:
            raise ValueError(f"ts not strictly increasing at {i}")
    for i in range(n):
        o, h, l, cl = c["open"][i], c["high"][i], c["low"][i], c["close"][i]
        if not (l <= o <= h and l <= cl <= h):
            raise ValueError(f"ohlc invariant violated at {i}: o={o} h={h} l={l} c={cl}")


def write_trades_csv(path: str, trades: list[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=TRADE_CSV_FIELDS, lineterminator="\n")
        w.writeheader()
        for t in trades:
            w.writerow({k: t[k] for k in TRADE_CSV_FIELDS})


def write_orders_csv(path: str, orders: list[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=ORDER_CSV_FIELDS, lineterminator="\n")
        w.writeheader()
        for o in orders:
            w.writerow({k: o[k] for k in ORDER_CSV_FIELDS})


def write_summary_json(path: str, summary: dict) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, sort_keys=True)


def write_equity_csv(path: str, equity: list[tuple[int, int]]) -> None:
    """(ts, equity_minor) rows — parity convenience output."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["ts", "equity_minor"])
        w.writerows(equity)


TRADE_CSV_FIELDS_MULTI = ["instrument_id"] + TRADE_CSV_FIELDS
ORDER_CSV_FIELDS_MULTI = ["instrument_id"] + ORDER_CSV_FIELDS


def write_trades_csv_multi(path: str, trades: list[dict]) -> None:
    """E14.4 multi-asset trades CSV (instrument_id first column)."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=TRADE_CSV_FIELDS_MULTI, lineterminator="\n")
        w.writeheader()
        for t in trades:
            w.writerow({k: t[k] for k in TRADE_CSV_FIELDS_MULTI})


def write_orders_csv_multi(path: str, orders: list[dict]) -> None:
    """E14.4 multi-asset orders CSV (instrument_id first column)."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=ORDER_CSV_FIELDS_MULTI, lineterminator="\n")
        w.writeheader()
        for o in orders:
            w.writerow({k: o[k] for k in ORDER_CSV_FIELDS_MULTI})
