"""T1 schema fingerprint: both engines parse the same parquet and must agree.

Writes specs/parity/schema_fingerprint.json (column dtypes, row count, first/last
rows, per-column i64 sums) for data/tiny bars_1.parquet. pytest (Python/pyarrow) and
cargo test (Rust/arrow-rs) both recompute and compare against this file.
"""
from __future__ import annotations

import json
import os
import sys

import pyarrow.parquet as pq

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


FNV_OFFSET = 14695981039346656037
FNV_PRIME = 1099511628211
MASK64 = (1 << 64) - 1


def fnv1a_i64(values) -> int:
    """FNV-1a over i64 values as u64 (XOR then wrapping prime-multiply per value).
    Protocol shared with engine-io/tests/t1_schema.rs — keep both in sync."""
    h = FNV_OFFSET
    for v in values:
        if v is None:
            continue
        h ^= int(v) & MASK64
        h = (h * FNV_PRIME) & MASK64
    return h


def fingerprint_bars(path: str) -> dict:
    tbl = pq.read_table(path)
    cols = {}
    first_row, last_row = {}, {}
    for name in tbl.schema.names:
        arr = tbl[name].to_pylist()
        dt = str(tbl.schema.field(name).type)
        cols[name] = {"dtype": dt, "hash": str(fnv1a_i64(arr))}
        first_row[name] = arr[0]
        last_row[name] = arr[-1]
    return {"rows": tbl.num_rows, "columns": cols, "first_row": first_row, "last_row": last_row}


if __name__ == "__main__":
    path = os.path.join(REPO, "data", "tiny", "bars_1.parquet")
    fp = fingerprint_bars(path)
    out = os.path.join(REPO, "specs", "parity", "schema_fingerprint.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(fp, f, indent=2, sort_keys=True)
    print("wrote", out, "| rows:", fp["rows"], "| columns:", list(fp["columns"]))
