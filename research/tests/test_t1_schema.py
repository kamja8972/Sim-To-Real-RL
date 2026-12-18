"""T1 (Python side): our fingerprint must match the committed one — ensuring the
Python/pyarrow parsing that generated it is stable; Rust test (t1_schema.rs) proves
arrow-rs agrees with the same file."""
import json
import os
import sys

import pyarrow.parquet as pq

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def test_t1_python_matches_committed_fingerprint():
    from qtresearch.tools.schema_fingerprint import fingerprint_bars
    committed = json.load(open(os.path.join(REPO, "specs", "parity", "schema_fingerprint.json"),
                               encoding="utf-8"))
    fresh = fingerprint_bars(os.path.join(REPO, "data", "tiny", "bars_1.parquet"))
    assert fresh == committed
