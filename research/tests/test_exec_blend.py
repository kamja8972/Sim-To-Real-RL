"""실측 데이터 연동 (v2): source-aware exec model retraining + synthetic blending.

Offline tests - the only model training uses tiny arrays (epochs=5).
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))), "research", "src"))

import numpy as np  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from qtresearch.engine_ref.config import SimConfig  # noqa: E402
from qtresearch.execmodel.ingest import (  # noqa: E402
    collect_fills, load_fill_rows, log_rows_to_xy)
from qtresearch.execmodel.model import (  # noqa: E402
    blend_synthetic, train_exec_model)
from qtresearch.live.pipeline import sync_and_deploy  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))  # repo/research/tests -> repo

CFG = os.path.join(REPO, "configs", "sim_l0_tiny.toml")


def _fake_bars(n: int = 60):
    ts = [1_700_000_000_000_000_000 + i * 60_000_000_000 for i in range(n)]
    cl = [1_500_000 + (i % 7) * 100 for i in range(n)]
    return {
        "ts": ts,
        "open": cl[:],
        "high": [c + 50 for c in cl],
        "low": [c - 50 for c in cl],
        "close": cl[:],
        "volume": [100.0 + i for i in range(n)],
        "best_bid": [c - 10 for c in cl],
        "best_ask": [c + 10 for c in cl],
        "bid_size": [50.0] * n,
        "ask_size": [50.0] * n,
    }


def _fake_log_rows(bars, n=10, source="live"):
    rows = []
    for k in range(n):
        j = 5 + k
        rows.append({
            "order_id": k + 1, "ts_send": bars["ts"][j - 1],
            "ts_fill": bars["ts"][j], "side": "buy",
            "qty_requested": 2, "qty_filled": 2,
            "px_requested": bars["open"][j], "px_filled": bars["open"][j] + 7,
            "fee": 3, "source": source,
        })
    return rows


def test_log_rows_to_xy_labels():
    bars = _fake_bars()
    sim = SimConfig.from_file(CFG)
    inst = {"instrument_id": 1, "tick_size": 1, "lot_size": 1, "contract_size": 1}
    rows = _fake_log_rows(bars, n=10)
    X, Y = log_rows_to_xy(rows, bars, inst, sim)
    assert X.shape == (10, 8) and Y.shape == (10,)
    # label = |px_filled - open[fill_bar]| (fill_bar = bar whose ts == ts_fill)
    assert Y[0] == abs(rows[0]["px_filled"] - bars["open"][5])
    assert Y[3] == abs(rows[3]["px_filled"] - bars["open"][8])


def test_load_fill_rows_source_and_window(tmp_path):
    bars = _fake_bars()
    log = str(tmp_path / "fills_log.parquet")
    csv_in = str(tmp_path / "fills.csv")
    # two collects with different sources
    pq.write_table(pa.table({
        "order_id": [1, 2], "ts_send": [0, 0], "ts_fill": [0, 0],
        "side": ["buy", "sell"], "qty_requested": [1, 1], "qty_filled": [1, 1],
        "px_requested": [1, 1], "px_filled": [1, 1], "fee": [0, 0],
        "liquidity": ["taker", "taker"]}), csv_in.replace(".parquet", ".csv"))
    # collect_fills reads fills.csv columns; write a matching csv via its reader
    with open(csv_in, "w", encoding="utf-8") as f:
        f.write("order_id,ts_send,ts_fill,side,qty_requested,qty_filled,"
                "px_requested,px_filled,fee,liquidity\n")
        f.write("1,10,20,buy,1,1,100,101,0,taker\n")
        f.write("2,11,21,sell,1,1,100,99,0,taker\n")
    assert collect_fills(csv_in, log, source="synthetic") == 2
    with open(csv_in, "w", encoding="utf-8") as f:
        f.write("order_id,ts_send,ts_fill,side,qty_requested,qty_filled,"
                "px_requested,px_filled,fee,liquidity\n")
        f.write("3,12,22,buy,2,2,100,103,0,taker\n")
    assert collect_fills(csv_in, log, source="live") == 1

    all_rows = load_fill_rows(log)
    assert len(all_rows) == 3
    live = load_fill_rows(log, sources=["live"])
    assert len(live) == 1 and live[0]["source"] == "live" and live[0]["order_id"] == 3
    syn = load_fill_rows(log, sources=["synthetic"])
    assert len(syn) == 2 and all(r["source"] == "synthetic" for r in syn)
    win = load_fill_rows(log, window=2)
    assert [r["order_id"] for r in win] == [2, 3]  # newest 2


def test_blend_synthetic_shapes_and_weights():
    live_X = np.zeros((6, 8), dtype=np.float32)
    live_Y = np.ones(6, dtype=np.float32)
    syn_X = np.ones((4, 8), dtype=np.float32)
    syn_Y = np.zeros(4, dtype=np.float32)
    X, Y, w = blend_synthetic(live_X, live_Y, syn_X, syn_Y, synthetic_weight=0.25)
    assert X.shape == (10, 8) and Y.shape == (10,)
    assert w.shape == (10,)
    assert (w[:6] == 1.0).all() and (w[6:] == 0.25).all()
    assert (X[:6] == 0).all() and (X[6:] == 1).all()


def test_train_exec_model_weighted_and_meta(tmp_path):
    rng = np.random.default_rng(3)
    X = rng.normal(0, 1, size=(64, 8)).astype(np.float32)
    Y = (X[:, 0] * 2 + rng.normal(0, 0.1, 64)).astype(np.float32)
    out = str(tmp_path / "exec")
    stats = train_exec_model(X, Y, out, epochs=5,
                             w=np.concatenate([np.ones(32), np.full(32, 0.25)]),
                             meta={"n_live_train": 32, "n_synthetic": 32,
                                   "synthetic_weight": 0.25, "epochs": 5})
    assert stats["n"] == 64
    man = json.load(open(os.path.join(out, "manifest.json"), encoding="utf-8"))
    assert man["training"]["n_synthetic"] == 32
    assert man["training"]["synthetic_weight"] == 0.25
    # default (w/meta omitted) keeps an empty training block
    out2 = str(tmp_path / "exec2")
    train_exec_model(X, Y, out2, epochs=2)
    man2 = json.load(open(os.path.join(out2, "manifest.json"), encoding="utf-8"))
    assert man2["training"] == {}


def test_pipeline_synthetic_blend_promotes(tmp_path):
    deploy = str(tmp_path / "exec_live")
    log = str(tmp_path / "fills_log.parquet")
    npz = str(tmp_path / "syn.npz")

    def _factory(seed):
        from qtresearch.live.broker import build_broker
        return lambda anchor, pxs: build_broker("paper", seed=seed,
                                                start_ts=anchor, px_path=pxs)

    r1 = sync_and_deploy(REPO, CFG, log, deploy, _factory(7),
                         min_fills=32, epochs=20, batch_fills=40)
    assert r1["status"] == "promoted" and r1["n_synthetic"] == 0  # no npz yet

    rng = np.random.default_rng(5)
    np.savez(npz, X=rng.normal(0, 1, size=(48, 8)).astype(np.float32),
             Y=rng.normal(3, 0.5, 48).astype(np.float32))
    r2 = sync_and_deploy(REPO, CFG, log, deploy, _factory(7),
                         min_fills=32, epochs=20, batch_fills=40,
                         synthetic_npz=npz, synthetic_weight=0.3)
    assert r2["status"] == "promoted", r2
    assert r2["n_synthetic"] == 48 and r2["synthetic_weight"] == 0.3
    assert r2["n_train"] == r2["n_fills_total"] - 16  # holdout stays live-only
    # provenance lands in the deployed exec manifest
    man = json.load(open(os.path.join(deploy, "current", "manifest.json"),
                         encoding="utf-8"))
    assert man["training"]["n_synthetic"] == 48
    assert man["training"]["n_live_train"] == r2["n_train"]
    assert man["training"]["synthetic_weight"] == 0.3
