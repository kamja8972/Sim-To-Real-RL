"""Phase 4c-2 live pipeline tests: broker determinism, sync/promote/rollback, gate."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))), "research", "src"))

from qtresearch.live.broker import build_broker  # noqa: E402
from qtresearch.live.pipeline import load_state, rollback, sync_and_deploy  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))  # repo/research/tests -> repo

CFG = os.path.join(REPO, "configs", "sim_l0_tiny.toml")


def test_paper_broker_deterministic_and_dedup():
    b1 = build_broker("paper", seed=7, start_ts=1_700_000_000_000_000_000)
    b2 = build_broker("paper", seed=7, start_ts=1_700_000_000_000_000_000)
    f1 = b1.fetch_fills(0, 50)
    f2 = b2.fetch_fills(0, 50)
    assert f1 == f2 and len(f1) == 50
    # since_ts semantics: next batch continues strictly after the last fill
    nxt = b1.fetch_fills(f1[-1]["ts_fill"], 50)
    assert nxt[0]["ts_fill"] > f1[-1]["ts_fill"]
    assert not ({r["ts_fill"] for r in f1} & {r["ts_fill"] for r in nxt})


def test_sync_promote_and_rollback(tmp_path):
    deploy = str(tmp_path / "exec_live")
    log = str(tmp_path / "fills_log.parquet")
    factory = lambda anchor, pxs: build_broker("paper", seed=7, start_ts=anchor, px_path=pxs)  # noqa: E731

    r1 = sync_and_deploy(REPO, CFG, log, deploy, factory,
                         min_fills=32, epochs=20, batch_fills=40)
    assert r1["status"] == "promoted" and r1["version"] == 1
    assert os.path.isfile(os.path.join(deploy, "current", "exec_model.onnx"))
    assert os.path.isfile(os.path.join(deploy, "v1", "exec_model.onnx"))

    r2 = sync_and_deploy(REPO, CFG, log, deploy, factory,
                         min_fills=32, epochs=20, batch_fills=40)
    assert r2["status"] == "promoted" and r2["version"] == 2

    # dedup: two batches of 40 -> exactly 80 rows in the log
    import pyarrow.parquet as pq
    assert len(pq.read_table(log)) == 80

    state = load_state(deploy)
    assert state["version"] == 2 and state["history"] == ["v1", "v2"]

    rb = rollback(deploy)
    assert rb["status"] == "rolled_back" and rb["version"] == 1
    assert os.path.isfile(os.path.join(deploy, "current", "exec_model.onnx"))


def test_validation_gate_rejects():
    """tolerance=-10 makes the gate impossible -> deterministic rejection."""
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        deploy = os.path.join(tmp, "exec_live")
        log = os.path.join(tmp, "fills_log.parquet")
        factory = lambda anchor, pxs: build_broker("paper", seed=11, start_ts=anchor, px_path=pxs)  # noqa: E731

        r1 = sync_and_deploy(REPO, CFG, log, deploy, factory,
                             min_fills=32, epochs=20, batch_fills=40)
        assert r1["status"] == "promoted"

        r2 = sync_and_deploy(REPO, CFG, log, deploy, factory,
                             min_fills=32, epochs=20, batch_fills=40,
                             tolerance=-10.0)
        assert r2["status"] == "rejected", r2
        assert r2["version"] == 1  # current model kept
        state = load_state(deploy)
        assert state["version"] == 1
