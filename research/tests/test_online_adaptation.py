"""Phase 4c-5 online adaptation tests: rolling window, drift detection, auto-rollback."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))), "research", "src"))

from qtresearch.live.broker import build_broker  # noqa: E402
from qtresearch.live.pipeline import load_state, sync_and_deploy  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))  # repo/research/tests -> repo

CFG = os.path.join(REPO, "configs", "sim_l0_tiny.toml")


def _factory(seed: int, slip_scale: float = 1.0):
    return lambda anchor, pxs: build_broker("paper", seed=seed, start_ts=anchor,
                                            px_path=pxs, slip_scale=slip_scale)


def test_rolling_window_limits_training(tmp_path):
    deploy = str(tmp_path / "exec_live")
    log = str(tmp_path / "fills_log.parquet")

    r1 = sync_and_deploy(REPO, CFG, log, deploy, _factory(7),
                         min_fills=32, epochs=20, batch_fills=40)
    assert r1["status"] == "promoted" and r1["version"] == 1

    # 80 fills in the log; window=50 -> holdout = max(8, 50*0.2)=10 -> n_train = 40
    r2 = sync_and_deploy(REPO, CFG, log, deploy, _factory(7),
                         min_fills=32, epochs=20, batch_fills=40, window=50)
    assert r2["status"] == "promoted" and r2["version"] == 2
    assert r2["n_train"] == 40, r2


def test_drift_detected_auto_rollback(tmp_path):
    deploy = str(tmp_path / "exec_live")
    log = str(tmp_path / "fills_log.parquet")

    # v1, v2 promoted on normal fills
    sync_and_deploy(REPO, CFG, log, deploy, _factory(7),
                    min_fills=32, epochs=20, batch_fills=40)
    r2 = sync_and_deploy(REPO, CFG, log, deploy, _factory(7),
                         min_fills=32, epochs=20, batch_fills=40)
    assert r2["status"] == "promoted"

    # regime change: slips x100 -> current model misses badly on the new holdout
    # (slip dominates the label noise floor from the broker walk vs bars)
    r3 = sync_and_deploy(REPO, CFG, log, deploy, _factory(7, slip_scale=100),
                         min_fills=32, epochs=20, batch_fills=40,
                         tolerance=-10.0, max_rejections=1, drift_threshold=1.5)
    assert r3["status"] == "auto_rolled_back", r3
    assert r3["reason"] == "drift_detected"
    assert r3["drift_detected"] is True
    assert r3["version"] == 1  # reverted from v2 to v1
    assert r3["rollback"]["status"] == "rolled_back"
    state = load_state(deploy)
    assert state["version"] == 1 and state["consecutive_rejections"] == 0


def test_consecutive_rejections_auto_rollback(tmp_path):
    deploy = str(tmp_path / "exec_live")
    log = str(tmp_path / "fills_log.parquet")

    sync_and_deploy(REPO, CFG, log, deploy, _factory(7),
                    min_fills=32, epochs=20, batch_fills=40)
    r2 = sync_and_deploy(REPO, CFG, log, deploy, _factory(7),
                         min_fills=32, epochs=20, batch_fills=40)
    assert r2["status"] == "promoted"

    # two consecutive rejections (no drift) -> auto-rollback at max_rejections=2
    r3 = sync_and_deploy(REPO, CFG, log, deploy, _factory(7),
                         min_fills=32, epochs=20, batch_fills=40,
                         tolerance=-10.0, max_rejections=2)
    assert r3["status"] == "rejected" and r3["consecutive_rejections"] == 1
    assert r3["drift_detected"] is False

    r4 = sync_and_deploy(REPO, CFG, log, deploy, _factory(7),
                         min_fills=32, epochs=20, batch_fills=40,
                         tolerance=-10.0, max_rejections=2)
    assert r4["status"] == "auto_rolled_back", r4
    assert r4["reason"] == "consecutive_rejections"
    assert r4["version"] == 1
    state = load_state(deploy)
    assert state["version"] == 1
