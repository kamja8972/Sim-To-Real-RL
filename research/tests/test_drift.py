"""B2: drift diagnostics tests - PSI/CUSUM math + pipeline integration."""
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))), "research", "src"))

from qtresearch.live.broker import build_broker  # noqa: E402
from qtresearch.live.drift import (  # noqa: E402
    FEATURE_NAMES, cusum, feature_diagnostics, psi, summarize)
from qtresearch.live.pipeline import load_state, sync_and_deploy  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))  # repo/research/tests -> repo

CFG = os.path.join(REPO, "configs", "sim_l0_tiny.toml")
rng = np.random.default_rng(11)


def test_psi_identical_is_zero():
    ref = rng.normal(0.0, 1.0, 256)
    assert psi(ref, ref.copy()) < 1e-12


def test_psi_shifted_is_large():
    ref = rng.normal(0.0, 1.0, 256)
    cur = rng.normal(3.0, 1.0, 256)
    assert psi(ref, cur) > 1.0


def test_psi_matches_definition():
    ref = np.arange(16.0)
    got = psi(ref, ref + 100.0, bins=4)
    eps = 1e-6
    p_ref = [0.25, 0.25, 0.25, 0.25]
    p_cur = [eps, eps, eps, 1.0]  # cur lands entirely in the last bin
    exp = sum((c - r) * math.log(c / r) for c, r in zip(p_cur, p_ref))
    assert abs(got - exp) < 1e-9


def test_psi_insufficient_rows():
    assert psi(np.arange(4.0), np.arange(4.0) + 1.0) == 0.0


def test_psi_constant_ref():
    ref = np.zeros(32)
    assert psi(ref, np.zeros(32)) == 0.0
    cur = np.zeros(32)
    cur[:4] = -1.0
    assert psi(ref, cur) > 1.0


def test_cusum_no_shift():
    # In-control series: every step is -0.5, so S stays at the 0 floor.
    x = np.zeros(200)
    score, breach = cusum(x, mu=0.0, sigma=1.0, k=0.5, h=5.0)
    assert breach == -1 and score == 0.0


def test_cusum_detects_mean_shift():
    x = np.concatenate([rng.normal(0.0, 1.0, 40), rng.normal(2.0, 1.0, 40)])
    score, breach = cusum(x, mu=0.0, sigma=1.0, k=0.5, h=5.0)
    assert breach >= 0 and breach < 60
    assert score > 5.0


def test_cusum_insufficient_rows():
    assert cusum(np.arange(4.0)) == (0.0, -1)


def test_feature_diagnostics_flags_shifted_feature():
    X_ref = rng.normal(0.0, 1.0, size=(512, 8))
    X_cur = rng.normal(0.0, 1.0, size=(512, 8))
    X_cur[:, 2] += 3.0  # shift ret5
    rows = feature_diagnostics(X_ref, X_cur)
    assert [r["feature"] for r in rows] == FEATURE_NAMES
    summ = summarize(rows)
    assert summ["shifted_features"] == ["ret5"]
    assert summ["any_shift"] and summ["psi_max"] > 0.25
    for r in rows:
        if r["feature"] != "ret5":
            assert r["verdict"] == "stable"
    r5 = rows[2]
    assert r5["cusum_shifted"] and r5["cusum_breach_idx"] >= 0


def test_feature_diagnostics_insufficient():
    assert feature_diagnostics(np.zeros((4, 8)), np.zeros((8, 8))) == []


def _factory(seed: int, slip_scale: float = 1.0):
    return lambda anchor, pxs: build_broker("paper", seed=seed, start_ts=anchor,
                                            px_path=pxs, slip_scale=slip_scale)


class _QtyScale:
    """Wraps a broker and multiplies fill qty by `m` (feature-shift scenario)."""

    def __init__(self, inner, m: int):
        self.inner = inner
        self.m = m

    def fetch_fills(self, since_ts: int, count: int) -> list[dict]:
        rows = self.inner.fetch_fills(since_ts, count)
        return [dict(r, qty_requested=int(r["qty_requested"]) * self.m,
                     qty_filled=int(r["qty_filled"]) * self.m) for r in rows]


def test_pipeline_reports_diagnostics(tmp_path):
    deploy = str(tmp_path / "exec_live")
    log = str(tmp_path / "fills_log.parquet")
    r1 = sync_and_deploy(REPO, CFG, log, deploy, _factory(7),
                         min_fills=32, epochs=20, batch_fills=40)
    assert r1["status"] == "promoted" and r1["version"] == 1
    r2 = sync_and_deploy(REPO, CFG, log, deploy, _factory(7),
                         min_fills=32, epochs=20, batch_fills=40)
    assert r2["status"] == "promoted"
    assert "psi_max" in r2  # diagnostics attached to the report
    rep = json.load(open(os.path.join(deploy, "drift_report.json"),
                         encoding="utf-8"))
    assert rep["n_cur"] == 40 and rep["n_ref"] == 40
    assert [f["feature"] for f in rep["features"]] == FEATURE_NAMES


def test_psi_gate_triggers_rollback(tmp_path):
    deploy = str(tmp_path / "exec_live")
    log = str(tmp_path / "fills_log.parquet")
    sync_and_deploy(REPO, CFG, log, deploy, _factory(7),
                    min_fills=32, epochs=20, batch_fills=40)
    r2 = sync_and_deploy(REPO, CFG, log, deploy, _factory(7),
                         min_fills=32, epochs=20, batch_fills=40)
    assert r2["status"] == "promoted"

    # qty x100 regime change in the newest batch -> features shift massively
    def fac(anchor, pxs):
        inner = build_broker("paper", seed=7, start_ts=anchor, px_path=pxs)
        return _QtyScale(inner, 100)

    r3 = sync_and_deploy(REPO, CFG, log, deploy, fac,
                         min_fills=32, epochs=20, batch_fills=40,
                         tolerance=-10.0, max_rejections=99, psi_gate=True)
    assert r3["status"] == "auto_rolled_back", r3
    assert r3["reason"] == "psi_drift"
    assert "qty_over_adv" in r3["drift_features"]
    assert r3["drift_detected"] is False  # MAE gate did not fire
    state = load_state(deploy)
    assert state["version"] == 1


def test_psi_gate_off_by_default(tmp_path):
    deploy = str(tmp_path / "exec_live")
    log = str(tmp_path / "fills_log.parquet")
    sync_and_deploy(REPO, CFG, log, deploy, _factory(7),
                    min_fills=32, epochs=20, batch_fills=40)
    r2 = sync_and_deploy(REPO, CFG, log, deploy, _factory(7),
                         min_fills=32, epochs=20, batch_fills=40)
    assert r2["status"] == "promoted"

    def fac(anchor, pxs):
        inner = build_broker("paper", seed=7, start_ts=anchor, px_path=pxs)
        return _QtyScale(inner, 100)

    # same scenario, gate off (default): diagnostics reported, no psi rollback
    r3 = sync_and_deploy(REPO, CFG, log, deploy, fac,
                         min_fills=32, epochs=20, batch_fills=40,
                         tolerance=-10.0, max_rejections=99)
    assert r3["status"] == "rejected", r3
    assert r3["psi_shift"] is True and r3["drift_detected"] is False
    assert load_state(deploy)["version"] == 2
