"""v2: HRL router refresh pipeline tests (bootstrap, gate, state consistency)."""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))), "research", "src"))

from qtresearch.dataio.generate import write_multi_dataset  # noqa: E402
import shutil  # noqa: E402

from qtresearch.live.router_pipeline import (  # noqa: E402
    load_router_state, refresh_router, rollback_router, save_router_state)

REPO = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))  # repo/research/tests -> repo

CFG = os.path.join(REPO, "configs", "sim_multi2.toml")

SPECS = [
    {"instrument_id": 1, "seed": 11, "price0": 1_500_000, "symbol": "SIM/USD"},
    {"instrument_id": 2, "seed": 99, "price0": 900_000, "symbol": "ALT/USD"},
]


def _ensure_data():
    write_multi_dataset(os.path.join(REPO, "data", "multi2"), 4, SPECS)


def test_refresh_router_bootstrap_and_gate(tmp_path):
    _ensure_data()
    deploy = str(tmp_path / "hrl_live")

    # cycle 1: no current router -> bootstrap (deploy unconditionally)
    r1 = refresh_router(CFG, train_steps=512, deploy_dir=deploy,
                        seed=42, interval=20, episodes=2)
    assert r1["status"] == "bootstrap" and r1["gate"] is True
    assert r1["router_version"] == 1 and r1["cur_mean_return_bp"] is None
    assert os.path.isfile(os.path.join(deploy, "current", "manifest.json"))
    state = load_router_state(deploy)
    assert state["router_version"] == 1 and state["history"] == ["r1"]

    # cycle 2: default tolerance -> the gate decides (promoted or kept)
    r2 = refresh_router(CFG, train_steps=512, deploy_dir=deploy,
                        seed=42, interval=20, episodes=2)
    assert r2["status"] in ("promoted", "kept") and r2["gate"] is (
        r2["cand_mean_return_bp"] >= r2["cur_mean_return_bp"])
    state = load_router_state(deploy)
    if r2["status"] == "promoted":
        assert state["router_version"] == 2 and state["history"] == ["r1", "r2"]
        assert os.path.isfile(os.path.join(deploy, "current", "manifest.json"))
    else:
        assert state["router_version"] == 1 and state["history"] == ["r1"]


def test_refresh_router_forced_keep(tmp_path):
    _ensure_data()
    deploy = str(tmp_path / "hrl_live")
    refresh_router(CFG, train_steps=512, deploy_dir=deploy,
                   seed=42, interval=20, episodes=2)  # bootstrap v1

    # negative tolerance: the candidate must beat cur + 1e9 bp -> impossible
    r2 = refresh_router(CFG, train_steps=512, deploy_dir=deploy,
                        seed=43, interval=20, episodes=2, tolerance=-1e9)
    assert r2["status"] == "kept" and r2["gate"] is False
    assert r2["router_version"] == 1
    assert load_router_state(deploy)["router_version"] == 1
    assert not os.path.exists(os.path.join(deploy, "staging_router"))  # cleaned


def test_rollback_router(tmp_path):
    _ensure_data()
    deploy = str(tmp_path / "hrl_live")
    refresh_router(CFG, train_steps=512, deploy_dir=deploy,
                   seed=42, interval=20, episodes=2)  # v1 bootstrap

    # manually create v2 (marker manifest) + current = v2 content
    cur = os.path.join(deploy, "current")
    r2 = os.path.join(deploy, "r2")
    shutil.copytree(cur, r2)
    man = json.load(open(os.path.join(r2, "manifest.json"), encoding="utf-8"))
    man["marker"] = "v2"
    with open(os.path.join(r2, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(man, f, indent=2)
    shutil.copytree(r2, cur, dirs_exist_ok=True)
    save_router_state(deploy, {"router_version": 2, "history": ["r1", "r2"]})

    rep = rollback_router(deploy)
    assert rep["status"] == "rolled_back" and rep["from"] == "r2" and rep["to"] == "r1"
    man_cur = json.load(open(os.path.join(cur, "manifest.json"), encoding="utf-8"))
    assert "marker" not in man_cur  # reverted to the v1 content
    st = load_router_state(deploy)
    assert st["router_version"] == 1 and st["history"] == ["r1"]


def test_rollback_router_no_history(tmp_path):
    deploy = str(tmp_path / "hrl_live")
    os.makedirs(deploy)
    rep = rollback_router(deploy)
    assert rep["status"] == "no_rollback_available" and rep["router_version"] == 0
