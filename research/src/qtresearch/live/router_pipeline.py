"""HRL router refresh pipeline (v2): retrain -> gate -> versioned deploy.

The E16 router trains on the SIMULATOR (UpperLevelEnvMulti), not on live fills,
so automation means a periodic refresh: train a candidate router, evaluate it
and the currently deployed router over identical deterministic simulation
seeds, and promote only when the candidate is not worse (tolerance, bp).
Deployment mirrors the exec-model layout: v<N>/ + current/ + state.json.
"""

from __future__ import annotations

import json
import os
import shutil

import numpy as np

from qtresearch.policies.hrl_multi import MultiHierarchicalPolicy
from qtresearch.engine_ref.engine_multi import MultiAssetRunner


def load_router_state(deploy_dir: str) -> dict:
    p = os.path.join(deploy_dir, "state.json")
    if os.path.exists(p):
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    return {"router_version": 0, "history": []}


def save_router_state(deploy_dir: str, state: dict) -> None:
    os.makedirs(deploy_dir, exist_ok=True)
    p = os.path.join(deploy_dir, "state.json")
    tmp = p + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2, sort_keys=True)
    os.replace(tmp, p)


def _load_multi_inputs(router_config: str):
    from qtresearch.dataio import io as dio
    from qtresearch.engine_ref.config import SimConfig
    from qtresearch.engine_ref.runner import find_repo_root

    repo = find_repo_root(router_config)
    sim = SimConfig.from_file(router_config)
    data_dir = sim.data_dir if os.path.isabs(sim.data_dir) else os.path.join(repo, sim.data_dir)
    by_id = {inst["instrument_id"]: inst for inst in dio.load_instruments(data_dir)}
    inst_list = [by_id[i] for i in sim.instruments]
    bars_list = [dio.load_bars(data_dir, i) for i in sim.instruments]
    return sim, bars_list, inst_list


def eval_router_mean_return(router_dir: str, sim, bars_list: list[dict],
                            inst_list: list[dict], seeds: list[int],
                            interval: int | None = None) -> float:
    """Mean account return_bp over deterministic episodes (same seeds for both routers)."""
    pol = MultiHierarchicalPolicy(router_dir, bars_list, inst_list, sim,
                                  decision_interval=interval)
    rets = []
    for s in seeds:
        rm = MultiAssetRunner(bars_list, inst_list, sim, None, s, 0)
        while not rm.done:
            o = rm.begin_bar()
            rm.end_bar(pol(o))
        rets.append(float(rm.result().summary["return_bp"]))
    return float(np.mean(rets))


def refresh_router(router_config: str, train_steps: int, deploy_dir: str,
                   seed: int = 42, interval: int = 20, episodes: int = 4,
                   tolerance: float = 0.0) -> dict:
    """One router refresh cycle: train -> evaluate -> gate -> versioned deploy.

    The candidate is trained with PPO on the simulator (train_upper_multi,
    seed + current router_version so consecutive refreshes explore). Both the
    candidate and the deployed router are evaluated over identical episode
    seeds; the candidate promotes when its mean return_bp is not worse than
    the deployed router's by more than `tolerance` (bp). The first cycle
    bootstraps (deploys unconditionally).
    """
    from qtresearch.policies.hrl_multi import train_upper_multi
    from qtresearch.live.pipeline import _deploy_files

    state = load_router_state(deploy_dir)
    version = int(state.get("router_version", 0))

    cand_dir = os.path.join(deploy_dir, "staging_router")
    if os.path.exists(cand_dir):
        shutil.rmtree(cand_dir)
    train_stats = train_upper_multi(router_config, train_steps, cand_dir,
                                    seed=seed + version,
                                    decision_interval=interval)

    sim, bars_list, inst_list = _load_multi_inputs(router_config)
    eval_seeds = [seed + 1_000_003 + k for k in range(episodes)]
    cand_mean = eval_router_mean_return(cand_dir, sim, bars_list, inst_list,
                                        eval_seeds, interval=interval)

    cur_dir = os.path.join(deploy_dir, "current")
    cur_mean = None
    if os.path.isfile(os.path.join(cur_dir, "manifest.json")):
        cur_mean = eval_router_mean_return(cur_dir, sim, bars_list, inst_list,
                                           eval_seeds, interval=interval)

    gate = True if cur_mean is None else bool(cand_mean >= cur_mean - tolerance)
    status = "bootstrap" if cur_mean is None else ("promoted" if gate else "kept")

    if gate:
        version += 1
        ver_dir = os.path.join(deploy_dir, f"r{version}")
        if os.path.exists(ver_dir):
            shutil.rmtree(ver_dir)
        shutil.copytree(cand_dir, ver_dir)
        _deploy_files(cand_dir, cur_dir)
        shutil.rmtree(cand_dir, ignore_errors=True)
        hist = list(state.get("history", []))
        hist.append(f"r{version}")
        state = {"router_version": version, "history": hist[-32:]}
        save_router_state(deploy_dir, state)
    else:
        shutil.rmtree(cand_dir, ignore_errors=True)

    return {"status": status, "router_version": int(state.get("router_version", version)),
            "train_steps": int(train_steps), "episodes": int(episodes),
            "cand_mean_return_bp": cand_mean,
            "cur_mean_return_bp": cur_mean,
            "gate": gate, "tolerance": float(tolerance),
            "train_stats": {k: train_stats[k] for k in ("timesteps", "skills")}}


def rollback_router(deploy_dir: str) -> dict:
    r"""Reverts the deployed HRL router to the previous version in history
    (mirrors the exec-model rollback in pipeline.py).
    """
    from qtresearch.live.pipeline import _deploy_files

    state = load_router_state(deploy_dir)
    hist = list(state.get("history", []))
    if len(hist) < 2:
        return {"status": "no_rollback_available",
                "router_version": int(state.get("router_version", 0))}
    prev = hist[-2]
    prev_dir = os.path.join(deploy_dir, prev)
    if not os.path.isdir(prev_dir):
        return {"status": "missing_version_dir", "version": prev}
    _deploy_files(prev_dir, os.path.join(deploy_dir, "current"))
    state["history"] = hist[:-1]
    state["router_version"] = int(prev[1:])
    save_router_state(deploy_dir, state)
    return {"status": "rolled_back", "router_version": state["router_version"],
            "from": hist[-1], "to": prev}
