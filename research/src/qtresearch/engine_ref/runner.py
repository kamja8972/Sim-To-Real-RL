"""Episode runner: config file -> EpisodeResult -> output files (engine_spec E11)."""
from __future__ import annotations

import os

from qtresearch.dataio import io as dio
from qtresearch.engine_ref.config import SimConfig, Randomization
from qtresearch.engine_ref.engine import run_episode
from qtresearch.engine_ref.policies import build_policy

REPO_ROOT_MARKERS = ("specs",)


def find_repo_root(start: str) -> str:
    d = os.path.abspath(start)
    for _ in range(8):
        if all(os.path.isdir(os.path.join(d, m)) for m in REPO_ROOT_MARKERS):
            return d
        d = os.path.dirname(d)
    raise FileNotFoundError(f"repo root not found from {start}")


def resolve_data_dir(sim: SimConfig, repo_root: str) -> str:
    p = sim.data_dir
    if os.path.isabs(p):
        return p
    return os.path.join(repo_root, p)


def run_from_config(config_path, rand_path, base_seed, episode_id,
                    out_dir=None, save_outputs=False):
    repo_root = find_repo_root(config_path)
    sim = SimConfig.from_file(config_path)
    rand = Randomization.from_file(rand_path).raw if rand_path else None
    data_dir = resolve_data_dir(sim, repo_root)
    if getattr(sim, "instruments", None):
        # E14 multi-asset mode (shared account, one runner for N instruments)
        from qtresearch.engine_ref.engine_multi import run_episode_multi
        from qtresearch.engine_ref.policies import DummySineMulti
        by_id = {inst["instrument_id"]: inst for inst in dio.load_instruments(data_dir)}
        inst_list = [by_id[i] for i in sim.instruments]
        bars_list = [dio.load_bars(data_dir, i) for i in sim.instruments]
        if sim.policy_type == "none":
            policy = None
        elif sim.policy_type == "dummy_sine_multi":
            policy = DummySineMulti(sim.policy_params, len(inst_list))
        elif sim.policy_type == "hrl-multi":
            from qtresearch.policies.hrl_multi import MultiHierarchicalPolicy
            policy = MultiHierarchicalPolicy(sim.policy_path, bars_list,
                                             inst_list, sim)
        else:
            raise ValueError(f"policy {sim.policy_type!r} not supported in multi mode (E14 v1.3)")
        return run_episode_multi(bars_list, inst_list, sim, rand, policy, base_seed, episode_id)
    bars = dio.load_bars(data_dir, sim.instrument_id)
    inst = dio.load_instruments(data_dir)[0]
    policy, controller = build_policy(sim, bars["close"][0], bars=bars, inst=inst)
    res = run_episode(bars, inst, sim, rand, policy, base_seed, episode_id)
    if save_outputs and out_dir:
        os.makedirs(out_dir, exist_ok=True)
        dio.write_trades_csv(os.path.join(out_dir, "trades.csv"), res.trades)
        dio.write_orders_csv(os.path.join(out_dir, "orders.csv"), res.orders)
        dio.write_summary_json(os.path.join(out_dir, "summary.json"), res.summary)
        dio.write_equity_csv(os.path.join(out_dir, "equity.csv"), res.equity)
    return res


if __name__ == "__main__":
    import sys
    res = run_from_config(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None,
                          int(sys.argv[3]) if len(sys.argv) > 3 else 42, 0)
    print(res.summary)
