"""qtresearch CLI (프롬프트 §5): prepare | train | export | evaluate | exec-model | t3.

모든 경로는 --repo (기본: 현재 디렉터리에서 repo 루트 자동 탐색) 기준 상대경로.
"""
from __future__ import annotations

import argparse
import os
import sys


def _default_repo(start: str | None) -> str:
    d = os.path.abspath(start or os.getcwd())
    for _ in range(8):
        if os.path.isdir(os.path.join(d, "specs")):
            return d
        d = os.path.dirname(d)
    raise FileNotFoundError("repo root (specs/ directory) not found")


def _extract_repo(argv: list[str]) -> tuple[list[str], str | None]:
    """Pull --repo <path> out of argv regardless of position (before/after subcommand)."""
    repo = None
    out: list[str] = []
    i = 0
    while i < len(argv):
        if argv[i] == "--repo" and i + 1 < len(argv):
            repo = argv[i + 1]
            i += 2
        else:
            out.append(argv[i])
            i += 1
    return out, repo


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    argv, repo_from_argv = _extract_repo(argv)
    p = argparse.ArgumentParser(prog="qtresearch",
                                description="Python research studio for the sim-to-real quant system")
    p.add_argument("--repo", default=repo_from_argv, help="repo root (auto-detected from specs/)")
    sub = p.add_subparsers(dest="cmd", required=True)

    prep = sub.add_parser("prepare", help="generate sample datasets + golden parity cases")
    train_p = sub.add_parser("train", help="PPO training + ONNX export")
    train_p.add_argument("--config", default="configs/sim_l0_tiny.toml")
    train_p.add_argument("--rand", default=None)
    train_p.add_argument("--steps", type=int, default=80000)
    train_p.add_argument("--out", default="models/ppo_v1")
    train_p.add_argument("--seed", type=int, default=42)
    exp = sub.add_parser("export", help="export saved PPO model to ONNX + manifest")
    exp.add_argument("--model-dir", default="models/ppo_v1")
    exp.add_argument("--config", default="configs/sim_l0_tiny.toml")
    ev = sub.add_parser("evaluate", help="evaluate an exported ONNX policy in the reference engine")
    ev.add_argument("--model-dir", default="models/ppo_v1")
    ev.add_argument("--config", default="configs/sim_l0_tiny.toml")
    ev.add_argument("--rand", default=None)
    ev.add_argument("--seed", type=int, default=999)
    exm = sub.add_parser("exec-model", help="collect synthetic fills + train execution model (M4)")
    exm.add_argument("--config", default="configs/sim_l1_rand_tiny.toml")
    exm.add_argument("--rand", default="configs/randomization.toml")
    exm.add_argument("--episodes", type=int, default=50)
    exm.add_argument("--save-xy", default=None,
                     help="save the collected (X, Y) samples to an .npz for live blending")
    exm.add_argument("--out", default="models/exec_v1")
    col = sub.add_parser("collect", help="D6: append live fills.csv into the cumulative fill log")
    col.add_argument("--fills", required=True)
    col.add_argument("--log", default="data/live/fills_log.parquet")
    col.add_argument("--source", default="live")
    ret = sub.add_parser("retrain-exec", help="D6: retrain the execution model from real fills")
    ret.add_argument("--log", default="data/live/fills_log.parquet")
    ret.add_argument("--config", default="configs/sim_l0_tiny.toml")
    ret.add_argument("--sources", default="any",
                     help="comma list of fill-log sources to train on (e.g. live)")
    ret.add_argument("--window", type=int, default=0,
                     help="train only on the newest N log rows (0 = all)")
    ret.add_argument("--out", default="models/exec_v2_live")
    t3p = sub.add_parser("t3", help="ONNX policy parity: Python vs Rust")
    t3p.add_argument("--model-dir", default="models/ppo_v1")
    t3p.add_argument("--config", default="configs/sim_l0_tiny.toml")
    ls = sub.add_parser("live-sync", help="4c-2: broker fills -> collect -> retrain -> gate -> deploy")
    ls.add_argument("--broker", default="paper",
                    choices=["paper", "csv", "binance-testnet"])
    ls.add_argument("--csv", default=None, help="broker CSV export (for --broker csv)")
    ls.add_argument("--paper-seed", type=int, default=7)
    ls.add_argument("--symbol", default="BTCUSDT", help="broker symbol (binance-testnet)")
    ls.add_argument("--price-scale", type=float, default=1.0,
                    help="broker quote price -> sim tick scale (binance)")
    ls.add_argument("--qty-scale", type=float, default=1.0,
                    help="broker base qty -> sim lot scale (binance)")
    ls.add_argument("--quote-asset", default="USDT",
                    help="quote asset for fee conversion (binance)")
    ls.add_argument("--base-url", default=None,
                    help="override Binance REST base URL")
    ls.add_argument("--router-config", default=None,
                    help="multi sim config for HRL router retraining (E16)")
    ls.add_argument("--router-deploy-dir", default="models/hrl_live")
    ls.add_argument("--router-steps", type=int, default=0,
                    help="PPO timesteps per cycle; 0 disables router retraining")
    ls.add_argument("--router-episodes", type=int, default=4)
    ls.add_argument("--router-interval", type=int, default=20)
    ls.add_argument("--router-tolerance", type=float, default=0.0,
                    help="promote when cand >= cur - tolerance (bp)")
    ls.add_argument("--router-seed", type=int, default=42)
    ls.add_argument("--config", default="configs/sim_l0_tiny.toml")
    ls.add_argument("--log", default="data/live/fills_log.parquet")
    ls.add_argument("--deploy-dir", default="models/exec_live")
    ls.add_argument("--min-fills", type=int, default=32)
    ls.add_argument("--epochs", type=int, default=300)
    ls.add_argument("--tolerance", type=float, default=0.05)
    ls.add_argument("--batch-fills", type=int, default=100)
    ls.add_argument("--window", type=int, default=0,
                    help="4c-5: rolling training window in fills (0 = whole log)")
    ls.add_argument("--max-rejections", type=int, default=2,
                    help="4c-5: consecutive gate rejections before auto-rollback")
    ls.add_argument("--drift-threshold", type=float, default=1.5,
                    help="4c-5: current/baseline holdout MAE ratio that flags drift")
    ls.add_argument("--psi-threshold", type=float, default=0.25,
                    help="B2: per-feature PSI above this flags a feature shift")
    ls.add_argument("--psi-gate", action="store_true",
                    help="B2: feature-level drift (PSI/CUSUM) triggers auto-rollback")
    rbk = sub.add_parser("live-rollback", help="4c-2: revert deployed exec model to the previous version")
    rbk.add_argument("--deploy-dir", default="models/exec_live")
    rrb = sub.add_parser("router-rollback",
                         help="v2: revert the deployed HRL router to the previous version")
    rrb.add_argument("--deploy-dir", default="models/hrl_live")
    tu = sub.add_parser("train-upper", help="4c-4: PPO upper-level (skill router) training")
    tu.add_argument("--config", default="configs/sim_l0_tiny.toml")
    tu.add_argument("--steps", type=int, default=4096)
    tu.add_argument("--interval", type=int, default=20)
    tu.add_argument("--out", default="models/hrl_v1")
    tu.add_argument("--seed", type=int, default=42)
    tum = sub.add_parser("train-upper-multi",
                         help="B3/E16: PPO upper-level training for multi-asset HRL")
    tum.add_argument("--config", default="configs/sim_multi2.toml")
    tum.add_argument("--steps", type=int, default=4096)
    tum.add_argument("--interval", type=int, default=20)
    tum.add_argument("--out", default="models/hrl_multi_v1")
    tum.add_argument("--seed", type=int, default=42)

    args = p.parse_args(argv)
    repo = _default_repo(args.repo)
    os.chdir(repo)
    sys.path.insert(0, os.path.join(repo, "research", "src"))

    if args.cmd == "prepare":
        from qtresearch.dataio.generate import write_dataset, DATASETS
        for name, (seed, days) in DATASETS.items():
            write_dataset(os.path.join("data", name), seed, days)
            print("wrote data/" + name)
        import subprocess
        r = subprocess.run([sys.executable, os.path.join("research", "tools", "make_golden.py")])
        return r.returncode

    if args.cmd == "train":
        from qtresearch.policies.ppo import train, export_onnx
        stats = train(_abs(args.config), _abs(args.rand) if args.rand else None,
                      args.steps, _abs(args.out), seed=args.seed)
        print("TRAIN_STATS", stats)
        export_onnx(_abs(args.out), _abs(args.out), _abs(args.config))
        print("EXPORT_OK ->", args.out)
        return 0

    if args.cmd == "export":
        from qtresearch.policies.ppo import export_onnx
        export_onnx(_abs(args.model_dir), _abs(args.model_dir), _abs(args.config))
        print("EXPORT_OK ->", args.model_dir)
        return 0

    if args.cmd == "evaluate":
        from qtresearch.policies.ppo import eval_onnx
        res = eval_onnx(_abs(args.model_dir), _abs(args.config),
                        _abs(args.rand) if args.rand else None, seed=args.seed)
        print(json.dumps(res["summary"], indent=2, sort_keys=True))
        return 0

    if args.cmd == "exec-model":
        from qtresearch.execmodel.model import collect_training_data, train_exec_model
        X, Y, meta = collect_training_data(_abs(args.config), _abs(args.rand),
                                           n_episodes=args.episodes)
        print("COLLECT", meta)
        if args.save_xy:
            import numpy as np
            np.savez(_abs(args.save_xy), X=X, Y=Y)
            print("SAVED_XY", _abs(args.save_xy))
        stats = train_exec_model(X, Y, _abs(args.out))
        print("EXEC_STATS", stats)
        return 0

    if args.cmd == "collect":
        from qtresearch.execmodel.ingest import collect_fills
        n = collect_fills(_abs(args.fills), _abs(args.log), source=args.source)
        print(f"appended {n} fills -> {args.log}")
        return 0

    if args.cmd == "retrain-exec":
        from qtresearch.execmodel.ingest import train_from_fill_log
        srcs = (None if args.sources.strip().lower() == "any"
                else [s.strip() for s in args.sources.split(",") if s.strip()])
        stats = train_from_fill_log(_abs(args.log), _abs(args.config),
                                    _abs(args.out), sources=srcs,
                                    window=args.window)
        print("RETRAIN_STATS", json.dumps(stats, indent=2))
        return 0

    if args.cmd == "live-sync":
        from qtresearch.live.broker import build_broker
        from qtresearch.live.pipeline import sync_and_deploy

        def _factory(anchor_ts: int, px_path: list[int]):
            if args.broker == "paper":
                return build_broker("paper", seed=args.paper_seed, start_ts=anchor_ts,
                                    px_path=px_path)
            if args.broker == "binance-testnet":
                kw = dict(symbol=args.symbol,
                          api_key=os.environ.get("QT_BINANCE_API_KEY", ""),
                          api_secret=os.environ.get("QT_BINANCE_API_SECRET", ""),
                          price_scale=args.price_scale, qty_scale=args.qty_scale,
                          quote_asset=args.quote_asset)
                if args.base_url:
                    kw["base_url"] = args.base_url
                return build_broker("binance-testnet", **kw)
            return build_broker("csv", csv_path=_abs(args.csv))

        report = sync_and_deploy(repo, _abs(args.config), _abs(args.log),
                                 _abs(args.deploy_dir), _factory,
                                 min_fills=args.min_fills, epochs=args.epochs,
                                 tolerance=args.tolerance, batch_fills=args.batch_fills,
                                 window=args.window, max_rejections=args.max_rejections,
                                 drift_threshold=args.drift_threshold,
                                 psi_threshold=args.psi_threshold,
                                 psi_gate=args.psi_gate)
        print("LIVE_SYNC", json.dumps(report, indent=2, sort_keys=True))
        if args.router_steps > 0 and args.router_config:
            from qtresearch.live.router_pipeline import refresh_router
            rr = refresh_router(_abs(args.router_config), args.router_steps,
                                _abs(args.router_deploy_dir),
                                seed=args.router_seed,
                                interval=args.router_interval,
                                episodes=args.router_episodes,
                                tolerance=args.router_tolerance)
            print("ROUTER_SYNC", json.dumps(rr, indent=2, sort_keys=True))
        return 0

    if args.cmd == "live-rollback":
        from qtresearch.live.pipeline import rollback
        report = rollback(_abs(args.deploy_dir))
        print("LIVE_ROLLBACK", json.dumps(report, indent=2, sort_keys=True))
        return 0

    if args.cmd == "router-rollback":
        from qtresearch.live.router_pipeline import rollback_router
        report = rollback_router(_abs(args.deploy_dir))
        print("ROUTER_ROLLBACK", json.dumps(report, indent=2, sort_keys=True))
        return 0

    if args.cmd == "train-upper":
        from qtresearch.policies.hrl import train_upper
        stats = train_upper(_abs(args.config), args.steps, _abs(args.out),
                            seed=args.seed, decision_interval=args.interval)
        print("UPPER_STATS", json.dumps(stats, indent=2, sort_keys=True))
        return 0

    if args.cmd == "train-upper-multi":
        from qtresearch.policies.hrl_multi import train_upper_multi
        stats = train_upper_multi(_abs(args.config), args.steps, _abs(args.out),
                                  seed=args.seed, decision_interval=args.interval)
        print("UPPER_STATS", json.dumps(stats, indent=2, sort_keys=True))
        return 0

    if args.cmd == "t3":
        from qtresearch.tools import t3_onnx_parity
        result = t3_onnx_parity.run_t3(_abs(args.model_dir), _abs(args.config))
        return 0 if result["pass"] else 1

    return 2


def _abs(path: str) -> str:
    return path if os.path.isabs(path) else os.path.join(os.getcwd(), path)


import json  # noqa: E402  (used in evaluate)

if __name__ == "__main__":
    raise SystemExit(main())
