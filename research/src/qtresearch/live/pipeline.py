"""Live sync pipeline (Phase 4c-2): fetch fills -> collect -> retrain -> validate -> deploy.

Deployment layout under `deploy_dir`:
    state.json     {"version": int, "last_sync_ts": int, "history": ["v1", ...]}
    v<N>/          immutable model versions (exec_model.onnx + manifest.json)
    current/       promoted files (atomic-ish swap via staging rename)

Promotion gate: the staged model must beat (or match within `tolerance`) the
currently deployed model on a holdout slice of the newest fills (MAE).
`live-rollback` reverts current/ to the previous version in history.
"""
from __future__ import annotations

import csv
import json
import math
import os
import shutil

import numpy as np
import pyarrow.parquet as pq


def _config_anchor_ts(config_path: str) -> int:
    """A bar ts inside the dataset range — anchor for stateless brokers (paper)."""
    from qtresearch.dataio import io as dio
    from qtresearch.engine_ref.config import SimConfig
    from qtresearch.engine_ref.runner import find_repo_root
    repo = find_repo_root(config_path)
    sim = SimConfig.from_file(config_path)
    data_dir = sim.data_dir if os.path.isabs(sim.data_dir) else os.path.join(repo, sim.data_dir)
    bars = dio.load_bars(data_dir, sim.instrument_id)
    return bars["ts"][min(30, len(bars["ts"]) - 1)]


def load_state(deploy_dir: str) -> dict:
    p = os.path.join(deploy_dir, "state.json")
    if os.path.exists(p):
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    return {"version": 0, "last_sync_ts": 0, "history": []}


def save_state(deploy_dir: str, state: dict) -> None:
    os.makedirs(deploy_dir, exist_ok=True)
    p = os.path.join(deploy_dir, "state.json")
    tmp = p + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2, sort_keys=True)
    os.replace(tmp, p)


def _log_to_xy(log_rows: list[dict], config_path: str) -> tuple[np.ndarray, np.ndarray]:
    """Fill-log rows -> (features, labels) at fill bar (mirrors ingest.train_from_fill_log)."""
    from qtresearch.dataio import io as dio
    from qtresearch.engine_ref.config import SimConfig
    from qtresearch.engine_ref.runner import find_repo_root
    from qtresearch.execmodel.model import features_at_fill

    repo = find_repo_root(config_path)
    sim = SimConfig.from_file(config_path)
    data_dir = sim.data_dir if os.path.isabs(sim.data_dir) else os.path.join(repo, sim.data_dir)
    bars = dio.load_bars(data_dir, sim.instrument_id)
    inst = dio.load_instruments(data_dir)[0]

    X, Y = [], []
    for row in log_rows:
        j = 0
        for k, ts in enumerate(bars["ts"]):
            if ts <= row["ts_fill"]:
                j = k
            else:
                break
        base = bars["open"][j]
        slip = abs(row["px_filled"] - base)
        f = features_at_fill(bars, j, row["qty_filled"], inst, 1.0, float(sim.slippage_ticks))
        X.append(f)
        Y.append(float(slip))
    return np.array(X, dtype=np.float32), np.array(Y, dtype=np.float32)


def _mae(model_dir: str, X: np.ndarray, Y: np.ndarray) -> float:
    import onnxruntime as ort
    p = os.path.join(model_dir, "exec_model.onnx")
    if not os.path.isfile(p):
        p = model_dir  # caller passed the onnx file path directly
    sess = ort.InferenceSession(p, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    # the exported exec model has a fixed batch dim of 1 -> infer row by row
    preds = []
    for row in X.reshape(-1, 8):
        x = np.array(row, dtype=np.float32).reshape(1, -1)
        preds.append(float(sess.run(None, {in_name: x})[0].reshape(-1)[0]))
    return float(np.mean(np.abs(np.array(preds) - Y)))


def _write_fills_csv(path: str, fills: list[dict]) -> None:
    cols = ["order_id", "ts_send", "ts_fill", "side", "qty_requested",
            "qty_filled", "px_requested", "px_filled", "fee"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, lineterminator="\n")
        w.writeheader()
        for r in fills:
            w.writerow({k: r[k] for k in cols})


def _deploy_files(src_dir: str, dst_dir: str) -> None:
    """Copy model files src -> dst via a temp dir + rename (atomic-ish swap)."""
    tmp = dst_dir + ".tmp"
    if os.path.exists(tmp):
        shutil.rmtree(tmp)
    shutil.copytree(src_dir, tmp)
    old = dst_dir + ".old"
    if os.path.exists(old):
        shutil.rmtree(old)
    if os.path.exists(dst_dir):
        os.rename(dst_dir, old)
    os.rename(tmp, dst_dir)
    if os.path.exists(old):
        shutil.rmtree(old)


def sync_and_deploy(repo: str, config_path: str, log_path: str, deploy_dir: str,
                    broker_factory, min_fills: int = 32, epochs: int = 300,
                    tolerance: float = 0.05, holdout_frac: float = 0.2,
                    batch_fills: int = 100) -> dict:
    """One live-sync cycle: fetch -> collect -> retrain -> gate -> promote.

    Returns a report dict with status: no_new_fills | not_enough_fills |
    promoted | rejected.
    """
    from qtresearch.execmodel.ingest import collect_fills
    from qtresearch.execmodel.model import train_exec_model

    state = load_state(deploy_dir)
    broker = broker_factory(_config_anchor_ts(config_path))
    fills = broker.fetch_fills(int(state.get("last_sync_ts", 0)), batch_fills)
    if not fills:
        return {"status": "no_new_fills", "version": state["version"]}

    tmp_csv = os.path.join(deploy_dir, "_incoming.csv")
    os.makedirs(deploy_dir, exist_ok=True)
    _write_fills_csv(tmp_csv, fills)
    collect_fills(tmp_csv, log_path, source="live")
    os.remove(tmp_csv)

    new_last_sync = max(r["ts_fill"] for r in fills)
    log_rows = pq.read_table(log_path).to_pylist()
    if len(log_rows) < min_fills:
        state["last_sync_ts"] = int(new_last_sync)
        save_state(deploy_dir, state)
        return {"status": "not_enough_fills", "n_fills": len(log_rows),
                "min_fills": min_fills, "version": state["version"]}

    X, Y = _log_to_xy(log_rows, config_path)
    holdout_n = max(8, int(len(Y) * holdout_frac))
    holdout_n = min(holdout_n, len(Y) - 8)
    X_tr, Y_tr = X[:-holdout_n], Y[:-holdout_n]
    X_ho, Y_ho = X[-holdout_n:], Y[-holdout_n:]

    staging = os.path.join(deploy_dir, "staging")
    if os.path.exists(staging):
        shutil.rmtree(staging)
    stats = train_exec_model(X_tr, Y_tr, staging, epochs=epochs)
    mae_staged = _mae(staging, X_ho, Y_ho)

    current = os.path.join(deploy_dir, "current")
    mae_current = None
    if os.path.exists(os.path.join(current, "exec_model.onnx")):
        mae_current = _mae(current, X_ho, Y_ho)
        gate = mae_current * (1.0 + tolerance)
        if mae_staged > gate:
            state["last_sync_ts"] = int(new_last_sync)
            save_state(deploy_dir, state)
            return {"status": "rejected", "version": state["version"],
                    "mae_staged": mae_staged, "mae_current": mae_current,
                    "gate": gate, "reason": "holdout MAE worse than tolerance"}

    new_version = int(state.get("version", 0)) + 1
    ver_dir = os.path.join(deploy_dir, f"v{new_version}")
    if os.path.exists(ver_dir):
        shutil.rmtree(ver_dir)
    shutil.copytree(staging, ver_dir)
    with open(os.path.join(ver_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump({
            "version": new_version,
            "trained_on_fills": int(len(Y_tr)),
            "holdout_fills": int(len(Y_ho)),
            "mae_holdout": mae_staged,
            "mae_previous": mae_current,
            "epochs": stats.get("epochs", epochs),
        }, f, indent=2, sort_keys=True)
    _deploy_files(staging, current)
    shutil.rmtree(staging, ignore_errors=True)

    state["version"] = new_version
    state["last_sync_ts"] = int(new_last_sync)
    hist = list(state.get("history", []))
    hist.append(f"v{new_version}")
    state["history"] = hist[-32:]
    save_state(deploy_dir, state)
    return {"status": "promoted", "version": new_version,
            "mae_staged": mae_staged, "mae_current": mae_current,
            "n_fills_total": len(log_rows)}


def rollback(deploy_dir: str) -> dict:
    """Revert current/ to the previous version in history (4c-2 auto-rollback hook)."""
    state = load_state(deploy_dir)
    hist = list(state.get("history", []))
    if len(hist) < 2:
        return {"status": "no_rollback_available", "version": state.get("version", 0)}
    prev = hist[-2]
    prev_dir = os.path.join(deploy_dir, prev)
    if not os.path.isdir(prev_dir):
        return {"status": "missing_version_dir", "version": prev}
    _deploy_files(prev_dir, os.path.join(deploy_dir, "current"))
    state["history"] = hist[:-1]
    state["version"] = int(prev[1:])
    save_state(deploy_dir, state)
    return {"status": "rolled_back", "version": state["version"], "from": hist[-1], "to": prev}
