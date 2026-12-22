"""T3: ONNX policy parity — Python (onnxruntime) vs Rust (engine-ort).

1. Rollout exported ONNX policy in the Python engine; log observation matrix + actions.
2. Feed the same observations to qt-engine eval-policy (Rust ort).
3. Compare actions (max abs diff <= 1e-6).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

def _find_repo(start: str) -> str:
    d = os.path.abspath(start)
    for _ in range(8):
        if os.path.isdir(os.path.join(d, "specs")):
            return d
        d = os.path.dirname(d)
    raise FileNotFoundError("repo root not found from " + start)

# repo root resolved lazily from the config path in run_t3()
ENGINE = None  # set in run_t3()


def run_t3(model_dir: str, config_path: str) -> dict:
    global ENGINE
    repo = _find_repo(config_path)
    ENGINE = os.path.join(repo, "engine")
    from qtresearch.policies.ppo import eval_onnx
    res = eval_onnx(model_dir, config_path, rand_path=None, seed=999)
    n = res["n_actions"]
    print(f"python rollout: {n} actions, pnl={res['summary']['pnl_minor']}, "
          f"term={res['summary']['terminated_reason']}")

    obs_path = os.path.join(model_dir, "t3_obs.json")
    py_act_path = os.path.join(model_dir, "t3_actions_py.json")
    rs_act_path = os.path.join(model_dir, "t3_actions_rs.json")
    with open(obs_path, "w", encoding="utf-8") as f:
        flat = [v for row in res["obs"]["data"] for v in row]
        json.dump({"rows": res["obs"]["rows"], "dim": res["obs"]["dim"], "data": flat}, f)
    with open(py_act_path, "w", encoding="utf-8") as f:
        json.dump({"rows": n, "data": res["actions"]}, f)

    # Linux CI builds `qt-engine` (no extension); Windows builds `qt-engine.exe`.
    exe = os.path.join(ENGINE, "target", "release",
                       "qt-engine.exe" if os.name == "nt" else "qt-engine")
    cmd = [exe, "eval-policy", "--model-dir", model_dir, "--obs", obs_path, "--out", rs_act_path]
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=ENGINE)
    if r.returncode != 0:
        raise RuntimeError("rust eval-policy failed:\n" + r.stderr)
    print(r.stdout.strip())

    with open(rs_act_path, encoding="utf-8") as f:
        rs = json.load(f)["data"]
    py = res["actions"]
    assert len(rs) == len(py), f"count mismatch: {len(rs)} vs {len(py)}"
    max_diff = max(abs(a - b) for a, b in zip(py, rs))
    ok = max_diff <= 1e-6
    result = {"n": len(rs), "max_abs_diff": max_diff, "pass": ok}
    print(f"T3 result: max_abs_diff={max_diff:.3e} -> {'PASS' if ok else 'FAIL'}")
    return result


if __name__ == "__main__":
    model_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(REPO, "models", "ppo_v1")
    config = sys.argv[2] if len(sys.argv) > 2 else os.path.join(REPO, "configs", "sim_l0_tiny.toml")
    run_t3(model_dir, config)
