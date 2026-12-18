"""Export deterministic dummy ONNX policies for the composite golden case (E10).

base:      mild trend-following linear map (mostly positive pos_frac weight)
risk_off:  position-reducing linear map (negative pos_frac weight)
Both: single Linear(7->1) + Tanh over FEATURES order, normalization 0/1.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                                "research", "src"))
from qtresearch.envs.sim_env import FEATURES  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def export_dummy(out_dir: str, weights: list[float], bias: float, policy_id: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    lin = torch.nn.Linear(len(FEATURES), 1)
    with torch.no_grad():
        lin.weight.copy_(torch.tensor([weights], dtype=torch.float32))
        lin.bias.fill_(bias)
    model = torch.nn.Sequential(lin, torch.nn.Tanh()).eval()
    dummy = torch.zeros(1, len(FEATURES))
    onnx_path = os.path.join(out_dir, "policy.onnx")
    torch.onnx.export(model, dummy, onnx_path, input_names=["obs"],
                      output_names=["action"], opset_version=15)
    with open(onnx_path, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()
    manifest = {
        "schema_version": 1,
        "policy_id": policy_id,
        "feature_list": FEATURES,
        "history_length": 0,
        "history_stride": 1,
        "normalization": {"mean": [0.0] * len(FEATURES), "std": [1.0] * len(FEATURES)},
        "action_space": {"dim": 1, "min": -1.0, "max": 1.0},
        "action_quantization": {"v_max_minor": 5000000},
        "onnx": {"file": "policy.onnx", "sha256": sha},
        "framework": "torch-dummy",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    with open(os.path.join(out_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print("exported", out_dir)


if __name__ == "__main__":
    export_dummy(os.path.join(REPO, "models", "dummy_base"),
                 weights=[0.5, -0.3, 0.2, -0.1, 0.4, 0.25, -0.35], bias=0.8,
                 policy_id="dummy_base")
    export_dummy(os.path.join(REPO, "models", "dummy_risk_off"),
                 weights=[-2.0, 0.0, 0.0, 0.0, -1.5, -1.0, 0.0], bias=-0.3,
                 policy_id="dummy_risk_off")
