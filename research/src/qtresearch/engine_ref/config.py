"""TOML config loading + JSON-Schema validation (data_spec D3)."""
from __future__ import annotations

import json
import os
import tomllib
from dataclasses import dataclass, field

import jsonschema

def _find_schema_dir() -> str:
    """Walk up from this file until a specs/schemas directory is found (repo root)."""
    d = os.path.dirname(os.path.abspath(__file__))
    for _ in range(8):
        cand = os.path.join(d, "specs", "schemas")
        if os.path.isdir(cand):
            return cand
        d = os.path.dirname(d)
    raise FileNotFoundError("specs/schemas not found above " + __file__)

_SCHEMA_DIR = _find_schema_dir()

SCHEMA_FILES = {
    "sim_config": "sim_config.schema.json",
    "randomization": "randomization.schema.json",
    "policy_manifest": "policy_manifest.schema.json",
}


def _load_schema(name: str) -> dict:
    with open(os.path.join(_SCHEMA_DIR, SCHEMA_FILES[name]), encoding="utf-8") as f:
        return json.load(f)


def load_toml(path: str) -> dict:
    with open(path, "rb") as f:
        return tomllib.load(f)


def load_validated(path: str, kind: str) -> dict:
    cfg = load_toml(path)
    jsonschema.validate(cfg, _load_schema(kind))
    return cfg


@dataclass
class SimConfig:
    raw: dict
    data_dir: str
    initial_cash_minor: int
    instrument_id: int
    v_max_minor: int
    max_leverage: float
    max_position_lots: int
    daily_loss_limit_minor: int
    max_drawdown_bp: int
    fill_model: str
    latency_ns: int
    slippage_ticks: float
    slippage_noise_std: float
    impact_lambda: float
    gap_prob: float
    gap_max_ticks: int
    exec_model_path: str
    order_type: str
    limit_offset_ticks: int
    participation_rate: float
    policy_type: str
    policy_path: str
    policy_path_risk_off: str
    switch_dd_bp: int
    policy_params: dict
    bars_per_year: int
    instruments: list[int] = field(default_factory=list)

    @classmethod
    def from_file(cls, path: str) -> "SimConfig":
        raw = load_validated(path, "sim_config")
        ep = raw["episode"]
        rk = raw["risk"]
        ex = raw["execution"]
        pol = raw["policy"]
        return cls(
            raw=raw,
            data_dir=raw["data"]["dir"],
            initial_cash_minor=ep["initial_cash_minor"],
            instrument_id=ep.get("instrument_id", 1),
            instruments=list(ep.get("instruments", [])),
            v_max_minor=rk["v_max_minor"],
            max_leverage=rk["max_leverage"],
            max_position_lots=rk["max_position_lots"],
            daily_loss_limit_minor=rk["daily_loss_limit_minor"],
            max_drawdown_bp=rk["max_drawdown_bp"],
            fill_model=ex["fill_model"],
            latency_ns=ex.get("latency_ns", 0),
            slippage_ticks=ex.get("slippage_ticks", 0.0),
            slippage_noise_std=ex.get("slippage_noise_std", 0.0),
            impact_lambda=ex.get("impact_lambda", 0.0),
            gap_prob=ex.get("gap_prob", 0.0),
            gap_max_ticks=ex.get("gap_max_ticks", 0),
            exec_model_path=ex.get("exec_model_path", ""),
            order_type=ex.get("order_type", "market"),
            limit_offset_ticks=ex.get("limit_offset_ticks", 0),
            participation_rate=ex.get("participation_rate", 1.0),
            policy_type=pol["type"],
            policy_path=pol.get("path", ""),
            policy_path_risk_off=pol.get("path_risk_off", ""),
            switch_dd_bp=pol.get("switch_dd_bp", 0),
            policy_params=pol.get("params", {}),
            bars_per_year=raw["metrics"]["bars_per_year"],
        )


@dataclass
class Randomization:
    raw: dict | None = None

    @classmethod
    def from_file(cls, path: str | None) -> "Randomization":
        if not path:
            return cls(None)
        cfg = load_validated(path, "randomization")
        return cls(cfg["scenarios"])


@dataclass
class Manifest:
    raw: dict

    @classmethod
    def from_file(cls, path: str) -> "Manifest":
        with open(path, encoding="utf-8") as f:
            raw = json.load(f)
        jsonschema.validate(raw, _load_schema("policy_manifest"))
        return cls(raw)
