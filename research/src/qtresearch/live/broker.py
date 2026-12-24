"""Broker adapters (Phase 4c-2): fetch fills in engine E11 format.

A BrokerAdapter returns fill rows (order_id, ts_send, ts_fill, side,
qty_requested, qty_filled, px_requested, px_filled, fee) with strictly
increasing ts_fill per call, deterministically derived from (seed, index).
Real broker APIs plug in by implementing the same three methods.
"""
from __future__ import annotations

import csv
import os
import random


class BrokerAdapter:
    """Interface for fill sources. All fills use engine E11 units."""

    def fetch_fills(self, since_ts: int, count: int) -> list[dict]:
        """Return up to `count` fills with ts_fill > since_ts (deterministic)."""
        raise NotImplementedError


class PaperBroker(BrokerAdapter):
    """Deterministic simulated broker (tests/demo): seeded random walk + slips.

    Fill k has ts_fill = start_ts + k * fill_gap_ns. Randomness is derived
    per-fill from random.Random(f"{seed}:{k}") so fetch_fills is pure.
    """

    def __init__(self, seed: int, start_ts: int, px0: int = 1_500_000,
                 fill_gap_ns: int = 3_600_000_000_000 // 12,
                 slip_scale: float = 1.0, px_path: list[int] | None = None):
        self.seed = seed
        self.start_ts = start_ts
        self.px0 = px0
        self.fill_gap_ns = fill_gap_ns
        # Slip magnitude multiplier > 1 simulates a regime change (4c-5 drift).
        self.slip_scale = float(slip_scale)
        # Optional per-fill requested price (bar-anchored, from the pipeline):
        # makes labels |px_filled - bar_open| track the slip instead of a walk.
        self.px_path = list(px_path) if px_path else None

    def _fill_at(self, k: int) -> dict:
        r = random.Random(f"{self.seed}:{k}")
        side = "buy" if r.random() < 0.5 else "sell"
        qty = r.randint(1, 5)
        if self.px_path:
            px_requested = self.px_path[min(k, len(self.px_path) - 1)]
        else:
            px_requested = self.px0 + r.randint(-40, 40)
        slip = int(round(r.randint(0, 3) * self.slip_scale)) * (1 if side == "buy" else -1)
        px_filled = px_requested + slip
        notional = px_filled * qty
        fee = int((2.0 * notional) / 10000.0 + 0.5)
        latency = r.randint(1_000_000, 30_000_000)
        ts_fill = self.start_ts + k * self.fill_gap_ns
        return {
            "order_id": k + 1,
            "ts_send": ts_fill - latency,
            "ts_fill": ts_fill,
            "side": side,
            "qty_requested": qty,
            "qty_filled": qty,
            "px_requested": px_requested,
            "px_filled": px_filled,
            "fee": fee,
        }

    def _first_index_after(self, since_ts: int) -> int:
        if since_ts < self.start_ts:
            return 0
        return int((since_ts - self.start_ts) // self.fill_gap_ns) + 1

    def fetch_fills(self, since_ts: int, count: int) -> list[dict]:
        k0 = self._first_index_after(since_ts)
        return [self._fill_at(k) for k in range(k0, k0 + count)]


class CsvBroker(BrokerAdapter):
    """Generic adapter: reads a broker CSV export in engine E11 column order."""

    def __init__(self, csv_path: str):
        self.csv_path = csv_path
        self._rows: list[dict] = []
        with open(csv_path, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                self._rows.append({
                    "order_id": int(row["order_id"]),
                    "ts_send": int(row["ts_send"]),
                    "ts_fill": int(row["ts_fill"]),
                    "side": row["side"],
                    "qty_requested": int(row["qty_requested"]),
                    "qty_filled": int(row["qty_filled"]),
                    "px_requested": int(row["px_requested"]),
                    "px_filled": int(row["px_filled"]),
                    "fee": int(row["fee"]),
                })
        self._rows.sort(key=lambda r: r["ts_fill"])

    def fetch_fills(self, since_ts: int, count: int) -> list[dict]:
        out = [r for r in self._rows if r["ts_fill"] > since_ts]
        return out[:count]


def build_broker(kind: str, **kwargs) -> BrokerAdapter:
    if kind == "paper":
        return PaperBroker(seed=kwargs["seed"], start_ts=kwargs["start_ts"],
                           px0=kwargs.get("px0", 1_500_000),
                           fill_gap_ns=kwargs.get("fill_gap_ns", 300_000_000_000),
                           slip_scale=kwargs.get("slip_scale", 1.0),
                           px_path=kwargs.get("px_path"))
    if kind == "csv":
        return CsvBroker(kwargs["csv_path"])
    if kind == "binance-testnet":
        from qtresearch.live.binance import BinanceTestnetAdapter
        return BinanceTestnetAdapter(
            symbol=kwargs["symbol"],
            api_key=kwargs.get("api_key", ""),
            api_secret=kwargs.get("api_secret", ""),
            base_url=kwargs.get("base_url", "https://testnet.binance.vision/api"),
            price_scale=kwargs.get("price_scale", 1.0),
            qty_scale=kwargs.get("qty_scale", 1.0),
            quote_asset=kwargs.get("quote_asset", "USDT"))
    raise ValueError(f"unknown broker kind: {kind}")
