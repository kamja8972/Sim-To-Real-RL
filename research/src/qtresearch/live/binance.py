"""Binance Spot Testnet adapter (Phase B1): REST -> engine E11 fill mapping.

Live network adapter for the `live-sync` pipeline. API keys come from the
environment (QT_BINANCE_API_KEY / QT_BINANCE_API_SECRET) - never hardcoded or
logged. The pure mapping/signature functions are offline-testable; the tests
make NO network calls.

Mapping (GET /v3/myTrades row -> E11 fill):
    ts_fill = time_ms * 1_000_000                (ms -> ns)
    ts_send = ts_fill                            (order send time is not in myTrades;
                                                  latency stats are unknown for live fills)
    side    = "buy" if isBuyer else "sell"
    qty     = round(qty * qty_scale)             (broker base units -> sim lots)
    price   = round(price * price_scale)         (broker quote -> sim tick scale)
    fee     = |commission| converted to sim minor units:
              quote-asset commission  -> commission * price_scale
              base-asset  commission  -> commission * raw_price * price_scale
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import time
import urllib.parse
import urllib.request

MS_TO_NS = 1_000_000
DEFAULT_BASE_URL = "https://testnet.binance.vision/api"


def parse_trade(row: dict, symbol: str, price_scale: float = 1.0,
                qty_scale: float = 1.0, quote_asset: str = "USDT") -> dict:
    """Maps one Binance myTrades row to an engine E11 fill (pure, offline)."""
    ts_fill = int(row["time"]) * MS_TO_NS
    raw_price = float(row["price"])
    price = int(raw_price * price_scale + 0.5)          # half-away (E2)
    qty = int(float(row["qty"]) * qty_scale + 0.5)      # half-away (E2)
    comm = abs(float(row["commission"]))
    comm_asset = str(row.get("commissionAsset", "")).upper()
    if comm_asset == quote_asset.upper():
        fee = int(comm * price_scale + 0.5)             # half-away (E2)
    else:
        fee = int(comm * raw_price * price_scale + 0.5)  # half-away (E2)
    return {
        "order_id": int(row["orderId"]),
        "ts_send": ts_fill,
        "ts_fill": ts_fill,
        "side": "buy" if row.get("isBuyer") else "sell",
        "qty_requested": qty,
        "qty_filled": qty,
        "px_requested": price,
        "px_filled": price,
        "fee": fee,
    }


def start_ms_after(since_ts: int) -> int:
    """E11 ns timestamp -> Binance startTime (ms), strictly after semantics."""
    return since_ts // MS_TO_NS + 1


class BinanceTestnetAdapter:
    """BrokerAdapter over the Binance Spot Testnet REST API (E11 fills)."""

    def __init__(self, symbol: str = "BTCUSDT", api_key: str = "",
                 api_secret: str = "",
                 base_url: str = DEFAULT_BASE_URL,
                 price_scale: float = 1.0, qty_scale: float = 1.0,
                 quote_asset: str = "USDT", recv_window: int = 5000,
                 timeout: int = 10):
        if not api_key or not api_secret:
            raise ValueError(
                "Binance adapter requires API keys - set QT_BINANCE_API_KEY / "
                "QT_BINANCE_API_SECRET environment variables (testnet keys)")
        self.symbol = symbol
        self.api_key = api_key
        self.api_secret = api_secret
        self.base_url = base_url.rstrip("/")
        self.price_scale = float(price_scale)
        self.qty_scale = float(qty_scale)
        self.quote_asset = quote_asset
        self.recv_window = int(recv_window)
        self.timeout = int(timeout)

    # ---- signing (pure, offline-testable) ----
    def _signed_query(self, params: dict, now_ms: int | None = None) -> str:
        p = dict(params)
        p["timestamp"] = int(now_ms if now_ms is not None else time.time() * 1000)
        p["recvWindow"] = self.recv_window
        qs = urllib.parse.urlencode(p)
        sig = hmac.new(self.api_secret.encode(), qs.encode(), hashlib.sha256).hexdigest()
        return f"{qs}&signature={sig}"

    # ---- HTTP ----
    def _get(self, path: str, query: str) -> list[dict]:
        url = f"{self.base_url}{path}?{query}"
        req = urllib.request.Request(url, headers={"X-MBX-APIKEY": self.api_key})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"binance {path} failed: {e.code} {body}") from e

    # ---- BrokerAdapter interface ----
    def fetch_fills(self, since_ts: int, count: int) -> list[dict]:
        """Trades with ts_fill > since_ts (ns), up to `count` (limit <= 1000)."""
        params = {
            "symbol": self.symbol,
            "startTime": start_ms_after(int(since_ts)),
            "limit": max(1, min(int(count), 1000)),
        }
        rows = self._get("/v3/myTrades", self._signed_query(params))
        return [parse_trade(r, self.symbol, self.price_scale, self.qty_scale,
                            self.quote_asset) for r in rows]
