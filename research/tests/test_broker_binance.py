"""B1: Binance testnet adapter offline tests (mapping/signature - no network)."""
import hashlib
import hmac
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))), "research", "src"))

from qtresearch.live.binance import (  # noqa: E402
    MS_TO_NS, BinanceTestnetAdapter, parse_trade, start_ms_after)
from qtresearch.live.broker import build_broker  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))  # repo/research/tests -> repo

ROW = {"symbol": "BTCUSDT", "id": 28457, "orderId": 100234,
       "time": 1599622140839, "qty": "2.00000000", "quoteQty": "23410.00",
       "price": "11705.00", "isBuyer": True, "isMaker": False,
       "commission": "-0.12", "commissionAsset": "USDT"}


def test_parse_trade_quote_commission():
    f = parse_trade(ROW, "BTCUSDT", price_scale=100.0, quote_asset="USDT")
    assert f["ts_fill"] == 1599622140839 * 1_000_000      # ms -> ns
    assert f["ts_send"] == f["ts_fill"]                    # send time unknown
    assert f["side"] == "buy"
    assert f["qty_requested"] == f["qty_filled"] == 2      # 2.0 base -> 2 lots
    assert f["px_requested"] == f["px_filled"] == 1_170_500  # 11705 x 100
    assert f["fee"] == 12                                  # 0.12 USDT -> 12 minor


def test_parse_trade_base_commission():
    row = dict(ROW, commission="-0.0001", commissionAsset="BTC")
    f = parse_trade(row, "BTCUSDT", price_scale=100.0, quote_asset="USDT")
    # 0.0001 BTC x 11705 $/BTC x 100 (quote->minor) = 117.05 -> 117
    assert f["fee"] == 117
    row2 = dict(ROW, commission="-0.0001", commissionAsset="BTC", isBuyer=False)
    f2 = parse_trade(row2, "BTCUSDT", price_scale=100.0, quote_asset="USDT")
    assert f2["side"] == "sell"
    assert f2["fee"] == 117                                # |commission|


def test_start_ms_strictly_after():
    ns = 1_599_622_140_839 * 1_000_000
    assert start_ms_after(ns) == 1_599_622_140_839 + 1
    assert start_ms_after(0) == 1


def test_signed_query_deterministic():
    ad = BinanceTestnetAdapter(symbol="BTCUSDT", api_key="KEY", api_secret="SECRET")
    q = ad._signed_query({"symbol": "BTCUSDT", "limit": 10},
                         now_ms=1_700_000_000_000)
    assert q.startswith(
        "symbol=BTCUSDT&limit=10&timestamp=1700000000000&recvWindow=5000")
    expected = hmac.new(
        b"SECRET",
        b"symbol=BTCUSDT&limit=10&timestamp=1700000000000&recvWindow=5000",
        hashlib.sha256).hexdigest()
    assert q.endswith("signature=" + expected)


def test_adapter_requires_keys():
    import pytest
    with pytest.raises(ValueError):
        BinanceTestnetAdapter(symbol="BTCUSDT", api_key="", api_secret="")


def test_build_broker_binance():
    ad = build_broker("binance-testnet", symbol="BTCUSDT",
                      api_key="K", api_secret="S", price_scale=100.0)
    assert ad.symbol == "BTCUSDT"
    assert ad.price_scale == 100.0
    assert ad.base_url.endswith("/api")
