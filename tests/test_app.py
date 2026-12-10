"""Unit and integration tests for Spot Market Chart + FastMCP Server."""

from __future__ import annotations

import asyncio
import json
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from config import normalize_symbol, normalize_timeframe  # noqa: E402
from main import app  # noqa: E402
from market_data import MarketDataError, MarketDataService, parse_swissquote_payload  # noqa: E402


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_normalize_symbol() -> None:
    assert normalize_symbol("XAUUSD") == "XAUUSD"
    assert normalize_symbol(" xau/usd ") == "XAUUSD"
    assert normalize_symbol("XAU-USD") == "XAUUSD"
    assert normalize_symbol("eurusd") == "EURUSD"
    assert normalize_symbol("GBP/USD") == "GBPUSD"
    assert normalize_symbol("usd_jpy") == "USDJPY"
    assert normalize_symbol("BTCUSDT") == "BTCUSD"
    assert normalize_symbol("btc/usd") == "BTCUSD"

    for paxg in ("PAXG", "PAXGUSDT", "paxg/usd"):
        with pytest.raises(ValueError, match="PAXG is not supported"):
            normalize_symbol(paxg)

    with pytest.raises(ValueError, match="Unsupported symbol"):
        normalize_symbol("ETHUSD")


def test_normalize_timeframe() -> None:
    assert normalize_timeframe("M1") == "M1"
    assert normalize_timeframe("1m") == "M1"
    assert normalize_timeframe("5min") == "M5"
    assert normalize_timeframe("M15") == "M15"
    assert normalize_timeframe("1h") == "H1"
    assert normalize_timeframe("h4") == "H4"
    assert normalize_timeframe("1day") == "D1"
    assert normalize_timeframe("D1") == "D1"

    with pytest.raises(ValueError, match="Unsupported timeframe"):
        normalize_timeframe("W1")


def test_parse_swissquote_payload() -> None:
    sample = [
        {
            "topo": {"platform": "AT", "server": "AT"},
            "spreadProfilePrices": [
                {"spreadProfile": "standard", "bid": 3760.1, "ask": 3760.9}
            ],
            "ts": 1796733170000,
        },
        {
            "topo": {"platform": "SwissquoteLtd", "server": "Live5"},
            "spreadProfilePrices": [
                {"spreadProfile": "premium", "bid": 3769.40, "ask": 3770.10},
                {"spreadProfile": "prime", "bid": 3769.50, "ask": 3770.00},
            ],
            "ts": 1796733170202,
        },
    ]
    quote = parse_swissquote_payload(sample, symbol="XAUUSD", decimals=2)
    assert quote["symbol"] == "XAUUSD"
    assert quote["spread_profile"] == "prime"
    assert quote["bid"] == 3769.50
    assert quote["ask"] == 3770.00
    assert quote["mid"] == 3769.75
    assert quote["spread"] == 0.5
    assert "Swissquote" in quote["source"]


@pytest.mark.asyncio
async def test_twelvedata_mock_cache_chronological_and_live_sync(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TWELVEDATA_API_KEY", "test-td-key-999")

    td_calls = 0
    sq_calls = 0
    sq_prices = [(3770.0, 3770.5), (3774.0, 3774.5), (3771.2, 3771.6)]
    seen_auth_headers: list[str | None] = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal td_calls, sq_calls
        url_str = str(request.url)
        if "api.twelvedata.com" in url_str:
            td_calls += 1
            seen_auth_headers.append(request.headers.get("Authorization"))
            # Return newest-first (Twelve Data default order) + duplicate timestamp
            return httpx.Response(
                200,
                json={
                    "status": "ok",
                    "meta": {"symbol": "XAU/USD", "interval": "15min"},
                    "values": [
                        {
                            "datetime": "2026-12-08 12:30:00",
                            "open": "3768.00",
                            "high": "3771.00",
                            "low": "3767.50",
                            "close": "3769.00",
                        },
                        {
                            "datetime": "2026-12-08 12:15:00",
                            "open": "3765.00",
                            "high": "3768.50",
                            "low": "3764.00",
                            "close": "3768.00",
                        },
                        {
                            "datetime": "2026-12-08 12:15:00",
                            "open": "3765.00",
                            "high": "3768.50",
                            "low": "3764.00",
                            "close": "3768.00",
                        },
                        {
                            "datetime": "2026-12-08 12:00:00",
                            "open": "3762.00",
                            "high": "3766.00",
                            "low": "3761.00",
                            "close": "3765.00",
                        },
                    ],
                },
            )
        if "swissquote.com" in url_str:
            bid, ask = sq_prices[min(sq_calls, len(sq_prices) - 1)]
            sq_calls += 1
            return httpx.Response(
                200,
                json=[
                    {
                        "topo": {"platform": "SwissquoteLtd", "server": "Live5"},
                        "spreadProfilePrices": [
                            {"spreadProfile": "prime", "bid": bid, "ask": ask}
                        ],
                        "ts": 1796733170202,
                    }
                ],
            )
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        svc = MarketDataService(http_client=client, cache_ttl=0.08)

        first = await svc.get_candles("XAUUSD", "M15", count=3)
        assert td_calls == 1
        assert sq_calls == 1
        assert seen_auth_headers == ["apikey test-td-key-999"]
        assert first["cached"] is False
        assert first["synced_with_live"] is True
        assert first["count"] == 3
        # Chronological ascending check
        times = [c["time"] for c in first["candles"]]
        assert times == sorted(times) and len(set(times)) == 3
        # First call synced with 3770.25 mid (which exceeds original 3771.00? no, <3771)
        assert first["candles"][-1]["close"] == 3770.25
        assert first["candles"][-1]["high"] == 3771.0

        # Immediate second call within TTL: cache hit, still syncs with fresh Swissquote (3774.25)
        second = await svc.get_candles("XAUUSD", "M15", count=3)
        assert td_calls == 1
        assert sq_calls == 2
        assert second["cached"] is True
        assert second["synced_with_live"] is True
        assert second["candles"][-1]["close"] == 3774.25
        assert second["candles"][-1]["high"] == 3774.25

        # Wait past TTL -> triggers fresh Twelve Data fetch
        await asyncio.sleep(0.1)
        third = await svc.get_candles("XAUUSD", "M15", count=3)
        assert td_calls == 2
        assert sq_calls == 3
        assert third["cached"] is False
        assert third["candles"][-1]["close"] == 3771.4


@pytest.mark.asyncio
async def test_twelvedata_daily_date_and_missing_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("TWELVEDATA_API_KEY", raising=False)
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _: httpx.Response(500))
    ) as client:
        svc = MarketDataService(http_client=client)
        with pytest.raises(MarketDataError) as exc_info:
            await svc.get_candles("EURUSD", "D1", count=2)
        assert exc_info.value.status_code == 503

    monkeypatch.setenv("TWELVEDATA_API_KEY", "demo-key")

    def handler(request: httpx.Request) -> httpx.Response:
        if "api.twelvedata.com" in str(request.url):
            return httpx.Response(
                200,
                json={
                    "status": "ok",
                    "values": [
                        {
                            "datetime": "2026-12-08",
                            "open": "1.0820",
                            "high": "1.0850",
                            "low": "1.0810",
                            "close": "1.0835",
                        },
                        {
                            "datetime": "2026-12-07",
                            "open": "1.0800",
                            "high": "1.0830",
                            "low": "1.0790",
                            "close": "1.0820",
                        },
                    ],
                },
            )
        return httpx.Response(
            200,
            json=[
                {
                    "topo": {"platform": "SwissquoteLtd"},
                    "spreadProfilePrices": [
                        {"spreadProfile": "prime", "bid": 1.0840, "ask": 1.0842}
                    ],
                    "ts": 1796733170202,
                }
            ],
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        svc = MarketDataService(http_client=client)
        res = await svc.get_candles("EURUSD", "D1", count=2)
        assert res["count"] == 2
        assert res["candles"][0]["time"] < res["candles"][1]["time"]
        assert res["candles"][-1]["close"] == 1.0841


@pytest.mark.asyncio
async def test_htf_swing_gate_fail_closed_when_data_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TWELVEDATA_API_KEY", "exhausted-key")
    monkeypatch.delenv("TWELVEDATA_API_KEYS", raising=False)

    def handler(request: httpx.Request) -> httpx.Response:
        if "api.twelvedata.com" in str(request.url):
            return httpx.Response(
                200,
                json={"status": "error", "code": 429, "message": "Quota API is not available"},
            )
        return httpx.Response(500)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        svc = MarketDataService(http_client=client)
        mtf = await svc.get_multi_timeframe_analysis("XAUUSD")
        assert mtf["timeframes_analyzed"] == []
        assert mtf["confluence_verdict"] == "UNAVAILABLE (DATA ERROR)"
        assert mtf["htf_swing_gate"]["status"] == "NO_TRADE_DATA_UNAVAILABLE"
        assert mtf["htf_swing_gate"]["binary_decision"] == "HARD_NO_TRADE"
        assert mtf["htf_swing_gate"]["allow_swing_trade"] is False


@pytest.mark.asyncio
async def test_twelvedata_multi_key_rotation_and_cross_tool_cache_sharing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from datetime import datetime, timezone

    monkeypatch.setenv("TWELVEDATA_API_KEY", "key-quota-dead,key-backup-live")
    monkeypatch.delenv("TWELVEDATA_API_KEYS", raising=False)

    td_calls: list[str] = []
    # Build 260 clean weekday H1 bars in Twelve Data newest-first format
    synth = _make_synthetic_candles(
        n=260, start_price=3750.0, trend_per_bar=0.25, amp=4.0, base_ts=1794000000, step_sec=3600
    )
    td_values = [
        {
            "datetime": datetime.fromtimestamp(c["time"], tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
            "open": f"{c['open']:.2f}",
            "high": f"{c['high']:.2f}",
            "low": f"{c['low']:.2f}",
            "close": f"{c['close']:.2f}",
        }
        for c in reversed(synth)
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        url_str = str(request.url)
        if "api.twelvedata.com" in url_str:
            auth = request.headers.get("Authorization", "")
            td_calls.append(auth)
            if "key-quota-dead" in auth:
                return httpx.Response(
                    200,
                    json={"status": "error", "code": 429, "message": "Quota API is not available"},
                )
            return httpx.Response(200, json={"status": "ok", "values": td_values})
        if "swissquote.com" in url_str:
            return httpx.Response(
                200,
                json=[
                    {
                        "topo": {"platform": "SwissquoteLtd"},
                        "spreadProfilePrices": [
                            {"spreadProfile": "prime", "bid": 3800.0, "ask": 3800.5}
                        ],
                        "ts": 1796733170202,
                    }
                ],
            )
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        svc = MarketDataService(http_client=client, cache_ttl=45.0)
        # 1st call: key-quota-dead fails -> auto-rotates to key-backup-live and caches 1000-bar fetch
        q1 = await svc.get_quant_analysis("XAUUSD", timeframe="H1", count=250)
        assert q1["formula_count"] == 60
        assert td_calls == ["apikey key-quota-dead", "apikey key-backup-live"]

        # 2nd & 3rd calls with larger counts (300 & 500) must reuse the single cached 1000-bar fetch (0 extra TD calls!)
        q2 = await svc.get_quant_analysis("XAUUSD", timeframe="H1", count=300)
        ps = await svc.calculate_position_size(
            "XAUUSD", account_balance=10000.0, risk_pct=1.0, timeframe="H1", lookback=500
        )
        assert q2["formula_count"] == 60
        assert ps["position_units"] > 0
        assert len(td_calls) == 2  # Zero extra Twelve Data calls!


@pytest.mark.asyncio
async def test_binance_fallback_host() -> None:
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.host)
        if request.url.host == "data-api.binance.vision":
            return httpx.Response(451, json={"msg": "Restricted"})
        if request.url.host == "api.binance.com":
            return httpx.Response(
                200,
                json={
                    "symbol": "BTCUSDT",
                    "bidPrice": "48000.00",
                    "askPrice": "48001.00",
                },
            )
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        svc = MarketDataService(http_client=client)
        quote = await svc.get_live_price("BTCUSD")
        assert calls == ["data-api.binance.vision", "api.binance.com"]
        assert quote["mid"] == 48000.5
        assert "api.binance.com" in quote["source"]


@pytest.mark.asyncio
async def test_live_swissquote_and_binance_feeds() -> None:
    svc = MarketDataService()
    try:
        overview = await svc.get_multi_market_overview()
        assert overview["available_symbols"] == 5
        for sym in ("XAUUSD", "EURUSD", "GBPUSD", "USDJPY", "BTCUSD"):
            q = overview["markets"][sym]
            assert q["bid"] > 0
            assert q["ask"] >= q["bid"]
            assert q["mid"] > 0

        btc_candles = await svc.get_candles("BTCUSD", timeframe="M5", count=5)
        assert btc_candles["count"] == 5
        times = [c["time"] for c in btc_candles["candles"]]
        assert times == sorted(times)
    finally:
        await svc.close()


@pytest.mark.asyncio
async def test_fastapi_rest_routes() -> None:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        r_index = await client.get("/")
        assert r_index.status_code == 200
        assert "lightweight-charts@4.2.1" in r_index.text
        assert 'id="symbol-select"' in r_index.text
        assert 'id="timeframe-select"' in r_index.text
        assert 'id="copy-mcp-btn"' in r_index.text

        r_health = await client.get("/health")
        assert r_health.status_code == 200
        assert r_health.json()["mcp_endpoint"] == "/ai/mcp"

        r_symbols = await client.get("/api/symbols")
        assert r_symbols.status_code == 200
        assert len(r_symbols.json()["symbols"]) == 5

        r_paxg = await client.get("/api/price/PAXG")
        assert r_paxg.status_code == 400
        assert "PAXG" in r_paxg.json()["detail"]

        r_xau = await client.get("/api/price/XAUUSD")
        assert r_xau.status_code == 200
        assert r_xau.json()["symbol"] == "XAUUSD"
        assert "Swissquote" in r_xau.json()["source"]

        r_btc_candles = await client.get("/api/candles/BTCUSD?timeframe=M5&count=5")
        assert r_btc_candles.status_code == 200
        btc_bars = r_btc_candles.json()["candles"]
        assert len(btc_bars) == 5

        # Historical pan-left pagination using `before`
        oldest_ts = btc_bars[0]["time"]
        r_older = await client.get(
            f"/api/candles/BTCUSD?timeframe=M5&count=5&before={oldest_ts}"
        )
        assert r_older.status_code == 200
        older_bars = r_older.json()["candles"]
        assert len(older_bars) == 5
        assert older_bars[-1]["time"] < oldest_ts

        # 60-formula Quant Bot REST endpoint
        r_quant = await client.get("/api/quant/BTCUSD?timeframe=H1&count=250")
        assert r_quant.status_code == 200
        q_json = r_quant.json()
        assert q_json["formula_count"] == 60
        assert len(q_json["formulas"]) == 60
        assert -100.0 <= q_json["composite_score"] <= 100.0
        assert 0.0 <= q_json["confidence_pct"] <= 100.0
        assert q_json["regime_mode"] in {"TRENDING", "MEAN_REVERTING", "BALANCED"}
        assert "market_structure" in q_json
        assert "latest_bos_choch" in q_json["market_structure"]
        assert "stop_loss_1_5_atr" in q_json["risk_plan"]

        # Multi-timeframe Quant Confluence REST endpoint
        r_mtf = await client.get("/api/quant/BTCUSD/mtf")
        assert r_mtf.status_code == 200
        mtf_json = r_mtf.json()
        assert mtf_json["formula_count_per_timeframe"] == 60
        assert set(mtf_json["timeframes_analyzed"]) == {"M15", "H1", "H4", "D1"}

        # Walk-forward backtest REST endpoint
        r_bt = await client.get("/api/quant/BTCUSD/backtest?timeframe=H1&lookback=350&risk_reward=2.0")
        assert r_bt.status_code == 200
        bt_json = r_bt.json()
        assert bt_json["symbol"] == "BTCUSD"
        assert "win_rate_pct" in bt_json
        assert "profit_factor" in bt_json
        assert "expectancy_r" in bt_json
        assert "max_drawdown_pct" in bt_json
        assert "sharpe_ratio" in bt_json
        assert len(bt_json["recent_trades"]) <= 5

        # Institutional Position Sizing REST endpoint
        r_ps = await client.get(
            "/api/quant/BTCUSD/position-size?account_balance=10000&risk_pct=1.0&timeframe=H1&risk_reward=3.0&lookback=350"
        )
        assert r_ps.status_code == 200
        ps_json = r_ps.json()
        assert ps_json["account_balance_usd"] == 10000.0
        assert ps_json["risk_amount_usd"] == 100.0
        assert ps_json["position_units"] > 0
        assert ps_json["rr_ratio_target"] == 3.0
        assert "take_profit_target" in ps_json
        assert "kelly_sizing" in ps_json
        assert ps_json["kelly_sizing"]["risk_reward"] == 3.0
        assert "backtest_profit_factor" in ps_json["kelly_sizing"]

        # Correlation Matrix REST endpoint (must not collide with /api/quant/{symbol})
        r_corr = await client.get("/api/quant/correlation?timeframe=H1&count=80")
        assert r_corr.status_code == 200
        corr_json = r_corr.json()
        assert "matrix" in corr_json
        assert "BTCUSD" in corr_json["symbols_included"]
        assert "usd_divergence_proxy" in corr_json


def _make_synthetic_candles(
    n: int = 320,
    start_price: float = 3700.0,
    trend_per_bar: float = 0.25,
    amp: float = 6.0,
    period: float = 14.0,
    base_ts: int = 1790000000,
    step_sec: int = 3600,
) -> list[dict]:
    import math

    candles = []
    price = start_price
    for i in range(n):
        delta = trend_per_bar + amp * (
            math.sin((i + 1) / period * 2.0 * math.pi)
            - math.sin(i / period * 2.0 * math.pi)
        )
        open_p = price
        close_p = max(1.0, open_p + delta)
        high_p = max(open_p, close_p) + abs(amp) * 0.35 + 1.2
        low_p = max(0.5, min(open_p, close_p) - abs(amp) * 0.35 - 1.1)
        candles.append(
            {
                "time": base_ts + i * step_sec,
                "open": open_p,
                "high": high_p,
                "low": low_p,
                "close": close_p,
                "volume": 1000.0 + i * 3.0,
            }
        )
        price = close_p
    return candles


def test_quant_engine_60_formulas_exact() -> None:
    from quant_engine import compute_quant_analysis

    candles = _make_synthetic_candles(n=260, start_price=3700.0, trend_per_bar=0.55, amp=2.0)
    report = compute_quant_analysis("XAUUSD", "H1", candles, decimals=2)

    assert report["formula_count"] == 60
    assert len(report["formulas"]) == 60
    assert [f["id"] for f in report["formulas"]] == list(range(1, 61))
    assert len({f["category"] for f in report["formulas"]}) == 6
    assert len([f for f in report["formulas"] if f["value"] is not None]) == 60

    # Regime-adaptive outputs
    assert report["regime_mode"] in {"TRENDING", "MEAN_REVERTING", "BALANCED"}
    assert 0.0 <= report["confidence_pct"] <= 100.0
    assert isinstance(report["top_bullish_drivers"], list)
    assert isinstance(report["top_bearish_drivers"], list)
    assert len(report["top_bullish_drivers"]) <= 5
    assert len(report["top_bearish_drivers"]) <= 5

    # Market structure outputs
    ms = report["market_structure"]
    assert ms["structure_bias"] in {"BULLISH", "BEARISH", "BULLISH_TILT", "BEARISH_TILT", "RANGING"}
    assert "event" in ms["latest_bos_choch"]
    assert isinstance(ms["recent_swing_highs"], list)
    assert isinstance(ms["recent_swing_lows"], list)
    assert ms["distance_to_support_atr"] >= 0.0
    assert ms["distance_to_resistance_atr"] >= 0.0


def test_regime_adaptive_trending_vs_mean_reverting() -> None:
    from quant_engine import compute_quant_analysis

    # Strong persistent uptrend -> TRENDING mode + bullish composite score
    trend_bars = _make_synthetic_candles(
        n=260, start_price=3500.0, trend_per_bar=1.8, amp=0.6, period=20.0
    )
    trend_report = compute_quant_analysis("XAUUSD", "H1", trend_bars, decimals=2)
    assert trend_report["regime_mode"] == "TRENDING"
    assert trend_report["composite_score"] > 30.0
    assert len(trend_report["top_bullish_drivers"]) > 0

    # Tight sideways oscillating range -> MEAN_REVERTING mode
    chop_bars = []
    base_ts = 1790000000
    for i in range(260):
        # Sharp alternating oscillation around 3750 with zero net drift
        osc = 4.0 if (i % 2 == 0) else -4.0
        o = 3750.0 - osc * 0.5
        c = 3750.0 + osc * 0.5
        chop_bars.append(
            {
                "time": base_ts + i * 3600,
                "open": o,
                "high": max(o, c) + 3.0,
                "low": min(o, c) - 3.0,
                "close": c,
                "volume": 0.0,
            }
        )
    chop_report = compute_quant_analysis("XAUUSD", "H1", chop_bars, decimals=2)
    assert chop_report["regime_mode"] == "MEAN_REVERTING"


def test_market_structure_fvg_and_bos_detection() -> None:
    from quant_engine import compute_market_structure

    base_ts = 1790000000
    # Construct clear swing high, swing low, breakout (BOS), and an unmitigated bullish FVG
    candles = []
    prices = [
        (100, 102, 99, 101),
        (101, 104, 100, 103),
        (103, 108, 102, 107),  # Swing high at idx 2 (108)
        (107, 106, 101, 102),
        (102, 103, 98, 99),
        (99, 100, 95, 96),     # Swing low at idx 5 (95)
        (96, 101, 96, 100),
        (100, 104, 99, 103),
        (103, 112, 102, 111),  # BOS above 108 + creates bullish FVG with idx 7 (high=104) and idx 9 (low=109)
        (111, 115, 109, 114),
        (114, 116, 112, 115),
    ]
    for i, (o, h, l, c) in enumerate(prices):
        candles.append(
            {"time": base_ts + i * 3600, "open": o, "high": h, "low": l, "close": c}
        )

    ms = compute_market_structure(candles, atr_safe=3.0, pivot_s1=108.0, pivot_r1=118.0, price_dec=2)
    assert len(ms["recent_swing_highs"]) >= 1
    assert len(ms["recent_swing_lows"]) >= 1
    assert ms["latest_bos_choch"]["event"] in {"BOS", "CHoCH"}
    assert ms["latest_bos_choch"]["direction"] == "BULLISH"
    assert ms["active_fvg_count"] >= 1
    assert ms["nearest_active_fvg"]["direction"] == "BULLISH"
    assert ms["nearest_active_fvg"]["low"] == 104.0
    assert ms["nearest_active_fvg"]["high"] == 109.0


def test_walk_forward_backtest_and_position_sizing() -> None:
    from quant_engine import (
        compute_position_sizing,
        compute_quant_analysis,
        run_walk_forward_backtest,
    )

    candles = _make_synthetic_candles(
        n=420, start_price=3600.0, trend_per_bar=0.45, amp=14.0, period=24.0
    )
    bt = run_walk_forward_backtest(
        "XAUUSD", "H1", candles, risk_reward=3.0, decimals=2, strategy_mode="classic_rr"
    )
    assert bt["bars_total"] == 420
    assert bt["rules"]["execution"] == "no_lookahead_next_bar_open"
    assert bt["total_trades"] >= 1
    assert 0.0 <= bt["win_rate_pct"] <= 100.0
    assert bt["max_drawdown_pct"] >= 0.0
    assert len(bt["recent_trades"]) <= 5

    # Minim-SL default backtest mode (Kalman + Limit Pullback + 2.0x ATR SL + TP1/BE+)
    bt_min = run_walk_forward_backtest(
        "XAUUSD", "H1", candles, risk_reward=2.0, decimals=2, strategy_mode="minim_sl"
    )
    assert bt_min["engine_version"] == "quant_bot_v4_numpy_minim_sl"
    assert bt_min["strategy_mode"] == "minim_sl"
    assert bt_min["rules"]["auto_break_even_after_tp1"] is True
    assert bt_min["rules"]["stop_loss_atr_mult"] == 2.0
    assert "full_sl_rate_pct" in bt_min
    assert "partial_be_wins" in bt_min
    assert "payoff_ratio" in bt_min

    q_rep = compute_quant_analysis("XAUUSD", "H1", candles[-300:], decimals=2)
    ps_xau = compute_position_sizing(
        "XAUUSD",
        account_balance=10000.0,
        risk_pct=1.0,
        quant_report=q_rep,
        backtest_report=bt,
        decimals=2,
        risk_reward=3.0,
    )
    assert ps_xau["risk_amount_usd"] == 100.0
    assert ps_xau["contract_size"] == 100.0
    assert ps_xau["standard_lots"] > 0
    assert ps_xau["rr_ratio_tp2"] == 2.0
    assert ps_xau["rr_ratio_target"] == 3.0
    assert "take_profit_target" in ps_xau
    assert ps_xau["kelly_sizing"]["risk_reward"] == 3.0
    assert ps_xau["kelly_sizing"]["backtest_expectancy_r"] == bt["expectancy_r"]
    assert ps_xau["kelly_sizing"]["backtest_profit_factor"] == bt["profit_factor"]
    assert "half_kelly_capped_pct" in ps_xau["kelly_sizing"]
    assert ps_xau["structural_sizing"]["tp1_scale_out_lots_60pct"] > 0
    assert ps_xau["structural_sizing"]["tp2_runner_lots_40pct"] > 0

    # Verify USDJPY JPY->USD quote conversion sizing
    jpy_candles = _make_synthetic_candles(
        n=260, start_price=155.0, trend_per_bar=0.02, amp=0.5, period=18.0
    )
    q_jpy = compute_quant_analysis("USDJPY", "H1", jpy_candles, decimals=3)
    ps_jpy = compute_position_sizing(
        "USDJPY", account_balance=10000.0, risk_pct=1.0, quant_report=q_jpy, backtest_report=None, decimals=3
    )
    assert ps_jpy["standard_lots"] > 0
    assert ps_jpy["notional_value_usd"] > 0
    assert "structural_sizing" in ps_jpy
    assert ps_jpy["structural_sizing"]["structural_standard_lots"] > 0


def test_v4_numpy_heavy_math_anti_chase_and_minim_sl() -> None:
    from quant_engine import (
        compute_position_sizing,
        compute_quant_analysis,
        run_walk_forward_backtest,
    )

    # 1. Post-FOMC Volatility Shock (+$130 spike candle) -> must trigger NO_TRADE_VOLATILITY_SHOCK & HARD_NO_TRADE
    base_bars = _make_synthetic_candles(
        n=260, start_price=3700.0, trend_per_bar=0.15, amp=4.0, period=18.0
    )
    last_bar = base_bars[-1]
    shock_bar = {
        "time": last_bar["time"] + 3600,
        "open": last_bar["close"],
        "high": last_bar["close"] + 135.0,
        "low": last_bar["close"] - 2.0,
        "close": last_bar["close"] + 132.0,
        "volume": 0.0,
    }
    shock_rep = compute_quant_analysis("XAUUSD", "H1", base_bars + [shock_bar], decimals=2)
    assert shock_rep["engine_version"] == "quant_bot_v4_numpy_minim_sl"
    assert shock_rep["trade_gate"]["status"] == "NO_TRADE_VOLATILITY_SHOCK"
    assert shock_rep["trade_gate"]["allow_market_entry"] is False
    assert shock_rep["signal"] == "NO_TRADE (VOLATILITY_SHOCK)"
    assert shock_rep["binary_decision"]["decision"] == "HARD_NO_TRADE"
    assert shock_rep["binary_decision"]["allow_trade"] is False
    assert shock_rep["sniper_execution_plan"]["order_type"] == "NO_ORDER"

    # Verify all 4 NumPy Heavy-Math modules & deterministic Monte Carlo reproducibility
    hm = shock_rep["heavy_math"]
    assert hm["kalman_filter"]["kalman_fair_value"] > 0
    assert hm["garch_volatility"]["garch_regime"] in {"CALM", "NORMAL", "ELEVATED", "VOLATILITY_SHOCK"}
    assert "ou_regime" in hm["ornstein_uhlenbeck"]
    mc = hm["monte_carlo_first_passage"]
    assert mc["n_paths"] == 3000
    assert 0.0 <= mc["prob_hit_tp1_pct"] <= 100.0
    assert 0.0 <= mc["prob_full_sl_pct"] <= 100.0

    # Identical call must produce identical deterministic Monte Carlo probabilities
    shock_rep_2 = compute_quant_analysis("XAUUSD", "H1", base_bars + [shock_bar], decimals=2)
    assert shock_rep_2["heavy_math"]["monte_carlo_first_passage"] == mc

    ps_shock = compute_position_sizing(
        "XAUUSD", account_balance=10000.0, risk_pct=1.0, quant_report=shock_rep, decimals=2
    )
    assert ps_shock["binary_decision"] == "HARD_NO_TRADE"
    assert ps_shock["trade_gate_status"] == "NO_TRADE_VOLATILITY_SHOCK"
    assert ps_shock["allow_market_entry"] is False
    assert ps_shock["kelly_sizing"]["recommended_risk_pct"] == 0.0

    # 2. Extended 4-bar bullish surge (~2.4x ATR, below 3.2x shock) -> must trigger WAIT_PULLBACK
    ext_bars = _make_synthetic_candles(
        n=260, start_price=3700.0, trend_per_bar=0.10, amp=5.0, period=18.0
    )
    prev_c = ext_bars[-1]["close"]
    prev_t = ext_bars[-1]["time"]
    for step in range(1, 5):
        o = prev_c
        c = o + 5.5
        ext_bars.append(
            {
                "time": prev_t + step * 3600,
                "open": o,
                "high": c + 1.5,
                "low": o - 1.0,
                "close": c,
                "volume": 0.0,
            }
        )
        prev_c = c
    ext_rep = compute_quant_analysis("XAUUSD", "H1", ext_bars, decimals=2)
    assert ext_rep["trade_gate"]["status"] == "WAIT_PULLBACK"
    assert ext_rep["trade_gate"]["allow_market_entry"] is False
    assert ext_rep["signal"] == "WAIT_PULLBACK (BULLISH)"
    sniper = ext_rep["sniper_execution_plan"]
    assert sniper["preferred_limit_entry"] <= ext_rep["closed_bar_close"]
    assert sniper["structural_stop_loss"] < sniper["preferred_limit_entry"]
    assert sniper["tp1_safe_1_1r"] > sniper["preferred_limit_entry"]
    assert sniper["break_even_stop_after_tp1"] > sniper["preferred_limit_entry"]
    assert sniper["take_profit_2r"] > sniper["tp1_safe_1_1r"]

    # 3. Strict closed-candle exclusion & forming-bar divergence detection
    now_bucket = (int(time.time()) // 3600) * 3600
    closed_series = _make_synthetic_candles(
        n=120,
        start_price=3750.0,
        trend_per_bar=0.4,
        amp=3.0,
        base_ts=now_bucket - 120 * 3600,
        step_sec=3600,
    )
    forming = {
        "time": now_bucket,
        "open": closed_series[-1]["close"],
        "high": closed_series[-1]["close"] + 1.0,
        "low": closed_series[-1]["close"] - 18.0,
        "close": closed_series[-1]["close"] - 15.0,
        "volume": 0.0,
    }
    split_closed, split_forming, prog, rem = MarketDataService._split_forming_candle(
        closed_series + [forming], timeframe="H1", market_closed=False
    )
    assert len(split_closed) == len(closed_series)
    assert split_forming is not None and split_forming["time"] == now_bucket
    assert prog is not None and 0.0 <= prog <= 100.0
    assert rem is not None and rem >= 0

    closed_rep = compute_quant_analysis(
        "XAUUSD",
        "H1",
        split_closed,
        decimals=2,
        forming_candle=split_forming,
        bar_progress_pct=prog,
        seconds_until_bar_close=rem,
    )
    assert closed_rep["candle_confirmation"]["evaluation_mode"] == "STRICT_CLOSED_CANDLE"
    assert closed_rep["candle_confirmation"]["forming_bar_excluded"] is True
    assert closed_rep["candle_confirmation"]["forming_diverges_from_signal"] is True
    assert closed_rep["session_context"]["session"] in {
        "ASIA_TOKYO",
        "LONDON",
        "LONDON_NY_OVERLAP",
        "NEW_YORK_PM",
        "ROLLOVER_TRANSITION",
    }

    # 4. Walk-forward backtest exposes v4 filter stats, max_consecutive_losses, and Minim-SL metrics
    bt_v4 = run_walk_forward_backtest(
        "XAUUSD", "H1", base_bars + [shock_bar], risk_reward=3.0, decimals=2, use_anti_chase_filter=True
    )
    assert bt_v4["engine_version"] == "quant_bot_v4_numpy_minim_sl"
    assert bt_v4["rules"]["use_anti_chase_filter"] is True
    assert "blocked_volatility_shock" in bt_v4["filter_stats"]
    assert "blocked_anti_chase" in bt_v4["filter_stats"]
    assert "blocked_kalman_alignment" in bt_v4["filter_stats"]
    assert "max_consecutive_losses" in bt_v4


def test_cross_market_correlation_and_usd_divergence() -> None:
    from quant_engine import compute_correlation_matrix

    base_ts = 1790000000
    # Construct correlated series: EURUSD & GBPUSD positively correlated, USDJPY inversely correlated,
    # XAUUSD rising strongly despite USD rising -> positive Gold-vs-USD divergence
    eur = _make_synthetic_candles(n=100, start_price=1.10, trend_per_bar=-0.0004, amp=0.002, period=10.0, base_ts=base_ts)
    gbp = _make_synthetic_candles(n=100, start_price=1.30, trend_per_bar=-0.0005, amp=0.0025, period=10.0, base_ts=base_ts)
    jpy = _make_synthetic_candles(n=100, start_price=155.0, trend_per_bar=0.06, amp=-0.30, period=10.0, base_ts=base_ts)
    xau = _make_synthetic_candles(n=100, start_price=3700.0, trend_per_bar=2.5, amp=4.0, period=10.0, base_ts=base_ts)
    btc = _make_synthetic_candles(n=100, start_price=47000.0, trend_per_bar=25.0, amp=180.0, period=15.0, base_ts=base_ts)

    res = compute_correlation_matrix(
        {"XAUUSD": xau, "EURUSD": eur, "GBPUSD": gbp, "USDJPY": jpy, "BTCUSD": btc},
        timeframe="H1",
    )
    assert res["engine_version"] == "quant_bot_v4_numpy_minim_sl"
    assert len(res["symbols_included"]) == 5
    assert res["matrix"]["EURUSD"]["GBPUSD"] > 0.9
    assert res["matrix"]["EURUSD"]["USDJPY"] < -0.9
    assert res["matrix"]["XAUUSD"]["XAUUSD"] == 1.0
    assert res["pca_factors"]["available"] is True
    assert res["pca_factors"]["pc1_variance_explained_pct"] > 0.0
    assert len(res["pca_factors"]["eigenvalues"]) == 5
    assert res["pca_factors"]["gold_factor_attribution"] is not None
    assert res["usd_divergence_proxy"]["usd_strength_proxy_pct"] > 0.0
    assert res["usd_divergence_proxy"]["gold_vs_usd_divergence_pct"] > 0.35
    assert "BULLISH GOLD DIVERGENCE" in res["usd_divergence_proxy"]["divergence_signal"]


def test_filter_closed_flat_bars() -> None:
    from datetime import datetime, timezone
    from market_data import _filter_closed_flat_bars

    def ts(s: str) -> int:
        return int(datetime.strptime(s, "%Y-%m-%d %H:%M").replace(tzinfo=timezone.utc).timestamp())

    # 2026-12-04 is Friday, 2026-12-05 Saturday, 2026-12-06 Sunday
    raw_h1 = [
        {"time": ts("2026-12-04 21:00"), "open": 3770.0, "high": 3775.0, "low": 3768.0, "close": 3772.0},
        # Fri 22:00 UTC -> weekend closed (must drop)
        {"time": ts("2026-12-04 22:00"), "open": 3772.0, "high": 3773.0, "low": 3771.0, "close": 3772.0},
        # Saturday -> weekend closed (must drop)
        {"time": ts("2026-12-05 12:00"), "open": 3772.0, "high": 3772.0, "low": 3772.0, "close": 3772.0},
        # Sunday 21:00 UTC -> still closed (must drop)
        {"time": ts("2026-12-06 21:00"), "open": 3772.0, "high": 3772.0, "low": 3772.0, "close": 3772.0},
        # Sunday 22:00 UTC -> market reopens (must keep)
        {"time": ts("2026-12-06 22:00"), "open": 3772.5, "high": 3779.0, "low": 3771.0, "close": 3777.0},
        # Historical mid-session flat bar (high == low, not last -> must drop)
        {"time": ts("2026-12-07 01:00"), "open": 3777.0, "high": 3777.0, "low": 3777.0, "close": 3777.0},
        # Current forming live candle that just opened flat (last bar -> must keep when preserve_last_live=True)
        {"time": ts("2026-12-07 02:00"), "open": 3777.0, "high": 3777.0, "low": 3777.0, "close": 3777.0},
    ]
    cleaned_h1 = _filter_closed_flat_bars(raw_h1, timeframe="H1", preserve_last_live=True)
    assert [c["time"] for c in cleaned_h1] == [
        ts("2026-12-04 21:00"),
        ts("2026-12-06 22:00"),
        ts("2026-12-07 02:00"),
    ]

    # D1 weekend filter: drops Sat & Sun daily bars
    raw_d1 = [
        {"time": ts("2026-12-04 00:00"), "open": 3750.0, "high": 3780.0, "low": 3740.0, "close": 3772.0},
        {"time": ts("2026-12-05 00:00"), "open": 3772.0, "high": 3773.0, "low": 3771.0, "close": 3772.0},
        {"time": ts("2026-12-06 00:00"), "open": 3772.0, "high": 3772.0, "low": 3772.0, "close": 3772.0},
        {"time": ts("2026-12-07 00:00"), "open": 3772.5, "high": 3795.0, "low": 3760.0, "close": 3790.0},
    ]
    cleaned_d1 = _filter_closed_flat_bars(raw_d1, timeframe="D1", preserve_last_live=True)
    assert [c["time"] for c in cleaned_d1] == [
        ts("2026-12-04 00:00"),
        ts("2026-12-07 00:00"),
    ]

    # XAUUSD daily 1-hour rollover break (17:00-18:00 NY = 22:00-23:00 UTC in EST, 21:00-22:00 UTC in EDT)
    raw_xau_m15_est = [
        {"time": ts("2026-12-08 21:45"), "open": 3760.0, "high": 3765.0, "low": 3758.0, "close": 3759.2},
        # Daily rollover bars (even with tiny synthetic high != low must be dropped)
        {"time": ts("2026-12-08 22:00"), "open": 3759.0, "high": 3759.5, "low": 3758.9, "close": 3759.3},
        {"time": ts("2026-12-08 22:15"), "open": 3759.3, "high": 3759.8, "low": 3759.2, "close": 3759.4},
        {"time": ts("2026-12-08 22:30"), "open": 3759.4, "high": 3759.9, "low": 3759.3, "close": 3759.6},
        {"time": ts("2026-12-08 22:45"), "open": 3759.6, "high": 3759.8, "low": 3759.5, "close": 3759.7},
        # Market reopens 23:00 UTC (18:00 EST) -> must keep
        {"time": ts("2026-12-08 23:00"), "open": 3759.8, "high": 3766.0, "low": 3757.0, "close": 3764.0},
    ]
    cleaned_xau_est = _filter_closed_flat_bars(
        raw_xau_m15_est, timeframe="M15", preserve_last_live=True, symbol="XAUUSD"
    )
    assert [c["time"] for c in cleaned_xau_est] == [
        ts("2026-12-08 21:45"),
        ts("2026-12-08 23:00"),
    ]

    # Summer DST (EDT): 2026-07-07 (Tuesday) 21:00-21:45 UTC = 17:00-17:45 EDT -> must drop for XAUUSD
    raw_xau_m15_edt = [
        {"time": ts("2026-07-07 20:45"), "open": 3700.0, "high": 3705.0, "low": 3698.0, "close": 3702.0},
        {"time": ts("2026-07-07 21:00"), "open": 3702.0, "high": 3702.6, "low": 3701.8, "close": 3702.1},
        {"time": ts("2026-07-07 21:45"), "open": 3702.1, "high": 3702.4, "low": 3701.9, "close": 3702.2},
        {"time": ts("2026-07-07 22:00"), "open": 3702.2, "high": 3709.0, "low": 3701.0, "close": 3707.5},
    ]
    cleaned_xau_edt = _filter_closed_flat_bars(
        raw_xau_m15_edt, timeframe="M15", preserve_last_live=True, symbol="XAUUSD"
    )
    assert [c["time"] for c in cleaned_xau_edt] == [
        ts("2026-07-07 20:45"),
        ts("2026-07-07 22:00"),
    ]

    # FX (EURUSD) holiday / paused-feed micro-flat streak (>=3 consecutive bars <= 0.3 pip) must drop,
    # while normal active 22:00 UTC bars are preserved
    raw_eur_m15 = [
        {"time": ts("2026-12-08 22:00"), "open": 1.08900, "high": 1.08935, "low": 1.08890, "close": 1.08920},
        # 3 consecutive dead micro-flat bars (<= 0.00003 range) -> dropped
        {"time": ts("2026-12-08 22:15"), "open": 1.08920, "high": 1.08922, "low": 1.08920, "close": 1.08921},
        {"time": ts("2026-12-08 22:30"), "open": 1.08921, "high": 1.08922, "low": 1.08920, "close": 1.08920},
        {"time": ts("2026-12-08 22:45"), "open": 1.08920, "high": 1.08921, "low": 1.08919, "close": 1.08920},
        {"time": ts("2026-12-08 23:00"), "open": 1.08920, "high": 1.08960, "low": 1.08910, "close": 1.08950},
    ]
    cleaned_eur = _filter_closed_flat_bars(
        raw_eur_m15, timeframe="M15", preserve_last_live=True, symbol="EURUSD"
    )
    assert [c["time"] for c in cleaned_eur] == [
        ts("2026-12-08 22:00"),
        ts("2026-12-08 23:00"),
    ]


@pytest.mark.asyncio
async def test_xauusd_daily_rollover_closed_sync_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from datetime import datetime, timezone

    monkeypatch.setenv("TWELVEDATA_API_KEY", "test-td-rollover")
    # Swissquote froze at exact 2026-12-09T22:00:00.079Z (17:00 NY Spot Gold daily break)
    frozen_ms = int(
        datetime(2026, 12, 9, 22, 0, 0, 79000, tzinfo=timezone.utc).timestamp() * 1000
    )

    def handler(request: httpx.Request) -> httpx.Response:
        url_str = str(request.url)
        if "api.twelvedata.com" in url_str:
            return httpx.Response(
                200,
                json={
                    "status": "ok",
                    "values": [
                        # Synthetic rollover bars during 22:00-22:45 UTC (must be dropped)
                        {
                            "datetime": "2026-12-09 22:45:00",
                            "open": "3833.68",
                            "high": "3833.94",
                            "low": "3833.28",
                            "close": "3833.28",
                        },
                        {
                            "datetime": "2026-12-09 22:00:00",
                            "open": "3833.00",
                            "high": "3834.21",
                            "low": "3832.48",
                            "close": "3833.29",
                        },
                        # Last real active bar before break (21:45 UTC)
                        {
                            "datetime": "2026-12-09 21:45:00",
                            "open": "3838.00",
                            "high": "3842.00",
                            "low": "3831.00",
                            "close": "3835.50",
                        },
                        {
                            "datetime": "2026-12-09 21:30:00",
                            "open": "3834.00",
                            "high": "3840.00",
                            "low": "3832.00",
                            "close": "3838.00",
                        },
                    ],
                },
            )
        if "swissquote.com" in url_str:
            return httpx.Response(
                200,
                json=[
                    {
                        "topo": {"platform": "SwissquoteLtd", "server": "Live5"},
                        "spreadProfilePrices": [
                            {"spreadProfile": "prime", "bid": 3832.96, "ask": 3833.59}
                        ],
                        "ts": frozen_ms,
                    }
                ],
            )
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        svc = MarketDataService(http_client=client)
        quote = await svc.get_live_price("XAUUSD")
        assert quote["market_closed"] is True
        assert quote["market_status"] == "CLOSED"
        assert "rollover" in (quote["market_closed_reason"] or "").lower()

        res = await svc.get_candles("XAUUSD", "M15", count=10)
        assert res["market_closed"] is True
        assert res["market_status"] == "CLOSED"
        assert res["synced_with_live"] is False
        # Rollover bars dropped; last candle stays intact at 21:45 UTC without being overwritten
        assert res["count"] == 2
        assert res["candles"][-1]["close"] == 3835.50


@pytest.mark.asyncio
async def test_twelvedata_historical_before_pagination(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TWELVEDATA_API_KEY", "test-key-hist")
    seen_end_dates: list[str | None] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if "api.twelvedata.com" in str(request.url):
            seen_end_dates.append(request.url.params.get("end_date"))
            return httpx.Response(
                200,
                json={
                    "status": "ok",
                    "values": [
                        {
                            "datetime": "2026-12-07 10:00:00",
                            "open": "3750.0",
                            "high": "3755.0",
                            "low": "3748.0",
                            "close": "3752.0",
                        },
                        {
                            "datetime": "2026-12-07 09:00:00",
                            "open": "3745.0",
                            "high": "3751.0",
                            "low": "3744.0",
                            "close": "3750.0",
                        },
                    ],
                },
            )
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        svc = MarketDataService(http_client=client)
        # 2026-12-07 11:00:00 UTC = 1796641200
        res = await svc.get_candles("XAUUSD", "H1", count=100, before=1796641200)
        assert len(seen_end_dates) == 1
        assert seen_end_dates[0] == "2026-12-07 10:59:59"
        assert res["count"] == 2
        assert res["synced_with_live"] is False
        assert res["candles"][-1]["time"] < 1796641200


@pytest.mark.asyncio
async def test_fastmcp_streamable_http_end_to_end() -> None:
    from fastmcp import Client

    port = _free_port()
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "main:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
        ],
        cwd=str(ROOT_DIR),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        # Wait until /health responds
        async with httpx.AsyncClient(timeout=2.0) as probe:
            ready = False
            for _ in range(40):
                try:
                    resp = await probe.get(f"http://127.0.0.1:{port}/health")
                    if resp.status_code == 200:
                        ready = True
                        break
                except Exception:
                    pass
                await asyncio.sleep(0.25)
            assert ready, "Uvicorn server failed to become ready in time."

        async with Client(f"http://127.0.0.1:{port}/ai/mcp") as mcp_client:
            tools = await mcp_client.list_tools()
            tool_names = {t.name for t in tools}
            assert {
                "get_live_price",
                "get_candles",
                "get_multi_market_overview",
                "get_quant_analysis",
                "get_multi_timeframe_analysis",
                "backtest_quant_strategy",
                "calculate_position_size",
                "get_correlation_matrix",
            }.issubset(tool_names)

            xau_res = await mcp_client.call_tool(
                "get_live_price", {"symbol": "XAUUSD"}
            )
            xau_data = json.loads(xau_res.content[0].text)
            assert xau_data["symbol"] == "XAUUSD"
            assert xau_data["bid"] > 0

            btc_res = await mcp_client.call_tool(
                "get_candles",
                {"symbol": "BTCUSD", "timeframe": "M5", "count": 5},
            )
            btc_data = json.loads(btc_res.content[0].text)
            assert btc_data["symbol"] == "BTCUSD"
            assert len(btc_data["candles"]) == 5
            assert btc_data["has_volume"] is True
            assert btc_data["volume_type"] == "real"

            ov_res = await mcp_client.call_tool("get_multi_market_overview", {})
            ov_data = json.loads(ov_res.content[0].text)
            assert ov_data["available_symbols"] == 5

            quant_res = await mcp_client.call_tool(
                "get_quant_analysis",
                {"symbol": "BTCUSD", "timeframe": "H1", "count": 250},
            )
            quant_data = json.loads(quant_res.content[0].text)
            assert quant_data["symbol"] == "BTCUSD"
            assert quant_data["formula_count"] == 60
            assert len(quant_data["formulas"]) == 60
            assert 0.0 <= quant_data["confidence_pct"] <= 100.0
            assert quant_data["regime_mode"] in {"TRENDING", "MEAN_REVERTING", "BALANCED"}
            assert quant_data["engine_version"] == "quant_bot_v4_numpy_minim_sl"
            assert "binary_decision" in quant_data
            assert quant_data["binary_decision"]["decision"] in {
                "EXECUTE_LONG_LIMIT",
                "EXECUTE_SHORT_LIMIT",
                "HARD_NO_TRADE",
            }
            assert "heavy_math" in quant_data
            assert quant_data["heavy_math"]["monte_carlo_first_passage"]["n_paths"] == 3000
            assert "trade_gate" in quant_data
            assert "candle_confirmation" in quant_data
            assert quant_data["candle_confirmation"]["evaluation_mode"] == "STRICT_CLOSED_CANDLE"
            assert "sniper_execution_plan" in quant_data
            assert "session_context" in quant_data
            assert "market_structure" in quant_data
            assert quant_data["has_volume"] is True
            assert quant_data["volume_type"] == "real"

            # MCP tool: get_multi_timeframe_analysis (v4 htf_swing_gate)
            mtf_res = await mcp_client.call_tool(
                "get_multi_timeframe_analysis", {"symbol": "BTCUSD"}
            )
            mtf_data = json.loads(mtf_res.content[0].text)
            assert mtf_data["engine_version"] == "quant_bot_v4_numpy_minim_sl"
            assert "htf_swing_gate" in mtf_data
            assert "allow_swing_trade" in mtf_data["htf_swing_gate"]
            assert "binary_decision" in mtf_data["htf_swing_gate"]

            # New MCP tool: backtest_quant_strategy (v4 Minim-SL default)
            bt_res = await mcp_client.call_tool(
                "backtest_quant_strategy",
                {"symbol": "BTCUSD", "timeframe": "H1", "lookback": 350, "risk_reward": 3.0},
            )
            bt_data = json.loads(bt_res.content[0].text)
            assert bt_data["symbol"] == "BTCUSD"
            assert bt_data["engine_version"] == "quant_bot_v4_numpy_minim_sl"
            assert bt_data["strategy_mode"] == "minim_sl"
            assert bt_data["rules"]["use_anti_chase_filter"] is True
            assert "filter_stats" in bt_data
            assert "max_consecutive_losses" in bt_data
            assert "full_sl_rate_pct" in bt_data
            assert "win_rate_pct" in bt_data
            assert "profit_factor" in bt_data
            assert "expectancy_r" in bt_data
            assert "sharpe_ratio" in bt_data

            # New MCP tool: calculate_position_size (matches Minim-SL backtest above)
            ps_res = await mcp_client.call_tool(
                "calculate_position_size",
                {
                    "symbol": "BTCUSD",
                    "account_balance": 10000.0,
                    "risk_pct": 1.0,
                    "timeframe": "H1",
                    "lookback": 350,
                },
            )
            ps_data = json.loads(ps_res.content[0].text)
            assert ps_data["symbol"] == "BTCUSD"
            assert ps_data["engine_version"] == "quant_bot_v4_numpy_minim_sl"
            assert "binary_decision" in ps_data
            assert "trade_gate_status" in ps_data
            assert "structural_sizing" in ps_data
            assert ps_data["structural_sizing"]["structural_standard_lots"] > 0
            assert ps_data["structural_sizing"]["tp1_scale_out_lots_60pct"] > 0
            assert ps_data["risk_amount_usd"] == 100.0
            assert ps_data["position_units"] > 0
            assert ps_data["rr_ratio_target"] == 3.0
            assert "take_profit_target" in ps_data
            assert "kelly_sizing" in ps_data
            assert ps_data["kelly_sizing"]["strategy_mode"] == "minim_sl"
            assert ps_data["kelly_sizing"]["risk_reward"] == 3.0
            assert ps_data["kelly_sizing"]["backtest_trades"] == bt_data["total_trades"]
            assert ps_data["kelly_sizing"]["backtest_expectancy_r"] == bt_data["expectancy_r"]
            assert ps_data["kelly_sizing"]["backtest_profit_factor"] == bt_data["profit_factor"]

            # New MCP tool: get_correlation_matrix (with v4 PCA factors)
            corr_res = await mcp_client.call_tool(
                "get_correlation_matrix",
                {"timeframe": "H1", "count": 80},
            )
            corr_data = json.loads(corr_res.content[0].text)
            assert corr_data["engine_version"] == "quant_bot_v4_numpy_minim_sl"
            assert "matrix" in corr_data
            assert "pca_factors" in corr_data
            assert "BTCUSD" in corr_data["symbols_included"]
            assert "usd_divergence_proxy" in corr_data

            # Audit v4.2.7: MCP protocol must return isError=True on PAXG and invalid params
            paxg_price = await mcp_client.call_tool(
                "get_live_price", {"symbol": "PAXG"}, raise_on_error=False
            )
            assert paxg_price.is_error is True
            assert "PAXG" in paxg_price.content[0].text

            paxg_candles = await mcp_client.call_tool(
                "get_candles",
                {"symbol": "PAXG", "timeframe": "M15", "count": 50},
                raise_on_error=False,
            )
            assert paxg_candles.is_error is True
            assert "PAXG" in paxg_candles.content[0].text

            bad_tf = await mcp_client.call_tool(
                "get_candles",
                {"symbol": "BTCUSD", "timeframe": "W1", "count": 10},
                raise_on_error=False,
            )
            assert bad_tf.is_error is True

            bad_count = await mcp_client.call_tool(
                "get_candles",
                {"symbol": "BTCUSD", "timeframe": "M15", "count": 0},
                raise_on_error=False,
            )
            assert bad_count.is_error is True

            bad_ps = await mcp_client.call_tool(
                "calculate_position_size",
                {"symbol": "BTCUSD", "account_balance": -100.0, "risk_pct": 1.0, "timeframe": "H1"},
                raise_on_error=False,
            )
            assert bad_ps.is_error is True

            bad_ps_rr = await mcp_client.call_tool(
                "calculate_position_size",
                {
                    "symbol": "BTCUSD",
                    "account_balance": 10000.0,
                    "risk_pct": 1.0,
                    "timeframe": "H1",
                    "risk_reward": 0.0,
                },
                raise_on_error=False,
            )
            assert bad_ps_rr.is_error is True

            bad_mode = await mcp_client.call_tool(
                "backtest_quant_strategy",
                {
                    "symbol": "BTCUSD",
                    "timeframe": "H1",
                    "lookback": 300,
                    "strategy_mode": "invalid_mode",
                },
                raise_on_error=False,
            )
            assert bad_mode.is_error is True

            bad_bt = await mcp_client.call_tool(
                "backtest_quant_strategy",
                {"symbol": "PAXG", "timeframe": "H1", "lookback": 300, "risk_reward": 2.0},
                raise_on_error=False,
            )
            assert bad_bt.is_error is True
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
