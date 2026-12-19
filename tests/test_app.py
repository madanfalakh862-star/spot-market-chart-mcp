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

        # 24/7 Auto-Scanner status REST endpoint
        r_scan = await client.get("/api/scanner/status")
        assert r_scan.status_code == 200
        scan_json = r_scan.json()
        assert scan_json["engine_version"] == "quant_bot_v4_numpy_minim_sl"
        assert "scanner_enabled" in scan_json
        assert "telegram_configured" in scan_json
        assert "schedule" in scan_json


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
                "scan_all_markets",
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
                "EXECUTE_LONG_NOW",
                "EXECUTE_SHORT_NOW",
                "EXECUTE_LONG_LIMIT",
                "EXECUTE_SHORT_LIMIT",
                "HARD_NO_TRADE",
            }
            assert "heavy_math" in quant_data
            assert quant_data["heavy_math"]["monte_carlo_first_passage"]["n_paths"] == 3000
            assert "prob_hit_tp_max_pct" in quant_data["heavy_math"]["monte_carlo_first_passage"]
            assert "trade_gate" in quant_data
            assert "candle_confirmation" in quant_data
            assert quant_data["candle_confirmation"]["evaluation_mode"] == "STRICT_CLOSED_CANDLE"
            assert "sniper_execution_plan" in quant_data
            assert quant_data["sniper_execution_plan"]["tp_derivation_mode"] == "NUMPY_MATH_WALL_TO_WALL"
            assert "tp_max_math" in quant_data["sniper_execution_plan"]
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


@pytest.mark.asyncio
async def test_auto_scanner_24_7_telegram_dedup_and_fail_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from scanner import AutoScannerService, _seconds_until_next_h1_scan

    # 1. Scheduler math: at 10:30:00 UTC -> next scan at 11:01:05 UTC (1865 seconds)
    assert _seconds_until_next_h1_scan(now_ts=1796812200.0, offset_sec=65) == 1865.0

    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "123456:TEST_TOKEN")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "999888777")
    monkeypatch.setenv("SCANNER_ACCOUNT_BALANCE", "10000")
    monkeypatch.setenv("SCANNER_RISK_PCT", "1.0")

    sent_messages: list[dict] = []

    def tg_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        sent_messages.append(body)
        return httpx.Response(200, json={"ok": True, "result": {"message_id": len(sent_messages)}})

    class _FakeMarketService:
        def __init__(self) -> None:
            self.calls: list[tuple[str, str]] = []

        async def get_quant_analysis(self, symbol: str, timeframe: str = "H1", count: int = 300) -> dict:
            self.calls.append((symbol, timeframe))
            if symbol == "BTCUSD":
                return {
                    "symbol": "BTCUSD",
                    "timeframe": timeframe,
                    "closed_bar_close": 50000.0,
                    "composite_score": 52.0,
                    "confidence_pct": 78.0,
                    "trade_gate": {"status": "CLEAR"},
                    "binary_decision": {
                        "decision": "EXECUTE_LONG_LIMIT",
                        "allow_trade": True,
                        "blockers": [],
                    },
                    "candle_confirmation": {"closed_bar_time": 1796810400},
                    "heavy_math": {
                        "kalman_filter": {"trend_state": "BULLISH_ACCELERATING", "kalman_fair_value": 49900.0},
                        "garch_volatility": {"garch_regime": "NORMAL", "sigma_1bar_pct": 0.85},
                        "ornstein_uhlenbeck": {"half_life_bars": 22.0, "ou_regime": "MODERATE_MEAN_REVERSION"},
                        "monte_carlo_first_passage": {
                            "prob_hit_tp1_pct": 64.5,
                            "prob_full_sl_pct": 29.0,
                            "expected_value_r": 0.42,
                        },
                    },
                    "sniper_execution_plan": {
                        "anchor_source": "KALMAN_FAIR_VALUE",
                        "entry_zone_low": 49800.0,
                        "entry_zone_high": 50000.0,
                        "preferred_limit_entry": 49900.0,
                        "structural_stop_loss": 49100.0,
                        "structural_sl_atr_mult": 2.0,
                        "tp1_safe_1_1r": 50780.0,
                        "break_even_stop_after_tp1": 49940.0,
                        "take_profit_2r": 51500.0,
                    },
                }
            if symbol == "EURUSD":
                raise MarketDataError("Quota API is not available", status_code=429)
            # XAUUSD: HARD_NO_TRADE -> must NOT fetch H4/D1 (2-stage quota save) & must NOT alert
            return {
                "symbol": symbol,
                "timeframe": timeframe,
                "closed_bar_close": 3780.0,
                "composite_score": 5.0,
                "confidence_pct": 12.0,
                "trade_gate": {"status": "NO_TRADE_LOW_CONVICTION"},
                "binary_decision": {
                    "decision": "HARD_NO_TRADE",
                    "allow_trade": False,
                    "blockers": ["Low conviction"],
                },
                "candle_confirmation": {"closed_bar_time": 1796810400},
                "heavy_math": {
                    "kalman_filter": {"trend_state": "FLAT_EQUILIBRIUM"},
                    "monte_carlo_first_passage": {
                        "prob_hit_tp1_pct": 35.0,
                        "prob_full_sl_pct": 60.0,
                        "expected_value_r": -0.25,
                    },
                },
                "sniper_execution_plan": {},
            }

        async def calculate_position_size(self, **kwargs) -> dict:
            return {
                "account_balance_usd": 10000.0,
                "requested_risk_pct": 1.0,
                "risk_amount_usd": 100.0,
                "structural_sizing": {
                    "structural_standard_lots": 0.125,
                    "tp1_scale_out_lots_60pct": 0.075,
                    "tp2_runner_lots_40pct": 0.05,
                },
            }

    fake_svc = _FakeMarketService()
    async with httpx.AsyncClient(transport=httpx.MockTransport(tg_handler)) as tg_client:
        scanner = AutoScannerService(
            service=fake_svc,  # type: ignore[arg-type]
            http_client=tg_client,
            inter_symbol_delay_sec=0.0,
            per_symbol_timeout_sec=10.0,
        )

        # 2. First scan: BTCUSD passes H1+H4+D1 -> sends 1 Telegram alert; EURUSD fails closed cleanly
        status1 = await scanner.scan_once(
            timeframe="H1", send_alerts=True, symbols=["BTCUSD", "EURUSD"]
        )
        assert status1["total_scans"] == 1
        assert status1["alerts_sent"] == 1
        assert status1["active_signals_count"] == 1
        assert status1["latest_results"]["BTCUSD"]["binary_decision"] == "EXECUTE_LONG_LIMIT"
        assert status1["latest_results"]["BTCUSD"]["alert_sent"] is True
        assert status1["latest_results"]["EURUSD"]["binary_decision"] == "HARD_NO_TRADE"
        assert status1["latest_results"]["EURUSD"]["status"] in {
            "DATA_ERROR_FAIL_CLOSED",
            "MARKET_CLOSED_SKIPPED",
        }
        assert len(sent_messages) == 1
        assert "EXECUTE_LONG_LIMIT" in sent_messages[0]["text"]
        assert "TP1 Safe" in sent_messages[0]["text"]

        # 3. Second scan on same closed H1 bar -> deduplicated (0 duplicate Telegram alerts!)
        status2 = await scanner.scan_once(
            timeframe="H1", send_alerts=True, symbols=["BTCUSD"]
        )
        assert status2["alerts_sent"] == 1
        assert status2["latest_results"]["BTCUSD"]["alert_sent"] is False
        assert len(sent_messages) == 1

        # 4. Test Telegram ping helper
        ping = await scanner.send_test_telegram()
        assert ping["ok"] is True
        assert ping["sent"] is True
        assert len(sent_messages) == 2


def test_math_derived_tp_targets_and_now_vs_limit_classification() -> None:
    """Verify NumPy math-derived TP1/TP2/TP Max monotonic structure and NOW vs LIMIT binary decisions."""
    from quant_engine import _build_binary_decision, compute_quant_analysis

    # Synthetic clean uptrend candles with realistic wicks
    base_ts = 1796000000
    candles: list[dict] = []
    price = 3700.0
    for i in range(260):
        step = 0.65 + (0.35 if i % 7 != 0 else -0.9)
        o = price
        c = o + step
        h = max(o, c) + 1.15
        l = min(o, c) - 0.95
        candles.append(
            {
                "time": base_ts + i * 3600,
                "open": round(o, 2),
                "high": round(h, 2),
                "low": round(l, 2),
                "close": round(c, 2),
                "volume": 0.0,
            }
        )
        price = c

    rep = compute_quant_analysis(
        symbol="XAUUSD",
        timeframe="H1",
        candles=candles,
        decimals=2,
    )
    sniper = rep["sniper_execution_plan"]
    mc = rep["heavy_math"]["monte_carlo_first_passage"]

    assert sniper["tp_derivation_mode"] == "NUMPY_MATH_WALL_TO_WALL"
    assert sniper["tp1_math"] is not None
    assert sniper["tp2_math"] is not None
    assert sniper["tp_max_math"] is not None
    assert sniper["tp1_math_source"] != "BASELINE_ATR"
    assert sniper["tp2_math_source"] != "BASELINE_ATR"
    assert sniper["tp_max_math_source"] != "BASELINE_ATR"
    assert sniper["tp1_math"] < sniper["tp2_math"] < sniper["tp_max_math"]
    assert 0.0 <= mc["prob_hit_tp_max_pct"] <= mc["prob_hit_tp1_pct"] <= 100.0
    kde_z = rep["heavy_math"]["kde_snr_zones"]
    assert kde_z["available"] is True
    assert len(kde_z["support_zones"]) >= 1
    assert 0.0 <= kde_z["support_zones"][0]["strength_score"] <= 100.0
    assert rep["heavy_math"]["volume_snr_profile"]["available"] is True

    # Verify NOW vs LIMIT binary decision differentiation
    common_args = dict(
        bias="LONG",
        trade_gate={"status": "CLEAR"},
        kalman={"kalman_velocity_atr": 0.08},
        garch={"garch_regime": "NORMAL", "vol_expansion_ratio": 1.0},
        ou={"ou_regime": "TRENDING_NON_STATIONARY", "ou_zscore": 0.5, "half_life_bars": None},
        monte_carlo={"prob_full_sl_pct": 28.0, "prob_hit_tp1_pct": 66.0, "expected_value_r": 0.45},
    )
    dec_now = _build_binary_decision(**common_args, recommended_entry_mode="MARKET_NOW")
    assert dec_now["allow_trade"] is True
    assert dec_now["decision"] == "EXECUTE_LONG_NOW"
    assert dec_now["execution_style"] == "MARKET_NOW_AT_FAIR_VALUE"

    dec_lim = _build_binary_decision(**common_args, recommended_entry_mode="LIMIT_PULLBACK")
    assert dec_lim["allow_trade"] is True
    assert dec_lim["decision"] == "EXECUTE_LONG_LIMIT"

    # Regression: pure Heavy-Math Wall-to-Wall dominance passes with ZERO EV/RR veto
    prob_dom_args = dict(
        bias="LONG",
        trade_gate={"status": "WAIT_PULLBACK"},
        kalman={"kalman_velocity_atr": 0.05},
        garch={"garch_regime": "NORMAL", "vol_expansion_ratio": 1.0},
        ou={"ou_regime": "MODERATE_MEAN_REVERSION", "ou_zscore": 0.4, "half_life_bars": 22.0},
        monte_carlo={"prob_full_sl_pct": 41.0, "prob_hit_tp1_pct": 56.5, "expected_value_r": -0.04},
    )
    dec_prob = _build_binary_decision(**prob_dom_args, recommended_entry_mode="LIMIT_PULLBACK")
    assert dec_prob["allow_trade"] is True
    assert dec_prob["decision"] == "EXECUTE_LONG_LIMIT"


@pytest.mark.asyncio
async def test_telegram_remote_bot_2way_menu_controls_and_security(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify 2-way Telegram inline keyboard remote control, M15/H1 toggle, pair picker, quant report, and chat_id security."""
    from scanner import AutoScannerService
    from telegram_bot import TelegramRemoteBot

    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "dummy-remote-token")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "777555333")
    monkeypatch.setenv("SCANNER_TIMEFRAME", "M15")

    api_calls: list[tuple[str, dict]] = []

    def tg_handler(request: httpx.Request) -> httpx.Response:
        method = request.url.path.rsplit("/", 1)[-1]
        body = json.loads(request.content.decode("utf-8")) if request.content else {}
        api_calls.append((method, body))
        return httpx.Response(200, json={"ok": True, "result": {"message_id": len(api_calls)}})

    class _FakeRemoteService:
        async def get_multi_market_overview(self) -> dict:
            return {
                "markets": {
                    "XAUUSD": {"bid": 3772.10, "ask": 3772.40, "spread": 0.30, "source": "Swissquote"},
                    "BTCUSD": {"bid": 95100.0, "ask": 95101.0, "spread": 1.0, "source": "Binance"},
                }
            }

        async def get_quant_analysis(self, symbol: str, timeframe: str = "M15", count: int = 300) -> dict:
            return {
                "symbol": symbol,
                "timeframe": timeframe,
                "closed_bar_close": 95100.0 if symbol == "BTCUSD" else 3772.0,
                "composite_score": 55.0,
                "confidence_pct": 81.0,
                "regime_mode": "TRENDING",
                "bias": "LONG",
                "trade_gate": {"status": "CLEAR"},
                "binary_decision": {
                    "decision": "EXECUTE_LONG_NOW",
                    "allow_trade": True,
                    "blockers": [],
                },
                "candle_confirmation": {"closed_bar_time": 1796810400},
                "top_bullish_drivers": [{"name": "KALMAN_SLOPE"}, {"name": "SUPERTREND"}],
                "heavy_math": {
                    "kalman_filter": {"trend_state": "BULLISH_DRIFT", "kalman_fair_value": 95050.0},
                    "garch_volatility": {"garch_regime": "NORMAL", "sigma_1bar_pct": 0.62},
                    "ornstein_uhlenbeck": {"half_life_bars": 26.0, "ou_regime": "SLOW_DRIFT_TRENDING"},
                    "monte_carlo_first_passage": {
                        "prob_hit_tp1_pct": 66.2,
                        "prob_hit_tp2_pct": 44.5,
                        "prob_hit_tp_max_pct": 21.8,
                        "prob_full_sl_pct": 28.4,
                        "expected_value_r": 0.48,
                        "tp1_r_multiple": 1.28,
                        "tp2_r_multiple": 2.24,
                        "tp_max_r_multiple": 3.55,
                    },
                },
                "sniper_execution_plan": {
                    "recommended_entry_mode": "MARKET_NOW",
                    "anchor_source": "KALMAN_FAIR_VALUE",
                    "entry_price_active": 95100.0,
                    "entry_zone_low": 94950.0,
                    "entry_zone_high": 95120.0,
                    "preferred_limit_entry": 95035.0,
                    "structural_stop_loss": 94100.0,
                    "structural_sl_atr_mult": 2.1,
                    "tp1_math": 96380.0,
                    "tp1_r_multiple": 1.28,
                    "tp1_math_source": "MC_P62_SR_FRONT_RUN",
                    "break_even_stop_after_tp1": 95150.0,
                    "tp2_math": 97340.0,
                    "tp2_r_multiple": 2.24,
                    "tp2_math_source": "MC_MEDIAN_STRUCTURAL_SR",
                    "tp_max_math": 98650.0,
                    "tp_max_r_multiple": 3.55,
                    "tp_max_math_source": "MC_P80_GARCH_VOL_CONE",
                },
            }

        async def calculate_position_size(self, **kwargs) -> dict:
            bal = kwargs.get("account_balance", 10000.0)
            rk = kwargs.get("risk_pct", 1.0)
            return {
                "account_balance_usd": bal,
                "requested_risk_pct": rk,
                "risk_amount_usd": round(bal * rk / 100.0, 2),
                "structural_sizing": {
                    "structural_standard_lots": 0.025,
                    "tp1_scale_out_lots_60pct": 0.015,
                    "tp2_runner_lots_40pct": 0.01,
                },
            }

        async def get_correlation_matrix(self, timeframe: str = "H1", count: int = 150) -> dict:
            return {
                "usd_divergence_proxy": "GOLD_OUTPERFORMING_USD",
                "matrix": {"XAUUSD": {"EURUSD": 0.62, "GBPUSD": 0.55, "USDJPY": -0.48, "BTCUSD": 0.21}},
                "pca_factors": {
                    "available": True,
                    "pc1_variance_explained_pct": 58.4,
                    "gold_factor_attribution": {
                        "dominant_driver": "PURE GOLD SAFE-HAVEN FLOW",
                        "macro_usd_factor_pct": 38.0,
                        "idiosyncratic_safe_haven_pct": 62.0,
                    },
                },
            }

    fake_svc = _FakeRemoteService()
    async with httpx.AsyncClient(transport=httpx.MockTransport(tg_handler)) as tg_client:
        scanner = AutoScannerService(
            service=fake_svc,  # type: ignore[arg-type]
            http_client=tg_client,
            inter_symbol_delay_sec=0.0,
            per_symbol_timeout_sec=10.0,
        )
        bot = TelegramRemoteBot(
            scanner=scanner,
            service=fake_svc,  # type: ignore[arg-type]
            http_client=tg_client,
        )

        # 1. Unauthorized user must be rejected
        unauth = await bot.process_update(
            {"message": {"chat": {"id": 111222333}, "text": "/menu"}}
        )
        assert unauth["handled"] is False
        assert unauth["reason"] == "unauthorized"

        # 2. Authorized /menu renders main inline keyboard
        r_menu = await bot.process_update(
            {"message": {"chat": {"id": 777555333}, "text": "/menu"}}
        )
        assert r_menu["handled"] is True
        assert api_calls[-1][0] == "sendMessage"
        assert "QUANT BOT v4 — HEAVY-MATH REMOTE" in api_calls[-1][1]["text"]
        assert "inline_keyboard" in api_calls[-1][1]["reply_markup"]

        # 3. Toggle TF M15 -> H1 via inline button
        r_tf = await bot.process_update(
            {
                "callback_query": {
                    "id": "cq1",
                    "data": "cb:toggle_tf",
                    "message": {"message_id": 1, "chat": {"id": 777555333}},
                }
            }
        )
        assert r_tf["handled"] is True
        assert scanner.timeframe == "H1"

        # 4. Pair preset gold_btc + toggle EURUSD
        await bot.process_update(
            {
                "callback_query": {
                    "id": "cq2",
                    "data": "cb:pair_preset:gold_btc",
                    "message": {"message_id": 1, "chat": {"id": 777555333}},
                }
            }
        )
        assert scanner.active_symbols == ["XAUUSD", "BTCUSD"]

        # 5. Live prices button (0 Twelve Data credits)
        r_px = await bot.process_update(
            {
                "callback_query": {
                    "id": "cq3",
                    "data": "cb:prices",
                    "message": {"message_id": 1, "chat": {"id": 777555333}},
                }
            }
        )
        assert r_px["handled"] is True
        assert "HARGA LIVE REAL-TIME" in api_calls[-1][1]["text"]

        # 6. On-demand Quant analysis renders BUY SEKARANG + pure Heavy-Math TP1/TP2/TP Max (no modal/RR)
        r_q = await bot.process_update(
            {
                "callback_query": {
                    "id": "cq4",
                    "data": "cb:qrun:BTCUSD:M15",
                    "message": {"message_id": 1, "chat": {"id": 777555333}},
                }
            }
        )
        assert r_q["handled"] is True
        sent_text = api_calls[-1][1]["text"]
        assert "BUY SEKARANG (MARKET)" in sent_text
        assert "EXECUTE_LONG_NOW" in sent_text
        assert "TP1 Safe" in sent_text
        assert "TP2 Core" in sent_text
        assert "TP Max" in sent_text
        assert "MC P80 + GARCH Cone" in sent_text
        assert "Ukuran Lot" not in sent_text
        assert "Saldo $" not in sent_text
        assert "~1.28R" not in sent_text

        # 7. Scan Now via button
        r_sc = await bot.process_update(
            {
                "callback_query": {
                    "id": "cq5",
                    "data": "cb:scan_now",
                    "message": {"message_id": 1, "chat": {"id": 777555333}},
                }
            }
        )
        assert r_sc["handled"] is True
        assert "HASIL SCAN LANGSUNG" in api_calls[-1][1]["text"]

        # 8. Toggle radar mode LIVE_5S -> CLOSED_BAR -> LIVE_5S
        assert scanner.scan_mode == "LIVE_5S"
        r_m1 = await bot.process_update(
            {
                "callback_query": {
                    "id": "cq6",
                    "data": "cb:toggle_mode",
                    "message": {"message_id": 1, "chat": {"id": 777555333}},
                }
            }
        )
        assert r_m1["handled"] is True
        assert scanner.scan_mode == "CLOSED_BAR"

        await scanner.stop()


@pytest.mark.asyncio
async def test_live_5s_mt5_radar_zero_extra_credits_and_2tick_confirmation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify MT5-style 5-second radar uses 0 extra Twelve Data credits between bar closes and enforces 2-tick confirmation."""
    from datetime import datetime, timezone
    from scanner import AutoScannerService

    monkeypatch.setenv("TWELVEDATA_API_KEY", "test-td-live5s")
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "dummy-live5s-token")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "777555333")

    now_ts = int(time.time())
    cur_m15_ts = (now_ts // 900) * 900
    td_calls = {"count": 0}
    sq_calls = {"count": 0}
    live_prices = [3750.20, 3751.40, 3752.10, 3753.00]

    # Build 160 clean OPEN-MARKET M15 candles (skipping weekend closure so test is deterministic 7 days/week)
    from market_data import _is_fx_market_closed
    td_values = []
    px = 3700.0
    open_times: list[int] = []
    cand_t = cur_m15_ts
    while len(open_times) < 160:
        closed_chk, _ = _is_fx_market_closed("XAUUSD", cand_t, "M15")
        if not closed_chk:
            open_times.append(cand_t)
        cand_t -= 900
    open_times.reverse()
    bars_asc = []
    for t in open_times:
        o = px
        c = o + 0.30
        bars_asc.append((t, o, max(o, c) + 0.6, min(o, c) - 0.5, c))
        px = c
    for t, o, h, l, c in reversed(bars_asc):
        dt_str = datetime.fromtimestamp(t, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        td_values.append(
            {"datetime": dt_str, "open": str(round(o, 2)), "high": str(round(h, 2)), "low": str(round(l, 2)), "close": str(round(c, 2))}
        )

    def data_handler(request: httpx.Request) -> httpx.Response:
        host = request.url.host
        if "twelvedata" in host:
            td_calls["count"] += 1
            return httpx.Response(200, json={"status": "ok", "values": td_values})
        if "swissquote" in host:
            idx = min(sq_calls["count"], len(live_prices) - 1)
            sq_calls["count"] += 1
            mid = live_prices[idx]
            return httpx.Response(
                200,
                json=[
                    {
                        "topo": {"platform": "SwissquoteLtd"},
                        "ts": now_ts * 1000,
                        "spreadProfilePrices": [
                            {"spreadProfile": "standard", "bid": mid - 0.15, "ask": mid + 0.15}
                        ],
                    }
                ],
            )
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(data_handler)) as data_client:
        svc = MarketDataService(http_client=data_client, cache_ttl=1.0)
        # Call 4 times inside the SAME M15 bar: Twelve Data must be hit ONLY ONCE (0 extra credits on ticks 2-4!)
        snaps = []
        for _ in range(4):
            snap = await svc.get_realtime_quant_snapshot("XAUUSD", "M15", count=120, include_live_bar=True)
            snaps.append(snap)

        assert td_calls["count"] == 1
        assert sq_calls["count"] >= 4
        assert snaps[0]["candle_confirmation"]["evaluation_mode"] == "REALTIME_LIVE_5S"
        assert snaps[0]["twelvedata_credit_used"] is True
        assert snaps[1]["twelvedata_credit_used"] is False
        assert snaps[2]["twelvedata_credit_used"] is False
        assert snaps[3]["twelvedata_credit_used"] is False
        assert snaps[3]["live_price"] == 3753.00

    # Now verify 2-tick anti-flash-wick confirmation & zero-spam deduplication in LIVE_5S mode
    sent_alerts: list[dict] = []

    def tg_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        sent_alerts.append(body)
        return httpx.Response(200, json={"ok": True, "result": {"message_id": len(sent_alerts)}})

    class _FakeLive5sSvc:
        async def get_realtime_quant_snapshot(
            self, symbol: str, timeframe: str = "M15", count: int = 250, include_live_bar: bool = True
        ) -> dict:
            return {
                "symbol": symbol,
                "timeframe": timeframe,
                "closed_bar_close": 47000.0,
                "live_price": 47000.0,
                "twelvedata_credit_used": False,
                "composite_score": 52.0,
                "confidence_pct": 76.0,
                "regime_mode": "TRENDING",
                "trade_gate": {"status": "CLEAR"},
                "binary_decision": {
                    "decision": "EXECUTE_LONG_NOW",
                    "allow_trade": True,
                    "blockers": [],
                },
                "candle_confirmation": {
                    "evaluation_mode": "REALTIME_LIVE_5S",
                    "closed_bar_time": cur_m15_ts,
                },
                "heavy_math": {
                    "kalman_filter": {"trend_state": "BULLISH_DRIFT", "kalman_fair_value": 46980.0},
                    "garch_volatility": {"garch_regime": "NORMAL", "sigma_1bar_pct": 0.45},
                    "ornstein_uhlenbeck": {"half_life_bars": 20.0, "equilibrium_price": 47100.0},
                    "monte_carlo_first_passage": {
                        "prob_hit_tp1_pct": 63.0,
                        "prob_hit_tp2_pct": 38.0,
                        "prob_hit_tp_max_pct": 18.0,
                        "prob_full_sl_pct": 34.0,
                        "expected_value_r": 0.25,
                    },
                },
                "sniper_execution_plan": {
                    "recommended_entry_mode": "MARKET_NOW",
                    "anchor_source": "KALMAN_FAIR_VALUE",
                    "entry_price_active": 47000.0,
                    "entry_zone_low": 46950.0,
                    "entry_zone_high": 47020.0,
                    "preferred_limit_entry": 46985.0,
                    "structural_stop_loss": 46600.0,
                    "structural_sl_atr_mult": 1.6,
                    "tp1_math": 47350.0,
                    "tp1_math_source": "TEMBOK_1_SR_FRONT_RUN",
                    "break_even_stop_after_tp1": 47020.0,
                    "tp2_math": 47700.0,
                    "tp2_math_source": "TEMBOK_UTAMA_SWING_SR",
                    "tp_max_math": 48200.0,
                    "tp_max_math_source": "TEMBOK_AKHIR_OUTER_WALL",
                },
            }

    async with httpx.AsyncClient(transport=httpx.MockTransport(tg_handler)) as tg_client:
        scanner = AutoScannerService(
            service=_FakeLive5sSvc(),  # type: ignore[arg-type]
            http_client=tg_client,
            inter_symbol_delay_sec=0.0,
            per_symbol_timeout_sec=10.0,
        )
        # Tick 1: pending confirmation (0 alerts yet -> protects against 1-tick flash wicks)
        s1 = await scanner.scan_once(timeframe="M15", send_alerts=True, symbols=["BTCUSD"], realtime_tick=True)
        assert s1["live_ticks"] == 1
        assert s1["alerts_sent"] == 0
        assert len(sent_alerts) == 0

        # Tick 2 (5 seconds later, sustained): fires 1 Telegram alert with Live Radar 5d badge!
        s2 = await scanner.scan_once(timeframe="M15", send_alerts=True, symbols=["BTCUSD"], realtime_tick=True)
        assert s2["live_ticks"] == 2
        assert s2["alerts_sent"] == 1
        assert len(sent_alerts) == 1
        assert "⚡ Live Radar 5d" in sent_alerts[0]["text"]
        assert "Tembok Akhir (Outer Wall)" in sent_alerts[0]["text"]

        # Tick 3 (same bar + direction): deduplicated -> ZERO spam!
        s3 = await scanner.scan_once(timeframe="M15", send_alerts=True, symbols=["BTCUSD"], realtime_tick=True)
        assert s3["live_ticks"] == 3
        assert s3["alerts_sent"] == 1
        assert len(sent_alerts) == 1
        assert s3["locked_trades_count"] == 1


@pytest.mark.asyncio
async def test_snr_wall_headroom_and_active_trade_lock_lifecycle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify SnR-to-SnR headroom guard blocks crammed entries, Position Lock prevents spam across bars,
    and live 5s ticks emit TP1/TP2/TP Max/BE+/SL/Cancel notifications and unlock automatically."""
    from quant_engine import _build_binary_decision
    from scanner import AutoScannerService
    from telegram_bot import TelegramRemoteBot

    # 1. SnR Headroom guard blocks when squeezed against opposing wall (<0.85 ATR)
    squeezed = _build_binary_decision(
        bias="SHORT",
        trade_gate={"status": "CLEAR"},
        kalman={"kalman_velocity_atr": -0.06},
        garch={"garch_regime": "NORMAL", "vol_expansion_ratio": 1.0},
        ou={"ou_regime": "TRENDING_NON_STATIONARY", "ou_zscore": -0.3, "half_life_bars": None},
        monte_carlo={"prob_full_sl_pct": 30.0, "prob_hit_tp1_pct": 65.0, "expected_value_r": 0.35},
        recommended_entry_mode="MARKET_NOW",
        headroom_to_wall_atr=0.35,
    )
    assert squeezed["allow_trade"] is False
    assert squeezed["decision"] == "HARD_NO_TRADE"
    assert any("SnR-to-SnR" in b for b in squeezed["blockers"])

    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "dummy-lock-token")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "777555333")
    sent_alerts: list[dict] = []

    def tg_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        sent_alerts.append(body)
        return httpx.Response(200, json={"ok": True, "result": {"message_id": len(sent_alerts)}})

    class _FakeLockSvc:
        def __init__(self) -> None:
            self.bar_t = 1797000000
            self.quant_calls = 0

        async def get_quant_analysis(self, symbol: str, timeframe: str = "H1", count: int = 300) -> dict:
            self.quant_calls += 1
            return {
                "symbol": symbol,
                "timeframe": timeframe,
                "closed_bar_close": 3740.0,
                "live_price": 3740.0,
                "composite_score": -52.0,
                "confidence_pct": 76.0,
                "regime_mode": "TRENDING",
                "trade_gate": {"status": "CLEAR"},
                "binary_decision": {"decision": "EXECUTE_SHORT_LIMIT", "allow_trade": True, "blockers": []},
                "candle_confirmation": {"closed_bar_time": self.bar_t},
                "heavy_math": {
                    "kalman_filter": {"trend_state": "BEARISH_DRIFT", "kalman_fair_value": 3748.0},
                    "garch_volatility": {"garch_regime": "NORMAL", "sigma_1bar_pct": 0.25},
                    "ornstein_uhlenbeck": {"half_life_bars": 22.0, "equilibrium_price": 3715.0},
                    "monte_carlo_first_passage": {
                        "prob_hit_tp1_pct": 64.0,
                        "prob_hit_tp2_pct": 38.0,
                        "prob_hit_tp_max_pct": 19.0,
                        "prob_full_sl_pct": 34.0,
                    },
                },
                "sniper_execution_plan": {
                    "recommended_entry_mode": "LIMIT_PULLBACK",
                    "anchor_source": "TEMBOK_RESISTANCE_SNR",
                    "entry_zone_low": 3746.0,
                    "entry_zone_high": 3750.0,
                    "preferred_limit_entry": 3748.0,
                    "entry_price_active": 3748.0,
                    "structural_stop_loss": 3760.0,
                    "structural_sl_atr_mult": 1.8,
                    "tp1_math": 3732.0,
                    "tp1_math_source": "TEMBOK_1_SR_FRONT_RUN",
                    "break_even_stop_after_tp1": 3747.0,
                    "tp2_math": 3720.0,
                    "tp2_math_source": "TEMBOK_UTAMA_SWING_SR",
                    "tp_max_math": 3705.0,
                    "tp_max_math_source": "TEMBOK_AKHIR_OUTER_WALL",
                },
            }

    svc = _FakeLockSvc()
    async with httpx.AsyncClient(transport=httpx.MockTransport(tg_handler)) as tg_client:
        scanner = AutoScannerService(
            service=svc,  # type: ignore[arg-type]
            http_client=tg_client,
            inter_symbol_delay_sec=0.0,
            per_symbol_timeout_sec=10.0,
        )
        bot = TelegramRemoteBot(scanner=scanner, service=svc, http_client=tg_client)  # type: ignore[arg-type]

        # A. Emit SELL LIMIT signal on H1 -> locks BTCUSD (M15 BTCUSD/XAUUSD LIMIT is blocked in v7.3 by VETO_LIMIT_ADVERSE_SELECTION)
        st1 = await scanner.scan_once(timeframe="H1", send_alerts=True, symbols=["BTCUSD"])
        assert st1["alerts_sent"] == 1
        assert st1["locked_trades_count"] == 1
        assert st1["locked_trades"]["BTCUSD"]["status"] == "PENDING_LIMIT"
        calls_after_lock = svc.quant_calls

        # Even if closed_bar_time advances, scanner MUST NOT spam duplicate entry signal while locked!
        svc.bar_t += 900
        st2 = await scanner.scan_once(timeframe="H1", send_alerts=True, symbols=["BTCUSD"])
        assert st2["alerts_sent"] == 1
        assert len(sent_alerts) == 1
        assert svc.quant_calls == calls_after_lock  # skipped heavy entry scan while locked!
        assert st2["latest_results"]["BTCUSD"]["status"] == "LOCKED_PENDING_LIMIT"

        # B. Test LIMIT_FILLED -> PROFIT_SHIELD_ON (65% TP1 -> +42%) -> TP1_HIT (+90% High-Retention Lock!) -> PROFIT_LOCK_HIT unlock
        ev_fill = await scanner.evaluate_active_trade_tick("BTCUSD", 3748.0, send_alerts=True)
        assert ev_fill["event"] == "LIMIT_FILLED"
        assert "LIMIT TERJEMPUT" in sent_alerts[-1]["text"]

        # Move 70% toward TP1 (3748 -> 3736.8 = +11.2 / 16.0 = 70%) -> activates Profit Shield locking +42% (+4.70 pts -> 3743.30)!
        ev_shield = await scanner.evaluate_active_trade_tick("BTCUSD", 3736.8, send_alerts=True)
        assert ev_shield["event"] == "PROFIT_SHIELD_ON"
        assert ev_shield["trade"]["shield_active"] is True
        assert ev_shield["trade"]["current_sl"] <= 3743.5  # locks >= +42% of +11.2 gain (~3743.30), stronger than v5.4's 35%!
        assert "PROFIT SHIELD AKTIF" in sent_alerts[-1]["text"]

        # Hit TP1 (3731.5 <= 3732.0) -> v6.2 IMMEDIATELY locks 90% of peak/TP1 (>= +14.85 pts -> 3733.15)!
        ev_tp1 = await scanner.evaluate_active_trade_tick("BTCUSD", 3731.5, send_alerts=True)
        assert ev_tp1["event"] == "TP1_HIT"
        assert ev_tp1["locked"] is True
        assert ev_tp1["trade"]["current_sl"] <= 3733.7  # >= 90% of 16.0 TP1 locked (vs v5.4's 65% = 3737.6)!
        assert "TP1 SAFE KENA" in sent_alerts[-1]["text"]

        # Reversal hits 90% Profit Lock -> exits banking ~90%+ of full TP1 (+14.4+ pts)!
        ev_lock = await scanner.evaluate_active_trade_tick("BTCUSD", 3735.0, send_alerts=True)
        assert ev_lock["event"] == "PROFIT_LOCK_HIT"
        assert ev_lock["locked"] is False
        assert ev_lock["trade"]["points_result"] >= 14.4
        assert "PROFIT LOCK EXIT" in sent_alerts[-1]["text"]
        assert scanner.get_active_trades_summary()["active_count"] == 0

        # Anti-Revenge Same-Direction Cooldown blocks immediate re-entry SHORT right after close!
        svc.bar_t += 900
        st_cd = await scanner.scan_once(timeframe="H1", send_alerts=True, symbols=["BTCUSD"])
        assert st_cd["latest_results"]["BTCUSD"]["status"] == "COOLDOWN_SAME_DIRECTION"
        assert scanner.get_active_trades_summary()["active_count"] == 0

        # C. Clear cooldown -> test Live Heavy-Math Predictive REVERSAL_PROFIT_CLOSE (>= 25% TP1 profit!)
        scanner._same_dir_cooldown.clear()
        await scanner.scan_once(timeframe="H1", send_alerts=True, symbols=["BTCUSD"])
        await scanner.evaluate_active_trade_tick("BTCUSD", 3748.0, send_alerts=True, now_ts=1797001000.0)
        rev_close = await scanner.evaluate_active_trade_reversal(
            symbol="BTCUSD",
            quant_rep={
                "composite_score": 28.5,
                "heavy_math": {"kalman_filter": {"kalman_velocity_atr": 0.065, "trend_state": "BULLISH_ACCELERATING"}},
            },
            live_px=3740.0,  # +8 pts profit (50% of TP1=16, >= 25%)
            send_alerts=True,
            now_ts=1797001120.0,  # 120s after fill
        )
        assert rev_close["event"] == "REVERSAL_PROFIT_CLOSE"
        assert rev_close["locked"] is False
        assert rev_close["trade"]["points_result"] == 8.0
        assert "BALIK ARAH TERDETEKSI" in sent_alerts[-1]["text"]

        # D. Clear cooldown -> test EARLY_CUT_REVERSAL before full SL!
        scanner._same_dir_cooldown.clear()
        svc.bar_t += 900
        await scanner.scan_once(timeframe="H1", send_alerts=True, symbols=["BTCUSD"])
        await scanner.evaluate_active_trade_tick("BTCUSD", 3748.0, send_alerts=True, now_ts=1797002000.0)
        early_cut = await scanner.evaluate_active_trade_reversal(
            symbol="BTCUSD",
            quant_rep={
                "composite_score": 44.0,
                "heavy_math": {"kalman_filter": {"kalman_velocity_atr": 0.11, "trend_state": "BULLISH_ACCELERATING"}},
            },
            live_px=3754.0,  # -6 pts (-50% of SL=12)
            send_alerts=True,
            now_ts=1797005700.0,  # > 3600s (1 H1 bar) after fill
        )
        assert early_cut["event"] == "EARLY_CUT_REVERSAL"
        assert early_cut["locked"] is False
        assert "CUT LOSS LEBIH AWAL" in sent_alerts[-1]["text"]

        # E. Clear cooldown -> test TP2_HIT (+92% lock) -> TP_MAX_HIT unlock
        scanner._same_dir_cooldown.clear()
        svc.bar_t += 900
        await scanner.scan_once(timeframe="H1", send_alerts=True, symbols=["BTCUSD"])
        await scanner.evaluate_active_trade_tick("BTCUSD", 3748.0, send_alerts=True)  # fill
        ev_tp2 = await scanner.evaluate_active_trade_tick("BTCUSD", 3719.0, send_alerts=True)
        assert ev_tp2["event"] == "TP2_HIT"
        assert "TP2 CORE KENA" in sent_alerts[-1]["text"]
        ev_max = await scanner.evaluate_active_trade_tick("BTCUSD", 3704.0, send_alerts=True)
        assert ev_max["event"] == "TP_MAX_HIT"
        assert ev_max["locked"] is False
        assert "TP MAX KENA (TEMBOK AKHIR)" in sent_alerts[-1]["text"]

        # F. Clear cooldown -> test SL_HIT before TP1 -> unlock & 2-bar (120m on H1) cooldown
        scanner._same_dir_cooldown.clear()
        svc.bar_t += 900
        await scanner.scan_once(timeframe="H1", send_alerts=True, symbols=["BTCUSD"])
        await scanner.evaluate_active_trade_tick("BTCUSD", 3748.0, send_alerts=True)  # fill
        ev_sl = await scanner.evaluate_active_trade_tick("BTCUSD", 3761.0, send_alerts=True)
        assert ev_sl["event"] == "SL_HIT"
        assert ev_sl["locked"] is False
        assert "STOP LOSS KENA" in sent_alerts[-1]["text"]
        assert "BTCUSD" in scanner._same_dir_cooldown
        assert scanner._same_dir_cooldown["BTCUSD"][1] - ev_sl["trade"]["closed_at"] >= 7190.0  # 2 H1 bars = 7200s!

        # G. Clear cooldown -> test manual cancel button cb:cancel_trade:BTCUSD & cb:active_trades
        scanner._same_dir_cooldown.clear()
        svc.bar_t += 900
        await scanner.scan_once(timeframe="H1", send_alerts=True, symbols=["BTCUSD"])
        assert scanner.get_active_trades_summary()["active_count"] == 1
        r_act = await bot.process_update(
            {"callback_query": {"id": "cqa", "data": "cb:active_trades", "message": {"message_id": 1, "chat": {"id": "777555333"}}}}
        )
        assert r_act["handled"] is True
        r_can = await bot.process_update(
            {"callback_query": {"id": "cqc", "data": "cb:cancel_trade:BTCUSD", "message": {"message_id": 1, "chat": {"id": "777555333"}}}}
        )
        assert r_can["cancelled"] is True
        assert scanner.get_active_trades_summary()["active_count"] == 0
        assert "BTCUSD" not in scanner._same_dir_cooldown  # manual cancel does NOT lock cooldown!

        # H. Verify v5.0 Anti-Climax & Falling-Knife entry gates block bad setups
        climax = _build_binary_decision(
            bias="SHORT",
            trade_gate={"status": "WAIT_PULLBACK", "impulse_3_4_bar_atr": -3.01, "dist_ema21_atr": -1.7},
            kalman={"kalman_velocity_atr": -0.20, "price_vs_kalman_atr": -0.15},
            garch={"garch_regime": "NORMAL", "vol_expansion_ratio": 1.0},
            ou={"ou_regime": "MODERATE_MEAN_REVERSION", "ou_zscore": 0.2},
            monte_carlo={"prob_full_sl_pct": 20.0, "prob_hit_tp1_pct": 80.0, "expected_value_r": 0.3},
            confidence_pct=95.0,
        )
        assert climax["allow_trade"] is False
        assert any("climax" in b.lower() for b in climax["blockers"])

        knife = _build_binary_decision(
            bias="LONG",
            trade_gate={"status": "CLEAR", "impulse_3_4_bar_atr": 0.5, "dist_ema21_atr": 0.2},
            kalman={"kalman_velocity_atr": 0.06, "price_vs_kalman_atr": -0.55},
            garch={"garch_regime": "NORMAL", "vol_expansion_ratio": 1.0},
            ou={"ou_regime": "TRENDING_NON_STATIONARY", "ou_zscore": -0.1},
            monte_carlo={"prob_full_sl_pct": 25.0, "prob_hit_tp1_pct": 75.0, "expected_value_r": 0.4},
            confidence_pct=70.0,
        )
        assert knife["allow_trade"] is False
        assert any("knife" in b.lower() for b in knife["blockers"])

        # I. Verify Volume / Order-Flow Absorption Anti-SL blocker & Anti-Trainwreck Live-Candle blocker
        vol_trap = _build_binary_decision(
            bias="LONG",
            trade_gate={"status": "CLEAR", "impulse_3_4_bar_atr": 0.6, "dist_ema21_atr": 0.3},
            kalman={"kalman_velocity_atr": 0.06, "price_vs_kalman_atr": 0.10},
            garch={"garch_regime": "NORMAL", "vol_expansion_ratio": 1.0},
            ou={"ou_regime": "TRENDING_NON_STATIONARY", "ou_zscore": 0.1},
            monte_carlo={"prob_full_sl_pct": 25.0, "prob_hit_tp1_pct": 75.0, "expected_value_r": 0.4},
            confidence_pct=70.0,
            volume_profile={"available": True, "has_real_volume": True, "delta_5bar": -0.52, "rvol_ratio": 1.45},
        )
        assert vol_trap["allow_trade"] is False
        assert any("volume/order-flow" in b.lower() for b in vol_trap["blockers"])

        trainwreck = _build_binary_decision(
            bias="SHORT",
            trade_gate={"status": "CLEAR", "impulse_3_4_bar_atr": -0.8, "dist_ema21_atr": -0.5},
            kalman={"kalman_velocity_atr": -0.09, "price_vs_kalman_atr": -0.10},
            garch={"garch_regime": "NORMAL", "vol_expansion_ratio": 1.0},
            ou={"ou_regime": "TRENDING_NON_STATIONARY", "ou_zscore": -0.1},
            monte_carlo={"prob_full_sl_pct": 30.0, "prob_hit_tp1_pct": 70.0, "expected_value_r": 0.35},
            confidence_pct=82.0,
            last_bar_body_atr=0.85,  # Roaring green reversal bar (+0.85x ATR)!
            last_bar_clv=0.82,
        )
        assert trainwreck["allow_trade"] is False
        assert any("anti-trainwreck" in b.lower() for b in trainwreck["blockers"])

        await scanner.stop()


def test_xauusd_v54_price_action_micro_guard_and_direct_now_preserves_btcusd() -> None:
    """Verify v5.4 Gold/FX 3-Law Price-Action Micro Guard + Direct-NOW discipline while keeping BTCUSD unchanged."""
    from quant_engine import _build_binary_decision

    base_short = dict(
        bias="SHORT",
        trade_gate={"status": "CLEAR", "impulse_3_4_bar_atr": -0.7, "dist_ema21_atr": -0.4},
        kalman={"kalman_velocity_atr": -0.08, "price_vs_kalman_atr": -0.10},
        garch={"garch_regime": "NORMAL", "vol_expansion_ratio": 0.9},
        ou={"ou_regime": "TRENDING_NON_STATIONARY", "ou_zscore": 0.2},
        monte_carlo={"prob_full_sl_pct": 28.0, "prob_hit_tp1_pct": 72.0, "expected_value_r": 0.35},
        confidence_pct=75.0,
        recommended_entry_mode="MARKET_NOW",
        volume_profile={"available": True, "has_real_volume": False, "delta_5bar": -0.2, "rvol_ratio": 1.1},
        market_unit=10.0,
    )

    # 1. Law 1: 3 consecutive green candles block XAUUSD SHORT
    three_green = [
        {"open": 3700.0, "high": 3702.0, "low": 3699.5, "close": 3701.0},
        {"open": 3701.0, "high": 3703.0, "low": 3700.5, "close": 3702.5},
        {"open": 3702.5, "high": 3705.0, "low": 3702.0, "close": 3704.0},
    ]
    res_3g = _build_binary_decision(**base_short, symbol="XAUUSD", recent_candles=three_green)
    assert res_3g["allow_trade"] is False
    assert any("3 consecutive green" in b.lower() for b in res_3g["blockers"])

    # 2. Law 2: Bullish demand-sweep hammer blocks XAUUSD SHORT
    hammer_bars = [
        {"open": 3710.0, "high": 3712.0, "low": 3705.0, "close": 3706.0},
        {"open": 3706.0, "high": 3707.0, "low": 3703.0, "close": 3704.0},
        {"open": 3704.0, "high": 3705.5, "low": 3696.0, "close": 3705.0},  # 84% lower wick!
    ]
    res_ham = _build_binary_decision(**base_short, symbol="XAUUSD", recent_candles=hammer_bars)
    assert res_ham["allow_trade"] is False
    assert any("hammer" in b.lower() for b in res_ham["blockers"])

    # 3. Law 3: Unreclaimed massive bearish dump blocks XAUUSD LONG
    base_long = dict(
        base_short,
        bias="LONG",
        kalman={"kalman_velocity_atr": 0.08, "price_vs_kalman_atr": 0.10},
        volume_profile={"available": True, "has_real_volume": False, "delta_5bar": 0.2, "rvol_ratio": 1.1},
    )
    dump_bars = [
        {"open": 3770.0, "high": 3788.0, "low": 3769.0, "close": 3786.0},
        {"open": 3786.0, "high": 3787.0, "low": 3767.0, "close": 3769.0},  # -1.70u dump!
        {"open": 3769.0, "high": 3774.0, "low": 3768.0, "close": 3772.5},  # tiny bounce, unreclaimed
    ]
    res_dump = _build_binary_decision(**base_long, symbol="XAUUSD", recent_candles=dump_bars)
    assert res_dump["allow_trade"] is False
    assert any("unreclaimed bearish dump" in b.lower() for b in res_dump["blockers"])

    # 4. Direct-NOW Guard: XAUUSD LIMIT_PULLBACK is blocked while clean XAUUSD MARKET_NOW passes
    clean_bear = [
        {"open": 3720.0, "high": 3721.0, "low": 3711.0, "close": 3712.0},
        {"open": 3712.0, "high": 3714.0, "low": 3710.0, "close": 3711.5},
        {"open": 3711.5, "high": 3715.0, "low": 3710.5, "close": 3711.8},  # upper rejection wick (with SHORT!)
    ]
    res_xau_now = _build_binary_decision(**base_short, symbol="XAUUSD", recent_candles=clean_bear)
    assert res_xau_now["allow_trade"] is True
    assert res_xau_now["decision"] == "EXECUTE_SHORT_NOW"

    res_xau_lim = _build_binary_decision(
        **{**base_short, "recommended_entry_mode": "LIMIT_PULLBACK"},
        symbol="XAUUSD",
        recent_candles=clean_bear,
    )
    assert res_xau_lim["allow_trade"] is False
    assert any("direct-now" in b.lower() for b in res_xau_lim["blockers"])

    # 5. BTCUSD invariance: real Binance volume pair keeps both LIMIT and NOW 100% intact
    res_btc_lim = _build_binary_decision(
        **{
            **base_short,
            "recommended_entry_mode": "LIMIT_PULLBACK",
            "volume_profile": {"available": True, "has_real_volume": True, "delta_5bar": -0.25, "rvol_ratio": 1.1},
        },
        symbol="BTCUSD",
        recent_candles=three_green,
    )
    assert res_btc_lim["allow_trade"] is True
    assert res_btc_lim["decision"] == "EXECUTE_SHORT_LIMIT"


def test_v62_high_wr_pareto_strict_gate_and_outlier_sl_cap() -> None:
    """Verify v6.2 High-WR Pareto Gate: Sniper Wick is confirming telemetry ONLY (never bypasses Heavy-Math/MC),
    BTCUSD outlier SL is capped <= 2.00u, and XAUUSD keeps Anti-Sweep <= 2.05u."""
    from quant_engine import (
        _build_binary_decision,
        _build_sniper_execution_plan,
        _detect_sniper_wick_snr_setup,
        compute_quant_analysis,
    )

    # 1. Build 30 bars ending with a textbook Bullish Pinbar sweeping Support wall 3700.0
    candles: list[dict] = []
    base_ts = 1797000000
    for i in range(28):
        p = 3705.0 + (i % 4) * 1.5
        candles.append({
            "time": base_ts + i * 900,
            "open": p,
            "high": p + 4.0,
            "low": p - 3.0,
            "close": p + 0.5,
            "volume": 0.0,
        })
    candles.append({
        "time": base_ts + 28 * 900,
        "open": 3706.0,
        "high": 3707.0,
        "low": 3701.0,
        "close": 3702.0,
        "volume": 0.0,
    })
    candles.append({
        "time": base_ts + 29 * 900,
        "open": 3703.5,
        "high": 3706.0,
        "low": 3697.5,
        "close": 3705.5,
        "volume": 0.0,
    })

    ms = {
        "support_walls": [3700.0],
        "resistance_walls": [3715.0, 3722.0],
        "nearest_support": 3700.0,
        "nearest_resistance": 3715.0,
        "recent_swing_lows": [{"price": 3700.0}],
        "recent_swing_highs": [{"price": 3720.0}],
    }
    wick = _detect_sniper_wick_snr_setup(
        candles=candles,
        market_structure=ms,
        volume_profile={"available": True, "has_real_volume": False, "delta_5bar": 0.15, "rvol_ratio": 1.1},
        kalman_info={"kalman_velocity_atr": 0.01},
        garch_info={"garch_regime": "NORMAL"},
        trade_gate={"impulse_3_4_bar_atr": 0.6},
        market_unit=7.5,
        price_dec=2,
    )
    assert wick["triggered"] is True
    assert wick["bias"] == "LONG"
    assert wick["trigger_type"] == "SNIPER_WICK_PINBAR"

    # 2. Verify NO_TRADE_LOW_CONVICTION is NEVER bypassed by a wick alone, and BTCUSD outlier SL is capped <= 2.00u
    plan_no_trade = _build_sniper_execution_plan(
        timeframe="M15",
        bias="LONG",
        last_close=3705.5,
        highs=[c["high"] for c in candles],
        lows=[c["low"] for c in candles],
        ema21=3704.0,
        atr_safe=7.5,
        market_structure=ms,
        price_dec=2,
        trade_gate_status="NO_TRADE_LOW_CONVICTION",
        symbol="XAUUSD",
        regime_mode="BALANCED",
        sniper_wick_setup=wick,
    )
    assert plan_no_trade["recommended_entry_mode"] == "NO_ORDER"
    assert plan_no_trade["structural_sl_atr_mult"] <= 2.05

    plan_btc = _build_sniper_execution_plan(
        timeframe="M15",
        bias="LONG",
        last_close=3705.5,
        highs=[c["high"] for c in candles],
        lows=[c["low"] for c in candles],
        ema21=3704.0,
        atr_safe=7.5,
        market_structure={"support_walls": [3650.0], "resistance_walls": [3735.0]},
        price_dec=2,
        trade_gate_status="CLEAR",
        symbol="BTCUSD",
        regime_mode="TRENDING",
        sniper_wick_setup=wick,
    )
    assert plan_btc["structural_sl_atr_mult"] <= 2.00

    # 3. Verify Binary Decision BLOCKS weak conviction / weak Monte Carlo even when Sniper Wick fired (prevents WR downgrade!)
    dec_blocked = _build_binary_decision(
        bias="LONG",
        trade_gate={"status": "NO_TRADE_LOW_CONVICTION", "impulse_3_4_bar_atr": 0.6, "dist_ema21_atr": 0.3},
        kalman={"kalman_velocity_atr": 0.005, "price_vs_kalman_atr": 0.05},
        garch={"garch_regime": "NORMAL", "vol_expansion_ratio": 0.95},
        ou={"ou_regime": "MODERATE_MEAN_REVERSION", "ou_zscore": -0.2},
        monte_carlo={"prob_full_sl_pct": 48.0, "prob_hit_tp1_pct": 52.0, "expected_value_r": 0.22},
        recommended_entry_mode="MARKET_NOW",
        headroom_to_wall_atr=1.25,
        confidence_pct=22.0,
        symbol="XAUUSD",
        sniper_wick_setup=wick,
    )
    assert dec_blocked["allow_trade"] is False
    assert dec_blocked["decision"] == "HARD_NO_TRADE"

    # 4. Verify Binary Decision approves with SNIPER_WICK_CONFIRMED_NOW when ALL strict Heavy-Math gates pass!
    dec_ok = _build_binary_decision(
        bias="LONG",
        trade_gate={"status": "CLEAR", "impulse_3_4_bar_atr": 0.6, "dist_ema21_atr": 0.3},
        kalman={"kalman_velocity_atr": 0.05, "price_vs_kalman_atr": 0.15, "trend_state": "BULLISH_ACCELERATING"},
        garch={"garch_regime": "NORMAL", "vol_expansion_ratio": 0.95},
        ou={"ou_regime": "MODERATE_MEAN_REVERSION", "ou_zscore": -0.2},
        monte_carlo={"prob_full_sl_pct": 34.0, "prob_hit_tp1_pct": 66.0, "expected_value_r": 0.45},
        recommended_entry_mode="MARKET_NOW",
        headroom_to_wall_atr=1.25,
        confidence_pct=78.0,
        symbol="XAUUSD",
        sniper_wick_setup=wick,
    )
    assert dec_ok["allow_trade"] is True
    assert dec_ok["decision"] == "EXECUTE_LONG_NOW"
    assert dec_ok["execution_style"] == "SNIPER_WICK_CONFIRMED_NOW"

    # 5. End-to-end compute_quant_analysis check: Anti-Sweep SL <= 2.05u & realistic TP Max <= 5.0u
    rep = compute_quant_analysis("XAUUSD", "M15", candles)
    sp = rep["sniper_execution_plan"]
    unit = float(sp["adaptive_market_unit"])
    ent = float(sp["entry_price_active"])
    sl_d = abs(ent - float(sp["structural_stop_loss"]))
    tpm_d = abs(float(sp["tp_max_math"]) - ent)
    assert sl_d <= 2.05 * unit + 0.05
    assert tpm_d <= 5.00 * unit + 0.15


def test_v63_true_wall_anti_float_and_climax_wick_guard() -> None:
    """Verify v6.3 blocks mid-air FX/XAUUSD entries, climax rejection-wick traps, and early forming-bar bounces while preserving BTCUSD."""
    from quant_engine import _build_binary_decision
    from scanner import format_telegram_signal_message

    base_args = dict(
        bias="SHORT",
        trade_gate={"status": "CLEAR", "impulse_3_4_bar_atr": -0.8, "dist_ema21_atr": -0.5},
        kalman={"kalman_velocity_atr": -0.05, "price_vs_kalman_atr": -0.15, "trend_state": "BEARISH_ACCELERATING"},
        garch={"garch_regime": "NORMAL", "vol_expansion_ratio": 1.0},
        ou={"ou_regime": "MODERATE_MEAN_REVERSION", "ou_zscore": 0.2},
        monte_carlo={"prob_full_sl_pct": 32.0, "prob_hit_tp1_pct": 68.0, "expected_value_r": 0.4},
        recommended_entry_mode="MARKET_NOW",
        headroom_to_wall_atr=1.5,
        confidence_pct=92.0,
        market_unit=0.00041,
        enforce_wall_proximity=True,
    )

    # 1. EURUSD mid-air (1.06u away from real wall 1.07347) -> BLOCKED!
    mid_air = _build_binary_decision(
        **base_args,
        symbol="EURUSD",
        real_wall_price=1.07347,
        dist_to_real_wall_atr=1.06,
        wall_touched_recent=False,
    )
    assert mid_air["allow_trade"] is False
    assert any("Mid-Air Anti-Float" in b for b in mid_air["blockers"])

    # 2. EURUSD hugging real KDE wall (0.22u) -> ALLOWED!
    at_wall = _build_binary_decision(
        **base_args,
        symbol="EURUSD",
        real_wall_price=1.07347,
        dist_to_real_wall_atr=0.22,
        wall_touched_recent=True,
    )
    assert at_wall["allow_trade"] is True
    assert at_wall["decision"] == "EXECUTE_SHORT_NOW"

    # 3. Law 4 Climax lower rejection wick (exact EURUSD 1797314400 pattern: 5.5 pip bottom wick = 1.33u) -> BLOCKED!
    climax_bars = [
        {"open": 1.07346, "high": 1.07386, "low": 1.07342, "close": 1.07382},
        {"open": 1.07377, "high": 1.07395, "low": 1.07235, "close": 1.07290},
        {"open": 1.07295, "high": 1.07320, "low": 1.07278, "close": 1.07303},
    ]
    wick_trap = _build_binary_decision(
        **base_args,
        symbol="EURUSD",
        real_wall_price=1.07347,
        dist_to_real_wall_atr=0.20,
        wall_touched_recent=True,
        recent_candles=climax_bars,
    )
    assert wick_trap["allow_trade"] is False
    assert any("climax lower rejection wick" in b.lower() for b in wick_trap["blockers"])

    # 4. Early forming-bar counter-bounce (10% into M15 bar bouncing green +0.12u on SHORT) -> BLOCKED!
    early_bounce = _build_binary_decision(
        **base_args,
        symbol="GBPUSD",
        real_wall_price=1.28346,
        dist_to_real_wall_atr=0.20,
        wall_touched_recent=True,
        last_bar_body_atr=0.12,
        last_bar_clv=0.40,
        bar_progress_pct=10.0,
    )
    assert early_bounce["allow_trade"] is False
    assert any("Anti-Trainwreck SHORT" in b for b in early_bounce["blockers"])

    # 5. BTCUSD remains untouched by FX mid-air/climax-wick blocks!
    btc_ok = _build_binary_decision(
        **base_args,
        symbol="BTCUSD",
        real_wall_price=None,
        dist_to_real_wall_atr=None,
        recent_candles=climax_bars,
    )
    assert btc_ok["allow_trade"] is True

    # 6. Telegram card displays explicit Tembok SnR Entry price & touch badge
    msg = format_telegram_signal_message(
        symbol="EURUSD",
        timeframe="M15",
        decision="EXECUTE_SHORT_NOW",
        quant_h1={
            "regime_mode": "TRENDING",
            "confidence_pct": 92.0,
            "sniper_execution_plan": {
                "entry_price_active": 1.07340,
                "entry_zone_low": 1.07340,
                "entry_zone_high": 1.07355,
                "anchor_source": "TEMBOK_KDE_RESISTANCE",
                "real_wall_price": 1.07347,
                "real_wall_source": "TEMBOK_KDE_RESISTANCE",
                "dist_to_real_wall_atr": 0.17,
                "wall_touched_recent": True,
                "structural_stop_loss": 1.07410,
                "structural_sl_atr_mult": 1.70,
                "break_even_stop_after_tp1": 1.07335,
                "tp1_math": 1.07280,
                "tp2_math": 1.07230,
                "tp_max_math": 1.07160,
            },
            "heavy_math": {
                "monte_carlo_first_passage": {"prob_hit_tp1_pct": 68.0, "prob_full_sl_pct": 32.0},
                "kde_snr_zones": {
                    "available": True,
                    "nearest_resistance_zone": {
                        "price": 1.07351,
                        "zone_low": 1.07342,
                        "zone_high": 1.07360,
                        "touches": 15,
                        "strength_score": 92.0,
                        "grade": "FORTRESS_WALL",
                    },
                },
            },
            "candle_confirmation": {"evaluation_mode": "REALTIME_LIVE_5S"},
        },
        sizing=None,
        htf_summary={},
    )
    assert "Tembok SnR Entry" in msg
    assert "Zona Sniper Wick" in msg
    assert "1.07342" in msg and "1.0736" in msg
    assert "1.07347" in msg
    assert "Sentuh Tembok" in msg


def test_v65_stage3_safety_verifier_blocks_silly_sls_and_3s_poll(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify v6.5 Stage-3 Pre-Send Safety Verifier blocks inverted TP1, live-drift chasing/bleeding,
    bloated SL > 2.25x TP1, and live-tick reversal snaps, while passing clean XAUUSD/FX setups and 3s poll."""
    from scanner import get_scanner_poll_seconds, verify_signal_safety

    monkeypatch.delenv("SCANNER_POLL_SECONDS", raising=False)
    assert get_scanner_poll_seconds() == 3.0

    # 1. Exact live BTCUSD bug tonight: live_price (44998) already below SHORT tp1 (45100.88) -> VETO_INVERTED_LEVELS!
    ok, code, _ = verify_signal_safety(
        "EXECUTE_SHORT_NOW",
        {
            "live_price": 44998.03,
            "closed_bar_close": 45200.0,
            "sniper_execution_plan": {
                "structural_stop_loss": 45619.72,
                "tp1_math": 45100.88,
                "adaptive_market_unit": 200.0,
            },
        },
    )
    assert ok is False
    assert code == "VETO_INVERTED_LEVELS"

    # 2. Chasing late (>= 45% already ran toward TP1 since M15 bar close) -> VETO_LIVE_PRICE_CHASED!
    ok2, code2, _ = verify_signal_safety(
        "EXECUTE_LONG_NOW",
        {
            "live_price": 3706.5,
            "closed_bar_close": 3702.0,
            "sniper_execution_plan": {
                "structural_stop_loss": 3692.0,
                "tp1_math": 3710.0,  # ref_tp1 = 8.0, fav_drift = +4.5 = 56% >= 45%
                "adaptive_market_unit": 6.0,
            },
        },
    )
    assert ok2 is False
    assert code2 == "VETO_LIVE_PRICE_CHASED"

    # 3. Bleeding before entry (>= 35% already drifted toward SL) -> VETO_LIVE_PRICE_BLEEDING!
    ok3, code3, _ = verify_signal_safety(
        "EXECUTE_SHORT_NOW",
        {
            "live_price": 45160.0,
            "closed_bar_close": 45000.0,
            "sniper_execution_plan": {
                "structural_stop_loss": 45400.0,  # ref_sl = 400, adv_drift = 160 = 40% >= 35%
                "tp1_math": 44750.0,
                "adaptive_market_unit": 200.0,
            },
        },
    )
    assert ok3 is False
    assert code3 == "VETO_LIVE_PRICE_BLEEDING"

    # 4. Bloated SL (> 2.25x TP1 from live entry) -> VETO_SL_TOO_WIDE_VS_TP1!
    ok4, code4, _ = verify_signal_safety(
        "EXECUTE_SHORT_NOW",
        {
            "live_price": 45000.0,
            "closed_bar_close": 45000.0,
            "sniper_execution_plan": {
                "structural_stop_loss": 45420.0,  # SL = 420
                "tp1_math": 44850.0,              # TP1 = 150 -> ratio = 2.80 > 2.25!
                "adaptive_market_unit": 200.0,
            },
        },
    )
    assert ok4 is False
    assert code4 == "VETO_SL_TOO_WIDE_VS_TP1"

    # 5. Live 2-tick adverse snap (>= 0.20x ATR against trade) -> VETO_LIVE_TICK_REVERSAL!
    ok5, code5, _ = verify_signal_safety(
        "EXECUTE_LONG_NOW",
        {
            "live_price": 3700.5,
            "closed_bar_close": 3702.0,
            "sniper_execution_plan": {
                "structural_stop_loss": 3692.0,
                "tp1_math": 3710.0,
                "adaptive_market_unit": 6.0,  # 0.20 * 6.0 = 1.2; drop 3702.0 -> 3700.5 = 1.5 >= 1.2!
            },
        },
        first_tick_px=3702.0,
    )
    assert ok5 is False
    assert code5 == "VETO_LIVE_TICK_REVERSAL"

    # 6. Clean XAUUSD winning setup passes Stage-3 Verifier cleanly!
    ok6, code6, _ = verify_signal_safety(
        "EXECUTE_LONG_NOW",
        {
            "live_price": 3702.30,
            "closed_bar_close": 3702.00,
            "sniper_execution_plan": {
                "structural_stop_loss": 3690.54,  # SL = 11.76
                "tp1_math": 3710.07,              # TP1 = 7.77 -> ratio = 1.51 <= 2.25
                "adaptive_market_unit": 6.0,
            },
        },
        first_tick_px=3702.10,
    )
    assert ok6 is True
    assert code6 is None

    # 7. v7.2 Hard SL Cap slashes bloated 402 pt BTCUSD SL strictly down to <= 150 pt (zero 200+ pt SLs ever!)
    from scanner import optimize_fair_sl_for_signal

    btc_rep = {
        "live_price": 45000.0,
        "sniper_execution_plan": {
            "structural_stop_loss": 45402.0,  # 402 pt bloated SL!
            "tp1_math": 44840.0,              # 160 pt TP1
            "adaptive_market_unit": 180.0,
            "structural_sl_source": "TEMBOK_SNR_VOLUME_GARCH_SYNC",
        },
    }
    optimize_fair_sl_for_signal("BTCUSD", "EXECUTE_SHORT_NOW", btc_rep)
    assert btc_rep["sniper_execution_plan"]["structural_stop_loss"] == 45150.0
    assert btc_rep["sniper_execution_plan"]["structural_sl_distance"] == 150.0
    assert btc_rep["sniper_execution_plan"]["structural_sl_source"].endswith("_FAIR_OPT")

    for sym, entry, bloated_sl, tp1, unit, expected_sl, expected_dist in (
        ("XAUUSD", 3680.0, 3693.5, 3670.0, 8.0, 3688.0, 8.0),
        ("EURUSD", 1.15000, 1.15140, 1.14880, 0.0007, 1.15080, 0.0008),
        ("GBPUSD", 1.32000, 1.32150, 1.31880, 0.0008, 1.32080, 0.0008),
        ("USDJPY", 150.000, 150.180, 149.880, 0.075, 150.080, 0.08),
    ):
        rep = {
            "live_price": entry,
            "sniper_execution_plan": {
                "structural_stop_loss": bloated_sl,
                "tp1_math": tp1,
                "adaptive_market_unit": unit,
                "structural_sl_source": "TEMBOK_SNR_VOLUME_GARCH_SYNC",
            },
        }
        optimize_fair_sl_for_signal(sym, "EXECUTE_SHORT_NOW", rep)
        assert rep["sniper_execution_plan"]["structural_stop_loss"] == expected_sl
        assert rep["sniper_execution_plan"]["structural_sl_distance"] == pytest.approx(expected_dist, abs=1e-6)


@pytest.mark.asyncio
async def test_v67_live_3s_sync_bid_ask_rollover_spread_sl_floor_and_climax_guard() -> None:
    """Verify v6.7 fixes:
    1. Live Bid/Ask execution price sync across Verifier, Optimizer, Telegram card, and Trade Lock.
    2. Rollover Sync Guard (blocks unsynced 0-34s FX bar) & Early Live-Bar Noise Guard (<8%).
    3. Spread Guard (>=35% TP1) & Dead-Session Micro-TP1 Guard (blocks 2.15-pip EURUSD noise).
    4. FX Minimum SL Floor (prevents 3.35-pip EURUSD SL choke while preserving BTC fair cap).
    5. Extreme Climax LIMIT V-Reversal Guard (blocks BTC LIMIT at |score| >= 92).
    6. True 3-second live-bar mode (`include_live_bar=True`) in AutoScannerService.
    """
    from scanner import (
        AutoScannerService,
        _resolve_execution_entry_price,
        format_telegram_signal_message,
        optimize_fair_sl_for_signal,
        verify_signal_safety,
    )

    # 1. Rollover sync pending (0-34s Twelve Data gap) -> VETO_ROLLOVER_SYNC_PENDING
    ok_roll, code_roll, _ = verify_signal_safety(
        "EXECUTE_SHORT_NOW",
        {
            "symbol": "EURUSD",
            "bar_rollover_pending": True,
            "live_price": 1.0700,
            "live_bid": 1.0699,
            "live_ask": 1.0701,
            "sniper_execution_plan": {
                "structural_stop_loss": 1.0710,
                "tp1_math": 1.0692,
                "adaptive_market_unit": 0.0008,
            },
        },
    )
    assert ok_roll is False and code_roll == "VETO_ROLLOVER_SYNC_PENDING"

    # 2. Early live-bar noise (<8% progress in REALTIME_LIVE_5S) -> VETO_EARLY_LIVE_BAR_NOISE
    ok_early, code_early, _ = verify_signal_safety(
        "EXECUTE_LONG_NOW",
        {
            "symbol": "XAUUSD",
            "candle_confirmation": {
                "evaluation_mode": "REALTIME_LIVE_5S",
                "forming_bar_progress_pct": 3.5,
            },
            "live_price": 3650.0,
            "sniper_execution_plan": {
                "structural_stop_loss": 3640.0,
                "tp1_math": 3658.0,
                "adaptive_market_unit": 6.0,
            },
        },
    )
    assert ok_early is False and code_early == "VETO_EARLY_LIVE_BAR_NOISE"

    # 3. Dead-session micro-TP1 (2.15 pip EURUSD) -> VETO_DEAD_SESSION_MICRO_TP1
    ok_micro, code_micro, _ = verify_signal_safety(
        "EXECUTE_SHORT_NOW",
        {
            "symbol": "EURUSD",
            "live_price": 1.07385,
            "live_bid": 1.07384,
            "live_ask": 1.07386,
            "closed_bar_close": 1.07385,
            "sniper_execution_plan": {
                "structural_stop_loss": 1.07420,
                "tp1_math": 1.07363,  # 2.1 pips < 4.0 pip min floor!
                "adaptive_market_unit": 0.00025,
            },
        },
    )
    assert ok_micro is False and code_micro == "VETO_DEAD_SESSION_MICRO_TP1"

    # 4. Wide spread (>= 35% of TP1) -> VETO_SPREAD_TOO_WIDE
    ok_spr, code_spr, _ = verify_signal_safety(
        "EXECUTE_SHORT_NOW",
        {
            "symbol": "GBPUSD",
            "live_price": 1.2750,
            "live_bid": 1.2740,
            "live_ask": 1.2760,  # 20-pip spread vs 50-pip TP1 = 40% >= 35%
            "closed_bar_close": 1.2750,
            "sniper_execution_plan": {
                "structural_stop_loss": 1.2795,
                "tp1_math": 1.2690,
                "adaptive_market_unit": 0.0020,
            },
        },
    )
    assert ok_spr is False and code_spr == "VETO_SPREAD_TOO_WIDE"

    # 5. Extreme climax LIMIT V-reversal trap (|score| >= 92 on BTCUSD LIMIT) -> VETO_CLIMAX_LIMIT_REVERSAL_TRAP
    ok_clim, code_clim, _ = verify_signal_safety(
        "EXECUTE_SHORT_LIMIT",
        {
            "symbol": "BTCUSD",
            "composite_score": -95.7,
            "live_price": 43632.0,
            "sniper_execution_plan": {
                "preferred_limit_entry": 43692.0,
                "structural_stop_loss": 44020.0,
                "tp1_math": 43442.0,
                "adaptive_market_unit": 220.0,
            },
        },
    )
    assert ok_clim is False and code_clim == "VETO_CLIMAX_LIMIT_REVERSAL_TRAP"

    # 6. Exact Bid/Ask live execution sync across Optimizer, Telegram card, and Trade Lock + FX min SL floor (7.5 pip)
    eur_rep = {
        "symbol": "EURUSD",
        "live_price": 1.07000,
        "live_bid": 1.06992,
        "live_ask": 1.07008,
        "closed_bar_close": 1.07025,
        "regime_mode": "TRENDING",
        "confidence_pct": 80.0,
        "candle_confirmation": {
            "evaluation_mode": "REALTIME_LIVE_5S",
            "closed_bar_time": 1797400000,
            "forming_bar_progress_pct": 45.0,
        },
        "sniper_execution_plan": {
            "entry_price_active": 1.07025,  # stale closed-bar value before sync
            "structural_stop_loss": 1.07120,  # 12.8 pip raw SL
            "tp1_math": 1.06945,              # 4.7 pip TP1 -> 1.50*4.7 = 7.05 pip, but min floor is 7.5 pip!
            "tp2_math": 1.06900,
            "tp_max_math": 1.06840,
            "adaptive_market_unit": 0.00050,
            "structural_sl_source": "SNR_SL",
        },
    }
    assert _resolve_execution_entry_price("EURUSD", "EXECUTE_SHORT_NOW", eur_rep) == 1.06992
    assert _resolve_execution_entry_price("EURUSD", "EXECUTE_LONG_NOW", eur_rep) == 1.07008

    optimize_fair_sl_for_signal("EURUSD", "EXECUTE_SHORT_NOW", eur_rep)
    # Entry synced to live Bid (1.06992), SL respects >= 7.5 pip floor (1.06992 + 0.00075 = 1.07067)
    assert eur_rep["sniper_execution_plan"]["entry_price_active"] == 1.06992
    assert eur_rep["sniper_execution_plan"]["structural_stop_loss"] == 1.07067

    tg_msg = format_telegram_signal_message("EURUSD", "M15", "EXECUTE_SHORT_NOW", eur_rep)
    assert "Entry Sekarang (Bid Live): <code>1.06992</code>" in tg_msg
    assert "Bid/Ask: <code>1.06992</code> / <code>1.07008</code>" in tg_msg

    sc = AutoScannerService(persist_state=False)
    locked = sc._lock_trade_from_signal("EURUSD", "M15", "EXECUTE_SHORT_NOW", eur_rep)
    assert locked["entry_price"] == 1.06992

    # 7. Verify AutoScannerService calls get_realtime_quant_snapshot with include_live_bar=True for trigger TF
    captured_calls: list[tuple[str, str, bool]] = []

    class _CaptureSvc:
        async def get_realtime_quant_snapshot(
            self, symbol: str, timeframe: str = "M15", count: int = 250, include_live_bar: bool = True
        ) -> dict:
            captured_calls.append((symbol, timeframe, include_live_bar))
            return {
                "symbol": symbol,
                "timeframe": timeframe,
                "live_price": 44000.0,
                "closed_bar_close": 44000.0,
                "twelvedata_credit_used": False,
                "binary_decision": {"decision": "HARD_NO_TRADE", "allow_trade": False, "blockers": []},
                "candle_confirmation": {"closed_bar_time": 1797400000},
                "trade_gate": {"status": "CLEAR"},
                "heavy_math": {},
                "sniper_execution_plan": {},
            }

    sc_cap = AutoScannerService(service=_CaptureSvc(), inter_symbol_delay_sec=0.0)  # type: ignore[arg-type]
    await sc_cap.scan_once(timeframe="M15", send_alerts=False, symbols=["BTCUSD"], realtime_tick=True)
    assert captured_calls == [("BTCUSD", "M15", True)]  # Pure M15 only, zero hidden H1/H4 calls!

    # 8. Verify M15 / H1 / H4 pure timeframe selection via scanner & Telegram cb:set_tf:<TF>
    sc_cap.set_timeframe("H4")
    assert sc_cap.timeframe == "H4"
    sc_cap.set_timeframe("H1")
    assert sc_cap.timeframe == "H1"
    sc_cap.set_timeframe("M15")
    assert sc_cap.timeframe == "M15"


@pytest.mark.asyncio
async def test_v70_precision_single_tp_max_root_filters_and_shield_lifecycle() -> None:
    """Verify v7.0 root-level upgrades:
    1. Root filters veto weak score (<45), low confidence (<55%), climax exhaustion (>=92), and OU overextension (>=1.45).
    2. optimize_fair_sl_for_signal calibrates ONE Precision TP MAX (0.75 * raw_tp1 clamped to [0.55u, 0.85u]) with single_precision_tp_max=True.
    3. Clean v7.0 Telegram card displays TP MAX Presisi (Close 100%) + Profit Shield (+25% di 58%).
    4. Active trade triggers PROFIT_SHIELD_ON at 58% (+25% lock) and closes 100% full profit immediately as TP_MAX_HIT on touch.
    """
    from scanner import (
        AutoScannerService,
        format_telegram_signal_message,
        optimize_fair_sl_for_signal,
        verify_signal_safety,
    )

    base_rep = {
        "symbol": "XAUUSD",
        "live_price": 3680.0,
        "live_bid": 3679.7,
        "live_ask": 3680.3,
        "closed_bar_close": 3680.0,
        "composite_score": 68.0,
        "confidence_pct": 78.0,
        "regime_mode": "TRENDING",
        "heavy_math": {"ornstein_uhlenbeck": {"ou_zscore": 0.45}},
        "candle_confirmation": {"evaluation_mode": "REALTIME_LIVE_5S", "closed_bar_time": 1797450000},
        "sniper_execution_plan": {
            "structural_stop_loss": 3670.0,
            "tp1_math": 3688.0,
            "tp2_math": 3696.0,
            "tp_max_math": 3704.0,
            "adaptive_market_unit": 8.0,
            "anchor_source": "TEMBOK_SUPPORT_SNR",
        },
    }

    # 1a. Weak score (<45) vetoed
    r_weak = json.loads(json.dumps(base_rep))
    r_weak["composite_score"] = 38.0
    ok_w, code_w, _ = verify_signal_safety("EXECUTE_LONG_NOW", r_weak)
    assert ok_w is False and code_w == "VETO_WEAK_SCORE_CONVICTION"

    # 1b. Low confidence (<55%) vetoed
    r_cf = json.loads(json.dumps(base_rep))
    r_cf["confidence_pct"] = 48.0
    ok_c, code_c, _ = verify_signal_safety("EXECUTE_LONG_NOW", r_cf)
    assert ok_c is False and code_c == "VETO_LOW_CONFIDENCE_CONVICTION"

    # 1c. Climax exhaustion (>=92 on NOW) vetoed
    r_cl = json.loads(json.dumps(base_rep))
    r_cl["composite_score"] = 95.8
    ok_cl, code_cl, _ = verify_signal_safety("EXECUTE_LONG_NOW", r_cl)
    assert ok_cl is False and code_cl == "VETO_CLIMAX_EXHAUSTION_TRAP"

    # 1d. OU overextension (dir * ou_z >= 1.45) vetoed
    r_ou = json.loads(json.dumps(base_rep))
    r_ou["heavy_math"]["ornstein_uhlenbeck"]["ou_zscore"] = 1.64
    ok_ou, code_ou, _ = verify_signal_safety("EXECUTE_LONG_NOW", r_ou)
    assert ok_ou is False and code_ou == "VETO_OU_OVEREXTENDED"

    # 1e. v7.3 M15 LIMIT adverse-selection veto on BTCUSD/XAUUSD
    r_lim = json.loads(json.dumps(base_rep))
    r_lim["timeframe"] = "M15"
    r_lim["sniper_execution_plan"]["preferred_limit_entry"] = 3679.0
    ok_lim, code_lim, _ = verify_signal_safety("EXECUTE_LONG_LIMIT", r_lim)
    assert ok_lim is False and code_lim == "VETO_LIMIT_ADVERSE_SELECTION"

    # 1f. v7.3 Universal Volatility-Fit guard (BTC ATR > 1.30 * 150 = 195 pt)
    r_vol = json.loads(json.dumps(base_rep))
    r_vol["symbol"] = "BTCUSD"
    r_vol["timeframe"] = "M15"
    r_vol["live_price"] = 45000.0
    r_vol["live_bid"] = 44995.0
    r_vol["live_ask"] = 45005.0
    r_vol["closed_bar_close"] = 45000.0
    r_vol["sniper_execution_plan"] = {
        "structural_stop_loss": 44800.0,
        "tp1_math": 45200.0,
        "adaptive_market_unit": 220.0,  # 220 > 1.30 * 150 = 195
    }
    ok_vol, code_vol, _ = verify_signal_safety("EXECUTE_LONG_NOW", r_vol)
    assert ok_vol is False and code_vol == "VETO_VOLATILITY_EXCEEDS_SL_CAP"

    # 1g. v7.3 XAUUSD rollover/Asian stop-hunt window (00-03 UTC / 07-10 WIB)
    r_hr = json.loads(json.dumps(base_rep))
    r_hr["timeframe"] = "M15"
    r_hr["candle_confirmation"] = {"closed_bar_time": 1797469200}  # 2026-12-17 01:00 UTC
    ok_hr, code_hr, _ = verify_signal_safety("EXECUTE_LONG_NOW", r_hr)
    assert ok_hr is False and code_hr == "VETO_XAU_ROLLOVER_ASIAN_CHOP"

    # 1h. v7.3 XAUUSD counter-trend SMA20/SMA50 guard
    r_tr = json.loads(json.dumps(base_rep))
    r_tr["timeframe"] = "M15"
    r_tr["candle_confirmation"] = {"closed_bar_time": 1797512400, "trend_sma20_50_dir": -1}  # 13:00 UTC, bearish SMA20<50
    ok_tr, code_tr, _ = verify_signal_safety("EXECUTE_LONG_NOW", r_tr)
    assert ok_tr is False and code_tr == "VETO_COUNTER_TREND_SMA20_50"

    # 2. Clean setup passes & calibrates v7.3 Single Precision TP MAX (0.50 * 7.7 = 3.85, within [0.35*8=2.8, 0.50*8=4.0])
    r_ok = json.loads(json.dumps(base_rep))
    r_ok["timeframe"] = "M15"
    r_ok["candle_confirmation"] = {"closed_bar_time": 1797512400, "trend_sma20_50_dir": 1}
    ok_good, code_good, _ = verify_signal_safety("EXECUTE_LONG_NOW", r_ok)
    assert ok_good is True and code_good is None

    optimize_fair_sl_for_signal("XAUUSD", "EXECUTE_LONG_NOW", r_ok)
    sp = r_ok["sniper_execution_plan"]
    assert sp["single_precision_tp_max"] is True
    assert sp["entry_price_active"] == 3680.3  # Ask Live for LONG
    assert sp["tp_max_math"] == sp["tp1_math"] == sp["tp2_math"]
    assert 3683.1 <= sp["tp_max_math"] <= 3684.3

    # 3. Clean v7.3 Telegram card + default pairs XAUUSD & BTCUSD
    from scanner import get_default_scanner_symbols
    card = format_telegram_signal_message("XAUUSD", "M15", "EXECUTE_LONG_NOW", r_ok)
    assert "v7.3" in card
    assert "TP MAX Presisi (Close 100% Penuh)" in card
    assert "Profit Shield (+30% otomatis saat 60% menuju TP MAX)" in card
    assert get_default_scanner_symbols() == ["XAUUSD", "BTCUSD"]

    # 4. Active trade lifecycle: 50% does NOT trigger shield yet, 62% triggers Profit Shield (+30%!), then touch TP MAX closes 100%
    sc = AutoScannerService(persist_state=False)
    tr = sc._lock_trade_from_signal("XAUUSD", "M15", "EXECUTE_LONG_NOW", r_ok)
    assert tr["single_precision_tp_max"] is True
    tp_d = tr["tp_max"] - tr["entry_price"]

    # At 50% of TP MAX -> must NOT trigger Profit Shield yet
    ev_mid = await sc.evaluate_active_trade_tick(
        "XAUUSD", live_px=tr["entry_price"] + 0.50 * tp_d, send_alerts=False
    )
    assert ev_mid["locked"] is True and ev_mid["event"] is None

    # Hit 62% of TP MAX -> activates Profit Shield at +30%
    ev_sh = await sc.evaluate_active_trade_tick(
        "XAUUSD", live_px=tr["entry_price"] + 0.62 * tp_d, send_alerts=False
    )
    assert ev_sh["locked"] is True and ev_sh["event"] == "PROFIT_SHIELD_ON"
    expected_lock = round(tr["entry_price"] + 0.30 * tp_d, 2)
    assert ev_sh["trade"]["current_sl"] == expected_lock

    # Touch TP MAX -> immediately closes 100% full profit as TP_MAX_HIT!
    ev_hit = await sc.evaluate_active_trade_tick(
        "XAUUSD", live_px=tr["tp_max"] + 0.10, send_alerts=False
    )
    assert ev_hit["locked"] is False and ev_hit["event"] == "TP_MAX_HIT"

    # 5. Dedicated Pre-SL Guardian Sentinel cuts confirmed structural reversal at -0.50R BEFORE full SL!
    tr2 = sc._lock_trade_from_signal("XAUUSD", "M15", "EXECUTE_LONG_NOW", r_ok)
    sl_d = tr2["entry_price"] - tr2["initial_sl"]
    cut_px = tr2["entry_price"] - 0.52 * sl_d
    rev_res = await sc.evaluate_active_trade_reversal(
        "XAUUSD",
        quant_rep={
            "composite_score": -22.0,
            "heavy_math": {
                "kalman_filter": {"kalman_velocity_atr": -0.05, "trend_state": "BEARISH_ACCELERATING"},
                "volume_snr_profile": {"delta_5bar": -0.30, "rvol_ratio": 1.1},
            },
            "candle_confirmation": {
                "last_bar_body_atr": -0.60,
                "last_bar_clv": -0.75,
                "forming_bar_progress_pct": 60.0,
            },
        },
        live_px=cut_px,
        send_alerts=False,
        now_ts=tr2["opened_at"] + 240.0,  # 4 minutes (>180s), doesn't wait 15 minutes!
    )
    assert rev_res["locked"] is False
    assert rev_res["event"] == "EARLY_CUT_REVERSAL"
    assert "[Pre-SL Sentinel]" in str(rev_res["trade"].get("reversal_reason") or "")














