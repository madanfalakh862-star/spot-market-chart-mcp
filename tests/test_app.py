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
        assert "stop_loss_1_5_atr" in q_json["risk_plan"]

        # Multi-timeframe Quant Confluence REST endpoint
        r_mtf = await client.get("/api/quant/BTCUSD/mtf")
        assert r_mtf.status_code == 200
        mtf_json = r_mtf.json()
        assert mtf_json["formula_count_per_timeframe"] == 60
        assert set(mtf_json["timeframes_analyzed"]) == {"M15", "H1", "H4", "D1"}


def test_quant_engine_60_formulas_exact() -> None:
    import math
    from quant_engine import compute_quant_analysis

    # Generate 260 realistic synthetic OHLC bars
    candles = []
    price = 3700.0
    base_ts = 1790000000
    for i in range(260):
        drift = 0.45 * math.sin(i / 12.0) + 0.18
        open_p = price
        close_p = max(100.0, open_p + drift)
        high_p = max(open_p, close_p) + 2.5
        low_p = min(open_p, close_p) - 2.2
        candles.append(
            {
                "time": base_ts + i * 3600,
                "open": open_p,
                "high": high_p,
                "low": low_p,
                "close": close_p,
                "volume": 1000.0 + i * 5.0,
            }
        )
        price = close_p

    report = compute_quant_analysis("XAUUSD", "H1", candles, decimals=2)
    assert report["formula_count"] == 60
    assert len(report["formulas"]) == 60
    ids = [f["id"] for f in report["formulas"]]
    assert ids == list(range(1, 61))
    categories = {f["category"] for f in report["formulas"]}
    assert len(categories) == 6
    # All 60 formulas should have numeric values with 260 bars
    non_null = [f for f in report["formulas"] if f["value"] is not None]
    assert len(non_null) == 60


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
            assert quant_data["has_volume"] is True
            assert quant_data["volume_type"] == "real"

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
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
