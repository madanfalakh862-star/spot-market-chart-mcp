"""FastAPI application serving the real-time web chart and mounted FastMCP server."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

from config import SYMBOLS, TIMEFRAMES, get_twelvedata_api_key
from market_data import MarketDataError, market_service
from mcp_server import mcp
from scanner import auto_scanner, get_telegram_config
from telegram_bot import telegram_remote_bot

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

mcp_app = mcp.http_app(path="/mcp", stateless_http=True)


@asynccontextmanager
async def _combined_lifespan(fastapi_app: FastAPI):
    async with mcp_app.lifespan(fastapi_app):
        await auto_scanner.start()
        await telegram_remote_bot.start()
        try:
            yield
        finally:
            await telegram_remote_bot.stop()
            await auto_scanner.stop()
            await market_service.close()


app = FastAPI(
    title="Spot Market Chart & MCP Server",
    description=(
        "Real-time Spot XAUUSD, EURUSD, GBPUSD, USDJPY & BTCUSD trading terminal "
        "with mounted FastMCP Streamable HTTP server at /ai/mcp."
    ),
    version="1.0.0",
    lifespan=_combined_lifespan,
)

app.mount("/ai", mcp_app)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", include_in_schema=False)
async def serve_index() -> FileResponse:
    """Serve the TradingView Lightweight Charts frontend."""
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
async def health_check() -> dict[str, Any]:
    """Return service health and runtime metadata."""
    tg_token, tg_chat = get_telegram_config()
    scanner_status = auto_scanner.get_status()
    tg_remote = telegram_remote_bot.get_status()
    return {
        "status": "ok",
        "service": "spot-market-chart-mcp",
        "mcp_endpoint": "/ai/mcp",
        "twelvedata_configured": bool(get_twelvedata_api_key()),
        "scanner_running": scanner_status["scanner_running"],
        "scanner_mode": scanner_status["scan_mode"],
        "scanner_timeframe": scanner_status["scan_timeframe"],
        "telegram_configured": bool(tg_token and tg_chat),
        "telegram_remote_running": tg_remote["polling_running"],
        "symbols": list(SYMBOLS.keys()),
        "timeframes": list(TIMEFRAMES.keys()),
    }


@app.get("/api/symbols")
async def list_symbols() -> dict[str, Any]:
    """Return supported instruments and timeframe definitions."""
    return {
        "symbols": list(SYMBOLS.values()),
        "timeframes": list(TIMEFRAMES.values()),
    }


@app.get("/api/price/{symbol}")
async def api_live_price(symbol: str) -> dict[str, Any]:
    """Return live Bid/Ask/Mid quote for the requested symbol."""
    try:
        return await market_service.get_live_price(symbol)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except MarketDataError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc


@app.get("/api/candles/{symbol}")
async def api_candles(
    symbol: str,
    timeframe: str = Query(default="M15"),
    count: int = Query(default=1000, ge=1, le=5000),
    before: int | None = Query(default=None, ge=1),
) -> dict[str, Any]:
    """Return chronological OHLC candles (up to 5000 bars) with optional historical pagination."""
    try:
        return await market_service.get_candles(
            symbol=symbol, timeframe=timeframe, count=count, before=before
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except MarketDataError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc


@app.get("/api/quant/correlation")
async def api_quant_correlation(
    timeframe: str = Query(default="H1"),
    count: int = Query(default=150, ge=20, le=1000),
) -> dict[str, Any]:
    """Return cross-market Pearson correlation matrix and USD divergence proxy."""
    try:
        return await market_service.get_correlation_matrix(
            timeframe=timeframe, count=count
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except MarketDataError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc


@app.get("/api/quant/{symbol}")
async def api_quant(
    symbol: str,
    timeframe: str = Query(default="M15"),
    count: int = Query(default=300, ge=50, le=2000),
) -> dict[str, Any]:
    """Run the 60-formula institutional quantitative bot engine for a symbol and timeframe."""
    try:
        return await market_service.get_quant_analysis(
            symbol=symbol, timeframe=timeframe, count=count
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except MarketDataError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc


@app.get("/api/quant/{symbol}/mtf")
async def api_quant_mtf(symbol: str) -> dict[str, Any]:
    """Run 60-formula quantitative confluence across M15, H1, H4, and D1."""
    try:
        return await market_service.get_multi_timeframe_analysis(symbol=symbol)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except MarketDataError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc


@app.get("/api/quant/{symbol}/backtest")
async def api_quant_backtest(
    symbol: str,
    timeframe: str = Query(default="H1"),
    lookback: int = Query(default=500, ge=100, le=2000),
    risk_reward: float = Query(default=2.0, gt=0.2, le=10.0),
    use_anti_chase_filter: bool = Query(default=True),
    strategy_mode: str = Query(default="minim_sl"),
) -> dict[str, Any]:
    """Run no-lookahead walk-forward backtest of Quant Bot v4 (NumPy + Minim-SL)."""
    try:
        return await market_service.backtest_quant_strategy(
            symbol=symbol,
            timeframe=timeframe,
            lookback=lookback,
            risk_reward=risk_reward,
            use_anti_chase_filter=use_anti_chase_filter,
            strategy_mode=strategy_mode,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except MarketDataError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc


@app.get("/api/quant/{symbol}/position-size")
async def api_quant_position_size(
    symbol: str,
    account_balance: float = Query(default=10000.0, gt=0),
    risk_pct: float = Query(default=1.0, gt=0, le=25.0),
    timeframe: str = Query(default="H1"),
    risk_reward: float = Query(default=3.0, gt=0.2, le=10.0),
    lookback: int = Query(default=500, ge=100, le=2000),
    use_anti_chase_filter: bool = Query(default=True),
    strategy_mode: str = Query(default="minim_sl"),
) -> dict[str, Any]:
    """Compute institutional ATR & Minim-SL anti-sweep lot sizing, Monte Carlo probabilities, and empirical Half-Kelly."""
    try:
        return await market_service.calculate_position_size(
            symbol=symbol,
            account_balance=account_balance,
            risk_pct=risk_pct,
            timeframe=timeframe,
            risk_reward=risk_reward,
            lookback=lookback,
            use_anti_chase_filter=use_anti_chase_filter,
            strategy_mode=strategy_mode,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except MarketDataError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc


@app.get("/api/overview")
async def api_overview() -> dict[str, Any]:
    """Return live quotes across all supported Spot symbols."""
    return await market_service.get_multi_market_overview()


@app.get("/api/scanner/status")
async def api_scanner_status() -> dict[str, Any]:
    """Return 24/7 Auto-Scanner health, schedule, Telegram remote status, and latest scan."""
    status = auto_scanner.get_status()
    status["telegram_remote"] = telegram_remote_bot.get_status()
    return status


@app.post("/api/scanner/toggle")
async def api_scanner_toggle(
    enabled: bool = Query(...),
    notify_telegram: bool = Query(default=False),
) -> dict[str, Any]:
    """Enable or disable the 24/7 background Auto-Scanner loop at runtime."""
    status = await auto_scanner.set_enabled(enabled=enabled, notify_telegram=notify_telegram)
    status["telegram_remote"] = telegram_remote_bot.get_status()
    return status


@app.post("/api/scanner/config")
async def api_scanner_config(
    timeframe: str | None = Query(default=None),
    mode: str | None = Query(default=None),
    symbols: str | None = Query(default=None),
    account_balance: float | None = Query(default=None, gt=0),
    risk_pct: float | None = Query(default=None, gt=0, le=25.0),
) -> dict[str, Any]:
    """Update runtime Auto-Scanner timeframe (M15/H1), mode (LIVE_5S/CLOSED_BAR), active pairs, and risk profile."""
    try:
        if timeframe is not None:
            auto_scanner.set_timeframe(timeframe)
        if mode is not None:
            auto_scanner.set_scan_mode(mode)
        if symbols is not None:
            parsed = [s.strip() for s in symbols.split(",") if s.strip()]
            auto_scanner.set_active_symbols(parsed)
        if account_balance is not None or risk_pct is not None:
            cur_bal, cur_risk = auto_scanner.risk_profile
            auto_scanner.set_risk_profile(
                account_balance if account_balance is not None else cur_bal,
                risk_pct if risk_pct is not None else cur_risk,
            )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    status = auto_scanner.get_status()
    status["telegram_remote"] = telegram_remote_bot.get_status()
    return status


@app.post("/api/scanner/run")
async def api_scanner_run(
    timeframe: str | None = Query(default=None),
    send_alerts: bool = Query(default=False),
) -> dict[str, Any]:
    """Trigger an immediate paced scan across active pairs (optionally dispatching Telegram alerts)."""
    try:
        return await auto_scanner.scan_once(timeframe=timeframe, send_alerts=send_alerts)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/scanner/test-telegram")
async def api_scanner_test_telegram() -> dict[str, Any]:
    """Send a test notification to verify TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID."""
    return await auto_scanner.send_test_telegram()


@app.get("/api/scanner/trades")
async def api_scanner_trades() -> dict[str, Any]:
    """Return currently locked active/pending signals and recent closed outcomes."""
    return auto_scanner.get_active_trades_summary()


@app.post("/api/scanner/trades/{symbol}/cancel")
async def api_scanner_cancel_trade(
    symbol: str,
    notify_telegram: bool = Query(default=True),
) -> dict[str, Any]:
    """Manually cancel and unlock an active/pending signal for `symbol`."""
    try:
        return await auto_scanner.cancel_active_trade(
            symbol=symbol, notify_telegram=notify_telegram
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/scanner/journal")
async def api_scanner_journal(
    symbol: str | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=1000),
) -> dict[str, Any]:
    """Return persistent SQLite trade journal statistics (WR by pair, WIB hour, regime, MAE/MFE)."""
    try:
        return auto_scanner.get_trade_journal_summary(symbol=symbol, limit=limit)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/scanner/export.csv")
async def api_scanner_export_csv(
    symbol: str | None = Query(default=None),
    limit: int = Query(default=1000, ge=1, le=10000),
) -> Response:
    """Download recorded live trades as CSV for Excel / Google Sheets / quantitative evaluation."""
    try:
        csv_text = auto_scanner.export_trade_journal_csv(symbol=symbol, limit=limit)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    filename = (
        f"quant_bot_trade_journal_{symbol.strip().upper()}.csv"
        if symbol
        else "quant_bot_trade_journal.csv"
    )
    return Response(
        content=csv_text,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


