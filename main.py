"""FastAPI application serving the real-time web chart and mounted FastMCP server."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from config import SYMBOLS, TIMEFRAMES, get_twelvedata_api_key
from market_data import MarketDataError, market_service
from mcp_server import mcp

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

mcp_app = mcp.http_app(path="/mcp", stateless_http=True)


@asynccontextmanager
async def _combined_lifespan(fastapi_app: FastAPI):
    async with mcp_app.lifespan(fastapi_app):
        try:
            yield
        finally:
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
    return {
        "status": "ok",
        "service": "spot-market-chart-mcp",
        "mcp_endpoint": "/ai/mcp",
        "twelvedata_configured": bool(get_twelvedata_api_key()),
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


@app.get("/api/overview")
async def api_overview() -> dict[str, Any]:
    """Return live quotes across all supported Spot symbols."""
    return await market_service.get_multi_market_overview()
