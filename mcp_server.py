"""FastMCP server exposing Spot Market real-time quotes, OHLC candles, and overview."""

from __future__ import annotations

from typing import Any

from fastmcp import FastMCP

from market_data import MarketDataError, market_service

mcp = FastMCP(
    "spot-market-chart-mcp",
    instructions=(
        "Real-time Spot market data server. Provides true Spot XAUUSD, EURUSD, "
        "GBPUSD, and USDJPY live quotes from Swissquote Public Feed, OHLC candles "
        "(M1, M5, M15, H1, H4, D1) from Twelve Data synchronized with live Swissquote "
        "prices, and BTCUSD real-time data from Binance Public API. Note: PAXG is rejected."
    ),
)


@mcp.tool()
async def get_live_price(symbol: str = "XAUUSD") -> dict[str, Any]:
    """Get live Bid, Ask, Mid price, and spread for a Spot market symbol.

    Supported symbols: XAUUSD (true Spot Gold, never PAXG), EURUSD, GBPUSD, USDJPY, BTCUSD.
    """
    try:
        return await market_service.get_live_price(symbol)
    except ValueError as exc:
        return {"error": str(exc), "symbol": symbol}
    except MarketDataError as exc:
        return {"error": exc.detail, "status_code": exc.status_code, "symbol": symbol}


@mcp.tool()
async def get_candles(
    symbol: str = "XAUUSD", timeframe: str = "M15", count: int = 50
) -> dict[str, Any]:
    """Get chronological OHLC candlesticks for a Spot market symbol.

    Supported symbols: XAUUSD, EURUSD, GBPUSD, USDJPY, BTCUSD.
    Supported timeframes: M1, M5, M15, H1, H4, D1.
    Count range: 1 to 500 candles.
    """
    try:
        return await market_service.get_candles(
            symbol=symbol, timeframe=timeframe, count=count
        )
    except ValueError as exc:
        return {
            "error": str(exc),
            "symbol": symbol,
            "timeframe": timeframe,
            "candles": [],
        }
    except MarketDataError as exc:
        return {
            "error": exc.detail,
            "status_code": exc.status_code,
            "symbol": symbol,
            "timeframe": timeframe,
            "candles": [],
        }


@mcp.tool()
async def get_multi_market_overview() -> dict[str, Any]:
    """Get a live multi-market snapshot of Bid, Ask, Mid, and spread for XAUUSD, EURUSD, GBPUSD, USDJPY, and BTCUSD."""
    return await market_service.get_multi_market_overview()
