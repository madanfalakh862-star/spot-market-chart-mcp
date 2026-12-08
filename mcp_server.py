"""FastMCP server exposing Spot Market live quotes, deep OHLC candles, and 60-formula quant analytics."""

from __future__ import annotations

from typing import Any

from fastmcp import FastMCP

from market_data import MarketDataError, market_service

mcp = FastMCP(
    "spot-market-chart-mcp",
    instructions=(
        "Real-time Spot market data & institutional 60-formula quantitative analysis server. "
        "Provides true Spot XAUUSD, EURUSD, GBPUSD, and USDJPY live quotes from Swissquote Public Feed, "
        "deep OHLC candles (M1, M5, M15, H1, H4, D1; up to 5000 bars with historical pagination) from "
        "Twelve Data synchronized with live Swissquote prices, BTCUSD real-time data from Binance Public API, "
        "and a 60-formula quantitative bot engine (get_quant_analysis & get_multi_timeframe_analysis). "
        "Note: PAXG is rejected."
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
    symbol: str = "XAUUSD",
    timeframe: str = "M15",
    count: int = 200,
    before: int | None = None,
) -> dict[str, Any]:
    """Get chronological OHLC candlesticks for a Spot market symbol.

    Supported symbols: XAUUSD, EURUSD, GBPUSD, USDJPY, BTCUSD.
    Supported timeframes: M1, M5, M15, H1, H4, D1.
    Count range: 1 to 5000 candles. Optional `before` (Unix epoch seconds) fetches older history.
    """
    try:
        return await market_service.get_candles(
            symbol=symbol, timeframe=timeframe, count=count, before=before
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


@mcp.tool()
async def get_quant_analysis(
    symbol: str = "XAUUSD", timeframe: str = "H1", count: int = 300
) -> dict[str, Any]:
    """Run the 60-formula institutional quantitative engine (trend, momentum, volatility, ADX/SuperTrend, econometrics, Hurst, Sharpe/Sortino, VaR/CVaR, Parkinson/Garman-Klass, pivots, Fibonacci, composite score & ATR risk plan).

    Supported symbols: XAUUSD, EURUSD, GBPUSD, USDJPY, BTCUSD.
    Supported timeframes: M1, M5, M15, H1, H4, D1.
    """
    try:
        return await market_service.get_quant_analysis(
            symbol=symbol, timeframe=timeframe, count=count
        )
    except ValueError as exc:
        return {"error": str(exc), "symbol": symbol, "timeframe": timeframe}
    except MarketDataError as exc:
        return {
            "error": exc.detail,
            "status_code": exc.status_code,
            "symbol": symbol,
            "timeframe": timeframe,
        }


@mcp.tool()
async def get_multi_timeframe_analysis(symbol: str = "XAUUSD") -> dict[str, Any]:
    """Run 60-formula quantitative confluence analysis across M15, H1, H4, and D1 for a Spot symbol."""
    try:
        return await market_service.get_multi_timeframe_analysis(symbol=symbol)
    except ValueError as exc:
        return {"error": str(exc), "symbol": symbol}
    except MarketDataError as exc:
        return {"error": exc.detail, "status_code": exc.status_code, "symbol": symbol}
