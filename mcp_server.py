"""FastMCP server exposing Spot Market live quotes, deep OHLC candles, and 60-formula quant analytics."""

from __future__ import annotations

from typing import Any

from fastmcp import FastMCP
from fastmcp.exceptions import ToolError

from market_data import MarketDataError, market_service

mcp = FastMCP(
    "spot-market-chart-mcp",
    instructions=(
        "Real-time Spot market data & institutional 60-formula quantitative analysis server. "
        "Provides true Spot XAUUSD, EURUSD, GBPUSD, and USDJPY live quotes from Swissquote Public Feed, "
        "clean OHLC candles (M1, M5, M15, H1, H4, D1; up to 5000 bars with historical pagination, "
        "weekend/flat bars filtered for FX/XAUUSD, and explicit has_volume/volume_type metadata) from "
        "Twelve Data synchronized with live Swissquote prices, 24/7 BTCUSD real-time data from Binance "
        "Public API, and a 60-formula quantitative bot engine (get_quant_analysis & "
        "get_multi_timeframe_analysis). Note: PAXG is rejected with MCP isError=true."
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
        raise ToolError(str(exc)) from exc
    except MarketDataError as exc:
        raise ToolError(exc.detail) from exc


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
    if count < 1 or count > 5000:
        raise ToolError(
            f"Invalid count '{count}'. Count must be an integer between 1 and 5000."
        )
    if before is not None and before < 1:
        raise ToolError(
            f"Invalid before timestamp '{before}'. Must be a positive Unix epoch in seconds."
        )
    try:
        return await market_service.get_candles(
            symbol=symbol, timeframe=timeframe, count=count, before=before
        )
    except ValueError as exc:
        raise ToolError(str(exc)) from exc
    except MarketDataError as exc:
        raise ToolError(exc.detail) from exc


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
    Count range: 50 to 2000 candles.
    """
    if count < 50 or count > 2000:
        raise ToolError(
            f"Invalid count '{count}'. Count for quant analysis must be between 50 and 2000."
        )
    try:
        return await market_service.get_quant_analysis(
            symbol=symbol, timeframe=timeframe, count=count
        )
    except ValueError as exc:
        raise ToolError(str(exc)) from exc
    except MarketDataError as exc:
        raise ToolError(exc.detail) from exc


@mcp.tool()
async def get_multi_timeframe_analysis(symbol: str = "XAUUSD") -> dict[str, Any]:
    """Run 60-formula quantitative confluence analysis across M15, H1, H4, and D1 for a Spot symbol."""
    try:
        return await market_service.get_multi_timeframe_analysis(symbol=symbol)
    except ValueError as exc:
        raise ToolError(str(exc)) from exc
    except MarketDataError as exc:
        raise ToolError(exc.detail) from exc
