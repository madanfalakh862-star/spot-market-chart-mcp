"""FastMCP server exposing Spot Market live quotes, deep OHLC candles, and 60-formula institutional quant bot tools."""

from __future__ import annotations

from typing import Any

from fastmcp import FastMCP
from fastmcp.exceptions import ToolError

from market_data import MarketDataError, market_service

mcp = FastMCP(
    "spot-market-chart-mcp",
    instructions=(
        "Real-time Spot market data & institutional 60-formula quantitative bot server. "
        "Provides true Spot XAUUSD, EURUSD, GBPUSD, and USDJPY live quotes from Swissquote Public Feed, "
        "clean OHLC candles (M1, M5, M15, H1, H4, D1; up to 5000 bars with historical pagination, "
        "weekend/flat bars filtered for FX/XAUUSD, and explicit has_volume/volume_type metadata) from "
        "Twelve Data synchronized with live Swissquote prices, 24/7 BTCUSD real-time data from Binance "
        "Public API, plus an institutional quant bot suite: get_quant_analysis (60 formulas, regime-adaptive "
        "scoring, confidence, top drivers, & BOS/CHoCH/FVG market structure), get_multi_timeframe_analysis, "
        "backtest_quant_strategy (no-lookahead walk-forward simulation), calculate_position_size (ATR & Half-Kelly), "
        "and get_correlation_matrix (cross-market Pearson correlations & USD divergence proxy). "
        "Note: PAXG is rejected with MCP isError=true."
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
    """Run the 60-formula institutional quantitative engine with regime-adaptive scoring, confidence_pct, top drivers, market structure (5-bar swings, BOS, CHoCH, active FVG, S/R ATR distances), and ATR risk plan.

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
    """Run 60-formula regime-adaptive quantitative confluence across M15, H1, H4, and D1 for a Spot symbol."""
    try:
        return await market_service.get_multi_timeframe_analysis(symbol=symbol)
    except ValueError as exc:
        raise ToolError(str(exc)) from exc
    except MarketDataError as exc:
        raise ToolError(exc.detail) from exc


@mcp.tool()
async def backtest_quant_strategy(
    symbol: str = "XAUUSD",
    timeframe: str = "H1",
    lookback: int = 500,
    risk_reward: float = 2.0,
) -> dict[str, Any]:
    """Run a no-lookahead walk-forward historical backtest of the 60-formula regime-adaptive quant bot (SL = 1.5*ATR, TP = risk_reward*SL).

    Returns total_trades, win_rate_pct, profit_factor, expectancy_r, max_drawdown_pct, sharpe_ratio, and last 5 closed trades.
    Lookback range: 100 to 2000 candles. risk_reward range: 0.2 to 10.0.
    """
    if lookback < 100 or lookback > 2000:
        raise ToolError(
            f"Invalid lookback '{lookback}'. Lookback must be between 100 and 2000 candles."
        )
    if risk_reward <= 0.2 or risk_reward > 10.0:
        raise ToolError(
            f"Invalid risk_reward '{risk_reward}'. Must be between 0.2 and 10.0."
        )
    try:
        return await market_service.backtest_quant_strategy(
            symbol=symbol,
            timeframe=timeframe,
            lookback=lookback,
            risk_reward=risk_reward,
        )
    except ValueError as exc:
        raise ToolError(str(exc)) from exc
    except MarketDataError as exc:
        raise ToolError(exc.detail) from exc


@mcp.tool()
async def calculate_position_size(
    symbol: str = "XAUUSD",
    account_balance: float = 10000.0,
    risk_pct: float = 1.0,
    timeframe: str = "H1",
    risk_reward: float = 3.0,
    lookback: int = 500,
) -> dict[str, Any]:
    """Calculate institutional ATR-based stop loss, exact lot/unit sizing, R:R ratios, and Half-Kelly risk recommendation from walk-forward backtest edge using matching risk_reward and lookback.

    account_balance must be > 0 (USD). risk_pct: 0.01..25.0. risk_reward: 0.2..10.0 (default 3.0). lookback: 100..2000 (default 500).
    """
    if account_balance <= 0:
        raise ToolError("Invalid account_balance. Must be greater than 0.")
    if risk_pct <= 0 or risk_pct > 25.0:
        raise ToolError("Invalid risk_pct. Must be between 0.01 and 25.0.")
    if risk_reward <= 0.2 or risk_reward > 10.0:
        raise ToolError(
            f"Invalid risk_reward '{risk_reward}'. Must be between 0.2 and 10.0."
        )
    if lookback < 100 or lookback > 2000:
        raise ToolError(
            f"Invalid lookback '{lookback}'. Lookback must be between 100 and 2000 candles."
        )
    try:
        return await market_service.calculate_position_size(
            symbol=symbol,
            account_balance=account_balance,
            risk_pct=risk_pct,
            timeframe=timeframe,
            risk_reward=risk_reward,
            lookback=lookback,
        )
    except ValueError as exc:
        raise ToolError(str(exc)) from exc
    except MarketDataError as exc:
        raise ToolError(exc.detail) from exc


@mcp.tool()
async def get_correlation_matrix(
    timeframe: str = "H1",
    count: int = 150,
) -> dict[str, Any]:
    """Compute rolling Pearson log-return correlation matrix across XAUUSD, EURUSD, GBPUSD, USDJPY, and BTCUSD plus USD strength & Gold-vs-USD divergence proxy.

    Count range: 20 to 1000 candles.
    """
    if count < 20 or count > 1000:
        raise ToolError(
            f"Invalid count '{count}'. Count for correlation matrix must be between 20 and 1000."
        )
    try:
        return await market_service.get_correlation_matrix(
            timeframe=timeframe, count=count
        )
    except ValueError as exc:
        raise ToolError(str(exc)) from exc
    except MarketDataError as exc:
        raise ToolError(exc.detail) from exc
