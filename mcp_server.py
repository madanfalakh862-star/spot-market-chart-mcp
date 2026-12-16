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
    """Run Quant Bot v4 (NumPy Heavy-Math & Minim-SL Sniper) STRICTLY on CLOSED candles.

    Combines 60 quantitative formulas with 4 NumPy institutional math models:
    1. Adaptive 2-State Kalman Filter (Bayesian fair value & velocity)
    2. GARCH(1,1) Conditional Volatility Forecast (1/4/12-bar sigma & shock regime)
    3. Ornstein-Uhlenbeck (OU) Mean-Reversion Half-Life & Equilibrium Z-Score
    4. 3,000-Path Fat-Tail Monte Carlo First-Passage Probability (prob_hit_tp1_pct, prob_full_sl_pct, expected_value_r)

    AI EXECUTION RULE: Strictly obey `binary_decision` (`EXECUTE_LONG_LIMIT` / `EXECUTE_SHORT_LIMIT` vs `HARD_NO_TRADE`).
    When `binary_decision.decision == "HARD_NO_TRADE"`, state HARD NO TRADE clearly with exact numeric blockers — NEVER give
    ambiguous "if it breaks up buy / if down sell" guesses, and NEVER enter on an unclosed forming candle.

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
    """Run Quant Bot v4 (NumPy Heavy-Math) confluence across M15, H1, H4, and D1 with strict binary `htf_swing_gate`.

    AI EXECUTION RULE: If `htf_swing_gate.allow_swing_trade` is false (`HARD_NO_TRADE`), instruct the trader to stay flat.
    """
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
    use_anti_chase_filter: bool = True,
    strategy_mode: str = "minim_sl",
) -> dict[str, Any]:
    """Run no-lookahead walk-forward historical backtest of Quant Bot v4 (NumPy).

    strategy_mode:
    - "minim_sl" (default): High-win-rate Minim-SL mode (Kalman alignment + Limit Pullback 0.30*ATR +
      2.0*ATR Anti-Sweep SL + Partial TP1 at 1.1R banking 60% & auto Break-Even + 40% Runner to TP2 2.0R).
    - "classic_rr": Classic next-bar open entry with 1.5*ATR SL and fixed risk_reward*SL TP.

    Returns win_rate_pct, full_sl_rate_pct, full_sl_count, partial_be_wins, profit_factor, expectancy_r,
    max_consecutive_losses, max_drawdown_pct, sharpe_ratio, filter_stats, and last 5 trades.
    Lookback: 100..2000 (prefer 1500-2000 for statistical significance). risk_reward: 0.2..10.0.
    """
    if lookback < 100 or lookback > 2000:
        raise ToolError(
            f"Invalid lookback '{lookback}'. Lookback must be between 100 and 2000 candles."
        )
    if risk_reward <= 0.2 or risk_reward > 10.0:
        raise ToolError(
            f"Invalid risk_reward '{risk_reward}'. Must be between 0.2 and 10.0."
        )
    if str(strategy_mode).strip().lower() not in {"minim_sl", "classic_rr"}:
        raise ToolError(
            f"Invalid strategy_mode '{strategy_mode}'. Must be 'minim_sl' or 'classic_rr'."
        )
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
    use_anti_chase_filter: bool = True,
    strategy_mode: str = "minim_sl",
) -> dict[str, Any]:
    """Calculate institutional ATR & Minim-SL anti-sweep structural lot sizing (with 60% TP1 scale-out + 40% runner lots), Monte Carlo probabilities, binary_decision, and empirical Half-Kelly.

    account_balance > 0 (USD). risk_pct: 0.01..25.0. risk_reward: 0.2..10.0 (default 3.0).
    lookback: 100..2000 (default 500). strategy_mode: 'minim_sl' (default) or 'classic_rr'.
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
    if str(strategy_mode).strip().lower() not in {"minim_sl", "classic_rr"}:
        raise ToolError(
            f"Invalid strategy_mode '{strategy_mode}'. Must be 'minim_sl' or 'classic_rr'."
        )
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
        raise ToolError(str(exc)) from exc
    except MarketDataError as exc:
        raise ToolError(exc.detail) from exc


@mcp.tool()
async def get_correlation_matrix(
    timeframe: str = "H1",
    count: int = 150,
) -> dict[str, Any]:
    """Compute rolling Pearson correlation matrix, USD divergence proxy, and NumPy PCA Eigenvalue factor attribution (Macro USD vs Pure Gold Safe-Haven) across XAUUSD, EURUSD, GBPUSD, USDJPY, and BTCUSD.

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


@mcp.tool()
async def scan_all_markets(
    timeframe: str = "H1",
    force_refresh: bool = False,
) -> dict[str, Any]:
    """Scan all 5 pairs (XAUUSD, EURUSD, GBPUSD, USDJPY, BTCUSD) via the 24/7 Quant Bot v4 Minim-SL scanner.

    Returns active EXECUTE signals vs HARD_NO_TRADE pairs, Monte Carlo TP1/Full-SL probabilities,
    sniper limit zones, and Telegram auto-scanner status. Reuses the latest cached hourly scan unless
    force_refresh=True or no scan has run yet (preserving Twelve Data quota).
    """
    from scanner import auto_scanner

    status = auto_scanner.get_status()
    if not force_refresh and status.get("latest_results"):
        return status
    try:
        return await auto_scanner.scan_once(timeframe=timeframe, send_alerts=False)
    except ValueError as exc:
        raise ToolError(str(exc)) from exc
    except MarketDataError as exc:
        raise ToolError(exc.detail) from exc


@mcp.tool()
async def get_live_trade_journal(
    symbol: str | None = None,
    limit: int = 50,
) -> dict[str, Any]:
    """Read the persistent SQLite Live Trade Journal recorded by the 24/7 Quant Bot Auto-Scanner.

    Returns overall Win Rate, wins/losses, average duration, average SL-to-TP1 ratio,
    average live MAE float & MFE peak, and structured breakdowns by pair (`by_symbol`),
    WIB trading hour (`by_hour_wib`), market regime (`by_regime`), outcome (`by_outcome`),
    plus the latest `limit` closed trades with full entry quant context (Kalman, GARCH, KDE wall, MC probs).

    Optional `symbol` filter: XAUUSD, EURUSD, GBPUSD, USDJPY, or BTCUSD.
    `limit`: 1 to 500 recent trades (default 50).
    """
    from scanner import auto_scanner

    if limit < 1 or limit > 500:
        raise ToolError(f"Invalid limit '{limit}'. Limit must be between 1 and 500.")
    try:
        return auto_scanner.get_trade_journal_summary(symbol=symbol, limit=limit)
    except ValueError as exc:
        raise ToolError(str(exc)) from exc


