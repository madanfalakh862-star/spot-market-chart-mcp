"""Institutional Quantitative Analysis Engine (Quant Bot v4 — 60 Formulas + NumPy Heavy-Math:
Kalman Filter, GARCH(1,1), Ornstein-Uhlenbeck Half-Life, 3,000-Path Fat-Tail Monte Carlo EV,
PCA Eigenvalue Factors, Minim-SL Anti-Sweep Execution, Walk-Forward Backtester & Sizing).
"""

from __future__ import annotations

from datetime import datetime, timezone
import math
from typing import Any

import numpy as np

from heavy_math import (
    compute_garch11_forecast,
    compute_kalman_filter,
    compute_kalman_filter_series,
    compute_kde_snr_zones,
    compute_math_tp_targets,
    compute_monte_carlo_first_passage,
    compute_ornstein_uhlenbeck,
    compute_pca_factor_decomposition,
    compute_volume_snr_profile,
)

_BARS_PER_YEAR: dict[str, float] = {
    "M1": 252.0 * 24.0 * 60.0,
    "M5": 252.0 * 24.0 * 12.0,
    "M15": 252.0 * 24.0 * 4.0,
    "H1": 252.0 * 24.0,
    "H4": 252.0 * 6.0,
    "D1": 252.0,
}

_CONTRACT_SPECS: dict[str, dict[str, Any]] = {
    "XAUUSD": {"contract_size": 100.0, "quote_currency": "USD", "unit_label": "oz", "min_lot": 0.01},
    "EURUSD": {"contract_size": 100_000.0, "quote_currency": "USD", "unit_label": "EUR", "min_lot": 0.01},
    "GBPUSD": {"contract_size": 100_000.0, "quote_currency": "USD", "unit_label": "GBP", "min_lot": 0.01},
    "USDJPY": {"contract_size": 100_000.0, "quote_currency": "JPY", "unit_label": "USD", "min_lot": 0.01},
    "BTCUSD": {"contract_size": 1.0, "quote_currency": "USD", "unit_label": "BTC", "min_lot": 0.001},
}


def _safe_round(val: float | None, digits: int = 4) -> float | None:
    if val is None or not math.isfinite(val):
        return None
    return round(float(val), digits)


def _sma_series(values: list[float], period: int) -> list[float | None]:
    n = len(values)
    out: list[float | None] = [None] * n
    if period <= 0 or n < period:
        return out
    running = sum(values[:period])
    out[period - 1] = running / period
    for i in range(period, n):
        running += values[i] - values[i - period]
        out[i] = running / period
    return out


def _ema_series(values: list[float], period: int) -> list[float | None]:
    n = len(values)
    out: list[float | None] = [None] * n
    if period <= 0 or n < period:
        return out
    k = 2.0 / (period + 1.0)
    ema = sum(values[:period]) / period
    out[period - 1] = ema
    for i in range(period, n):
        ema = values[i] * k + ema * (1.0 - k)
        out[i] = ema
    return out


def _wma_series(values: list[float], period: int) -> list[float | None]:
    n = len(values)
    out: list[float | None] = [None] * n
    if period <= 0 or n < period:
        return out
    denom = period * (period + 1) / 2.0
    for i in range(period - 1, n):
        acc = 0.0
        for j in range(period):
            acc += values[i - period + 1 + j] * (j + 1)
        out[i] = acc / denom
    return out


def _hma_series(values: list[float], period: int) -> list[float | None]:
    n = len(values)
    out: list[float | None] = [None] * n
    half = max(1, period // 2)
    sqrt_p = max(1, int(round(math.sqrt(period))))
    wma_half = _wma_series(values, half)
    wma_full = _wma_series(values, period)

    diff_vals: list[float] = []
    diff_indices: list[int] = []
    for idx, (h, f) in enumerate(zip(wma_half, wma_full)):
        if h is not None and f is not None:
            diff_vals.append(2.0 * h - f)
            diff_indices.append(idx)

    if len(diff_vals) < sqrt_p:
        return out
    hma_vals = _wma_series(diff_vals, sqrt_p)
    for orig_idx, val in zip(diff_indices, hma_vals):
        out[orig_idx] = val
    return out


def _hma_last(values: list[float], period: int) -> float | None:
    series = _hma_series(values, period)
    return series[-1] if series else None


def _dema_last(values: list[float], period: int) -> float | None:
    ema1 = _ema_series(values, period)
    valid1 = [v for v in ema1 if v is not None]
    if len(valid1) < period:
        return None
    ema2 = _ema_series(valid1, period)
    if ema2[-1] is None:
        return None
    return 2.0 * valid1[-1] - ema2[-1]


def _std_series(values: list[float], period: int) -> list[float | None]:
    n = len(values)
    out: list[float | None] = [None] * n
    if period <= 1 or n < period:
        return out
    s = sum(values[:period])
    s2 = sum(x * x for x in values[:period])
    var = max(0.0, (s2 / period) - (s / period) ** 2)
    out[period - 1] = math.sqrt(var)
    for i in range(period, n):
        old_v = values[i - period]
        new_v = values[i]
        s += new_v - old_v
        s2 += new_v * new_v - old_v * old_v
        mean = s / period
        var = max(0.0, (s2 / period) - mean * mean)
        out[i] = math.sqrt(var)
    return out


def _std_last(values: list[float], period: int) -> float | None:
    if len(values) < period or period <= 1:
        return None
    window = values[-period:]
    mean = sum(window) / period
    var = sum((x - mean) ** 2 for x in window) / period
    return math.sqrt(max(var, 0.0))


def _rsi_series(closes: list[float], period: int = 14) -> list[float | None]:
    n = len(closes)
    out: list[float | None] = [None] * n
    if n <= period:
        return out
    gains: list[float] = []
    losses: list[float] = []
    for i in range(1, n):
        delta = closes[i] - closes[i - 1]
        gains.append(max(delta, 0.0))
        losses.append(max(-delta, 0.0))
    avg_gain = sum(gains[:period]) / period
    avg_loss = sum(losses[:period]) / period
    out[period] = 100.0 if avg_loss == 0 else 100.0 - (100.0 / (1.0 + avg_gain / avg_loss))
    for i in range(period, len(gains)):
        avg_gain = (avg_gain * (period - 1) + gains[i]) / period
        avg_loss = (avg_loss * (period - 1) + losses[i]) / period
        out[i + 1] = 100.0 if avg_loss == 0 else 100.0 - (100.0 / (1.0 + avg_gain / avg_loss))
    return out


def _true_ranges(highs: list[float], lows: list[float], closes: list[float]) -> list[float]:
    n = len(closes)
    if n == 0:
        return []
    trs = [highs[0] - lows[0]]
    for i in range(1, n):
        tr = max(
            highs[i] - lows[i],
            abs(highs[i] - closes[i - 1]),
            abs(lows[i] - closes[i - 1]),
        )
        trs.append(tr)
    return trs


def _wilder_smooth(values: list[float], period: int) -> list[float | None]:
    n = len(values)
    out: list[float | None] = [None] * n
    if n < period or period <= 0:
        return out
    avg = sum(values[:period]) / period
    out[period - 1] = avg
    for i in range(period, n):
        avg = (avg * (period - 1) + values[i]) / period
        out[i] = avg
    return out


def _adx_di_series(
    highs: list[float], lows: list[float], closes: list[float], period: int = 14
) -> tuple[list[float | None], list[float | None], list[float | None]]:
    n = len(closes)
    adx_out: list[float | None] = [None] * n
    pdi_out: list[float | None] = [None] * n
    mdi_out: list[float | None] = [None] * n
    if n < period * 2 + 1:
        return adx_out, pdi_out, mdi_out

    trs = _true_ranges(highs, lows, closes)
    plus_dm = [0.0]
    minus_dm = [0.0]
    for i in range(1, n):
        up_move = highs[i] - highs[i - 1]
        down_move = lows[i - 1] - lows[i]
        plus_dm.append(up_move if (up_move > down_move and up_move > 0) else 0.0)
        minus_dm.append(down_move if (down_move > up_move and down_move > 0) else 0.0)

    sm_tr = _wilder_smooth(trs[1:], period)
    sm_plus = _wilder_smooth(plus_dm[1:], period)
    sm_minus = _wilder_smooth(minus_dm[1:], period)

    dx_vals: list[float] = []
    dx_indices: list[int] = []
    for offset, (tr_v, p_v, m_v) in enumerate(zip(sm_tr, sm_plus, sm_minus)):
        idx = offset + 1
        if tr_v is None or p_v is None or m_v is None or tr_v <= 0:
            continue
        pdi = 100.0 * p_v / tr_v
        mdi = 100.0 * m_v / tr_v
        pdi_out[idx] = pdi
        mdi_out[idx] = mdi
        denom = pdi + mdi
        dx = 100.0 * abs(pdi - mdi) / denom if denom > 0 else 0.0
        dx_vals.append(dx)
        dx_indices.append(idx)

    if len(dx_vals) >= period:
        adx_smooth = _wilder_smooth(dx_vals, period)
        for idx, val in zip(dx_indices, adx_smooth):
            adx_out[idx] = val

    return adx_out, pdi_out, mdi_out


def _adx_di(
    highs: list[float], lows: list[float], closes: list[float], period: int = 14
) -> tuple[float | None, float | None, float | None]:
    adx_s, pdi_s, mdi_s = _adx_di_series(highs, lows, closes, period)
    return (
        adx_s[-1] if adx_s else None,
        pdi_s[-1] if pdi_s else None,
        mdi_s[-1] if mdi_s else None,
    )


def _supertrend_series(
    highs: list[float],
    lows: list[float],
    closes: list[float],
    period: int = 10,
    mult: float = 3.0,
) -> tuple[list[float | None], list[int | None]]:
    n = len(closes)
    st: list[float | None] = [None] * n
    direction: list[int | None] = [None] * n
    if n < period + 2:
        return st, direction

    trs = _true_ranges(highs, lows, closes)
    atrs = _wilder_smooth(trs, period)

    final_upper: list[float | None] = [None] * n
    final_lower: list[float | None] = [None] * n

    for i in range(period - 1, n):
        atr_v = atrs[i]
        if atr_v is None:
            continue
        hl2 = (highs[i] + lows[i]) / 2.0
        basic_upper = hl2 + mult * atr_v
        basic_lower = hl2 - mult * atr_v

        if i == period - 1 or final_upper[i - 1] is None or final_lower[i - 1] is None:
            final_upper[i] = basic_upper
            final_lower[i] = basic_lower
            direction[i] = 1 if closes[i] >= hl2 else -1
            st[i] = final_lower[i] if direction[i] == 1 else final_upper[i]
            continue

        prev_u = final_upper[i - 1]
        prev_l = final_lower[i - 1]
        assert prev_u is not None and prev_l is not None

        fu = basic_upper if (basic_upper < prev_u or closes[i - 1] > prev_u) else prev_u
        fl = basic_lower if (basic_lower > prev_l or closes[i - 1] < prev_l) else prev_l
        final_upper[i] = fu
        final_lower[i] = fl

        prev_dir = direction[i - 1] or 1
        if prev_dir == 1:
            direction[i] = -1 if closes[i] < fl else 1
        else:
            direction[i] = 1 if closes[i] > fu else -1
        st[i] = fl if direction[i] == 1 else fu

    return st, direction


def _supertrend(
    highs: list[float],
    lows: list[float],
    closes: list[float],
    period: int = 10,
    mult: float = 3.0,
) -> tuple[float | None, int | None]:
    st, direction = _supertrend_series(highs, lows, closes, period, mult)
    return (st[-1] if st else None, direction[-1] if direction else None)


def _ols_regression(values: list[float]) -> tuple[float | None, float | None]:
    """Return normalized linear regression slope (%/bar) and R^2."""
    n = len(values)
    if n < 3:
        return None, None
    x_mean = (n - 1) / 2.0
    y_mean = sum(values) / n
    if y_mean == 0:
        return None, None
    sxx = sum((i - x_mean) ** 2 for i in range(n))
    sxy = sum((i - x_mean) * (values[i] - y_mean) for i in range(n))
    syy = sum((values[i] - y_mean) ** 2 for i in range(n))
    if sxx == 0:
        return None, None
    slope = sxy / sxx
    r2 = (sxy * sxy) / (sxx * syy) if syy > 0 else 0.0
    slope_pct = (slope / y_mean) * 100.0
    return slope_pct, max(0.0, min(1.0, r2))


def _hurst_exponent(log_returns: list[float]) -> float | None:
    """Estimate Hurst exponent via multi-scale Rescaled Range (R/S) analysis."""
    n = len(log_returns)
    if n < 32:
        return None
    lags = [lag for lag in (8, 16, 32, 64, 128) if lag <= n // 2]
    if len(lags) < 2:
        lags = [8, min(16, n // 2)]

    log_lags: list[float] = []
    log_rs: list[float] = []
    for lag in lags:
        chunks = n // lag
        if chunks < 1:
            continue
        rs_vals: list[float] = []
        for c in range(chunks):
            seg = log_returns[c * lag : (c + 1) * lag]
            mean = sum(seg) / lag
            cum = 0.0
            cums: list[float] = []
            for x in seg:
                cum += x - mean
                cums.append(cum)
            r = max(cums) - min(cums)
            s = math.sqrt(sum((x - mean) ** 2 for x in seg) / lag)
            if s > 1e-12 and r > 0:
                rs_vals.append(r / s)
        if rs_vals:
            avg_rs = sum(rs_vals) / len(rs_vals)
            if avg_rs > 0:
                log_lags.append(math.log(lag))
                log_rs.append(math.log(avg_rs))

    if len(log_lags) < 2:
        return None
    mx = sum(log_lags) / len(log_lags)
    my = sum(log_rs) / len(log_rs)
    sxx = sum((x - mx) ** 2 for x in log_lags)
    sxy = sum((x - mx) * (y - my) for x, y in zip(log_lags, log_rs))
    if sxx <= 0:
        return None
    h = sxy / sxx
    return max(0.0, min(1.0, h))


def _formula_entry(
    idx: int,
    key: str,
    name: str,
    category: str,
    value: float | None,
    unit: str = "",
    signal: str = "INFO",
    decimals: int = 4,
) -> dict[str, Any]:
    return {
        "id": idx,
        "key": key,
        "name": name,
        "category": category,
        "value": _safe_round(value, decimals),
        "unit": unit,
        "signal": signal,
    }


def _classify_regime_mode(
    adx14: float | None,
    choppiness14: float | None,
    hurst: float | None,
) -> str:
    """Classify market into TRENDING, MEAN_REVERTING, or BALANCED regime mode."""
    is_trending = (adx14 is not None and adx14 >= 22.0) or (
        hurst is not None and hurst >= 0.55
    )
    is_mean_rev = (choppiness14 is not None and choppiness14 >= 58.0) or (
        hurst is not None and hurst < 0.45
    )
    if is_trending and not is_mean_rev:
        return "TRENDING"
    if is_mean_rev and not is_trending:
        return "MEAN_REVERTING"
    if is_trending and is_mean_rev:
        if adx14 is not None and adx14 >= 26.0:
            return "TRENDING"
        if choppiness14 is not None and choppiness14 >= 62.0:
            return "MEAN_REVERTING"
    return "BALANCED"


def _score_regime_adaptive(
    *,
    last_close: float,
    ema9: float | None,
    ema21: float | None,
    ema50: float | None,
    ema200: float | None,
    hma20: float | None,
    rsi14: float | None,
    stoch_k: float | None,
    stoch_rsi: float | None,
    macd_hist: float | None,
    cci20: float | None,
    williams_r: float | None,
    roc12: float | None,
    bb_pct_b: float | None,
    adx14: float | None,
    plus_di14: float | None,
    minus_di14: float | None,
    aroon_osc: float | None,
    st_bias: int | None,
    choppiness14: float | None,
    zscore20: float | None,
    zscore50: float | None,
    linreg_slope20: float | None,
    hurst: float | None,
    bars_count: int,
) -> dict[str, Any]:
    """Compute regime-adaptive composite score (-100..+100), confidence, and top drivers."""
    regime_mode = _classify_regime_mode(adx14, choppiness14, hurst)

    if regime_mode == "TRENDING":
        weights = {
            "EMA_9": 6.0,
            "EMA_21": 8.0,
            "EMA_50": 11.0,
            "EMA_200": 12.0,
            "HMA_20": 10.0,
            "SUPERTREND_BIAS": 14.0,
            "MACD_HISTOGRAM": 11.0,
            "LINEAR_REG_SLOPE_20": 11.0,
            "DMI_SPREAD": 9.0,
            "AROON_OSCILLATOR": 6.0,
            "ROC_12": 6.0,
            "RSI_14": 4.0,
            "STOCH_K_14": 2.0,
            "ZSCORE_20": 2.0,
            "BB_PERCENT_B": 2.0,
            "WILLIAMS_R_14": 2.0,
            "CCI_20": 4.0,
        }
    elif regime_mode == "MEAN_REVERTING":
        weights = {
            "RSI_14": 15.0,
            "STOCH_K_14": 13.0,
            "STOCH_RSI_14": 10.0,
            "ZSCORE_20": 16.0,
            "ZSCORE_50": 8.0,
            "BB_PERCENT_B": 15.0,
            "WILLIAMS_R_14": 12.0,
            "CCI_20": 10.0,
            "EMA_21": 3.0,
            "EMA_50": 3.0,
            "EMA_200": 4.0,
            "HMA_20": 3.0,
            "SUPERTREND_BIAS": 3.0,
            "MACD_HISTOGRAM": 4.0,
            "LINEAR_REG_SLOPE_20": 3.0,
        }
    else:  # BALANCED
        weights = {
            "EMA_9": 5.0,
            "EMA_21": 7.0,
            "EMA_50": 9.0,
            "EMA_200": 10.0,
            "HMA_20": 8.0,
            "SUPERTREND_BIAS": 11.0,
            "MACD_HISTOGRAM": 9.0,
            "LINEAR_REG_SLOPE_20": 8.0,
            "DMI_SPREAD": 7.0,
            "AROON_OSCILLATOR": 5.0,
            "ROC_12": 5.0,
            "RSI_14": 8.0,
            "STOCH_K_14": 6.0,
            "ZSCORE_20": 7.0,
            "BB_PERCENT_B": 6.0,
            "WILLIAMS_R_14": 5.0,
            "CCI_20": 6.0,
        }

    factors: list[tuple[str, str, float, float | None, str]] = []

    def add_factor(key: str, name: str, vote: float | None, value: float | None, reason: str) -> None:
        w = weights.get(key, 0.0)
        if w <= 0.0 or vote is None:
            return
        clamped = max(-1.0, min(1.0, float(vote)))
        factors.append((key, name, w * clamped, value, reason))

    # Trend MA votes
    for key, name, ma_v in (
        ("EMA_9", "EMA (9)", ema9),
        ("EMA_21", "EMA (21)", ema21),
        ("EMA_50", "EMA (50)", ema50),
        ("EMA_200", "EMA (200)", ema200),
        ("HMA_20", "Hull MA (20)", hma20),
    ):
        if ma_v is not None:
            v = 1.0 if last_close > ma_v else (-1.0 if last_close < ma_v else 0.0)
            add_factor(key, name, v, ma_v, "Price above MA" if v > 0 else "Price below MA")

    if st_bias is not None:
        add_factor(
            "SUPERTREND_BIAS",
            "SuperTrend (10, 3.0)",
            float(st_bias),
            float(st_bias),
            "SuperTrend bullish" if st_bias > 0 else "SuperTrend bearish",
        )

    if macd_hist is not None:
        v = 1.0 if macd_hist > 0 else (-1.0 if macd_hist < 0 else 0.0)
        add_factor("MACD_HISTOGRAM", "MACD Histogram", v, macd_hist, "Positive MACD momentum" if v > 0 else "Negative MACD momentum")

    if linreg_slope20 is not None:
        v = 1.0 if linreg_slope20 > 0 else (-1.0 if linreg_slope20 < 0 else 0.0)
        add_factor("LINEAR_REG_SLOPE_20", "OLS Linear Reg Slope (20)", v, linreg_slope20, "Upward regression slope" if v > 0 else "Downward regression slope")

    if plus_di14 is not None and minus_di14 is not None:
        v = 1.0 if plus_di14 > minus_di14 else (-1.0 if minus_di14 > plus_di14 else 0.0)
        add_factor("DMI_SPREAD", "+DI / -DI Directional Spread", v, plus_di14 - minus_di14, "+DI > -DI" if v > 0 else "-DI > +DI")

    if aroon_osc is not None:
        v = max(-1.0, min(1.0, aroon_osc / 50.0))
        add_factor("AROON_OSCILLATOR", "Aroon Oscillator", v, aroon_osc, "Aroon bullish dominance" if v > 0 else "Aroon bearish dominance")

    if roc12 is not None:
        v = 1.0 if roc12 > 0 else (-1.0 if roc12 < 0 else 0.0)
        add_factor("ROC_12", "Rate of Change (12)", v, roc12, "Positive 12-bar ROC" if v > 0 else "Negative 12-bar ROC")

    # Oscillator votes adapt semantics by regime_mode
    if rsi14 is not None:
        if regime_mode == "TRENDING":
            v = 1.0 if rsi14 >= 55.0 else (-1.0 if rsi14 <= 45.0 else (rsi14 - 50.0) / 10.0)
            reason = "Bullish trend RSI momentum" if v > 0 else "Bearish trend RSI momentum"
        else:
            if rsi14 <= 30.0:
                v, reason = 1.0, "Oversold RSI mean-reversion buy"
            elif rsi14 >= 70.0:
                v, reason = -1.0, "Overbought RSI mean-reversion sell"
            elif rsi14 <= 40.0:
                v, reason = 0.5, "Lower RSI range support"
            elif rsi14 >= 60.0:
                v, reason = -0.5, "Upper RSI range resistance"
            else:
                v, reason = 0.0, "Neutral RSI zone"
        add_factor("RSI_14", "Wilder RSI (14)", v, rsi14, reason)

    if stoch_k is not None:
        if regime_mode == "TRENDING":
            v = 0.7 if stoch_k > 55.0 else (-0.7 if stoch_k < 45.0 else 0.0)
            reason = "Stochastic trend continuation"
        else:
            if stoch_k <= 20.0:
                v, reason = 1.0, "Stochastic oversold reversal"
            elif stoch_k >= 80.0:
                v, reason = -1.0, "Stochastic overbought reversal"
            elif stoch_k <= 35.0:
                v, reason = 0.4, "Stochastic lower zone"
            elif stoch_k >= 65.0:
                v, reason = -0.4, "Stochastic upper zone"
            else:
                v, reason = 0.0, "Neutral Stochastic"
        add_factor("STOCH_K_14", "Stochastic %K (14)", v, stoch_k, reason)

    if stoch_rsi is not None:
        if stoch_rsi <= 20.0:
            v, reason = 1.0, "Stoch RSI oversold"
        elif stoch_rsi >= 80.0:
            v, reason = -1.0, "Stoch RSI overbought"
        else:
            v, reason = 0.0, "Neutral Stoch RSI"
        add_factor("STOCH_RSI_14", "Stochastic RSI (14)", v, stoch_rsi, reason)

    if zscore20 is not None:
        if regime_mode == "TRENDING":
            v = max(-1.0, min(1.0, zscore20 / 2.0))
            reason = "Positive Z-score trend push" if v > 0 else "Negative Z-score trend push"
        else:
            # Contrarian mean-reversion: negative z-score -> buy, positive -> sell
            v = max(-1.0, min(1.0, -zscore20 / 1.8))
            reason = "Below-mean Z-score reversion buy" if v > 0 else "Above-mean Z-score reversion sell"
        add_factor("ZSCORE_20", "Mean-Reversion Z-Score (20)", v, zscore20, reason)

    if zscore50 is not None:
        v = max(-1.0, min(1.0, -zscore50 / 2.0))
        add_factor("ZSCORE_50", "Mean-Reversion Z-Score (50)", v, zscore50, "50-bar mean reversion")

    if bb_pct_b is not None:
        if regime_mode == "TRENDING":
            v = 0.8 if bb_pct_b > 0.6 else (-0.8 if bb_pct_b < 0.4 else 0.0)
            reason = "Upper Bollinger band momentum" if v > 0 else "Lower Bollinger band momentum"
        else:
            v = max(-1.0, min(1.0, (0.5 - bb_pct_b) * 2.2))
            reason = "Near lower Bollinger band" if v > 0 else "Near upper Bollinger band"
        add_factor("BB_PERCENT_B", "Bollinger %B", v, bb_pct_b, reason)

    if williams_r is not None:
        if williams_r <= -80.0:
            v, reason = 1.0, "Williams %R oversold"
        elif williams_r >= -20.0:
            v, reason = -1.0, "Williams %R overbought"
        else:
            v, reason = (-50.0 - williams_r) / 50.0, "Williams %R mid-range"
        add_factor("WILLIAMS_R_14", "Williams %R (14)", v, williams_r, reason)

    if cci20 is not None:
        if regime_mode == "MEAN_REVERTING":
            if cci20 <= -100.0:
                v, reason = 1.0, "CCI oversold mean-reversion"
            elif cci20 >= 100.0:
                v, reason = -1.0, "CCI overbought mean-reversion"
            else:
                v, reason = 0.0, "Neutral CCI"
        else:
            if cci20 >= 100.0:
                v, reason = 1.0, "CCI bullish breakout"
            elif cci20 <= -100.0:
                v, reason = -1.0, "CCI bearish breakdown"
            else:
                v, reason = cci20 / 150.0, "CCI directional drift"
        add_factor("CCI_20", "Commodity Channel Index (20)", v, cci20, reason)

    total_weight = sum(weights[k] for k, _, _, _, _ in factors)
    raw_sum = sum(contrib for _, _, contrib, _, _ in factors)
    composite_score = (raw_sum / total_weight) * 100.0 if total_weight > 0 else 0.0
    composite_score = max(-100.0, min(100.0, composite_score))

    # Confidence combines directional agreement across active factors + sample sufficiency
    abs_contrib_sum = sum(abs(c) for _, _, c, _, _ in factors)
    agreement = (abs(raw_sum) / abs_contrib_sum) if abs_contrib_sum > 1e-9 else 0.0
    sample_factor = min(1.0, max(0.4, bars_count / 200.0))
    magnitude_factor = min(1.0, abs(composite_score) / 65.0)
    confidence_pct = round(
        max(5.0, min(99.0, (0.55 * agreement + 0.45 * magnitude_factor) * sample_factor * 100.0)),
        1,
    )

    bull_drivers = sorted(
        [
            {
                "key": k,
                "name": nm,
                "contribution": round((c / total_weight) * 100.0, 2) if total_weight > 0 else 0.0,
                "value": _safe_round(val, 4),
                "reason": rsn,
            }
            for k, nm, c, val, rsn in factors
            if c > 0.01
        ],
        key=lambda d: d["contribution"],
        reverse=True,
    )[:5]

    bear_drivers = sorted(
        [
            {
                "key": k,
                "name": nm,
                "contribution": round((c / total_weight) * 100.0, 2) if total_weight > 0 else 0.0,
                "value": _safe_round(val, 4),
                "reason": rsn,
            }
            for k, nm, c, val, rsn in factors
            if c < -0.01
        ],
        key=lambda d: d["contribution"],
    )[:5]

    if composite_score >= 45.0:
        verdict = "STRONG BUY"
    elif composite_score >= 15.0:
        verdict = "BUY"
    elif composite_score <= -45.0:
        verdict = "STRONG SELL"
    elif composite_score <= -15.0:
        verdict = "SELL"
    else:
        verdict = "NEUTRAL"

    if regime_mode == "TRENDING":
        regime_label = (
            "Trending Bullish"
            if composite_score >= 0
            else "Trending Bearish"
        )
    elif regime_mode == "MEAN_REVERTING":
        regime_label = "Mean-Reverting / Choppy Range"
    else:
        regime_label = "Transitional / Balanced"

    return {
        "regime_mode": regime_mode,
        "regime": regime_label,
        "composite_score": composite_score,
        "signal": verdict,
        "confidence_pct": confidence_pct,
        "top_bullish_drivers": bull_drivers,
        "top_bearish_drivers": bear_drivers,
    }


def compute_market_structure(
    candles: list[dict[str, Any]],
    atr_safe: float,
    pivot_s1: float,
    pivot_r1: float,
    price_dec: int = 2,
) -> dict[str, Any]:
    """Detect 5-bar fractal Swing High/Low, BOS, CHoCH, active FVGs, and ATR distance to S/R."""
    n = len(candles)
    highs = [float(c["high"]) for c in candles]
    lows = [float(c["low"]) for c in candles]
    closes = [float(c["close"]) for c in candles]
    times = [int(c["time"]) for c in candles]
    last_close = closes[-1]

    swing_highs: list[dict[str, Any]] = []
    swing_lows: list[dict[str, Any]] = []
    for i in range(2, n - 2):
        if (
            highs[i] > highs[i - 1]
            and highs[i] >= highs[i - 2]
            and highs[i] > highs[i + 1]
            and highs[i] >= highs[i + 2]
        ):
            swing_highs.append({"index": i, "time": times[i], "price": _safe_round(highs[i], price_dec)})
        if (
            lows[i] < lows[i - 1]
            and lows[i] <= lows[i - 2]
            and lows[i] < lows[i + 1]
            and lows[i] <= lows[i + 2]
        ):
            swing_lows.append({"index": i, "time": times[i], "price": _safe_round(lows[i], price_dec)})

    # Determine structural trend from last two swing highs & lows
    structure_bias = "RANGING"
    if len(swing_highs) >= 2 and len(swing_lows) >= 2:
        hh = swing_highs[-1]["price"] > swing_highs[-2]["price"]
        hl = swing_lows[-1]["price"] > swing_lows[-2]["price"]
        lh = swing_highs[-1]["price"] < swing_highs[-2]["price"]
        ll = swing_lows[-1]["price"] < swing_lows[-2]["price"]
        if hh and hl:
            structure_bias = "BULLISH"
        elif lh and ll:
            structure_bias = "BEARISH"
        elif hh or hl:
            structure_bias = "BULLISH_TILT"
        elif lh or ll:
            structure_bias = "BEARISH_TILT"

    # Detect most recent Break of Structure (BOS) or Change of Character (CHoCH)
    latest_event: dict[str, Any] = {
        "event": "NONE",
        "direction": "NEUTRAL",
        "broken_level": None,
        "bar_time": None,
        "bars_ago": None,
    }
    if swing_highs and swing_lows:
        sh_by_idx = {s["index"]: s for s in swing_highs}
        sl_by_idx = {s["index"]: s for s in swing_lows}
        active_sh: float | None = None
        active_sl: float | None = None
        trend_state = "NEUTRAL"

        for i in range(n):
            # A 5-bar fractal at i-2 becomes confirmed at bar i
            if (i - 2) in sh_by_idx:
                active_sh = float(sh_by_idx[i - 2]["price"])
            if (i - 2) in sl_by_idx:
                active_sl = float(sl_by_idx[i - 2]["price"])

            if active_sh is not None and closes[i] > active_sh:
                ev_type = "CHoCH" if trend_state == "BEARISH" else "BOS"
                trend_state = "BULLISH"
                latest_event = {
                    "event": ev_type,
                    "direction": "BULLISH",
                    "broken_level": _safe_round(active_sh, price_dec),
                    "bar_time": times[i],
                    "bars_ago": (n - 1) - i,
                }
                active_sh = None
            elif active_sl is not None and closes[i] < active_sl:
                ev_type = "CHoCH" if trend_state == "BULLISH" else "BOS"
                trend_state = "BEARISH"
                latest_event = {
                    "event": ev_type,
                    "direction": "BEARISH",
                    "broken_level": _safe_round(active_sl, price_dec),
                    "bar_time": times[i],
                    "bars_ago": (n - 1) - i,
                }
                active_sl = None

    # Active (unmitigated) Fair Value Gaps (FVG) over recent 120 bars
    active_bull_fvgs: list[dict[str, Any]] = []
    active_bear_fvgs: list[dict[str, Any]] = []
    scan_start = max(2, n - 120)
    for i in range(scan_start, n):
        # Bullish FVG: candle[i].low > candle[i-2].high
        if lows[i] > highs[i - 2]:
            gap_low = highs[i - 2]
            gap_high = lows[i]
            # Unmitigated if no subsequent bar traded down through gap_low
            mitigated = any(lows[j] <= gap_low for j in range(i + 1, n))
            if not mitigated:
                mid = (gap_low + gap_high) / 2.0
                active_bull_fvgs.append(
                    {
                        "direction": "BULLISH",
                        "low": _safe_round(gap_low, price_dec),
                        "high": _safe_round(gap_high, price_dec),
                        "midpoint": _safe_round(mid, price_dec),
                        "distance_atr": _safe_round(abs(last_close - mid) / atr_safe, 2),
                        "time": times[i],
                    }
                )
        # Bearish FVG: candle[i].high < candle[i-2].low
        if highs[i] < lows[i - 2]:
            gap_low = highs[i]
            gap_high = lows[i - 2]
            mitigated = any(highs[j] >= gap_high for j in range(i + 1, n))
            if not mitigated:
                mid = (gap_low + gap_high) / 2.0
                active_bear_fvgs.append(
                    {
                        "direction": "BEARISH",
                        "low": _safe_round(gap_low, price_dec),
                        "high": _safe_round(gap_high, price_dec),
                        "midpoint": _safe_round(mid, price_dec),
                        "distance_atr": _safe_round(abs(last_close - mid) / atr_safe, 2),
                        "time": times[i],
                    }
                )

    all_active_fvgs = active_bull_fvgs + active_bear_fvgs
    nearest_fvg = (
        min(all_active_fvgs, key=lambda g: g["distance_atr"] if g["distance_atr"] is not None else 9999.0)
        if all_active_fvgs
        else None
    )

    # Structural Support & Resistance Walls (fractal swings + broken BOS S/R flips; pivots only as fallback)
    support_candidates = [float(s["price"]) for s in swing_lows if float(s["price"]) < last_close]
    if (
        latest_event.get("direction") == "BULLISH"
        and latest_event.get("broken_level") is not None
        and float(latest_event["broken_level"]) < last_close
    ):
        support_candidates.append(float(latest_event["broken_level"]))
    if not support_candidates and pivot_s1 < last_close:
        support_candidates.append(float(pivot_s1))
    support_candidates.sort(reverse=True)
    support_walls: list[float] = []
    for lvl in support_candidates:
        if not support_walls or abs(support_walls[-1] - lvl) >= 0.40 * max(atr_safe, 1e-9):
            support_walls.append(_safe_round(lvl, price_dec) or lvl)
    nearest_support = support_walls[0] if support_walls else min(lows[-min(50, n) :])

    resistance_candidates = [float(s["price"]) for s in swing_highs if float(s["price"]) > last_close]
    if (
        latest_event.get("direction") == "BEARISH"
        and latest_event.get("broken_level") is not None
        and float(latest_event["broken_level"]) > last_close
    ):
        resistance_candidates.append(float(latest_event["broken_level"]))
    if not resistance_candidates and pivot_r1 > last_close:
        resistance_candidates.append(float(pivot_r1))
    resistance_candidates.sort()
    resistance_walls: list[float] = []
    for lvl in resistance_candidates:
        if not resistance_walls or abs(lvl - resistance_walls[-1]) >= 0.40 * max(atr_safe, 1e-9):
            resistance_walls.append(_safe_round(lvl, price_dec) or lvl)
    nearest_resistance = resistance_walls[0] if resistance_walls else max(highs[-min(50, n) :])

    dist_sup_atr = max(0.0, (last_close - nearest_support) / atr_safe) if atr_safe > 0 else 0.0
    dist_res_atr = max(0.0, (nearest_resistance - last_close) / atr_safe) if atr_safe > 0 else 0.0

    return {
        "structure_bias": structure_bias,
        "latest_bos_choch": latest_event,
        "recent_swing_highs": swing_highs[-5:],
        "recent_swing_lows": swing_lows[-5:],
        "support_walls": support_walls[:5],
        "resistance_walls": resistance_walls[:5],
        "active_fvg_count": len(all_active_fvgs),
        "nearest_active_fvg": nearest_fvg,
        "nearest_bullish_fvg": active_bull_fvgs[-1] if active_bull_fvgs else None,
        "nearest_bearish_fvg": active_bear_fvgs[-1] if active_bear_fvgs else None,
        "nearest_support": _safe_round(nearest_support, price_dec),
        "nearest_resistance": _safe_round(nearest_resistance, price_dec),
        "distance_to_support_atr": _safe_round(dist_sup_atr, 2),
        "distance_to_resistance_atr": _safe_round(dist_res_atr, 2),
    }


def _evaluate_trade_gate(
    highs: list[float],
    lows: list[float],
    closes: list[float],
    idx: int,
    atr14: float | None,
    atr50: float | None,
    ema21: float | None,
    rsi14: float | None,
    zscore20: float | None,
    composite_score: float,
    confidence_pct: float,
    raw_signal: str,
) -> dict[str, Any]:
    """Causal Anti-Chase / Exhaustion & Volatility Shock gate (Quant Bot v3).

    Prevents market-chasing after parabolic news spikes (e.g. FOMC/CPI) and flags
    abnormal volatility regimes where tight ATR stops are routinely swept.
    """
    atr_safe = atr14 if (atr14 is not None and atr14 > 0) else max(closes[idx] * 0.002, 1e-6)
    last_range_atr = (highs[idx] - lows[idx]) / atr_safe

    imp3 = ((closes[idx] - closes[idx - 3]) / atr_safe) if idx >= 3 else 0.0
    imp4 = ((closes[idx] - closes[idx - 4]) / atr_safe) if idx >= 4 else imp3
    impulse_atr = imp4 if abs(imp4) >= abs(imp3) else imp3

    vol_shock_ratio = (
        (atr_safe / atr50) if (atr50 is not None and atr50 > 1e-9) else 1.0
    )
    dist_ema21_atr = (
        ((closes[idx] - ema21) / atr_safe) if ema21 is not None else 0.0
    )

    reasons: list[str] = []
    # Priority 1: Volatility Shock / Parabolic News Climax -> NO_TRADE
    is_vol_shock = False
    if last_range_atr >= 2.5:
        is_vol_shock = True
        reasons.append(f"Last closed bar range is {last_range_atr:.2f}x ATR (>=2.5x shock threshold)")
    if vol_shock_ratio >= 1.75:
        is_vol_shock = True
        reasons.append(f"ATR14/ATR50 volatility expansion ratio is {vol_shock_ratio:.2f}x (>=1.75x shock)")
    if abs(impulse_atr) >= 3.2:
        is_vol_shock = True
        reasons.append(f"3-4 bar parabolic impulse is {impulse_atr:+.2f}x ATR (>=3.2x climax)")

    if is_vol_shock:
        return {
            "status": "NO_TRADE_VOLATILITY_SHOCK",
            "allow_market_entry": False,
            "effective_signal": "NO_TRADE (VOLATILITY_SHOCK)",
            "raw_signal": raw_signal,
            "impulse_3_4_bar_atr": _safe_round(impulse_atr, 2),
            "last_bar_range_atr": _safe_round(last_range_atr, 2),
            "vol_shock_ratio": _safe_round(vol_shock_ratio, 2),
            "dist_ema21_atr": _safe_round(dist_ema21_atr, 2),
            "reasons": reasons,
            "action_guidance": "Stand aside until volatility normalizes (<1.5x ATR bars); do not chase post-news spikes.",
        }

    # Priority 2: Anti-Chase / Overextension -> WAIT_PULLBACK
    is_bull_dir = composite_score >= 15.0
    is_bear_dir = composite_score <= -15.0
    chase_reasons: list[str] = []
    if is_bull_dir:
        if impulse_atr >= 2.0:
            chase_reasons.append(f"Bullish 3-4 bar surge +{impulse_atr:.2f}x ATR (>=2.0x)")
        if dist_ema21_atr >= 1.8:
            chase_reasons.append(f"Price extended +{dist_ema21_atr:.2f}x ATR above EMA21 (>=1.8x)")
        if (zscore20 is not None and zscore20 >= 2.0) and (rsi14 is not None and rsi14 >= 72.0):
            chase_reasons.append(f"Climax overbought (Z-Score {zscore20:.2f}, RSI {rsi14:.1f})")
    elif is_bear_dir:
        if impulse_atr <= -2.0:
            chase_reasons.append(f"Bearish 3-4 bar drop {impulse_atr:.2f}x ATR (<=-2.0x)")
        if dist_ema21_atr <= -1.8:
            chase_reasons.append(f"Price extended {dist_ema21_atr:.2f}x ATR below EMA21 (<=-1.8x)")
        if (zscore20 is not None and zscore20 <= -2.0) and (rsi14 is not None and rsi14 <= 28.0):
            chase_reasons.append(f"Climax oversold (Z-Score {zscore20:.2f}, RSI {rsi14:.1f})")

    if chase_reasons:
        dir_label = "BULLISH" if is_bull_dir else "BEARISH"
        return {
            "status": "WAIT_PULLBACK",
            "allow_market_entry": False,
            "effective_signal": f"WAIT_PULLBACK ({dir_label})",
            "raw_signal": raw_signal,
            "impulse_3_4_bar_atr": _safe_round(impulse_atr, 2),
            "last_bar_range_atr": _safe_round(last_range_atr, 2),
            "vol_shock_ratio": _safe_round(vol_shock_ratio, 2),
            "dist_ema21_atr": _safe_round(dist_ema21_atr, 2),
            "reasons": chase_reasons,
            "action_guidance": "Do NOT enter at market; wait for a pullback into sniper_execution_plan.entry_zone on a closed candle.",
        }

    # Priority 3: Low Conviction / Neutral Chop -> NO_TRADE_LOW_CONVICTION
    if abs(composite_score) < 15.0 or confidence_pct < 25.0:
        return {
            "status": "NO_TRADE_LOW_CONVICTION",
            "allow_market_entry": False,
            "effective_signal": "NEUTRAL",
            "raw_signal": raw_signal,
            "impulse_3_4_bar_atr": _safe_round(impulse_atr, 2),
            "last_bar_range_atr": _safe_round(last_range_atr, 2),
            "vol_shock_ratio": _safe_round(vol_shock_ratio, 2),
            "dist_ema21_atr": _safe_round(dist_ema21_atr, 2),
            "reasons": [
                f"Low directional conviction (score {composite_score:+.1f}, confidence {confidence_pct:.1f}%)"
            ],
            "action_guidance": "No valid edge; stay flat until directional alignment and confidence >= 25%.",
        }

    return {
        "status": "CLEAR",
        "allow_market_entry": True,
        "effective_signal": raw_signal,
        "raw_signal": raw_signal,
        "impulse_3_4_bar_atr": _safe_round(impulse_atr, 2),
        "last_bar_range_atr": _safe_round(last_range_atr, 2),
        "vol_shock_ratio": _safe_round(vol_shock_ratio, 2),
        "dist_ema21_atr": _safe_round(dist_ema21_atr, 2),
        "reasons": ["Closed-bar momentum, distance to EMA21, and volatility within normal institutional bounds."],
        "action_guidance": "Gate CLEAR on closed bar; prefer limit fill near sniper_execution_plan.entry_zone with structural_stop_loss.",
    }


def _detect_sniper_wick_snr_setup(
    candles: list[dict[str, Any]],
    market_structure: dict[str, Any],
    volume_profile: dict[str, Any] | None,
    kalman_info: dict[str, Any],
    garch_info: dict[str, Any],
    trade_gate: dict[str, Any],
    market_unit: float,
    price_dec: int = 2,
) -> dict[str, Any]:
    """Detect a formed ('jadi dulu!') Sniper Wick Rejection or Engulfing directly at a Math SnR Wall.

    Uses verified Gaussian KDE multi-touch zones, structural S/R walls, 20-bar swings, and
    Volume/Effort Profile walls (VPOC/VAH/VAL/HVN). Requires non-shock GARCH, non-climax impulse,
    non-opposing Kalman velocity, and non-opposing Volume Order-Flow Absorption.
    """
    none_res: dict[str, Any] = {
        "triggered": False,
        "bias": None,
        "trigger_type": None,
        "wall_price": None,
        "wick_extreme": None,
        "reason": None,
    }
    if not candles or len(candles) < 20 or market_unit <= 0:
        return none_res
    if str(garch_info.get("garch_regime") or "") == "VOLATILITY_SHOCK":
        return none_res

    imp = abs(float(trade_gate.get("impulse_3_4_bar_atr") or 0.0))
    if imp >= 2.30:
        return none_res

    b1, b2 = candles[-2], candles[-1]
    o2, h2, l2, c2 = float(b2["open"]), float(b2["high"]), float(b2["low"]), float(b2["close"])
    o1, h1, l1, c1 = float(b1["open"]), float(b1["high"]), float(b1["low"]), float(b1["close"])
    rng2 = max(h2 - l2, 1e-9)
    body2 = c2 - o2
    up_w2 = h2 - max(o2, c2)
    dn_w2 = min(o2, c2) - l2
    clv2 = ((c2 - l2) - (h2 - c2)) / rng2
    unit = float(market_unit)

    vp = volume_profile if isinstance(volume_profile, dict) and volume_profile.get("available") else {}
    sup_walls: list[float] = []
    res_walls: list[float] = []
    for z in (market_structure.get("kde_support_zones") or []):
        sup_walls.append(float(z["price"]))
    for z in (market_structure.get("kde_resistance_zones") or []):
        res_walls.append(float(z["price"]))
    for w in (market_structure.get("support_walls") or []):
        sup_walls.append(float(w))
    for w in (market_structure.get("resistance_walls") or []):
        res_walls.append(float(w))
    for s in (market_structure.get("recent_swing_lows") or [])[-5:]:
        sup_walls.append(float(s["price"]))
    for s in (market_structure.get("recent_swing_highs") or [])[-5:]:
        res_walls.append(float(s["price"]))
    for k in ("vpoc", "val"):
        if vp.get(k) is not None:
            sup_walls.append(float(vp[k]))
    for k in ("vpoc", "vah"):
        if vp.get(k) is not None:
            res_walls.append(float(vp[k]))
    for w in (vp.get("hvn_support_walls") or []):
        sup_walls.append(float(w))
    for w in (vp.get("hvn_resistance_walls") or []):
        res_walls.append(float(w))
    sup_walls.append(min(float(x["low"]) for x in candles[-20:-1]))
    res_walls.append(max(float(x["high"]) for x in candles[-20:-1]))

    near_sup = [w for w in sup_walls if (l2 - 0.35 * unit) <= w <= (min(o2, c2) + 0.35 * unit)]
    near_res = [w for w in res_walls if (max(o2, c2) - 0.35 * unit) <= w <= (h2 + 0.35 * unit)]

    long_pin = (dn_w2 >= 0.44 * rng2 and dn_w2 >= 0.32 * unit and clv2 >= 0.18 and body2 >= -0.08 * unit)
    long_eng = (body2 >= 0.42 * unit and clv2 >= 0.40 and c2 > max(o1, c1) and l2 <= l1 + 0.18 * unit)
    short_pin = (up_w2 >= 0.44 * rng2 and up_w2 >= 0.32 * unit and clv2 <= -0.18 and body2 <= 0.08 * unit)
    short_eng = (body2 <= -0.42 * unit and clv2 <= -0.40 and c2 < min(o1, c1) and h2 >= h1 - 0.18 * unit)

    kv = float(kalman_info.get("kalman_velocity_atr") or 0.0)
    d5 = float(vp.get("delta_5bar") or 0.0)
    rvol = float(vp.get("rvol_ratio") or 1.0)

    # Check LONG sniper rejection at Support wall
    if near_sup and (long_pin or long_eng) and kv >= -0.01 and not (d5 <= -0.40 and rvol >= 1.20):
        wick_ext = min(l2, l1) if (l1 < l2 and (l2 - l1) <= 0.45 * unit) else l2
        if (c2 - wick_ext) <= 1.35 * unit:
            wall_px = max(near_sup)
            trig = "SNIPER_WICK_PINBAR" if long_pin else "SNIPER_WALL_ENGULF"
            return {
                "triggered": True,
                "bias": "LONG",
                "trigger_type": trig,
                "wall_price": _safe_round(wall_px, price_dec),
                "wick_extreme": _safe_round(wick_ext, price_dec),
                "reason": f"{trig} at Support {_safe_round(wall_px, price_dec)} (wick {dn_w2/unit:.2f}u, CLV {clv2:+.2f})",
            }

    # Check SHORT sniper rejection at Resistance wall
    if near_res and (short_pin or short_eng) and kv <= 0.01 and not (d5 >= 0.40 and rvol >= 1.20):
        wick_ext = max(h2, h1) if (h1 > h2 and (h1 - h2) <= 0.45 * unit) else h2
        if (wick_ext - c2) <= 1.35 * unit:
            wall_px = min(near_res)
            trig = "SNIPER_WICK_PINBAR" if short_pin else "SNIPER_WALL_ENGULF"
            return {
                "triggered": True,
                "bias": "SHORT",
                "trigger_type": trig,
                "wall_price": _safe_round(wall_px, price_dec),
                "wick_extreme": _safe_round(wick_ext, price_dec),
                "reason": f"{trig} at Resistance {_safe_round(wall_px, price_dec)} (wick {up_w2/unit:.2f}u, CLV {clv2:+.2f})",
            }

    return none_res


def _build_sniper_execution_plan(
    timeframe: str,
    bias: str,
    last_close: float,
    highs: list[float],
    lows: list[float],
    ema21: float | None,
    atr_safe: float,
    market_structure: dict[str, Any],
    price_dec: int,
    trade_gate_status: str,
    kalman_fair_value: float | None = None,
    garch_sigma_1bar: float | None = None,
    symbol: str = "XAUUSD",
    volume_profile: dict[str, Any] | None = None,
    regime_mode: str = "BALANCED",
    sniper_wick_setup: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build v6.0 Sniper Wick & Wall-to-Wall Entry + Tight SL Plan.

    Anchors SL tightly right behind the rejection wick / nearest SnR wall + disciplined GARCH
    noise buffer (0.90-1.45u non-BTC, 0.95-1.55u BTC) so 1 SL never wipes out 3 wins.
    """
    recent_w = min(12, len(highs))
    imp_high = max(highs[-recent_w:])
    imp_low = min(lows[-recent_w:])
    imp_mid = (imp_high + imp_low) / 2.0

    is_long = bias == "LONG"
    is_btc = symbol.upper() == "BTCUSD"
    reg = str(regime_mode or "BALANCED").upper()
    is_trending = reg == "TRENDING"
    is_mean_rev = reg == "MEAN_REVERTING"

    # Dynamic Market-Adaptive Scale: GARCH(1,1) 1-bar conditional vol blended with realized median bar range
    rng_w = min(20, len(highs))
    bar_ranges = sorted(max(float(highs[-k]) - float(lows[-k]), 0.0) for k in range(1, rng_w + 1))
    med_rng = bar_ranges[len(bar_ranges) // 2] if bar_ranges else atr_safe
    garch_1bar_px = (
        float(last_close) * float(garch_sigma_1bar)
        if (garch_sigma_1bar is not None and garch_sigma_1bar > 0)
        else 0.0
    )
    if garch_1bar_px > 0 and med_rng > 0:
        market_unit = max(0.55 * atr_safe, min(1.45 * atr_safe, 0.55 * garch_1bar_px + 0.45 * med_rng))
    elif med_rng > 0:
        market_unit = max(0.60 * atr_safe, min(1.40 * atr_safe, med_rng))
    else:
        market_unit = atr_safe

    vp = volume_profile if isinstance(volume_profile, dict) and volume_profile.get("available") else {}
    anchor_sources: list[tuple[float, str]] = []

    # Regime-Adaptive Anti-Sweep Wall Buffer & Disciplined Outlier SL Bounds (v6.2 High-WR)
    garch_buf = garch_1bar_px * (1.05 if is_trending else 0.85) if garch_1bar_px > 0 else 0.0
    min_buf_mult = 0.45 if is_mean_rev else (0.50 if is_btc else 0.58)
    wall_buf = max(min_buf_mult * market_unit, min(1.25 * market_unit, garch_buf))
    if is_btc:
        sl_min_mult, sl_max_mult = (1.15, 1.90) if is_mean_rev else (1.35, 2.00)
    elif is_mean_rev:
        sl_min_mult, sl_max_mult = (1.15, 1.95)
    else:
        sl_min_mult, sl_max_mult = (1.45, 2.05)

    # Regime-Adaptive MARKET_NOW reach: wider in TRENDING so confirmed Gold/BTC moves don't get left behind!
    now_reach_unit = 1.15 if is_trending else (0.60 if is_mean_rev else 0.85)
    now_headroom_min = 0.65 if is_trending else 0.60

    bos = market_structure.get("latest_bos_choch") or {}
    bos_dir = str(bos.get("direction") or "")
    bos_lvl = bos.get("broken_level")

    real_wall_price: float | None = None
    real_wall_source: str | None = None
    dist_to_real_wall_atr: float | None = None
    wall_touched_recent: bool = False

    if is_long:
        real_walls: list[tuple[float, str]] = []
        for z in market_structure.get("kde_support_zones") or []:
            fl = float(z["price"])
            if (last_close - 2.2 * market_unit) <= fl <= (last_close + 0.15 * market_unit):
                real_walls.append((fl, "TEMBOK_KDE_SUPPORT"))
                anchor_sources.append((fl, "TEMBOK_KDE_SUPPORT"))
        for lvl in market_structure.get("support_walls") or []:
            fl = float(lvl)
            if (last_close - 2.2 * market_unit) <= fl <= (last_close + 0.15 * market_unit):
                real_walls.append((fl, "TEMBOK_SUPPORT_SNR"))
            if (last_close - 2.8 * market_unit) <= fl <= (last_close + 0.15 * market_unit):
                anchor_sources.append((fl, "TEMBOK_SUPPORT_SNR"))

        # Institutional Volume / Effort Profile Support Walls (VPOC, VAL, HVN)
        for vp_key, vp_lbl in (("vpoc", "TEMBOK_VPOC_VOLUME_SNR"), ("val", "TEMBOK_VAL_VOLUME_SNR")):
            vl = vp.get(vp_key)
            if vl is not None:
                fv = float(vl)
                if (last_close - 2.2 * market_unit) <= fv <= (last_close + 0.15 * market_unit):
                    real_walls.append((fv, vp_lbl))
                if (last_close - 2.8 * market_unit) <= fv <= (last_close + 0.15 * market_unit):
                    anchor_sources.append((fv, vp_lbl))
        for hlvl in vp.get("hvn_support_walls") or []:
            fh = float(hlvl)
            if (last_close - 2.2 * market_unit) <= fh <= (last_close + 0.15 * market_unit):
                real_walls.append((fh, "TEMBOK_HVN_VOLUME_WALL"))
            if (last_close - 2.8 * market_unit) <= fh <= (last_close + 0.15 * market_unit):
                anchor_sources.append((fh, "TEMBOK_HVN_VOLUME_WALL"))

        if bos_dir == "BULLISH" and bos_lvl is not None:
            bl = float(bos_lvl)
            if (last_close - 2.2 * market_unit) <= bl <= (last_close + 0.15 * market_unit):
                real_walls.append((bl, "BOS_SR_FLIP_SUPPORT"))
            if (last_close - 2.5 * market_unit) <= bl <= (last_close + 0.15 * market_unit):
                anchor_sources.append((bl, "BOS_SR_FLIP_SUPPORT"))

        # Secondary structural anchors (only used if no real wall nearby, never override real SnR wall telemetry)
        bull_fvg = market_structure.get("nearest_bullish_fvg")
        if isinstance(bull_fvg, dict):
            fvg_top = float(bull_fvg["high"])
            fvg_mid = (float(bull_fvg["low"]) + fvg_top) / 2.0
            if (last_close - 2.8 * market_unit) <= fvg_mid <= (last_close + 0.15 * market_unit):
                anchor_sources.append((min(last_close, fvg_top), "ACTIVE_BULLISH_FVG"))

        if ema21 is not None and (last_close - 2.5 * market_unit) <= ema21 <= (last_close + 0.15 * market_unit):
            anchor_sources.append((ema21, "EMA21_DYNAMIC_SNR"))

        if (last_close - 2.5 * market_unit) <= imp_mid < last_close:
            anchor_sources.append((imp_mid, "IMPULSE_50PCT_FIB"))

        if real_walls:
            real_wall_price, real_wall_source = max(real_walls, key=lambda x: x[0])
            dist_to_real_wall_atr = (last_close - real_wall_price) / market_unit
            recent_lo = min(float(lows[-1]), float(lows[-2]) if len(lows) >= 2 else float(lows[-1]))
            wall_touched_recent = (recent_lo <= real_wall_price + 0.25 * market_unit) and (
                last_close >= real_wall_price - 0.15 * market_unit
            )

        if real_walls and not is_btc:
            # On FX/XAUUSD, anchor strictly to the nearest VERIFIED real SnR wall so entry zones are crystal-clear!
            anchor, anchor_label = real_wall_price, str(real_wall_source)
        elif anchor_sources:
            # Nearest real SnR / Volume Support wall at or below current close -> minimal float
            anchor, anchor_label = max(anchor_sources, key=lambda x: x[0])
        elif kalman_fair_value is not None and (last_close - 2.0 * market_unit) <= kalman_fair_value <= last_close:
            anchor = float(kalman_fair_value)
            anchor_label = "KALMAN_FAIR_VALUE"
        else:
            anchor = last_close - 0.50 * market_unit
            anchor_label = "MARKET_RHYTHM_WALL"

        dist_to_wall_atr = (last_close - anchor) / market_unit
        zone_high = min(last_close, anchor + 0.20 * market_unit)
        zone_low = min(zone_high, anchor - 0.20 * market_unit)
        preferred_entry = (zone_low + zone_high) / 2.0

        opp_walls_live = [
            float(w) for w in (market_structure.get("resistance_walls") or []) if float(w) > last_close + 0.38 * market_unit
        ]
        nr = market_structure.get("nearest_resistance")
        if nr is not None and float(nr) > last_close + 0.38 * market_unit:
            opp_walls_live.append(float(nr))
        vah = vp.get("vah")
        if vah is not None and float(vah) > last_close + 0.38 * market_unit:
            opp_walls_live.append(float(vah))
        live_headroom_atr = (
            (min(opp_walls_live) - last_close) / market_unit if opp_walls_live else 2.5
        )

        # Market-Sync Entry Decision (strictly honors trade_gate — never bypasses NO_TRADE!)
        if trade_gate_status.startswith("NO_TRADE"):
            recommended_entry_mode = "NO_ORDER"
            entry_active = preferred_entry
        elif (
            trade_gate_status in {"CLEAR", "WAIT_PULLBACK"}
            and -0.25 <= dist_to_wall_atr <= now_reach_unit
            and live_headroom_atr >= now_headroom_min
        ):
            recommended_entry_mode = "MARKET_NOW"
            entry_active = last_close
        else:
            recommended_entry_mode = "LIMIT_PULLBACK"
            # Keep sniper limit ultra-tight (<= 0.30 unit) so it fills cleanly or cancels fast
            max_pullback = last_close - 0.30 * market_unit
            preferred_entry = max(preferred_entry, max_pullback)
            zone_high = min(last_close, max(zone_high, preferred_entry + 0.10 * market_unit))
            zone_low = min(zone_high, preferred_entry - 0.12 * market_unit)
            entry_active = preferred_entry

        opp_walls_entry = [
            float(w) for w in (market_structure.get("resistance_walls") or []) if float(w) > entry_active + 0.35 * market_unit
        ]
        if nr is not None and float(nr) > entry_active + 0.35 * market_unit:
            opp_walls_entry.append(float(nr))
        if vah is not None and float(vah) > entry_active + 0.35 * market_unit:
            opp_walls_entry.append(float(vah))
        headroom_atr = (
            (min(opp_walls_entry) - entry_active) / market_unit if opp_walls_entry else 2.5
        )

        sl_ref = min(entry_active, anchor)
        origin_walls = [
            float(s["price"])
            for s in (market_structure.get("recent_swing_lows") or [])
            if float(s["price"]) < (sl_ref - 0.15 * market_unit)
        ]
        for lvl in market_structure.get("support_walls") or []:
            if float(lvl) < (sl_ref - 0.15 * market_unit):
                origin_walls.append(float(lvl))
        for hlvl in vp.get("hvn_support_walls") or []:
            if float(hlvl) < (sl_ref - 0.15 * market_unit):
                origin_walls.append(float(hlvl))
        val_lvl = vp.get("val")
        if val_lvl is not None and float(val_lvl) < (sl_ref - 0.15 * market_unit):
            origin_walls.append(float(val_lvl))

        if origin_walls:
            nearest_wall = max(origin_walls)
            raw_sl = nearest_wall - wall_buf
            sl_source = "TEMBOK_SNR_VOLUME_GARCH_SYNC"
        else:
            raw_sl = sl_ref - (1.70 if is_btc else 1.75) * market_unit
            sl_source = "GARCH_MARKET_RHYTHM_SL"

        sl_dist = max(sl_min_mult * market_unit, min(sl_max_mult * market_unit, entry_active - raw_sl))
        structural_sl = entry_active - sl_dist
        tp1_safe = entry_active + 1.20 * market_unit
        tp2_runner = entry_active + 2.40 * market_unit
        tp_3r = entry_active + 3.80 * market_unit
        be_stop = entry_active + 0.08 * market_unit
        invalidation = f"Cancel LONG setup if {timeframe} candle closes below {_safe_round(structural_sl, price_dec)}"
    else:
        real_walls = []
        for z in market_structure.get("kde_resistance_zones") or []:
            fl = float(z["price"])
            if (last_close - 0.15 * market_unit) <= fl <= (last_close + 2.2 * market_unit):
                real_walls.append((fl, "TEMBOK_KDE_RESISTANCE"))
                anchor_sources.append((fl, "TEMBOK_KDE_RESISTANCE"))
        for lvl in market_structure.get("resistance_walls") or []:
            fl = float(lvl)
            if (last_close - 0.15 * market_unit) <= fl <= (last_close + 2.2 * market_unit):
                real_walls.append((fl, "TEMBOK_RESISTANCE_SNR"))
            if (last_close - 0.15 * market_unit) <= fl <= (last_close + 2.8 * market_unit):
                anchor_sources.append((fl, "TEMBOK_RESISTANCE_SNR"))

        for vp_key, vp_lbl in (("vpoc", "TEMBOK_VPOC_VOLUME_SNR"), ("vah", "TEMBOK_VAH_VOLUME_SNR")):
            vl = vp.get(vp_key)
            if vl is not None:
                fv = float(vl)
                if (last_close - 0.15 * market_unit) <= fv <= (last_close + 2.2 * market_unit):
                    real_walls.append((fv, vp_lbl))
                if (last_close - 0.15 * market_unit) <= fv <= (last_close + 2.8 * market_unit):
                    anchor_sources.append((fv, vp_lbl))
        for hlvl in vp.get("hvn_resistance_walls") or []:
            fh = float(hlvl)
            if (last_close - 0.15 * market_unit) <= fh <= (last_close + 2.2 * market_unit):
                real_walls.append((fh, "TEMBOK_HVN_VOLUME_WALL"))
            if (last_close - 0.15 * market_unit) <= fh <= (last_close + 2.8 * market_unit):
                anchor_sources.append((fh, "TEMBOK_HVN_VOLUME_WALL"))

        if bos_dir == "BEARISH" and bos_lvl is not None:
            bl = float(bos_lvl)
            if (last_close - 0.15 * market_unit) <= bl <= (last_close + 2.2 * market_unit):
                real_walls.append((bl, "BOS_SR_FLIP_RESISTANCE"))
            if (last_close - 0.15 * market_unit) <= bl <= (last_close + 2.5 * market_unit):
                anchor_sources.append((bl, "BOS_SR_FLIP_RESISTANCE"))

        bear_fvg = market_structure.get("nearest_bearish_fvg")
        if isinstance(bear_fvg, dict):
            fvg_bot = float(bear_fvg["low"])
            fvg_mid = (fvg_bot + float(bear_fvg["high"])) / 2.0
            if (last_close - 0.15 * market_unit) <= fvg_mid <= (last_close + 2.8 * market_unit):
                anchor_sources.append((max(last_close, fvg_bot), "ACTIVE_BEARISH_FVG"))

        if ema21 is not None and (last_close - 0.15 * market_unit) <= ema21 <= (last_close + 2.5 * market_unit):
            anchor_sources.append((ema21, "EMA21_DYNAMIC_SNR"))

        if last_close < imp_mid <= (last_close + 2.5 * market_unit):
            anchor_sources.append((imp_mid, "IMPULSE_50PCT_FIB"))

        if real_walls:
            real_wall_price, real_wall_source = min(real_walls, key=lambda x: x[0])
            dist_to_real_wall_atr = (real_wall_price - last_close) / market_unit
            recent_hi = max(float(highs[-1]), float(highs[-2]) if len(highs) >= 2 else float(highs[-1]))
            wall_touched_recent = (recent_hi >= real_wall_price - 0.25 * market_unit) and (
                last_close <= real_wall_price + 0.15 * market_unit
            )

        if real_walls and not is_btc:
            anchor, anchor_label = real_wall_price, str(real_wall_source)
        elif anchor_sources:
            anchor, anchor_label = min(anchor_sources, key=lambda x: x[0])
        elif kalman_fair_value is not None and last_close <= kalman_fair_value <= (last_close + 2.0 * market_unit):
            anchor = float(kalman_fair_value)
            anchor_label = "KALMAN_FAIR_VALUE"
        else:
            anchor = last_close + 0.50 * market_unit
            anchor_label = "MARKET_RHYTHM_WALL"

        dist_to_wall_atr = (anchor - last_close) / market_unit
        zone_low = max(last_close, anchor - 0.20 * market_unit)
        zone_high = max(zone_low, anchor + 0.20 * market_unit)
        preferred_entry = (zone_low + zone_high) / 2.0

        opp_walls_live = [
            float(w) for w in (market_structure.get("support_walls") or []) if float(w) < last_close - 0.38 * market_unit
        ]
        ns = market_structure.get("nearest_support")
        if ns is not None and float(ns) < last_close - 0.38 * market_unit:
            opp_walls_live.append(float(ns))
        val = vp.get("val")
        if val is not None and float(val) < last_close - 0.38 * market_unit:
            opp_walls_live.append(float(val))
        live_headroom_atr = (
            (last_close - max(opp_walls_live)) / market_unit if opp_walls_live else 2.5
        )

        if trade_gate_status.startswith("NO_TRADE"):
            recommended_entry_mode = "NO_ORDER"
            entry_active = preferred_entry
        elif (
            trade_gate_status in {"CLEAR", "WAIT_PULLBACK"}
            and -0.25 <= dist_to_wall_atr <= now_reach_unit
            and live_headroom_atr >= now_headroom_min
        ):
            recommended_entry_mode = "MARKET_NOW"
            entry_active = last_close
        else:
            recommended_entry_mode = "LIMIT_PULLBACK"
            # Keep sniper limit ultra-tight (<= 0.30 unit) so it fills cleanly or cancels fast
            max_pullback = last_close + 0.30 * market_unit
            preferred_entry = min(preferred_entry, max_pullback)
            zone_low = max(last_close, min(zone_low, preferred_entry - 0.10 * market_unit))
            zone_high = max(zone_low, preferred_entry + 0.12 * market_unit)
            entry_active = preferred_entry

        opp_walls_entry = [
            float(w) for w in (market_structure.get("support_walls") or []) if float(w) < entry_active - 0.35 * market_unit
        ]
        if ns is not None and float(ns) < entry_active - 0.35 * market_unit:
            opp_walls_entry.append(float(ns))
        if val is not None and float(val) < entry_active - 0.35 * market_unit:
            opp_walls_entry.append(float(val))
        headroom_atr = (
            (entry_active - max(opp_walls_entry)) / market_unit if opp_walls_entry else 2.5
        )

        sl_ref = max(entry_active, anchor)
        origin_walls = [
            float(s["price"])
            for s in (market_structure.get("recent_swing_highs") or [])
            if float(s["price"]) > (sl_ref + 0.15 * market_unit)
        ]
        for lvl in market_structure.get("resistance_walls") or []:
            if float(lvl) > (sl_ref + 0.15 * market_unit):
                origin_walls.append(float(lvl))
        for hlvl in vp.get("hvn_resistance_walls") or []:
            if float(hlvl) > (sl_ref + 0.15 * market_unit):
                origin_walls.append(float(hlvl))
        vah_lvl = vp.get("vah")
        if vah_lvl is not None and float(vah_lvl) > (sl_ref + 0.15 * market_unit):
            origin_walls.append(float(vah_lvl))

        if origin_walls:
            nearest_wall = min(origin_walls)
            raw_sl = nearest_wall + wall_buf
            sl_source = "TEMBOK_SNR_VOLUME_GARCH_SYNC"
        else:
            raw_sl = sl_ref + (1.70 if is_btc else 1.75) * market_unit
            sl_source = "GARCH_MARKET_RHYTHM_SL"

        sl_dist = max(sl_min_mult * market_unit, min(sl_max_mult * market_unit, raw_sl - entry_active))
        structural_sl = entry_active + sl_dist
        tp1_safe = entry_active - 1.20 * market_unit
        tp2_runner = entry_active - 2.40 * market_unit
        tp_3r = entry_active - 3.80 * market_unit
        be_stop = entry_active - 0.08 * market_unit
        invalidation = f"Cancel SHORT setup if {timeframe} candle closes above {_safe_round(structural_sl, price_dec)}"

    return {
        "order_type": recommended_entry_mode,
        "recommended_entry_mode": recommended_entry_mode,
        "adaptive_regime": reg,
        "adaptive_market_unit": _safe_round(market_unit, price_dec + 1),
        "dist_to_fair_value_atr": _safe_round(dist_to_wall_atr, 2),
        "real_wall_price": _safe_round(real_wall_price, price_dec) if real_wall_price is not None else None,
        "real_wall_source": real_wall_source,
        "dist_to_real_wall_atr": _safe_round(dist_to_real_wall_atr, 2) if dist_to_real_wall_atr is not None else None,
        "wall_touched_recent": wall_touched_recent,
        "headroom_to_wall_atr": _safe_round(headroom_atr, 2),
        "bias": bias,
        "anchor_source": anchor_label,
        "entry_zone_low": _safe_round(zone_low, price_dec),
        "entry_zone_high": _safe_round(zone_high, price_dec),
        "preferred_limit_entry": _safe_round(preferred_entry, price_dec),
        "entry_price_active": _safe_round(entry_active, price_dec),
        "structural_stop_loss": _safe_round(structural_sl, price_dec),
        "structural_sl_distance": _safe_round(sl_dist, price_dec + 1),
        "structural_sl_atr_mult": _safe_round(sl_dist / market_unit, 2),
        "structural_sl_source": sl_source,
        "tp_derivation_mode": "NUMPY_MATH_WALL_TO_WALL",
        "tp1_safe_1_1r": _safe_round(tp1_safe, price_dec),
        "tp1_math": _safe_round(tp1_safe, price_dec),
        "tp1_r_multiple": _safe_round(abs(tp1_safe - entry_active) / sl_dist, 2),
        "tp1_math_source": "BASELINE_ATR",
        "tp1_scale_out_pct": 60,
        "break_even_stop_after_tp1": _safe_round(be_stop, price_dec),
        "take_profit_2r": _safe_round(tp2_runner, price_dec),
        "tp2_math": _safe_round(tp2_runner, price_dec),
        "tp2_r_multiple": _safe_round(abs(tp2_runner - entry_active) / sl_dist, 2),
        "tp2_math_source": "BASELINE_ATR",
        "tp2_runner_pct": 40,
        "take_profit_3r": _safe_round(tp_3r, price_dec),
        "tp_max_math": _safe_round(tp_3r, price_dec),
        "tp_max_r_multiple": _safe_round(abs(tp_3r - entry_active) / sl_dist, 2),
        "tp_max_math_source": "BASELINE_ATR",
        "management_rule": "At TP1 (Tembok 1), secure partial profit and move SL to break-even; follow math rhythm toward TP2 (Tembok Utama) & TP Max (Tembok Akhir).",
        "invalidation_rule": invalidation,
    }


def _detect_price_action_micro_trap(
    bias: str,
    recent_candles: list[dict[str, Any]] | None,
    market_unit: float | None,
) -> str | None:
    """Detect institutional candlestick microstructure traps on zero-volume FX/XAUUSD feeds.

    3 first-principles price-action laws (zero curve-fitting):
      1. 3-Bar Counter-Momentum Reversal: never SHORT into 3 straight green closes or LONG into 3 straight red closes.
      2. Opposing Liquidity-Sweep Hammer / Shooting Star: never SHORT on a bullish demand-sweep hammer
         (lower wick >= 55%, upper wick <= 25%) or LONG beneath a bearish supply-sweep shooting star.
      3. Unreclaimed Counter-Engulfing Shock: never LONG right after a >= 1.35x unit bearish dump bar
         (or SHORT after a >= 1.35x unit bullish surge bar) that has not been reclaimed.
    """
    if not recent_candles or len(recent_candles) < 3 or market_unit is None or market_unit <= 0:
        return None

    b0, b1, b2 = recent_candles[-3], recent_candles[-2], recent_candles[-1]
    bodies = [float(b["close"]) - float(b["open"]) for b in (b0, b1, b2)]
    unit = float(market_unit)

    # Law 1: 3 consecutive opposing closed candles
    if bias == "SHORT" and all(x > 0.0 for x in bodies):
        return "Price-Action Micro Guard: 3 consecutive green candles opposing SHORT (micro reversal active)."
    if bias == "LONG" and all(x < 0.0 for x in bodies):
        return "Price-Action Micro Guard: 3 consecutive red candles opposing LONG (micro reversal active)."

    # Law 2: Opposing liquidity-sweep hammer / shooting star on latest bar
    rng2 = max(float(b2["high"]) - float(b2["low"]), 1e-9)
    up_w2 = (float(b2["high"]) - max(float(b2["open"]), float(b2["close"]))) / rng2
    dn_w2 = (min(float(b2["open"]), float(b2["close"])) - float(b2["low"])) / rng2
    if bias == "SHORT" and bodies[2] >= 0.0 and dn_w2 >= 0.55 and up_w2 <= 0.25 and rng2 >= 0.25 * unit:
        return (
            f"Price-Action Micro Guard: bullish demand-sweep hammer (lower wick {dn_w2*100:.0f}%) opposes SHORT."
        )
    if bias == "LONG" and bodies[2] <= 0.0 and up_w2 >= 0.55 and dn_w2 <= 0.25 and rng2 >= 0.25 * unit:
        return (
            f"Price-Action Micro Guard: bearish supply-sweep shooting star (upper wick {up_w2*100:.0f}%) opposes LONG."
        )

    # Law 3: Unreclaimed massive counter-engulfing shock bar on b[-2]
    if bias == "LONG" and bodies[1] <= -1.35 * unit and float(b2["close"]) < float(b1["open"]) - 0.30 * abs(bodies[1]):
        return (
            f"Price-Action Micro Guard: unreclaimed bearish dump ({bodies[1]/unit:+.2f}u) opposes LONG."
        )
    if bias == "SHORT" and bodies[1] >= 1.35 * unit and float(b2["close"]) > float(b1["open"]) + 0.30 * abs(bodies[1]):
        return (
            f"Price-Action Micro Guard: unreclaimed bullish surge ({bodies[1]/unit:+.2f}u) opposes SHORT."
        )

    # Law 4: Climax Opposing Rejection Wick Trap on b[-2] or b[-1]
    # (Never SELL right at the bottom of a giant lower rejection wick, or BUY beneath a giant upper rejection wick!)
    for idx_lbl, bar_x in (("prev", b1), ("last", b2)):
        ox, hx, lx, cx = float(bar_x["open"]), float(bar_x["high"]), float(bar_x["low"]), float(bar_x["close"])
        rng_x = max(hx - lx, 1e-9)
        dn_wx = min(ox, cx) - lx
        up_wx = hx - max(ox, cx)
        if bias == "SHORT" and dn_wx >= 0.70 * unit and (dn_wx / rng_x) >= 0.28:
            return (
                f"Price-Action Micro Guard: climax lower rejection wick on {idx_lbl} bar ({dn_wx/unit:.2f}u, {dn_wx/rng_x*100:.0f}% range) — buyer defense active below, do not SHORT mid-air."
            )
        if bias == "LONG" and up_wx >= 0.70 * unit and (up_wx / rng_x) >= 0.28:
            return (
                f"Price-Action Micro Guard: climax upper rejection wick on {idx_lbl} bar ({up_wx/unit:.2f}u, {up_wx/rng_x*100:.0f}% range) — seller defense active above, do not LONG mid-air."
            )

    return None


def _build_binary_decision(
    bias: str,
    trade_gate: dict[str, Any],
    kalman: dict[str, Any],
    garch: dict[str, Any],
    ou: dict[str, Any],
    monte_carlo: dict[str, Any],
    max_full_sl_prob_pct: float = 44.0,
    recommended_entry_mode: str = "LIMIT_PULLBACK",
    headroom_to_wall_atr: float | None = None,
    confidence_pct: float | None = None,
    min_tp1_prob_pct: float = 56.0,
    min_prob_edge_pct: float = 12.0,
    volume_profile: dict[str, Any] | None = None,
    last_bar_body_atr: float | None = None,
    last_bar_clv: float | None = None,
    symbol: str | None = None,
    recent_candles: list[dict[str, Any]] | None = None,
    market_unit: float | None = None,
    sniper_wick_setup: dict[str, Any] | None = None,
    tight_sl_mode: bool = False,
    real_wall_price: float | None = None,
    dist_to_real_wall_atr: float | None = None,
    wall_touched_recent: bool = False,
    enforce_wall_proximity: bool = False,
    bar_progress_pct: float | None = None,
) -> dict[str, Any]:
    """Strict binary Heavy-Math Wall-to-Wall Signal Gate v6.3 (True-Wall Anti-Float + 90% High-WR Pareto Gate)."""
    blockers: list[str] = []
    gate_status = str(trade_gate.get("status") or "CLEAR")
    wick_confirmed = bool(
        isinstance(sniper_wick_setup, dict)
        and sniper_wick_setup.get("triggered")
        and sniper_wick_setup.get("bias") == bias
        and recommended_entry_mode == "MARKET_NOW"
    )

    if gate_status == "NO_TRADE_VOLATILITY_SHOCK":
        blockers.append("Trade Gate blocked: VOLATILITY_SHOCK (post-news climax).")
    elif gate_status == "NO_TRADE_LOW_CONVICTION":
        blockers.append("Trade Gate blocked: LOW_CONVICTION (<25% confidence or neutral score).")

    if confidence_pct is not None and float(confidence_pct) < 38.0:
        blockers.append(
            f"Conviction too weak for consistent SnR entry ({float(confidence_pct):.1f}% < 38.0%)."
        )

    # Anti-Trainwreck Live-Candle Reversal Guard: NEVER sell into a roaring green reversal candle
    # or buy into a waterfall red dump candle (even if lagging EMAs still point the old way!)
    if last_bar_body_atr is not None:
        lb = float(last_bar_body_atr)
        clv = float(last_bar_clv) if last_bar_clv is not None else 0.0
        early_bar = bar_progress_pct is not None and float(bar_progress_pct) < 35.0
        if bias == "SHORT" and (lb >= 0.30 or (lb >= 0.15 and clv >= 0.65) or (early_bar and lb >= 0.10)):
            blockers.append(
                f"Anti-Trainwreck SHORT guard: active candle reversing bullish ({lb:+.2f}x ATR, CLV {clv:+.2f})."
            )
        elif bias == "LONG" and (lb <= -0.30 or (lb <= -0.15 and clv <= -0.65) or (early_bar and lb <= -0.10)):
            blockers.append(
                f"Anti-Trainwreck LONG guard: active candle dumping bearish ({lb:+.2f}x ATR, CLV {clv:+.2f})."
            )

    # Zero-Volume Spot Gold/FX Microstructure, Direct-NOW & True-Wall Anti-Float Discipline (keeps BTCUSD 100% unchanged!)
    sym_u = str(symbol or "").upper()
    has_real_vol_flag = bool(isinstance(volume_profile, dict) and volume_profile.get("has_real_volume"))
    is_non_crypto_spot = bool(sym_u) and sym_u != "BTCUSD" and not has_real_vol_flag
    if is_non_crypto_spot:
        pa_trap = _detect_price_action_micro_trap(bias, recent_candles, market_unit)
        if pa_trap:
            blockers.append(pa_trap)
        if recommended_entry_mode != "MARKET_NOW":
            blockers.append(
                f"{sym_u} Direct-NOW Guard: tunggu harga sync dengan tembok SnR untuk eksekusi BUY/SELL SEKARANG (hindari limit ketinggalan / adverse fill)."
            )
        if enforce_wall_proximity:
            if real_wall_price is None or dist_to_real_wall_atr is None:
                blockers.append(
                    f"{sym_u} True-Wall Anti-Float Guard: tidak ada Tembok SnR nyata (KDE/Swing/Volume) di area entry — hindari entry buta di tengah udara."
                )
            else:
                dw = float(dist_to_real_wall_atr)
                at_wall = (-0.25 <= dw <= 0.45) or (wall_touched_recent and (-0.25 <= dw <= 0.70))
                if not at_wall:
                    blockers.append(
                        f"{sym_u} Mid-Air Anti-Float Guard: harga masih {dw:.2f}x ATR jauh dari Tembok SnR asli ({real_wall_price}) — tunggu harga retest area tembok dulu!"
                    )

    # Anti-Climax Exhaustion Guard: block even LIMIT orders immediately after extreme spike/crash climaxes
    imp_atr = abs(float(trade_gate.get("impulse_3_4_bar_atr") or 0.0))
    dist_ema_atr = abs(float(trade_gate.get("dist_ema21_atr") or 0.0))
    if imp_atr >= 2.60:
        blockers.append(
            f"Post-climax exhaustion ({imp_atr:.2f}x ATR 3-4 bar impulse >= 2.60x) — wait for base formation."
        )
    elif dist_ema_atr >= 2.20:
        blockers.append(
            f"Extreme EMA21 stretch ({dist_ema_atr:.2f}x ATR >= 2.20x) — high snap-back SL risk."
        )

    if garch.get("garch_regime") == "VOLATILITY_SHOCK":
        blockers.append(
            f"GARCH(1,1) volatility shock active (expansion {garch.get('vol_expansion_ratio')}x >= 1.75x)."
        )

    if headroom_to_wall_atr is not None and headroom_to_wall_atr < 0.65:
        blockers.append(
            f"No SnR-to-SnR room: squeezed against opposing wall ({headroom_to_wall_atr:.2f}x ATR < 0.65x ATR)."
        )

    k_vel_atr = float(kalman.get("kalman_velocity_atr") or 0.0)
    k_z = float(kalman.get("price_vs_kalman_atr") or 0.0)
    k_state = str(kalman.get("trend_state") or "")
    if bias == "LONG":
        if k_vel_atr < 0.02:
            blockers.append(f"Kalman velocity ({k_vel_atr:+.3f} ATR/bar) lacks bullish drift (>= +0.020).")
        if k_z < -0.35:
            blockers.append(f"Falling-knife LONG guard: price {k_z:+.2f}x ATR below Kalman Fair Value.")
        if k_state == "BULLISH_DECELERATING" and k_z >= 0.85:
            blockers.append(f"Kalman decelerating at stretched top (Z={k_z:+.2f}x ATR).")
    elif bias == "SHORT":
        if k_vel_atr > -0.02:
            blockers.append(f"Kalman velocity ({k_vel_atr:+.3f} ATR/bar) lacks bearish drift (<= -0.020).")
        if k_z > 0.35:
            blockers.append(f"Rising-knife SHORT guard: price {k_z:+.2f}x ATR above Kalman Fair Value.")
        if k_state == "BEARISH_DECELERATING" and k_z <= -0.85:
            blockers.append(f"Kalman decelerating at stretched bottom (Z={k_z:+.2f}x ATR).")

    # Volume / Order-Flow Absorption Trap Anti-SL Guard
    if isinstance(volume_profile, dict) and volume_profile.get("available"):
        delta5 = float(volume_profile.get("delta_5bar") or 0.0)
        rvol = float(volume_profile.get("rvol_ratio") or 1.0)
        has_real_vol = bool(volume_profile.get("has_real_volume"))
        if bias == "LONG" and delta5 <= -0.40 and rvol >= 1.25:
            blockers.append(
                f"Volume/Order-Flow Anti-SL: heavy sell absorption (delta {delta5:+.2f}, RVOL {rvol:.2f}x) opposes LONG."
            )
        elif bias == "SHORT" and delta5 >= 0.40 and rvol >= 1.25:
            blockers.append(
                f"Volume/Order-Flow Anti-SL: heavy buy absorption (delta {delta5:+.2f}, RVOL {rvol:.2f}x) opposes SHORT."
            )
        if has_real_vol and rvol < 0.40:
            blockers.append(
                f"Dead-book low real volume (RVOL {rvol:.2f}x < 0.40x) — high fakeout SL risk."
            )

    ou_z = float(ou.get("ou_zscore") or 0.0)
    if ou.get("ou_regime") == "FAST_MEAN_REVERSION":
        if bias == "LONG" and ou_z >= 1.8:
            blockers.append(
                f"Ornstein-Uhlenbeck fast snap-back risk (Z={ou_z:+.2f}, half-life={ou.get('half_life_bars')} bars)."
            )
        elif bias == "SHORT" and ou_z <= -1.8:
            blockers.append(
                f"Ornstein-Uhlenbeck fast snap-back risk (Z={ou_z:+.2f}, half-life={ou.get('half_life_bars')} bars)."
            )

    p_sl = float(monte_carlo.get("prob_full_sl_pct") or 100.0)
    p_tp1 = float(monte_carlo.get("prob_hit_tp1_pct") or 0.0)
    ev_r = float(monte_carlo.get("expected_value_r") or -1.0)

    if p_sl > max_full_sl_prob_pct:
        blockers.append(
            f"Monte Carlo SL wall risk {p_sl:.1f}% exceeds safety ceiling ({max_full_sl_prob_pct:.0f}%)."
        )
    if p_tp1 < min_tp1_prob_pct:
        blockers.append(
            f"Monte Carlo TP1 Valid probability ({p_tp1:.1f}%) below minimum threshold ({min_tp1_prob_pct:.0f}%)."
        )
    if (p_tp1 - p_sl) < min_prob_edge_pct:
        blockers.append(
            f"Monte Carlo probability edge too thin (TP1 {p_tp1:.1f}% vs SL {p_sl:.1f}%; need >= +{min_prob_edge_pct:.0f}%)."
        )

    if blockers:
        return {
            "decision": "HARD_NO_TRADE",
            "allow_trade": False,
            "execution_style": "STAND_ASIDE",
            "prob_hit_tp1_pct": p_tp1,
            "prob_full_sl_pct": p_sl,
            "expected_value_r": ev_r,
            "blockers": blockers,
            "rule": "HARD_NO_TRADE: Do NOT suggest alternative 'if it breaks up buy / if down sell' entries. Stay flat.",
        }

    is_market_now = recommended_entry_mode == "MARKET_NOW"
    if is_market_now:
        decision_label = "EXECUTE_LONG_NOW" if bias == "LONG" else "EXECUTE_SHORT_NOW"
        exec_style = "SNIPER_WICK_CONFIRMED_NOW" if wick_confirmed else "MARKET_NOW_AT_FAIR_VALUE"
        rule_text = (
            f"{decision_label}: Price is synced with live SnR/Volume wall & Heavy-Math momentum — enter NOW with "
            f"structural_stop_loss; secure Profit Shield (65% TP1 -> +42%) & High-Retention 90% Profit Lock at TP1."
        )
    else:
        decision_label = "EXECUTE_LONG_LIMIT" if bias == "LONG" else "EXECUTE_SHORT_LIMIT"
        exec_style = "LIMIT_PULLBACK_ONLY" if gate_status == "WAIT_PULLBACK" else "LIMIT_PULLBACK_SNIPER"
        rule_text = (
            f"{decision_label}: Place limit order inside sniper_execution_plan.entry_zone with "
            f"structural_stop_loss; secure Profit Shield & 90% Profit Lock at TP1."
        )

    return {
        "decision": decision_label,
        "allow_trade": True,
        "execution_style": exec_style,
        "prob_hit_tp1_pct": p_tp1,
        "prob_full_sl_pct": p_sl,
        "expected_value_r": ev_r,
        "blockers": [],
        "rule": rule_text,
    }


def _classify_session_context(bar_time: int, symbol: str) -> dict[str, Any]:
    """Classify current trading session in UTC for intraday swing liquidity guidance."""
    utc_dt = datetime.fromtimestamp(int(bar_time), tz=timezone.utc)
    hour = utc_dt.hour
    sym = symbol.upper()
    if sym == "BTCUSD":
        return {
            "session": "CRYPTO_24_7",
            "utc_hour": hour,
            "liquidity_quality": "HIGH",
            "note": "BTCUSD trades 24/7; highest volatility typically occurs during US equity open (13:00-17:00 UTC).",
        }
    if 0 <= hour < 7:
        return {
            "session": "ASIA_TOKYO",
            "utc_hour": hour,
            "liquidity_quality": "MODERATE",
            "note": "Asia/Tokyo session — elevated risk of post-NY profit-taking reversals & false breakouts on XAUUSD; prefer limit pullbacks.",
        }
    if 7 <= hour < 12:
        return {
            "session": "LONDON",
            "utc_hour": hour,
            "liquidity_quality": "HIGH",
            "note": "London session — strong institutional liquidity and cleaner intraday swing structure.",
        }
    if 12 <= hour < 17:
        return {
            "session": "LONDON_NY_OVERLAP",
            "utc_hour": hour,
            "liquidity_quality": "PEAK",
            "note": "London/NY overlap — peak liquidity & major US macro release window (CPI/NFP/FOMC); respect volatility_shock gate.",
        }
    if 17 <= hour < 21:
        return {
            "session": "NEW_YORK_PM",
            "utc_hour": hour,
            "liquidity_quality": "MODERATE",
            "note": "New York afternoon — post-FOMC/late-session drift; avoid chasing extended intraday moves.",
        }
    return {
        "session": "ROLLOVER_TRANSITION",
        "utc_hour": hour,
        "liquidity_quality": "LOW",
        "note": "Daily NY rollover transition — thin liquidity / Spot Gold maintenance break; avoid fresh swing entries.",
    }


def compute_quant_analysis(
    symbol: str,
    timeframe: str,
    candles: list[dict[str, Any]],
    decimals: int = 2,
    forming_candle: dict[str, Any] | None = None,
    bar_progress_pct: float | None = None,
    seconds_until_bar_close: int | None = None,
) -> dict[str, Any]:
    """Compute all 60 quantitative formulas, regime-adaptive score, trade gate, sniper plan, and market structure."""
    if not candles or len(candles) < 20:
        raise ValueError(
            f"At least 20 candles are required for quantitative analysis (received {len(candles)})."
        )

    opens = [float(c["open"]) for c in candles]
    highs = [float(c["high"]) for c in candles]
    lows = [float(c["low"]) for c in candles]
    closes = [float(c["close"]) for c in candles]
    n = len(closes)
    last_close = closes[-1]
    price_dec = max(2, min(decimals, 5))
    bars_per_year = _BARS_PER_YEAR.get(timeframe, 252.0 * 24.0)

    log_returns = [
        math.log(closes[i] / closes[i - 1])
        for i in range(1, n)
        if closes[i] > 0 and closes[i - 1] > 0
    ]

    # --- 1. Trend & Moving Averages (1-10) ---
    sma20_s = _sma_series(closes, 20)
    sma50_s = _sma_series(closes, 50)
    sma200_s = _sma_series(closes, 200)
    ema9_s = _ema_series(closes, 9)
    ema21_s = _ema_series(closes, 21)
    ema50_s = _ema_series(closes, 50)
    ema200_s = _ema_series(closes, 200)
    wma20_s = _wma_series(closes, 20)

    sma20 = sma20_s[-1]
    sma50 = sma50_s[-1]
    sma200 = sma200_s[-1]
    ema9 = ema9_s[-1]
    ema21 = ema21_s[-1]
    ema50 = ema50_s[-1]
    ema200 = ema200_s[-1]
    wma20 = wma20_s[-1]
    hma20 = _hma_last(closes, 20)
    dema20 = _dema_last(closes, 20)

    def _ma_sig(ma_val: float | None) -> str:
        if ma_val is None:
            return "NEUT"
        return "BULL" if last_close > ma_val else ("BEAR" if last_close < ma_val else "NEUT")

    # --- 2. Momentum & Oscillators (11-20) ---
    rsi_s = _rsi_series(closes, 14)
    rsi14 = rsi_s[-1]

    stoch_k_series: list[float] = []
    for i in range(13, n):
        hh = max(highs[i - 13 : i + 1])
        ll = min(lows[i - 13 : i + 1])
        stoch_k_series.append(
            ((closes[i] - ll) / (hh - ll)) * 100.0 if (hh - ll) > 0 else 50.0
        )
    stoch_k = stoch_k_series[-1] if stoch_k_series else None
    stoch_d = (
        sum(stoch_k_series[-3:]) / 3.0 if len(stoch_k_series) >= 3 else stoch_k
    )

    valid_rsi = [v for v in rsi_s if v is not None]
    if len(valid_rsi) >= 14:
        r_win = valid_rsi[-14:]
        r_min, r_max = min(r_win), max(r_win)
        stoch_rsi = (
            ((r_win[-1] - r_min) / (r_max - r_min)) * 100.0
            if (r_max - r_min) > 0
            else 50.0
        )
    else:
        stoch_rsi = None

    ema12_s = _ema_series(closes, 12)
    ema26_s = _ema_series(closes, 26)
    macd_series = [
        a - b for a, b in zip(ema12_s, ema26_s) if a is not None and b is not None
    ]
    macd_line = macd_series[-1] if macd_series else None
    macd_sig_s = _ema_series(macd_series, 9) if len(macd_series) >= 9 else []
    macd_signal = macd_sig_s[-1] if macd_sig_s else None
    macd_hist = (
        (macd_line - macd_signal)
        if (macd_line is not None and macd_signal is not None)
        else None
    )

    tps = [(h + l + c) / 3.0 for h, l, c in zip(highs, lows, closes)]
    tp_win = tps[-20:]
    tp_mean = sum(tp_win) / len(tp_win)
    mean_dev = sum(abs(x - tp_mean) for x in tp_win) / len(tp_win)
    cci20 = (tps[-1] - tp_mean) / (0.015 * mean_dev) if mean_dev > 0 else 0.0

    hh14 = max(highs[-14:])
    ll14 = min(lows[-14:])
    williams_r = (
        ((hh14 - last_close) / (hh14 - ll14)) * -100.0 if (hh14 - ll14) > 0 else -50.0
    )

    roc12 = (
        ((last_close - closes[-13]) / closes[-13]) * 100.0
        if n >= 13 and closes[-13] != 0
        else None
    )

    # --- 3. Volatility, Channels & Risk (21-30) ---
    trs = _true_ranges(highs, lows, closes)
    atr_s = _wilder_smooth(trs, 14)
    atr14 = atr_s[-1]
    atr50_s = _wilder_smooth(trs, 50)
    atr50 = atr50_s[-1] if atr50_s[-1] is not None else (sum(trs) / len(trs) if trs else atr14)
    atr_pct = (atr14 / last_close) * 100.0 if (atr14 is not None and last_close > 0) else None
    natr14 = atr_pct

    std20 = _std_last(closes, 20)
    bb_upper = (sma20 + 2.0 * std20) if (sma20 is not None and std20 is not None) else None
    bb_lower = (sma20 - 2.0 * std20) if (sma20 is not None and std20 is not None) else None
    bb_pct_b = (
        (last_close - bb_lower) / (bb_upper - bb_lower)
        if (bb_upper is not None and bb_lower is not None and (bb_upper - bb_lower) > 0)
        else None
    )
    bb_width = (
        ((bb_upper - bb_lower) / sma20) * 100.0
        if (bb_upper is not None and bb_lower is not None and sma20)
        else None
    )

    ema20_s = _ema_series(closes, 20)
    ema20 = ema20_s[-1]
    keltner_upper = (ema20 + 2.0 * atr14) if (ema20 is not None and atr14 is not None) else None
    keltner_lower = (ema20 - 2.0 * atr14) if (ema20 is not None and atr14 is not None) else None

    hh20 = max(highs[-20:])
    ll20 = min(lows[-20:])
    donchian_width = ((hh20 - ll20) / last_close) * 100.0 if last_close > 0 else None

    # --- 4. Directional Strength & Trend Quality (31-40) ---
    adx14, plus_di14, minus_di14 = _adx_di(highs, lows, closes, 14)

    aroon_len = min(25, n - 1)
    aroon_h = highs[-(aroon_len + 1) :]
    aroon_l = lows[-(aroon_len + 1) :]
    bars_since_high = aroon_len - max(range(len(aroon_h)), key=lambda idx: aroon_h[idx])
    bars_since_low = aroon_len - min(range(len(aroon_l)), key=lambda idx: aroon_l[idx])
    aroon_up = ((aroon_len - bars_since_high) / aroon_len) * 100.0 if aroon_len > 0 else 50.0
    aroon_down = ((aroon_len - bars_since_low) / aroon_len) * 100.0 if aroon_len > 0 else 50.0
    aroon_osc = aroon_up - aroon_down

    st_val, st_bias = _supertrend(highs, lows, closes, period=10, mult=3.0)

    er_n = min(20, n - 1)
    net_change = abs(closes[-1] - closes[-1 - er_n])
    path_len = sum(abs(closes[i] - closes[i - 1]) for i in range(n - er_n, n))
    kaufman_er = (net_change / path_len) if path_len > 0 else 0.0

    sum_tr14 = sum(trs[-14:])
    if (hh14 - ll14) > 0 and sum_tr14 > 0:
        choppiness14 = 100.0 * math.log10(sum_tr14 / (hh14 - ll14)) / math.log10(14.0)
    else:
        choppiness14 = 50.0

    # --- 5. Quantitative Statistics & Econometrics (41-50) ---
    log_ret_1 = (log_returns[-1] * 100.0) if log_returns else 0.0
    if len(log_returns) >= 2:
        mean_lr = sum(log_returns) / len(log_returns)
        var_lr = sum((r - mean_lr) ** 2 for r in log_returns) / (len(log_returns) - 1)
        std_lr = math.sqrt(max(var_lr, 0.0))
        ann_vol = std_lr * math.sqrt(bars_per_year) * 100.0
    else:
        mean_lr = 0.0
        std_lr = 0.0
        ann_vol = 0.0

    zscore20 = (
        (last_close - sma20) / std20 if (sma20 is not None and std20 and std20 > 0) else 0.0
    )
    std50 = _std_last(closes, 50)
    zscore50 = (
        (last_close - sma50) / std50 if (sma50 is not None and std50 and std50 > 0) else None
    )

    linreg_slope20, linreg_r2_20 = _ols_regression(closes[-20:])
    hurst = _hurst_exponent(log_returns)

    sharpe_proxy = (
        (mean_lr * bars_per_year) / (std_lr * math.sqrt(bars_per_year))
        if std_lr > 1e-12
        else 0.0
    )

    downside_sq = [min(0.0, r) ** 2 for r in log_returns]
    downside_std = math.sqrt(sum(downside_sq) / len(downside_sq)) if downside_sq else 0.0
    sortino_proxy = (
        (mean_lr * bars_per_year) / (downside_std * math.sqrt(bars_per_year))
        if downside_std > 1e-12
        else 0.0
    )

    peak = closes[0]
    max_dd = 0.0
    for c in closes:
        if c > peak:
            peak = c
        dd = (c - peak) / peak if peak > 0 else 0.0
        if dd < max_dd:
            max_dd = dd
    max_dd_pct = abs(max_dd) * 100.0

    # --- 6. Tail Risk, Microstructure, Pivots & Risk-Reward (51-60) ---
    sorted_lr = sorted(log_returns)
    if sorted_lr:
        var_idx = max(0, int(math.floor(0.05 * len(sorted_lr))) - 1)
        hist_var_95 = abs(min(0.0, sorted_lr[var_idx])) * 100.0
        tail = sorted_lr[: max(1, var_idx + 1)]
        cvar_95 = abs(min(0.0, sum(tail) / len(tail))) * 100.0
    else:
        hist_var_95 = 0.0
        cvar_95 = 0.0

    if len(log_returns) >= 4 and std_lr > 1e-12:
        skewness = (
            sum(((r - mean_lr) / std_lr) ** 3 for r in log_returns) / len(log_returns)
        )
        kurtosis = (
            sum(((r - mean_lr) / std_lr) ** 4 for r in log_returns) / len(log_returns) - 3.0
        )
    else:
        skewness = 0.0
        kurtosis = 0.0

    pk_terms = [
        (math.log(h / l) ** 2) for h, l in zip(highs[-50:], lows[-50:]) if h > 0 and l > 0 and h >= l
    ]
    parkinson_vol = (
        math.sqrt((sum(pk_terms) / (4.0 * len(pk_terms) * math.log(2.0))) * bars_per_year) * 100.0
        if pk_terms
        else 0.0
    )

    gk_terms: list[float] = []
    for o, h, l, c in zip(opens[-50:], highs[-50:], lows[-50:], closes[-50:]):
        if o > 0 and h > 0 and l > 0 and c > 0 and h >= l:
            hl_log = math.log(h / l)
            co_log = math.log(c / o)
            gk_terms.append(0.5 * (hl_log ** 2) - (2.0 * math.log(2.0) - 1.0) * (co_log ** 2))
    gk_mean = sum(gk_terms) / len(gk_terms) if gk_terms else 0.0
    garman_klass_vol = math.sqrt(max(gk_mean, 0.0) * bars_per_year) * 100.0

    prev_idx = -2 if n >= 2 else -1
    pivot_p = (highs[prev_idx] + lows[prev_idx] + closes[prev_idx]) / 3.0
    pivot_r1 = 2.0 * pivot_p - lows[prev_idx]
    pivot_s1 = 2.0 * pivot_p - highs[prev_idx]

    swing_window = min(50, n)
    swing_high = max(highs[-swing_window:])
    swing_low = min(lows[-swing_window:])
    swing_range = swing_high - swing_low
    fib_618 = swing_high - 0.618 * swing_range

    dist_ema200_pct = (
        ((last_close - ema200) / ema200) * 100.0 if (ema200 and ema200 > 0) else None
    )

    # --- Regime-Adaptive Multi-Factor Composite Scoring ---
    adaptive = _score_regime_adaptive(
        last_close=last_close,
        ema9=ema9,
        ema21=ema21,
        ema50=ema50,
        ema200=ema200,
        hma20=hma20,
        rsi14=rsi14,
        stoch_k=stoch_k,
        stoch_rsi=stoch_rsi,
        macd_hist=macd_hist,
        cci20=cci20,
        williams_r=williams_r,
        roc12=roc12,
        bb_pct_b=bb_pct_b,
        adx14=adx14,
        plus_di14=plus_di14,
        minus_di14=minus_di14,
        aroon_osc=aroon_osc,
        st_bias=st_bias,
        choppiness14=choppiness14,
        zscore20=zscore20,
        zscore50=zscore50,
        linreg_slope20=linreg_slope20,
        hurst=hurst,
        bars_count=n,
    )
    composite_score = adaptive["composite_score"]
    raw_verdict = adaptive["signal"]
    regime = adaptive["regime"]
    regime_mode = adaptive["regime_mode"]

    # ATR-based Risk Plan
    atr_safe = atr14 if (atr14 and atr14 > 0) else (last_close * 0.002)
    direction_mult = 1.0 if composite_score >= 0 else -1.0
    bias = "LONG" if composite_score >= 0 else "SHORT"

    # Quant Bot v3 Trade Gate (Anti-Chase / Exhaustion + Volatility Shock)
    trade_gate = _evaluate_trade_gate(
        highs=highs,
        lows=lows,
        closes=closes,
        idx=n - 1,
        atr14=atr_safe,
        atr50=atr50,
        ema21=ema21,
        rsi14=rsi14,
        zscore20=zscore20,
        composite_score=composite_score,
        confidence_pct=float(adaptive["confidence_pct"]),
        raw_signal=raw_verdict,
    )
    verdict = trade_gate["effective_signal"]

    risk_plan = {
        "bias": bias,
        "entry_reference": _safe_round(last_close, price_dec),
        "atr_14": _safe_round(atr_safe, price_dec + 1),
        "stop_loss_1_5_atr": _safe_round(last_close - direction_mult * 1.5 * atr_safe, price_dec),
        "take_profit_1_2_atr": _safe_round(last_close + direction_mult * 2.0 * atr_safe, price_dec),
        "take_profit_2_3_atr": _safe_round(last_close + direction_mult * 3.0 * atr_safe, price_dec),
        "support_s1": _safe_round(pivot_s1, price_dec),
        "resistance_r1": _safe_round(pivot_r1, price_dec),
        "swing_high_50": _safe_round(swing_high, price_dec),
        "swing_low_50": _safe_round(swing_low, price_dec),
    }

    # Market Structure & Price Action Quant Module
    market_structure = compute_market_structure(
        candles=candles,
        atr_safe=atr_safe,
        pivot_s1=pivot_s1,
        pivot_r1=pivot_r1,
        price_dec=price_dec,
    )

    # --- Quant Bot v5 NumPy Heavy-Math Models (Kalman + GARCH(1,1) + OU + Volume/Effort SnR Profile) ---
    opens_np = np.asarray(opens, dtype=np.float64)
    highs_np = np.asarray(highs, dtype=np.float64)
    lows_np = np.asarray(lows, dtype=np.float64)
    closes_np = np.asarray(closes, dtype=np.float64)
    volumes_np = np.asarray([float(c.get("volume", 0.0) or 0.0) for c in candles], dtype=np.float64)
    atr_np = np.asarray(
        [float(v) if v is not None else np.nan for v in atr_s], dtype=np.float64
    )
    log_rets_np = np.asarray(log_returns, dtype=np.float64)

    kalman_info = compute_kalman_filter(
        closes=closes_np, atr_series=atr_np, atr_safe=atr_safe, price_dec=price_dec
    )
    garch_raw = compute_garch11_forecast(
        log_returns=log_rets_np, bars_per_year=bars_per_year
    )
    ou_info = compute_ornstein_uhlenbeck(closes=closes_np, price_dec=price_dec)
    volume_profile = compute_volume_snr_profile(
        opens=opens_np,
        highs=highs_np,
        lows=lows_np,
        closes=closes_np,
        volumes=volumes_np,
        atr_safe=atr_safe,
        price_dec=price_dec,
    )

    # Gaussian KDE SnR Zone Clustering & Multi-Touch / S-R Polarity Flip Scorer (uses live GARCH+Median scale)
    _rng_w = min(20, len(highs))
    _br = sorted(max(float(highs[-k]) - float(lows[-k]), 0.0) for k in range(1, _rng_w + 1))
    _med_r = _br[len(_br) // 2] if _br else atr_safe
    _g1_px = float(last_close) * float(garch_raw.get("sigma_1bar_raw") or 0.0)
    _kde_unit = (
        max(0.55 * atr_safe, min(1.45 * atr_safe, 0.55 * _g1_px + 0.45 * _med_r))
        if (_g1_px > 0 and _med_r > 0)
        else atr_safe
    )
    kde_snr = compute_kde_snr_zones(
        opens=opens_np,
        highs=highs_np,
        lows=lows_np,
        closes=closes_np,
        volumes=volumes_np,
        market_unit=_kde_unit,
        volume_profile=volume_profile,
        price_dec=price_dec,
    )
    if kde_snr.get("available"):
        market_structure["kde_support_zones"] = kde_snr["support_zones"]
        market_structure["kde_resistance_zones"] = kde_snr["resistance_zones"]
        # Prioritize verified multi-touch KDE walls (>=50 score) in support_walls / resistance_walls
        kde_sups = [float(z["price"]) for z in kde_snr["support_zones"] if float(z["strength_score"]) >= 50.0]
        kde_ress = [float(z["price"]) for z in kde_snr["resistance_zones"] if float(z["strength_score"]) >= 50.0]
        if kde_sups:
            merged_s = sorted(set(kde_sups + list(market_structure.get("support_walls") or [])), reverse=True)
            dedup_s: list[float] = []
            for lvl in merged_s:
                if not dedup_s or abs(dedup_s[-1] - lvl) >= 0.35 * _kde_unit:
                    dedup_s.append(_safe_round(lvl, price_dec) or lvl)
            market_structure["support_walls"] = dedup_s[:6]
            market_structure["nearest_support"] = _safe_round(kde_sups[0], price_dec)
        if kde_ress:
            merged_r = sorted(set(kde_ress + list(market_structure.get("resistance_walls") or [])))
            dedup_r: list[float] = []
            for lvl in merged_r:
                if not dedup_r or abs(lvl - dedup_r[-1]) >= 0.35 * _kde_unit:
                    dedup_r.append(_safe_round(lvl, price_dec) or lvl)
            market_structure["resistance_walls"] = dedup_r[:6]
            market_structure["nearest_resistance"] = _safe_round(kde_ress[0], price_dec)

    # v6.2 Formed Sniper Wick / Engulfing Rejection telemetry at verified Math SnR Walls (confirming badge only — never bypasses Heavy-Math!)
    sniper_wick_setup = _detect_sniper_wick_snr_setup(
        candles=candles,
        market_structure=market_structure,
        volume_profile=volume_profile,
        kalman_info=kalman_info,
        garch_info=garch_raw,
        trade_gate=trade_gate,
        market_unit=_kde_unit,
        price_dec=price_dec,
    )

    # Regime-Adaptive Market-Sync Execution Plan & Anti-Sweep Origin-Wall + Disciplined Outlier SL Cap
    sniper_execution_plan = _build_sniper_execution_plan(
        timeframe=timeframe,
        bias=bias,
        last_close=last_close,
        highs=highs,
        lows=lows,
        ema21=ema21,
        atr_safe=atr_safe,
        market_structure=market_structure,
        price_dec=price_dec,
        trade_gate_status=trade_gate["status"],
        kalman_fair_value=kalman_info.get("kalman_fair_value"),
        garch_sigma_1bar=garch_raw.get("sigma_1bar_raw"),
        symbol=symbol,
        volume_profile=volume_profile,
        regime_mode=regime_mode,
        sniper_wick_setup=sniper_wick_setup,
    )
    sniper_execution_plan["sniper_wick_setup"] = sniper_wick_setup

    # 3,000-Path Math-Derived TP1 / TP2 / TP Max using live adaptive_market_unit (GARCH + realized swing scale)
    closed_bar_time = int(candles[-1]["time"])
    active_entry = float(sniper_execution_plan["entry_price_active"])
    structural_sl_val = float(sniper_execution_plan["structural_stop_loss"])
    adaptive_unit = float(sniper_execution_plan.get("adaptive_market_unit") or atr_safe)
    math_tps = compute_math_tp_targets(
        symbol=symbol,
        last_bar_time=closed_bar_time,
        opens=opens_np,
        highs=highs_np,
        lows=lows_np,
        closes=closes_np,
        bias=bias,
        entry_price=active_entry,
        stop_loss=structural_sl_val,
        atr_safe=adaptive_unit,
        market_structure=market_structure,
        garch_info=garch_raw,
        kalman_info=kalman_info,
        ou_info=ou_info,
        price_dec=price_dec,
        n_paths=3000,
        horizon_bars=36,
        volume_profile=volume_profile,
    )
    sim_cache = math_tps.pop("_sim_cache", None)
    sniper_execution_plan["tp1_safe_1_1r"] = math_tps["tp1_price"]
    sniper_execution_plan["tp1_math"] = math_tps["tp1_price"]
    sniper_execution_plan["tp1_r_multiple"] = math_tps["tp1_r_multiple"]
    sniper_execution_plan["tp1_math_source"] = math_tps["tp1_math_source"]
    sniper_execution_plan["take_profit_2r"] = math_tps["tp2_price"]
    sniper_execution_plan["tp2_math"] = math_tps["tp2_price"]
    sniper_execution_plan["tp2_r_multiple"] = math_tps["tp2_r_multiple"]
    sniper_execution_plan["tp2_math_source"] = math_tps["tp2_math_source"]
    sniper_execution_plan["take_profit_3r"] = math_tps["tp_max_price"]
    sniper_execution_plan["tp_max_math"] = math_tps["tp_max_price"]
    sniper_execution_plan["tp_max_r_multiple"] = math_tps["tp_max_r_multiple"]
    sniper_execution_plan["tp_max_math_source"] = math_tps["tp_max_math_source"]
    sniper_execution_plan["mfe_median_atr"] = math_tps["mfe_median_atr"]
    sniper_execution_plan["mfe_p80_atr"] = math_tps["mfe_p80_atr"]

    # 3,000-Path Fat-Tail Monte Carlo First-Passage Probability & EV Simulation (reusing exact paths)
    mc_info = compute_monte_carlo_first_passage(
        symbol=symbol,
        last_bar_time=closed_bar_time,
        opens=opens_np,
        highs=highs_np,
        lows=lows_np,
        closes=closes_np,
        bias=bias,
        entry_price=active_entry,
        stop_loss=structural_sl_val,
        tp1_price=float(sniper_execution_plan["tp1_math"]),
        tp2_price=float(sniper_execution_plan["tp2_math"]),
        tp_max_price=float(sniper_execution_plan["tp_max_math"]),
        garch_info=garch_raw,
        kalman_info=kalman_info,
        ou_info=ou_info,
        n_paths=3000,
        horizon_bars=36,
        precomputed_paths=sim_cache,
    )

    garch_public = {
        k: v for k, v in garch_raw.items() if not k.endswith("_raw") and k != "conditional_sigma_series_tail"
    }

    # Active/latest candle body & CLV for Anti-Trainwreck reversal guard
    ref_bar = forming_candle if forming_candle is not None else candles[-1]
    rb_o = float(ref_bar["open"])
    rb_h = float(ref_bar["high"])
    rb_l = float(ref_bar["low"])
    rb_c = float(ref_bar["close"])
    last_bar_body_atr = (rb_c - rb_o) / atr_safe if atr_safe > 0 else 0.0
    rb_span = max(rb_h - rb_l, 1e-9)
    last_bar_clv = ((rb_c - rb_l) - (rb_h - rb_c)) / rb_span

    binary_decision = _build_binary_decision(
        bias=bias,
        trade_gate=trade_gate,
        kalman=kalman_info,
        garch=garch_public,
        ou=ou_info,
        monte_carlo=mc_info,
        recommended_entry_mode=str(sniper_execution_plan.get("recommended_entry_mode") or "LIMIT_PULLBACK"),
        headroom_to_wall_atr=sniper_execution_plan.get("headroom_to_wall_atr"),
        confidence_pct=float(adaptive["confidence_pct"]),
        volume_profile=volume_profile,
        last_bar_body_atr=last_bar_body_atr,
        last_bar_clv=last_bar_clv,
        symbol=symbol,
        recent_candles=candles[-3:],
        market_unit=float(sniper_execution_plan.get("adaptive_market_unit") or atr_safe),
        sniper_wick_setup=sniper_wick_setup,
        tight_sl_mode=False,
        real_wall_price=sniper_execution_plan.get("real_wall_price"),
        dist_to_real_wall_atr=sniper_execution_plan.get("dist_to_real_wall_atr"),
        wall_touched_recent=bool(sniper_execution_plan.get("wall_touched_recent")),
        enforce_wall_proximity=True,
        bar_progress_pct=bar_progress_pct,
    )
    if not binary_decision["allow_trade"]:
        sniper_execution_plan["order_type"] = "NO_ORDER"
        sniper_execution_plan["recommended_entry_mode"] = "NO_ORDER"

    # Session Context & Closed-Candle Confirmation Metadata
    session_ref_time = int(forming_candle["time"]) if forming_candle else closed_bar_time
    session_context = _classify_session_context(session_ref_time, symbol)

    live_ref_price = (
        float(forming_candle["close"]) if forming_candle is not None else last_close
    )
    forming_diverges = False
    forming_delta_atr = 0.0
    if forming_candle is not None and atr_safe > 0:
        forming_delta = live_ref_price - float(forming_candle["open"])
        forming_delta_atr = forming_delta / atr_safe
        if (bias == "LONG" and forming_delta_atr <= -0.5) or (
            bias == "SHORT" and forming_delta_atr >= 0.5
        ):
            forming_diverges = True

    candle_confirmation: dict[str, Any] = {
        "evaluation_mode": "STRICT_CLOSED_CANDLE",
        "closed_bar_time": closed_bar_time,
        "closed_bar_close": _safe_round(last_close, price_dec),
        "last_bar_body_atr": _safe_round(last_bar_body_atr, 2),
        "last_bar_clv": _safe_round(last_bar_clv, 2),
        "trend_sma20_50_dir": (
            (1 if sma20 > sma50 else (-1 if sma20 < sma50 else 0))
            if (sma20 is not None and sma50 is not None)
            else None
        ),
        "forming_bar_excluded": forming_candle is not None,
        "forming_bar_time": int(forming_candle["time"]) if forming_candle is not None else None,
        "forming_live_price": _safe_round(live_ref_price, price_dec),
        "forming_bar_progress_pct": _safe_round(bar_progress_pct, 1) if bar_progress_pct is not None else None,
        "seconds_until_bar_close": seconds_until_bar_close,
        "forming_delta_atr": _safe_round(forming_delta_atr, 2) if forming_candle is not None else 0.0,
        "forming_diverges_from_signal": forming_diverges,
        "rule": "Official 60-formula & NumPy Heavy-Math signal is computed strictly on the last CLOSED candle; never enter early on an unclosed forming candle.",
    }

    # Build exact 60 formula entries
    formulas: list[dict[str, Any]] = [
        # Category 1: Trend & Moving Averages (1-10)
        _formula_entry(1, "SMA_20", "Simple Moving Average (20)", "Trend & Moving Averages", sma20, "", _ma_sig(sma20), price_dec),
        _formula_entry(2, "SMA_50", "Simple Moving Average (50)", "Trend & Moving Averages", sma50, "", _ma_sig(sma50), price_dec),
        _formula_entry(3, "SMA_200", "Simple Moving Average (200)", "Trend & Moving Averages", sma200, "", _ma_sig(sma200), price_dec),
        _formula_entry(4, "EMA_9", "Exponential Moving Average (9)", "Trend & Moving Averages", ema9, "", _ma_sig(ema9), price_dec),
        _formula_entry(5, "EMA_21", "Exponential Moving Average (21)", "Trend & Moving Averages", ema21, "", _ma_sig(ema21), price_dec),
        _formula_entry(6, "EMA_50", "Exponential Moving Average (50)", "Trend & Moving Averages", ema50, "", _ma_sig(ema50), price_dec),
        _formula_entry(7, "EMA_200", "Exponential Moving Average (200)", "Trend & Moving Averages", ema200, "", _ma_sig(ema200), price_dec),
        _formula_entry(8, "WMA_20", "Weighted Moving Average (20)", "Trend & Moving Averages", wma20, "", _ma_sig(wma20), price_dec),
        _formula_entry(9, "HMA_20", "Hull Moving Average (20)", "Trend & Moving Averages", hma20, "", _ma_sig(hma20), price_dec),
        _formula_entry(10, "DEMA_20", "Double Exponential MA (20)", "Trend & Moving Averages", dema20, "", _ma_sig(dema20), price_dec),
        # Category 2: Momentum & Oscillators (11-20)
        _formula_entry(11, "RSI_14", "Wilder RSI (14)", "Momentum & Oscillators", rsi14, "", "BEAR" if (rsi14 and rsi14 >= 70) else ("BULL" if (rsi14 and rsi14 <= 30) else "NEUT"), 2),
        _formula_entry(12, "STOCH_K_14", "Stochastic %K (14)", "Momentum & Oscillators", stoch_k, "", "BEAR" if (stoch_k and stoch_k >= 80) else ("BULL" if (stoch_k and stoch_k <= 20) else "NEUT"), 2),
        _formula_entry(13, "STOCH_D_3", "Stochastic %D (3)", "Momentum & Oscillators", stoch_d, "", "BULL" if (stoch_k and stoch_d and stoch_k > stoch_d) else "BEAR", 2),
        _formula_entry(14, "STOCH_RSI_14", "Stochastic RSI (14)", "Momentum & Oscillators", stoch_rsi, "", "BEAR" if (stoch_rsi and stoch_rsi >= 80) else ("BULL" if (stoch_rsi and stoch_rsi <= 20) else "NEUT"), 2),
        _formula_entry(15, "MACD_LINE", "MACD Line (12, 26)", "Momentum & Oscillators", macd_line, "", "BULL" if (macd_line and macd_line > 0) else "BEAR", price_dec + 1),
        _formula_entry(16, "MACD_SIGNAL", "MACD Signal (9)", "Momentum & Oscillators", macd_signal, "", "INFO", price_dec + 1),
        _formula_entry(17, "MACD_HISTOGRAM", "MACD Histogram", "Momentum & Oscillators", macd_hist, "", "BULL" if (macd_hist and macd_hist > 0) else "BEAR", price_dec + 1),
        _formula_entry(18, "CCI_20", "Commodity Channel Index (20)", "Momentum & Oscillators", cci20, "", "BULL" if cci20 > 100 else ("BEAR" if cci20 < -100 else "NEUT"), 2),
        _formula_entry(19, "WILLIAMS_R_14", "Williams %R (14)", "Momentum & Oscillators", williams_r, "", "BEAR" if williams_r > -20 else ("BULL" if williams_r < -80 else "NEUT"), 2),
        _formula_entry(20, "ROC_12", "Rate of Change (12)", "Momentum & Oscillators", roc12, "%", "BULL" if (roc12 and roc12 > 0) else "BEAR", 3),
        # Category 3: Volatility, Channels & Risk (21-30)
        _formula_entry(21, "ATR_14", "Average True Range (14)", "Volatility & Channels", atr14, "", "INFO", price_dec + 1),
        _formula_entry(22, "ATR_PCT", "ATR % of Price", "Volatility & Channels", atr_pct, "%", "INFO", 3),
        _formula_entry(23, "NATR_14", "Normalized ATR (14)", "Volatility & Channels", natr14, "%", "INFO", 3),
        _formula_entry(24, "BB_UPPER_20", "Bollinger Upper (20, 2σ)", "Volatility & Channels", bb_upper, "", "BEAR" if (bb_upper and last_close >= bb_upper) else "INFO", price_dec),
        _formula_entry(25, "BB_LOWER_20", "Bollinger Lower (20, 2σ)", "Volatility & Channels", bb_lower, "", "BULL" if (bb_lower and last_close <= bb_lower) else "INFO", price_dec),
        _formula_entry(26, "BB_PERCENT_B", "Bollinger %B", "Volatility & Channels", bb_pct_b, "", "BEAR" if (bb_pct_b and bb_pct_b > 1.0) else ("BULL" if (bb_pct_b and bb_pct_b < 0.0) else "NEUT"), 3),
        _formula_entry(27, "BB_BANDWIDTH", "Bollinger Bandwidth", "Volatility & Channels", bb_width, "%", "INFO", 3),
        _formula_entry(28, "KELTNER_UPPER", "Keltner Channel Upper", "Volatility & Channels", keltner_upper, "", "INFO", price_dec),
        _formula_entry(29, "KELTNER_LOWER", "Keltner Channel Lower", "Volatility & Channels", keltner_lower, "", "INFO", price_dec),
        _formula_entry(30, "DONCHIAN_WIDTH_20", "Donchian Channel Width (20)", "Volatility & Channels", donchian_width, "%", "INFO", 3),
        # Category 4: Directional Strength & Trend Quality (31-40)
        _formula_entry(31, "ADX_14", "Average Directional Index (14)", "Directional & Structure", adx14, "", "BULL" if (adx14 and adx14 >= 25) else "NEUT", 2),
        _formula_entry(32, "PLUS_DI_14", "Positive Directional (+DI 14)", "Directional & Structure", plus_di14, "", "BULL" if (plus_di14 and minus_di14 and plus_di14 > minus_di14) else "NEUT", 2),
        _formula_entry(33, "MINUS_DI_14", "Negative Directional (-DI 14)", "Directional & Structure", minus_di14, "", "BEAR" if (plus_di14 and minus_di14 and minus_di14 > plus_di14) else "NEUT", 2),
        _formula_entry(34, "AROON_UP_25", "Aroon Up (25)", "Directional & Structure", aroon_up, "", "BULL" if aroon_up >= 70 else "NEUT", 1),
        _formula_entry(35, "AROON_DOWN_25", "Aroon Down (25)", "Directional & Structure", aroon_down, "", "BEAR" if aroon_down >= 70 else "NEUT", 1),
        _formula_entry(36, "AROON_OSCILLATOR", "Aroon Oscillator", "Directional & Structure", aroon_osc, "", "BULL" if aroon_osc > 0 else "BEAR", 1),
        _formula_entry(37, "SUPERTREND_VALUE", "SuperTrend (10, 3.0)", "Directional & Structure", st_val, "", "BULL" if st_bias == 1 else "BEAR", price_dec),
        _formula_entry(38, "SUPERTREND_BIAS", "SuperTrend Regime (+1/-1)", "Directional & Structure", float(st_bias) if st_bias is not None else None, "", "BULL" if st_bias == 1 else "BEAR", 0),
        _formula_entry(39, "KAUFMAN_ER_20", "Kaufman Efficiency Ratio (20)", "Directional & Structure", kaufman_er, "", "BULL" if kaufman_er >= 0.4 else "NEUT", 3),
        _formula_entry(40, "CHOPPINESS_INDEX_14", "Choppiness Index (14)", "Directional & Structure", choppiness14, "", "NEUT" if choppiness14 >= 58 else "BULL", 2),
        # Category 5: Quantitative Statistics & Econometrics (41-50)
        _formula_entry(41, "LOG_RETURN_1", "1-Bar Log Return", "Quant Statistics", log_ret_1, "%", "BULL" if log_ret_1 > 0 else "BEAR", 4),
        _formula_entry(42, "ANNUALIZED_VOLATILITY", "Annualized Realized Volatility", "Quant Statistics", ann_vol, "%", "INFO", 2),
        _formula_entry(43, "ZSCORE_20", "Mean-Reversion Z-Score (20)", "Quant Statistics", zscore20, "σ", "BEAR" if zscore20 >= 2.0 else ("BULL" if zscore20 <= -2.0 else "NEUT"), 3),
        _formula_entry(44, "ZSCORE_50", "Mean-Reversion Z-Score (50)", "Quant Statistics", zscore50, "σ", "BEAR" if (zscore50 and zscore50 >= 2.0) else ("BULL" if (zscore50 and zscore50 <= -2.0) else "NEUT"), 3),
        _formula_entry(45, "LINEAR_REG_SLOPE_20", "OLS Linear Reg Slope (20)", "Quant Statistics", linreg_slope20, "%/bar", "BULL" if (linreg_slope20 and linreg_slope20 > 0) else "BEAR", 4),
        _formula_entry(46, "LINEAR_REG_R2_20", "OLS Trend Fit R² (20)", "Quant Statistics", linreg_r2_20, "", "BULL" if (linreg_r2_20 and linreg_r2_20 >= 0.6) else "NEUT", 3),
        _formula_entry(47, "HURST_EXPONENT", "Hurst Exponent (R/S)", "Quant Statistics", hurst, "", "BULL" if (hurst and hurst > 0.55) else ("NEUT" if (hurst and hurst < 0.45) else "INFO"), 3),
        _formula_entry(48, "SHARPE_PROXY", "Annualized Sharpe Proxy", "Quant Statistics", sharpe_proxy, "", "BULL" if sharpe_proxy > 1.0 else ("BEAR" if sharpe_proxy < -1.0 else "NEUT"), 2),
        _formula_entry(49, "SORTINO_PROXY", "Annualized Sortino Proxy", "Quant Statistics", sortino_proxy, "", "BULL" if sortino_proxy > 1.5 else ("BEAR" if sortino_proxy < -1.5 else "NEUT"), 2),
        _formula_entry(50, "MAX_DRAWDOWN_PCT", "Lookback Max Drawdown", "Quant Statistics", max_dd_pct, "%", "INFO", 2),
        # Category 6: Tail Risk, Microstructure & Pivots (51-60)
        _formula_entry(51, "HIST_VAR_95", "Historical VaR (95%, 1-bar)", "Tail Risk & Pivots", hist_var_95, "%", "INFO", 3),
        _formula_entry(52, "CVAR_95", "Expected Shortfall CVaR (95%)", "Tail Risk & Pivots", cvar_95, "%", "INFO", 3),
        _formula_entry(53, "RETURN_SKEWNESS", "Return Distribution Skewness", "Tail Risk & Pivots", skewness, "", "BULL" if skewness > 0.3 else ("BEAR" if skewness < -0.3 else "NEUT"), 3),
        _formula_entry(54, "RETURN_KURTOSIS", "Excess Kurtosis (Fat Tails)", "Tail Risk & Pivots", kurtosis, "", "INFO", 3),
        _formula_entry(55, "PARKINSON_VOLATILITY", "Parkinson Range Volatility", "Tail Risk & Pivots", parkinson_vol, "%", "INFO", 2),
        _formula_entry(56, "GARMAN_KLASS_VOLATILITY", "Garman-Klass OHLC Volatility", "Tail Risk & Pivots", garman_klass_vol, "%", "INFO", 2),
        _formula_entry(57, "CLASSIC_PIVOT_P", "Classic Pivot Point (P)", "Tail Risk & Pivots", pivot_p, "", "BULL" if last_close > pivot_p else "BEAR", price_dec),
        _formula_entry(58, "FIB_RETRACEMENT_618", "Fibonacci 0.618 Golden Level", "Tail Risk & Pivots", fib_618, "", "BULL" if last_close > fib_618 else "BEAR", price_dec),
        _formula_entry(59, "DIST_FROM_EMA200_PCT", "Distance from EMA 200", "Tail Risk & Pivots", dist_ema200_pct, "%", "BULL" if (dist_ema200_pct and dist_ema200_pct > 0) else "BEAR", 3),
        _formula_entry(60, "QUANT_COMPOSITE_SCORE", "60-Factor Composite Score", "Tail Risk & Pivots", composite_score, "/100", "BULL" if composite_score >= 15 else ("BEAR" if composite_score <= -15 else "NEUT"), 1),
    ]

    bull_count = sum(1 for f in formulas if f["signal"] == "BULL")
    bear_count = sum(1 for f in formulas if f["signal"] == "BEAR")
    neut_count = len(formulas) - bull_count - bear_count

    return {
        "engine_version": "quant_bot_v4_numpy_minim_sl",
        "symbol": symbol,
        "timeframe": timeframe,
        "bars_analyzed": n,
        "last_price": _safe_round(live_ref_price, price_dec),
        "closed_bar_close": _safe_round(last_close, price_dec),
        "formula_count": len(formulas),
        "composite_score": _safe_round(composite_score, 1),
        "confidence_pct": adaptive["confidence_pct"],
        "signal": verdict,
        "raw_signal": raw_verdict,
        "binary_decision": binary_decision,
        "heavy_math": {
            "kalman_filter": kalman_info,
            "garch_volatility": garch_public,
            "ornstein_uhlenbeck": ou_info,
            "volume_snr_profile": volume_profile,
            "kde_snr_zones": kde_snr,
            "monte_carlo_first_passage": mc_info,
        },
        "trade_gate": trade_gate,
        "candle_confirmation": candle_confirmation,
        "session_context": session_context,
        "regime": regime,
        "regime_mode": regime_mode,
        "top_bullish_drivers": adaptive["top_bullish_drivers"],
        "top_bearish_drivers": adaptive["top_bearish_drivers"],
        "signal_breakdown": {
            "bullish": bull_count,
            "bearish": bear_count,
            "neutral_or_info": neut_count,
        },
        "risk_plan": risk_plan,
        "sniper_execution_plan": sniper_execution_plan,
        "market_structure": market_structure,
        "formulas": formulas,
    }


def run_walk_forward_backtest(
    symbol: str,
    timeframe: str,
    candles: list[dict[str, Any]],
    risk_reward: float = 2.0,
    decimals: int = 2,
    entry_threshold: float = 25.0,
    atr_sl_mult: float = 1.5,
    use_anti_chase_filter: bool = True,
    strategy_mode: str = "minim_sl",
) -> dict[str, Any]:
    """No-lookahead bar-by-bar walk-forward simulation of the Quant Bot v4 (NumPy) engine.

    Supported `strategy_mode` values:
    - `"minim_sl"` (default): High-win-rate Minim-SL Sniper mode using causal Kalman Filter trend alignment,
      Anti-Chase / Volatility Shock gate, Limit Pullback entry (0.30*ATR retrace, 3-bar validity),
      Anti-Sweep 2.0*ATR Stop Loss, Partial TP1 at 1.1R (bank 60% + move SL to Break-Even +0.05R),
      and 40% Runner to TP2 (2.0R).
    - `"classic_rr"`: Classic next-bar market open entry with `atr_sl_mult * ATR` SL and fixed `risk_reward * SL` TP.
    """
    n = len(candles)
    if n < 80:
        raise ValueError(
            f"At least 80 candles are required for walk-forward backtest (received {n})."
        )
    if risk_reward <= 0.2 or risk_reward > 10.0:
        raise ValueError("risk_reward must be between 0.2 and 10.0.")
    mode = str(strategy_mode or "minim_sl").strip().lower()
    if mode not in {"minim_sl", "classic_rr"}:
        raise ValueError("strategy_mode must be 'minim_sl' or 'classic_rr'.")

    opens = [float(c["open"]) for c in candles]
    highs = [float(c["high"]) for c in candles]
    lows = [float(c["low"]) for c in candles]
    closes = [float(c["close"]) for c in candles]
    times = [int(c["time"]) for c in candles]
    price_dec = max(2, min(decimals, 5))

    # Strictly causal precomputation (value at index i only depends on 0..i)
    sma20_s = _sma_series(closes, 20)
    sma50_s = _sma_series(closes, 50)
    std20_s = _std_series(closes, 20)
    std50_s = _std_series(closes, 50)
    ema9_s = _ema_series(closes, 9)
    ema12_s = _ema_series(closes, 12)
    ema21_s = _ema_series(closes, 21)
    ema26_s = _ema_series(closes, 26)
    ema50_s = _ema_series(closes, 50)
    ema200_s = _ema_series(closes, 200)
    hma20_s = _hma_series(closes, 20)
    rsi14_s = _rsi_series(closes, 14)

    # MACD histogram aligned to original indices
    macd_raw_vals: list[float] = []
    macd_raw_idx: list[int] = []
    for i in range(n):
        if ema12_s[i] is not None and ema26_s[i] is not None:
            macd_raw_vals.append(ema12_s[i] - ema26_s[i])  # type: ignore[operator]
            macd_raw_idx.append(i)
    macd_sig_vals = _ema_series(macd_raw_vals, 9)
    macd_hist_s: list[float | None] = [None] * n
    for idx, m_v, s_v in zip(macd_raw_idx, macd_raw_vals, macd_sig_vals):
        if s_v is not None:
            macd_hist_s[idx] = m_v - s_v

    trs = _true_ranges(highs, lows, closes)
    atr14_s = _wilder_smooth(trs, 14)
    atr50_s = _wilder_smooth(trs, 50)
    adx14_s, pdi14_s, mdi14_s = _adx_di_series(highs, lows, closes, 14)
    _, st_bias_s = _supertrend_series(highs, lows, closes, period=10, mult=3.0)

    # Causal NumPy Kalman Filter series
    closes_np = np.asarray(closes, dtype=np.float64)
    atr14_np = np.asarray(
        [float(v) if v is not None else np.nan for v in atr14_s], dtype=np.float64
    )
    k_levels, k_vels, _ = compute_kalman_filter_series(closes_np, atr14_np)

    log_ret_s: list[float] = [0.0]
    for i in range(1, n):
        log_ret_s.append(
            math.log(closes[i] / closes[i - 1])
            if closes[i] > 0 and closes[i - 1] > 0
            else 0.0
        )

    tps = [(h + l + c) / 3.0 for h, l, c in zip(highs, lows, closes)]
    warmup = 200 if n >= 240 else max(55, n // 3)

    closed_trades: list[dict[str, Any]] = []
    open_pos: dict[str, Any] | None = None
    pending_limit: dict[str, Any] | None = None
    last_hurst: float | None = None
    blocked_vol_shock = 0
    blocked_anti_chase = 0
    blocked_kalman = 0
    unfilled_limits = 0

    eff_sl_mult = 2.0 if mode == "minim_sl" else float(atr_sl_mult)

    for i in range(warmup, n - 1):
        # 0. Check pending limit pullback order fill on bar `i` (minim_sl mode)
        if open_pos is None and pending_limit is not None:
            if i > pending_limit["expires_idx"]:
                pending_limit = None
                unfilled_limits += 1
            else:
                lim_dir = pending_limit["direction"]
                lim_p = pending_limit["limit_price"]
                filled = False
                fill_p = lim_p
                if lim_dir == "LONG" and lows[i] <= lim_p:
                    fill_p = min(opens[i], lim_p)
                    filled = True
                elif lim_dir == "SHORT" and highs[i] >= lim_p:
                    fill_p = max(opens[i], lim_p)
                    filled = True

                if filled:
                    sl_d = pending_limit["sl_dist"]
                    d_mult = 1.0 if lim_dir == "LONG" else -1.0
                    open_pos = {
                        "direction": lim_dir,
                        "entry_idx": i,
                        "entry_time": times[i],
                        "entry_price": fill_p,
                        "stop_loss": fill_p - d_mult * sl_d,
                        "tp1": fill_p + d_mult * (1.10 * sl_d),
                        "take_profit": fill_p + d_mult * (2.00 * sl_d),
                        "be_stop": fill_p + d_mult * (0.05 * sl_d),
                        "tp1_hit": False,
                        "regime_mode": pending_limit["regime_mode"],
                    }
                    pending_limit = None

        # 1. Manage active position on bar `i`
        if open_pos is not None:
            direction = open_pos["direction"]
            sl = open_pos["stop_loss"]
            tp = open_pos["take_profit"]
            exit_price: float | None = None
            result: str | None = None
            r_mult = 0.0

            if mode == "minim_sl":
                tp1 = open_pos["tp1"]
                be_stop = open_pos["be_stop"]
                if not open_pos["tp1_hit"]:
                    # Conservative intrabar ordering: SL checked before TP1
                    if direction == "LONG":
                        if lows[i] <= sl:
                            exit_price, result, r_mult = sl, "LOSS", -1.0
                        elif highs[i] >= tp1:
                            open_pos["tp1_hit"] = True
                            open_pos["stop_loss"] = be_stop
                            if highs[i] >= tp:
                                exit_price = tp
                                result = "WIN_FULL_TP2"
                                r_mult = 0.60 * 1.10 + 0.40 * 2.00
                    else:
                        if highs[i] >= sl:
                            exit_price, result, r_mult = sl, "LOSS", -1.0
                        elif lows[i] <= tp1:
                            open_pos["tp1_hit"] = True
                            open_pos["stop_loss"] = be_stop
                            if lows[i] <= tp:
                                exit_price = tp
                                result = "WIN_FULL_TP2"
                                r_mult = 0.60 * 1.10 + 0.40 * 2.00
                else:
                    # Runner management (40% left, SL already at Break-Even +0.05R)
                    if direction == "LONG":
                        if lows[i] <= be_stop:
                            exit_price = be_stop
                            result = "WIN_PARTIAL_BE"
                            r_mult = 0.60 * 1.10 + 0.40 * 0.05
                        elif highs[i] >= tp:
                            exit_price = tp
                            result = "WIN_FULL_TP2"
                            r_mult = 0.60 * 1.10 + 0.40 * 2.00
                    else:
                        if highs[i] >= be_stop:
                            exit_price = be_stop
                            result = "WIN_PARTIAL_BE"
                            r_mult = 0.60 * 1.10 + 0.40 * 0.05
                        elif lows[i] <= tp:
                            exit_price = tp
                            result = "WIN_FULL_TP2"
                            r_mult = 0.60 * 1.10 + 0.40 * 2.00
            else:
                if direction == "LONG":
                    if lows[i] <= sl:
                        exit_price, result, r_mult = sl, "LOSS", -1.0
                    elif highs[i] >= tp:
                        exit_price, result, r_mult = tp, "WIN", float(risk_reward)
                else:
                    if highs[i] >= sl:
                        exit_price, result, r_mult = sl, "LOSS", -1.0
                    elif lows[i] <= tp:
                        exit_price, result, r_mult = tp, "WIN", float(risk_reward)

            if exit_price is not None and result is not None:
                closed_trades.append(
                    {
                        "direction": direction,
                        "entry_time": open_pos["entry_time"],
                        "exit_time": times[i],
                        "entry_price": _safe_round(open_pos["entry_price"], price_dec),
                        "exit_price": _safe_round(exit_price, price_dec),
                        "stop_loss": _safe_round(sl, price_dec),
                        "take_profit": _safe_round(tp, price_dec),
                        "result": result,
                        "r_multiple": round(r_mult, 2),
                        "bars_held": i - open_pos["entry_idx"],
                        "regime_mode": open_pos["regime_mode"],
                    }
                )
                open_pos = None

        # 2. Evaluate new entry strictly on closed bar `i`
        if open_pos is not None or pending_limit is not None:
            continue

        atr_val = atr14_s[i]
        if atr_val is None or atr_val <= 0:
            continue

        # Refresh Hurst every 10 bars on trailing window (<=128 returns) for O(N) speed
        if (i - warmup) % 10 == 0:
            lr_win = log_ret_s[max(1, i - 127) : i + 1]
            last_hurst = _hurst_exponent(lr_win)

        # Bar-i causal oscillators
        hh14 = max(highs[i - 13 : i + 1])
        ll14 = min(lows[i - 13 : i + 1])
        stoch_k = ((closes[i] - ll14) / (hh14 - ll14)) * 100.0 if (hh14 - ll14) > 0 else 50.0
        williams_r = ((hh14 - closes[i]) / (hh14 - ll14)) * -100.0 if (hh14 - ll14) > 0 else -50.0

        sum_tr14 = sum(trs[i - 13 : i + 1])
        chop14 = (
            100.0 * math.log10(sum_tr14 / (hh14 - ll14)) / math.log10(14.0)
            if (hh14 - ll14) > 0 and sum_tr14 > 0
            else 50.0
        )

        tp_win = tps[i - 19 : i + 1]
        tp_mean = sum(tp_win) / 20.0
        mean_dev = sum(abs(x - tp_mean) for x in tp_win) / 20.0
        cci20 = (tps[i] - tp_mean) / (0.015 * mean_dev) if mean_dev > 0 else 0.0

        roc12 = ((closes[i] - closes[i - 12]) / closes[i - 12]) * 100.0 if closes[i - 12] != 0 else 0.0
        sma20_v = sma20_s[i]
        std20_v = std20_s[i]
        z20 = ((closes[i] - sma20_v) / std20_v) if (sma20_v is not None and std20_v and std20_v > 0) else 0.0
        sma50_v = sma50_s[i]
        std50_v = std50_s[i]
        z50 = ((closes[i] - sma50_v) / std50_v) if (sma50_v is not None and std50_v and std50_v > 0) else None
        bb_pct_b = (
            (closes[i] - (sma20_v - 2.0 * std20_v)) / (4.0 * std20_v)
            if (sma20_v is not None and std20_v and std20_v > 0)
            else None
        )
        slope20, _ = _ols_regression(closes[i - 19 : i + 1])

        aroon_h = highs[i - 25 : i + 1]
        aroon_l = lows[i - 25 : i + 1]
        bsh = 25 - max(range(26), key=lambda k: aroon_h[k])
        bsl = 25 - min(range(26), key=lambda k: aroon_l[k])
        aroon_osc = ((25 - bsh) / 25.0 - (25 - bsl) / 25.0) * 100.0

        rsi_hist = [v for v in rsi14_s[max(0, i - 13) : i + 1] if v is not None]
        if len(rsi_hist) >= 14:
            rmin, rmax = min(rsi_hist), max(rsi_hist)
            s_rsi = ((rsi_hist[-1] - rmin) / (rmax - rmin)) * 100.0 if (rmax - rmin) > 0 else 50.0
        else:
            s_rsi = None

        scored = _score_regime_adaptive(
            last_close=closes[i],
            ema9=ema9_s[i],
            ema21=ema21_s[i],
            ema50=ema50_s[i],
            ema200=ema200_s[i],
            hma20=hma20_s[i],
            rsi14=rsi14_s[i],
            stoch_k=stoch_k,
            stoch_rsi=s_rsi,
            macd_hist=macd_hist_s[i],
            cci20=cci20,
            williams_r=williams_r,
            roc12=roc12,
            bb_pct_b=bb_pct_b,
            adx14=adx14_s[i],
            plus_di14=pdi14_s[i],
            minus_di14=mdi14_s[i],
            aroon_osc=aroon_osc,
            st_bias=st_bias_s[i],
            choppiness14=chop14,
            zscore20=z20,
            zscore50=z50,
            linreg_slope20=slope20,
            hurst=last_hurst,
            bars_count=i + 1,
        )

        comp = scored["composite_score"]
        if abs(comp) < entry_threshold:
            continue

        if use_anti_chase_filter:
            gate = _evaluate_trade_gate(
                highs=highs,
                lows=lows,
                closes=closes,
                idx=i,
                atr14=atr_val,
                atr50=atr50_s[i],
                ema21=ema21_s[i],
                rsi14=rsi14_s[i],
                zscore20=z20,
                composite_score=comp,
                confidence_pct=float(scored["confidence_pct"]),
                raw_signal=scored["signal"],
            )
            if not gate["allow_market_entry"]:
                if gate["status"] == "NO_TRADE_VOLATILITY_SHOCK":
                    blocked_vol_shock += 1
                elif gate["status"] == "WAIT_PULLBACK":
                    blocked_anti_chase += 1
                continue

        direction = "LONG" if comp >= entry_threshold else "SHORT"
        sl_dist = eff_sl_mult * atr_val
        if sl_dist <= 0:
            continue

        if mode == "minim_sl":
            # Causal Kalman Filter alignment & fair-value anti-chase check
            kv = float(k_vels[i])
            kl = float(k_levels[i])
            if (direction == "LONG" and (kv <= 0.0 or (closes[i] - kl) > 1.3 * atr_val)) or (
                direction == "SHORT" and (kv >= 0.0 or (kl - closes[i]) > 1.3 * atr_val)
            ):
                blocked_kalman += 1
                continue

            # Place 3-bar pullback limit order at 0.30*ATR retrace (avoids market-chase stop-outs)
            d_mult = 1.0 if direction == "LONG" else -1.0
            pending_limit = {
                "direction": direction,
                "limit_price": closes[i] - d_mult * (0.30 * atr_val),
                "sl_dist": sl_dist,
                "expires_idx": i + 3,
                "regime_mode": scored["regime_mode"],
            }
        else:
            entry_p = opens[i + 1]
            d_mult = 1.0 if direction == "LONG" else -1.0
            open_pos = {
                "direction": direction,
                "entry_idx": i + 1,
                "entry_time": times[i + 1],
                "entry_price": entry_p,
                "stop_loss": entry_p - d_mult * sl_dist,
                "take_profit": entry_p + d_mult * (risk_reward * sl_dist),
                "regime_mode": scored["regime_mode"],
            }

    # Aggregate statistics
    total_trades = len(closed_trades)
    wins = sum(1 for t in closed_trades if str(t["result"]).startswith("WIN"))
    partial_be_wins = sum(1 for t in closed_trades if t["result"] == "WIN_PARTIAL_BE")
    full_sl_count = sum(1 for t in closed_trades if t["result"] == "LOSS")
    losses = full_sl_count
    win_rate_pct = (wins / total_trades) * 100.0 if total_trades > 0 else 0.0
    full_sl_rate_pct = (full_sl_count / total_trades) * 100.0 if total_trades > 0 else 0.0

    max_consec_losses = 0
    cur_consec_losses = 0
    for t in closed_trades:
        if t["result"] == "LOSS":
            cur_consec_losses += 1
            if cur_consec_losses > max_consec_losses:
                max_consec_losses = cur_consec_losses
        else:
            cur_consec_losses = 0

    r_list = [float(t["r_multiple"]) for t in closed_trades]
    win_rs = [r for r in r_list if r > 0]
    loss_rs = [r for r in r_list if r < 0]
    avg_win_r = (sum(win_rs) / len(win_rs)) if win_rs else 0.0
    avg_loss_r = (sum(loss_rs) / len(loss_rs)) if loss_rs else -1.0
    payoff_ratio = (avg_win_r / abs(avg_loss_r)) if (avg_win_r > 0 and abs(avg_loss_r) > 1e-9) else float(risk_reward)

    gross_profit_r = sum(win_rs)
    gross_loss_r = abs(sum(loss_rs))
    if gross_loss_r > 0:
        profit_factor: float | None = gross_profit_r / gross_loss_r
    elif gross_profit_r > 0:
        profit_factor = 99.99
    else:
        profit_factor = 0.0

    expectancy_r = (sum(r_list) / total_trades) if total_trades > 0 else 0.0

    # Equity curve assuming 1.0% risk per trade
    equity = 1.0
    peak_eq = 1.0
    max_dd = 0.0
    trade_returns: list[float] = []
    for r in r_list:
        ret = 0.01 * r
        trade_returns.append(ret)
        equity *= 1.0 + ret
        if equity > peak_eq:
            peak_eq = equity
        dd = (peak_eq - equity) / peak_eq if peak_eq > 0 else 0.0
        if dd > max_dd:
            max_dd = dd

    if len(trade_returns) >= 2:
        mean_tr = sum(trade_returns) / len(trade_returns)
        var_tr = sum((x - mean_tr) ** 2 for x in trade_returns) / (len(trade_returns) - 1)
        std_tr = math.sqrt(max(var_tr, 0.0))
        sharpe_ratio = (mean_tr / std_tr) * math.sqrt(len(trade_returns)) if std_tr > 1e-12 else 0.0
    else:
        sharpe_ratio = 0.0

    sample_warning = (
        f"Low statistical sample ({total_trades} trades < 20); use lookback=1500-2000 for stronger validation."
        if total_trades < 20
        else None
    )

    return {
        "engine_version": "quant_bot_v4_numpy_minim_sl",
        "strategy_mode": mode,
        "symbol": symbol,
        "timeframe": timeframe,
        "bars_total": n,
        "warmup_bars": warmup,
        "bars_simulated": max(0, (n - 1) - warmup),
        "rules": {
            "strategy_mode": mode,
            "entry_score_threshold": entry_threshold,
            "stop_loss_atr_mult": eff_sl_mult,
            "risk_reward": 2.0 if mode == "minim_sl" else risk_reward,
            "partial_tp1_r": 1.1 if mode == "minim_sl" else None,
            "partial_tp1_scale_out_pct": 60 if mode == "minim_sl" else None,
            "auto_break_even_after_tp1": mode == "minim_sl",
            "use_anti_chase_filter": use_anti_chase_filter,
            "execution": (
                "no_lookahead_limit_pullback_0.30_atr"
                if mode == "minim_sl"
                else "no_lookahead_next_bar_open"
            ),
        },
        "filter_stats": {
            "blocked_volatility_shock": blocked_vol_shock,
            "blocked_anti_chase": blocked_anti_chase,
            "blocked_kalman_alignment": blocked_kalman,
            "unfilled_pullback_limits": unfilled_limits,
        },
        "total_trades": total_trades,
        "wins": wins,
        "partial_be_wins": partial_be_wins,
        "losses": losses,
        "full_sl_count": full_sl_count,
        "win_rate_pct": _safe_round(win_rate_pct, 2),
        "full_sl_rate_pct": _safe_round(full_sl_rate_pct, 2),
        "avg_win_r": _safe_round(avg_win_r, 3),
        "avg_loss_r": _safe_round(avg_loss_r, 3),
        "payoff_ratio": _safe_round(payoff_ratio, 3),
        "profit_factor": _safe_round(profit_factor, 2),
        "expectancy_r": _safe_round(expectancy_r, 3),
        "max_consecutive_losses": max_consec_losses,
        "cumulative_return_pct_1pct_risk": _safe_round((equity - 1.0) * 100.0, 2),
        "max_drawdown_pct": _safe_round(max_dd * 100.0, 2),
        "sharpe_ratio": _safe_round(sharpe_ratio, 2),
        "sample_size_warning": sample_warning,
        "has_open_position_at_end": open_pos is not None,
        "recent_trades": closed_trades[-5:],
    }


def compute_position_sizing(
    symbol: str,
    account_balance: float,
    risk_pct: float,
    quant_report: dict[str, Any],
    backtest_report: dict[str, Any] | None = None,
    decimals: int = 2,
    risk_reward: float = 3.0,
) -> dict[str, Any]:
    """Compute institutional ATR & Minim-SL anti-sweep structural lot sizing, R:R, and empirical Half-Kelly."""
    if account_balance <= 0:
        raise ValueError("account_balance must be greater than 0.")
    if risk_pct <= 0 or risk_pct > 25.0:
        raise ValueError("risk_pct must be between 0.01 and 25.0.")
    if risk_reward <= 0.2 or risk_reward > 10.0:
        raise ValueError("risk_reward must be between 0.2 and 10.0.")

    spec = _CONTRACT_SPECS.get(
        symbol,
        {"contract_size": 1.0, "quote_currency": "USD", "unit_label": "units", "min_lot": 0.01},
    )
    price_dec = max(2, min(decimals, 5))
    risk_plan = quant_report.get("risk_plan") or {}
    entry = float(risk_plan.get("entry_reference") or quant_report.get("last_price") or 0.0)
    atr_14 = float(risk_plan.get("atr_14") or 0.0)
    if entry <= 0:
        raise ValueError(f"Invalid entry price for {symbol}.")
    if atr_14 <= 0:
        atr_14 = entry * 0.002

    bias = str(risk_plan.get("bias") or ("LONG" if float(quant_report.get("composite_score", 0)) >= 0 else "SHORT"))
    direction_mult = 1.0 if bias == "LONG" else -1.0

    sl_dist = 1.5 * atr_14
    tp1_dist = 2.0 * atr_14
    tp2_dist = 3.0 * atr_14
    tp_target_dist = float(risk_reward) * sl_dist
    sl_price = entry - direction_mult * sl_dist
    tp1_price = entry + direction_mult * tp1_dist
    tp2_price = entry + direction_mult * tp2_dist
    tp_target_price = entry + direction_mult * tp_target_dist

    risk_amount_usd = account_balance * (risk_pct / 100.0)
    # Convert 1 unit of quote currency PnL into USD
    quote_to_usd = (1.0 / entry) if spec["quote_currency"] == "JPY" else 1.0
    usd_risk_per_unit = sl_dist * quote_to_usd
    position_units = (risk_amount_usd / usd_risk_per_unit) if usd_risk_per_unit > 0 else 0.0

    contract_size = float(spec["contract_size"])
    standard_lots = position_units / contract_size
    notional_usd = position_units * (1.0 if spec["quote_currency"] == "JPY" else entry)
    effective_leverage = notional_usd / account_balance if account_balance > 0 else 0.0

    # Minim-SL / Structural Anti-Sweep Sizing (same USD risk with 2.0-3.2x ATR sweep-safe SL + 60/40 partial split)
    sniper = quant_report.get("sniper_execution_plan") or {}
    struct_entry = float(sniper.get("entry_price_active") or sniper.get("preferred_limit_entry") or entry)
    struct_sl = float(sniper.get("structural_stop_loss") or sl_price)
    struct_sl_dist = abs(struct_entry - struct_sl)
    if struct_sl_dist <= 1e-9:
        struct_sl_dist = sl_dist
    struct_quote_to_usd = (1.0 / struct_entry) if spec["quote_currency"] == "JPY" else 1.0
    struct_units = (
        risk_amount_usd / (struct_sl_dist * struct_quote_to_usd)
        if (struct_sl_dist * struct_quote_to_usd) > 0
        else position_units
    )
    struct_lots = struct_units / contract_size
    struct_tp_target = float(
        sniper.get("tp_max_math")
        or (struct_entry + direction_mult * float(risk_reward) * struct_sl_dist)
    )

    # Half-Kelly from walk-forward backtest (uses empirical payoff_ratio for minim_sl, or risk_reward for classic_rr)
    full_kelly_pct: float | None = None
    half_kelly_raw_pct: float | None = None
    half_kelly_capped_pct: float | None = None
    recommended_risk_pct = risk_pct
    kelly_note = "Insufficient backtest trades (<5); using requested risk_pct."
    bt_mode = str(backtest_report.get("strategy_mode", "classic_rr")) if backtest_report else "classic_rr"
    if backtest_report and bt_mode == "minim_sl" and backtest_report.get("payoff_ratio"):
        kelly_b = float(backtest_report["payoff_ratio"])
    else:
        kelly_b = float(
            backtest_report.get("rules", {}).get("risk_reward", risk_reward)
            if backtest_report
            else risk_reward
        )

    if backtest_report and int(backtest_report.get("total_trades", 0)) >= 5:
        p = float(backtest_report.get("win_rate_pct", 0.0)) / 100.0
        q = 1.0 - p
        if kelly_b > 0:
            raw_k = (p - (q / kelly_b)) * 100.0
            full_kelly_pct = max(0.0, raw_k)
            half_kelly_raw_pct = full_kelly_pct / 2.0
            half_kelly_capped_pct = min(half_kelly_raw_pct, 5.0)
            if half_kelly_capped_pct <= 0.0:
                recommended_risk_pct = 0.0
                kelly_note = (
                    f"Negative/zero backtest edge at payoff {kelly_b:.2f} (Kelly <= 0%); reduce size or stand aside."
                )
            else:
                recommended_risk_pct = min(risk_pct, half_kelly_capped_pct)
                kelly_note = (
                    f"Half-Kelly positive edge confirmed ({bt_mode}, payoff {kelly_b:.2f}); capped at min(requested risk_pct, Half-Kelly, 5%)."
                )

    trade_gate = quant_report.get("trade_gate") or {}
    binary_dec = quant_report.get("binary_decision") or {}
    gate_status = str(trade_gate.get("status") or "CLEAR")
    allow_market_entry = bool(trade_gate.get("allow_market_entry", True))
    gate_guidance = str(
        binary_dec.get("rule")
        or trade_gate.get("action_guidance")
        or "Use structural_sizing with limit pullback order inside sniper_execution_plan.entry_zone."
    )
    if gate_status == "NO_TRADE_VOLATILITY_SHOCK":
        recommended_risk_pct = 0.0
        kelly_note = "Trade Gate blocked (NO_TRADE_VOLATILITY_SHOCK); recommended risk overridden to 0%."

    rec_scale = (recommended_risk_pct / risk_pct) if risk_pct > 0 else 0.0
    mc_summary = (quant_report.get("heavy_math") or {}).get("monte_carlo_first_passage") or {}

    return {
        "engine_version": "quant_bot_v4_numpy_minim_sl",
        "symbol": symbol,
        "timeframe": quant_report.get("timeframe"),
        "signal": quant_report.get("signal"),
        "raw_signal": quant_report.get("raw_signal", quant_report.get("signal")),
        "binary_decision": binary_dec.get("decision", "HARD_NO_TRADE"),
        "allow_trade": bool(binary_dec.get("allow_trade", False)),
        "trade_gate_status": gate_status,
        "allow_market_entry": allow_market_entry,
        "trade_gate_guidance": gate_guidance,
        "regime_mode": quant_report.get("regime_mode"),
        "bias": bias,
        "account_balance_usd": _safe_round(account_balance, 2),
        "requested_risk_pct": _safe_round(risk_pct, 2),
        "risk_amount_usd": _safe_round(risk_amount_usd, 2),
        "entry_price": _safe_round(entry, price_dec),
        "atr_14": _safe_round(atr_14, price_dec + 1),
        "stop_loss": _safe_round(sl_price, price_dec),
        "stop_distance": _safe_round(sl_dist, price_dec + 1),
        "take_profit_1": _safe_round(tp1_price, price_dec),
        "take_profit_2": _safe_round(tp2_price, price_dec),
        "take_profit_target": _safe_round(tp_target_price, price_dec),
        "rr_ratio_tp1": _safe_round(tp1_dist / sl_dist, 2),
        "rr_ratio_tp2": _safe_round(tp2_dist / sl_dist, 2),
        "rr_ratio_target": _safe_round(risk_reward, 2),
        "contract_size": contract_size,
        "unit_label": spec["unit_label"],
        "position_units": _safe_round(position_units, 4),
        "standard_lots": _safe_round(standard_lots, 4),
        "mini_lots": _safe_round(standard_lots * 10.0, 3),
        "micro_lots": _safe_round(standard_lots * 100.0, 2),
        "notional_value_usd": _safe_round(notional_usd, 2),
        "effective_leverage": _safe_round(effective_leverage, 2),
        "structural_sizing": {
            "order_type": sniper.get("order_type", "LIMIT_PULLBACK"),
            "recommended_entry_mode": sniper.get("recommended_entry_mode", "LIMIT_PULLBACK"),
            "entry_price_active": _safe_round(struct_entry, price_dec),
            "sniper_entry_zone_low": sniper.get("entry_zone_low"),
            "sniper_entry_zone_high": sniper.get("entry_zone_high"),
            "preferred_limit_entry": sniper.get("preferred_limit_entry", _safe_round(struct_entry, price_dec)),
            "structural_stop_loss": _safe_round(struct_sl, price_dec),
            "structural_stop_distance": _safe_round(struct_sl_dist, price_dec + 1),
            "structural_sl_source": sniper.get("structural_sl_source", "MINIM_SL_ANTISWEEP"),
            "tp1_safe_1_1r": sniper.get("tp1_math", sniper.get("tp1_safe_1_1r")),
            "tp1_math": sniper.get("tp1_math", sniper.get("tp1_safe_1_1r")),
            "tp1_r_multiple": sniper.get("tp1_r_multiple"),
            "tp1_scale_out_lots_60pct": _safe_round(struct_lots * 0.60, 4),
            "break_even_stop_after_tp1": sniper.get("break_even_stop_after_tp1"),
            "tp2_runner_2_0r": sniper.get("tp2_math", sniper.get("take_profit_2r")),
            "tp2_math": sniper.get("tp2_math", sniper.get("take_profit_2r")),
            "tp2_r_multiple": sniper.get("tp2_r_multiple"),
            "tp2_runner_lots_40pct": _safe_round(struct_lots * 0.40, 4),
            "tp_max_math": sniper.get("tp_max_math", sniper.get("take_profit_3r")),
            "tp_max_r_multiple": sniper.get("tp_max_r_multiple"),
            "take_profit_target": _safe_round(struct_tp_target, price_dec),
            "structural_position_units": _safe_round(struct_units, 4),
            "structural_standard_lots": _safe_round(struct_lots, 4),
            "recommended_structural_lots": _safe_round(struct_lots * rec_scale, 4),
            "monte_carlo_prob_hit_tp1_pct": mc_summary.get("prob_hit_tp1_pct"),
            "monte_carlo_prob_hit_tp2_pct": mc_summary.get("prob_hit_tp2_pct"),
            "monte_carlo_prob_hit_tp_max_pct": mc_summary.get("prob_hit_tp_max_pct"),
            "monte_carlo_prob_full_sl_pct": mc_summary.get("prob_full_sl_pct"),
            "monte_carlo_expected_value_r": mc_summary.get("expected_value_r"),
        },
        "kelly_sizing": {
            "strategy_mode": bt_mode,
            "risk_reward": _safe_round(risk_reward, 2),
            "empirical_payoff_ratio": _safe_round(kelly_b, 3),
            "backtest_trades": backtest_report.get("total_trades", 0) if backtest_report else 0,
            "backtest_win_rate_pct": backtest_report.get("win_rate_pct") if backtest_report else None,
            "backtest_full_sl_rate_pct": backtest_report.get("full_sl_rate_pct") if backtest_report else None,
            "backtest_profit_factor": backtest_report.get("profit_factor") if backtest_report else None,
            "backtest_expectancy_r": backtest_report.get("expectancy_r") if backtest_report else None,
            "full_kelly_pct": _safe_round(full_kelly_pct, 2),
            "half_kelly_raw_pct": _safe_round(half_kelly_raw_pct, 2),
            "half_kelly_capped_pct": _safe_round(half_kelly_capped_pct, 2),
            "recommended_risk_pct": _safe_round(recommended_risk_pct, 2),
            "recommended_standard_lots": _safe_round(standard_lots * rec_scale, 4),
            "note": kelly_note,
        },
    }


def _pearson_corr(xs: list[float], ys: list[float]) -> float | None:
    n = len(xs)
    if n < 5 or n != len(ys):
        return None
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if dx <= 1e-12 or dy <= 1e-12:
        return None
    return max(-1.0, min(1.0, num / (dx * dy)))


def compute_correlation_matrix(
    candles_by_symbol: dict[str, list[dict[str, Any]]],
    timeframe: str,
) -> dict[str, Any]:
    """Compute rolling Pearson correlation matrix, USD divergence proxy, and NumPy PCA Eigenvalue factors."""
    symbols = list(candles_by_symbol.keys())

    # Build time -> log_return map per symbol
    ret_maps: dict[str, dict[int, float]] = {}
    cum_ret_20: dict[str, float] = {}
    for sym, bars in candles_by_symbol.items():
        rmap: dict[int, float] = {}
        for i in range(1, len(bars)):
            c_prev = float(bars[i - 1]["close"])
            c_curr = float(bars[i]["close"])
            if c_prev > 0 and c_curr > 0:
                rmap[int(bars[i]["time"])] = math.log(c_curr / c_prev)
        ret_maps[sym] = rmap
        if len(bars) >= 2:
            win = min(20, len(bars) - 1)
            c0 = float(bars[-1 - win]["close"])
            c1 = float(bars[-1]["close"])
            if c0 > 0 and c1 > 0:
                cum_ret_20[sym] = ((c1 - c0) / c0) * 100.0

    matrix: dict[str, dict[str, float | None]] = {s: {} for s in symbols}
    pair_details: list[dict[str, Any]] = []

    for idx_a, sym_a in enumerate(symbols):
        for idx_b, sym_b in enumerate(symbols):
            if sym_a == sym_b:
                matrix[sym_a][sym_b] = 1.0
                continue
            common_ts = sorted(set(ret_maps[sym_a].keys()) & set(ret_maps[sym_b].keys()))
            xs = [ret_maps[sym_a][t] for t in common_ts]
            ys = [ret_maps[sym_b][t] for t in common_ts]
            corr = _pearson_corr(xs, ys)
            rounded = _safe_round(corr, 4)
            matrix[sym_a][sym_b] = rounded
            if idx_a < idx_b and rounded is not None:
                pair_details.append(
                    {
                        "pair": f"{sym_a}/{sym_b}",
                        "symbol_a": sym_a,
                        "symbol_b": sym_b,
                        "correlation": rounded,
                        "aligned_observations": len(common_ts),
                        "relationship": (
                            "STRONG POSITIVE"
                            if rounded >= 0.65
                            else (
                                "STRONG NEGATIVE"
                                if rounded <= -0.65
                                else (
                                    "MODERATE POSITIVE"
                                    if rounded >= 0.35
                                    else (
                                        "MODERATE NEGATIVE"
                                        if rounded <= -0.35
                                        else "WEAK / UNCORRELATED"
                                    )
                                )
                            )
                        ),
                    }
                )

    pair_details.sort(key=lambda d: abs(d["correlation"]), reverse=True)

    # USD Index Strength Proxy & Gold-vs-USD Divergence
    usd_components: list[float] = []
    if "EURUSD" in cum_ret_20:
        usd_components.append(-cum_ret_20["EURUSD"])
    if "GBPUSD" in cum_ret_20:
        usd_components.append(-cum_ret_20["GBPUSD"])
    if "USDJPY" in cum_ret_20:
        usd_components.append(cum_ret_20["USDJPY"])

    usd_proxy_pct = (sum(usd_components) / len(usd_components)) if usd_components else None
    xau_ret = cum_ret_20.get("XAUUSD")
    gold_usd_div: float | None = None
    div_label = "UNAVAILABLE"
    if xau_ret is not None and usd_proxy_pct is not None:
        gold_usd_div = xau_ret + usd_proxy_pct
        if gold_usd_div >= 0.35:
            div_label = "BULLISH GOLD DIVERGENCE (Gold outperforming USD strength)"
        elif gold_usd_div <= -0.35:
            div_label = "BEARISH GOLD DIVERGENCE (Gold lagging USD weakness)"
        else:
            div_label = "ALIGNED WITH USD MACRO"

    # NumPy PCA Eigenvalue Decomposition
    pca_factors = compute_pca_factor_decomposition(matrix=matrix, symbols=symbols)

    return {
        "engine_version": "quant_bot_v4_numpy_minim_sl",
        "timeframe": timeframe,
        "symbols_included": symbols,
        "matrix": matrix,
        "strongest_pairs": pair_details,
        "pca_factors": pca_factors,
        "usd_divergence_proxy": {
            "lookback_bars": 20,
            "usd_strength_proxy_pct": _safe_round(usd_proxy_pct, 3),
            "symbol_returns_pct": {k: _safe_round(v, 3) for k, v in cum_ret_20.items()},
            "gold_vs_usd_divergence_pct": _safe_round(gold_usd_div, 3),
            "divergence_signal": div_label,
        },
    }
