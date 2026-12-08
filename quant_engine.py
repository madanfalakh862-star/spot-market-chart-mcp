"""Institutional Quantitative Analysis Engine (60 mathematical/statistical formulas).

Pure-Python implementation using only the standard library (`math`) so it runs in
milliseconds with minimal memory footprint on lightweight cloud containers.
"""

from __future__ import annotations

import math
from typing import Any

from config import TIMEFRAMES

_BARS_PER_YEAR: dict[str, float] = {
    "M1": 252.0 * 24.0 * 60.0,
    "M5": 252.0 * 24.0 * 12.0,
    "M15": 252.0 * 24.0 * 4.0,
    "H1": 252.0 * 24.0,
    "H4": 252.0 * 6.0,
    "D1": 252.0,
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


def _hma_last(values: list[float], period: int) -> float | None:
    half = max(1, period // 2)
    sqrt_p = max(1, int(round(math.sqrt(period))))
    wma_half = _wma_series(values, half)
    wma_full = _wma_series(values, period)
    diff = [
        2.0 * h - f
        for h, f in zip(wma_half, wma_full)
        if h is not None and f is not None
    ]
    if len(diff) < sqrt_p:
        return None
    hma = _wma_series(diff, sqrt_p)
    return hma[-1]


def _dema_last(values: list[float], period: int) -> float | None:
    ema1 = _ema_series(values, period)
    valid1 = [v for v in ema1 if v is not None]
    if len(valid1) < period:
        return None
    ema2 = _ema_series(valid1, period)
    if ema2[-1] is None:
        return None
    return 2.0 * valid1[-1] - ema2[-1]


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


def _adx_di(
    highs: list[float], lows: list[float], closes: list[float], period: int = 14
) -> tuple[float | None, float | None, float | None]:
    n = len(closes)
    if n < period * 2 + 1:
        return None, None, None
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

    dx_list: list[float] = []
    last_pdi: float | None = None
    last_mdi: float | None = None
    for tr_v, p_v, m_v in zip(sm_tr, sm_plus, sm_minus):
        if tr_v is None or p_v is None or m_v is None or tr_v <= 0:
            continue
        pdi = 100.0 * p_v / tr_v
        mdi = 100.0 * m_v / tr_v
        last_pdi = pdi
        last_mdi = mdi
        denom = pdi + mdi
        dx_list.append(100.0 * abs(pdi - mdi) / denom if denom > 0 else 0.0)

    if len(dx_list) < period:
        return None, last_pdi, last_mdi
    adx_series = _wilder_smooth(dx_list, period)
    return adx_series[-1], last_pdi, last_mdi


def _supertrend(
    highs: list[float],
    lows: list[float],
    closes: list[float],
    period: int = 10,
    mult: float = 3.0,
) -> tuple[float | None, int | None]:
    n = len(closes)
    if n < period + 2:
        return None, None
    trs = _true_ranges(highs, lows, closes)
    atrs = _wilder_smooth(trs, period)

    final_upper: list[float | None] = [None] * n
    final_lower: list[float | None] = [None] * n
    st: list[float | None] = [None] * n
    direction: list[int] = [1] * n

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

        prev_dir = direction[i - 1]
        if prev_dir == 1:
            direction[i] = -1 if closes[i] < fl else 1
        else:
            direction[i] = 1 if closes[i] > fu else -1
        st[i] = fl if direction[i] == 1 else fu

    return st[-1], direction[-1]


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


def compute_quant_analysis(
    symbol: str,
    timeframe: str,
    candles: list[dict[str, Any]],
    decimals: int = 2,
) -> dict[str, Any]:
    """Compute all 60 quantitative formulas, composite score, regime, and ATR risk plan."""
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

    # Log returns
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

    # Stochastic %K / %D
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

    # CCI 20
    tps = [(h + l + c) / 3.0 for h, l, c in zip(highs, lows, closes)]
    tp_win = tps[-20:]
    tp_mean = sum(tp_win) / len(tp_win)
    mean_dev = sum(abs(x - tp_mean) for x in tp_win) / len(tp_win)
    cci20 = (tps[-1] - tp_mean) / (0.015 * mean_dev) if mean_dev > 0 else 0.0

    # Williams %R 14
    hh14 = max(highs[-14:])
    ll14 = min(lows[-14:])
    williams_r = (
        ((hh14 - last_close) / (hh14 - ll14)) * -100.0 if (hh14 - ll14) > 0 else -50.0
    )

    # ROC 12
    roc12 = (
        ((last_close - closes[-13]) / closes[-13]) * 100.0
        if n >= 13 and closes[-13] != 0
        else None
    )

    # --- 3. Volatility, Channels & Risk (21-30) ---
    trs = _true_ranges(highs, lows, closes)
    atr_s = _wilder_smooth(trs, 14)
    atr14 = atr_s[-1]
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

    # Kaufman Efficiency Ratio 20
    er_n = min(20, n - 1)
    net_change = abs(closes[-1] - closes[-1 - er_n])
    path_len = sum(abs(closes[i] - closes[i - 1]) for i in range(n - er_n, n))
    kaufman_er = (net_change / path_len) if path_len > 0 else 0.0

    # Choppiness Index 14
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

    # Parkinson Volatility (high-low range estimator)
    pk_terms = [
        (math.log(h / l) ** 2) for h, l in zip(highs[-50:], lows[-50:]) if h > 0 and l > 0 and h >= l
    ]
    parkinson_vol = (
        math.sqrt((sum(pk_terms) / (4.0 * len(pk_terms) * math.log(2.0))) * bars_per_year) * 100.0
        if pk_terms
        else 0.0
    )

    # Garman-Klass Volatility (OHLC estimator)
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

    # --- Multi-Factor Quantitative Composite Score (-100 to +100) ---
    score = 0.0
    # Trend votes (up to +/-40)
    for ma_v, w in ((ema9, 5), (ema21, 7), (ema50, 9), (ema200, 10), (hma20, 9)):
        if ma_v is not None:
            score += w if last_close > ma_v else -w
    # Momentum votes (up to +/-30)
    if rsi14 is not None:
        if rsi14 > 55:
            score += 8
        elif rsi14 < 45:
            score -= 8
    if macd_hist is not None:
        score += 10 if macd_hist > 0 else -10
    if roc12 is not None:
        score += 6 if roc12 > 0 else -6
    if cci20 > 50:
        score += 6
    elif cci20 < -50:
        score -= 6
    # Directional / Structure votes (up to +/-30)
    if st_bias is not None:
        score += 12 * st_bias
    if plus_di14 is not None and minus_di14 is not None:
        score += 8 if plus_di14 > minus_di14 else -8
    if linreg_slope20 is not None:
        score += 10 if linreg_slope20 > 0 else -10

    composite_score = max(-100.0, min(100.0, score))

    if composite_score >= 45:
        verdict = "STRONG BUY"
    elif composite_score >= 15:
        verdict = "BUY"
    elif composite_score <= -45:
        verdict = "STRONG SELL"
    elif composite_score <= -15:
        verdict = "SELL"
    else:
        verdict = "NEUTRAL"

    # Market Regime classification
    is_trending = (adx14 is not None and adx14 >= 22) or (hurst is not None and hurst >= 0.55)
    if is_trending and composite_score > 10:
        regime = "Trending Bullish"
    elif is_trending and composite_score < -10:
        regime = "Trending Bearish"
    elif choppiness14 >= 58 or (hurst is not None and hurst < 0.45):
        regime = "Mean-Reverting / Choppy Range"
    else:
        regime = "Transitional / Balanced"

    # ATR-based Risk Plan
    atr_safe = atr14 if (atr14 and atr14 > 0) else (last_close * 0.002)
    direction_mult = 1.0 if composite_score >= 0 else -1.0
    risk_plan = {
        "bias": "LONG" if composite_score >= 0 else "SHORT",
        "entry_reference": _safe_round(last_close, price_dec),
        "stop_loss_1_5_atr": _safe_round(last_close - direction_mult * 1.5 * atr_safe, price_dec),
        "take_profit_1_2_atr": _safe_round(last_close + direction_mult * 2.0 * atr_safe, price_dec),
        "take_profit_2_3_atr": _safe_round(last_close + direction_mult * 3.0 * atr_safe, price_dec),
        "support_s1": _safe_round(pivot_s1, price_dec),
        "resistance_r1": _safe_round(pivot_r1, price_dec),
        "swing_high_50": _safe_round(swing_high, price_dec),
        "swing_low_50": _safe_round(swing_low, price_dec),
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
        "symbol": symbol,
        "timeframe": timeframe,
        "bars_analyzed": n,
        "last_price": _safe_round(last_close, price_dec),
        "formula_count": len(formulas),
        "composite_score": _safe_round(composite_score, 1),
        "signal": verdict,
        "regime": regime,
        "signal_breakdown": {
            "bullish": bull_count,
            "bearish": bear_count,
            "neutral_or_info": neut_count,
        },
        "risk_plan": risk_plan,
        "formulas": formulas,
    }
