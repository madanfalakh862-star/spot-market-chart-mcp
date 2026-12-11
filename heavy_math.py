"""Institutional Heavy-Math Quantitative Engine (NumPy) — Quant Bot v4.

Implements 5 vectorized institutional mathematical models using NumPy:
1. Adaptive 2-State Kalman Filter (Bayesian State-Space Local Linear Trend)
2. GARCH(1,1) Conditional Volatility Forecasting (Quasi-MLE Variance Targeting)
3. Ornstein-Uhlenbeck (OU) Mean-Reversion Half-Life & Equilibrium Z-Score
4. Monte Carlo First-Passage Probability Simulation (3,000 Fat-Tail Bootstrap Paths
   with Intrabar Wick Excursions, Partial TP1 + Auto Break-Even & Expected Value EV)
5. PCA Eigenvalue Factor Decomposition (Macro/USD vs Idiosyncratic Gold Safe-Haven)
"""

from __future__ import annotations

import hashlib
import math
from typing import Any

import numpy as np


def _safe_round(val: float | None, digits: int = 4) -> float | None:
    if val is None or not math.isfinite(val):
        return None
    return round(float(val), digits)


def compute_kalman_filter_series(
    closes: np.ndarray,
    atr_series: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run causal 2-state Local Linear Trend Kalman Filter over price series.

    State vector: x_t = [level_t, velocity_t]^T
    Transition:   F   = [[1, 1], [0, 1]]
    Observation:  H   = [1, 0]

    Returns (levels, velocities, estimation_stds) of shape (n,).
    """
    n = len(closes)
    levels = np.empty(n, dtype=np.float64)
    velocities = np.empty(n, dtype=np.float64)
    stds = np.empty(n, dtype=np.float64)

    if n == 0:
        return levels, velocities, stds

    # Initial state
    x_level = float(closes[0])
    x_vel = float(closes[1] - closes[0]) if n >= 2 else 0.0

    # Baseline scale for process & observation noise
    diffs = np.diff(closes) if n >= 2 else np.array([max(abs(x_level) * 0.001, 1e-6)])
    base_var = float(np.var(diffs)) if len(diffs) >= 2 else max((x_level * 0.001) ** 2, 1e-12)
    base_var = max(base_var, 1e-12)

    p00, p01, p11 = base_var * 2.0, 0.0, base_var * 0.25

    for i in range(n):
        z = float(closes[i])
        if atr_series is not None and np.isfinite(atr_series[i]) and atr_series[i] > 0:
            r_var = max((float(atr_series[i]) * 0.55) ** 2, 1e-12)
        else:
            r_var = base_var

        q_level = r_var * 0.14
        q_vel = r_var * 0.018

        # Predict step: x = F x, P = F P F^T + Q
        pred_level = x_level + x_vel
        pred_vel = x_vel * 0.96  # mild velocity damping to prevent runaway overshoot

        pp00 = p00 + 2.0 * p01 + p11 + q_level
        pp01 = (p01 + p11) * 0.96
        pp11 = (p11 * 0.96 * 0.96) + q_vel

        # Update step: innovation y = z - H x_pred, S = H P H^T + R
        innov = z - pred_level
        s_var = pp00 + r_var
        k0 = pp00 / s_var
        k1 = pp01 / s_var

        x_level = pred_level + k0 * innov
        x_vel = pred_vel + k1 * innov

        p00 = max((1.0 - k0) * pp00, 1e-12)
        p01 = (1.0 - k0) * pp01
        p11 = max(pp11 - k1 * pp01, 1e-12)

        levels[i] = x_level
        velocities[i] = x_vel
        stds[i] = math.sqrt(p00)

    return levels, velocities, stds


def compute_kalman_filter(
    closes: np.ndarray,
    atr_series: np.ndarray | None,
    atr_safe: float,
    price_dec: int = 2,
) -> dict[str, Any]:
    """Compute Bayesian Kalman Filter state estimate and fair-value deviation."""
    levels, velocities, stds = compute_kalman_filter_series(closes, atr_series)
    last_close = float(closes[-1])
    k_price = float(levels[-1])
    k_vel = float(velocities[-1])
    k_std = float(stds[-1])
    prev_vel = float(velocities[-2]) if len(velocities) >= 2 else k_vel
    k_accel = k_vel - prev_vel

    vel_atr = k_vel / atr_safe if atr_safe > 0 else 0.0
    z_dev = (last_close - k_price) / atr_safe if atr_safe > 0 else 0.0

    if vel_atr >= 0.08:
        trend_state = "BULLISH_ACCELERATING" if k_accel >= 0 else "BULLISH_DECELERATING"
    elif vel_atr <= -0.08:
        trend_state = "BEARISH_ACCELERATING" if k_accel <= 0 else "BEARISH_DECELERATING"
    else:
        trend_state = "FLAT_EQUILIBRIUM"

    return {
        "kalman_fair_value": _safe_round(k_price, price_dec),
        "kalman_velocity": _safe_round(k_vel, price_dec + 2),
        "kalman_velocity_atr": _safe_round(vel_atr, 3),
        "kalman_acceleration": _safe_round(k_accel, price_dec + 2),
        "kalman_uncertainty_std": _safe_round(k_std, price_dec + 1),
        "price_vs_kalman_atr": _safe_round(z_dev, 2),
        "trend_state": trend_state,
    }


def compute_garch11_forecast(
    log_returns: np.ndarray,
    bars_per_year: float = 252.0 * 24.0,
) -> dict[str, Any]:
    """Fit GARCH(1,1) via vectorized variance-targeted quasi-MLE and forecast 1/4/12-bar volatility.

    sigma_t^2 = omega + alpha * eps_{t-1}^2 + beta * sigma_{t-1}^2
    """
    n = len(log_returns)
    if n < 25:
        sigma = float(np.std(log_returns, ddof=1)) if n >= 2 else 0.002
        sigma = max(sigma, 1e-6)
        return {
            "alpha": 0.08,
            "beta": 0.88,
            "persistence": 0.96,
            "sigma_1bar_pct": _safe_round(sigma * 100.0, 4),
            "sigma_4bar_pct": _safe_round(sigma * 2.0 * 100.0, 4),
            "sigma_12bar_pct": _safe_round(sigma * math.sqrt(12.0) * 100.0, 4),
            "long_run_sigma_pct": _safe_round(sigma * 100.0, 4),
            "annualized_garch_vol_pct": _safe_round(sigma * math.sqrt(bars_per_year) * 100.0, 2),
            "vol_expansion_ratio": 1.0,
            "garch_regime": "NORMAL",
            "conditional_sigma_series_tail": [sigma],
        }

    r = log_returns - float(np.mean(log_returns))
    r2 = r * r
    uncond_var = max(float(np.mean(r2)), 1e-12)

    # Compact stationary grid for fast (<2ms) quasi-MLE parameter calibration
    best_ll = -1e30
    best_alpha = 0.08
    best_beta = 0.88
    best_last_var = uncond_var

    alphas = (0.04, 0.07, 0.11, 0.16, 0.22)
    betas = (0.72, 0.80, 0.86, 0.91, 0.94)

    for alpha in alphas:
        for beta in betas:
            if alpha + beta >= 0.985:
                continue
            omega = uncond_var * (1.0 - alpha - beta)
            h = np.empty(n, dtype=np.float64)
            v = uncond_var
            for i in range(n):
                h[i] = v
                v = omega + alpha * float(r2[i]) + beta * v
                if v < 1e-12:
                    v = 1e-12
            # Gaussian quasi-log-likelihood (up to constant)
            ll = -0.5 * float(np.sum(np.log(h) + (r2 / h)))
            if ll > best_ll:
                best_ll = ll
                best_alpha = alpha
                best_beta = beta
                best_last_var = v

    persistence = best_alpha + best_beta
    omega = uncond_var * (1.0 - persistence)

    # Multi-step analytic GARCH(1,1) variance forecasts: E[sigma^2_{t+k}] = uncond + persistence^(k-1)*(h_{t+1} - uncond)
    h1 = max(best_last_var, 1e-12)
    var_4bar = sum(
        max(uncond_var + (persistence ** k) * (h1 - uncond_var), 1e-12) for k in range(4)
    )
    var_12bar = sum(
        max(uncond_var + (persistence ** k) * (h1 - uncond_var), 1e-12) for k in range(12)
    )

    sigma_1 = math.sqrt(h1)
    sigma_4 = math.sqrt(var_4bar)
    sigma_12 = math.sqrt(var_12bar)
    long_run_sigma = math.sqrt(uncond_var)
    vol_ratio = sigma_1 / long_run_sigma if long_run_sigma > 1e-12 else 1.0

    if vol_ratio >= 1.75:
        garch_regime = "VOLATILITY_SHOCK"
    elif vol_ratio >= 1.30:
        garch_regime = "ELEVATED"
    elif vol_ratio <= 0.78:
        garch_regime = "CALM"
    else:
        garch_regime = "NORMAL"

    return {
        "alpha": round(best_alpha, 3),
        "beta": round(best_beta, 3),
        "persistence": round(persistence, 3),
        "sigma_1bar_pct": _safe_round(sigma_1 * 100.0, 4),
        "sigma_4bar_pct": _safe_round(sigma_4 * 100.0, 4),
        "sigma_12bar_pct": _safe_round(sigma_12 * 100.0, 4),
        "long_run_sigma_pct": _safe_round(long_run_sigma * 100.0, 4),
        "annualized_garch_vol_pct": _safe_round(sigma_1 * math.sqrt(bars_per_year) * 100.0, 2),
        "vol_expansion_ratio": _safe_round(vol_ratio, 2),
        "garch_regime": garch_regime,
        "sigma_1bar_raw": sigma_1,
        "long_run_sigma_raw": long_run_sigma,
    }


def compute_ornstein_uhlenbeck(
    closes: np.ndarray,
    price_dec: int = 2,
    window: int = 120,
) -> dict[str, Any]:
    """Estimate Ornstein-Uhlenbeck (OU) mean-reversion speed, half-life, and equilibrium Z-score.

    dX_t = theta * (mu - X_t) dt + sigma dW_t
    Estimated on trailing log-prices via exact AR(1) OLS: delta_x = a + b * x_{t-1} + eps.
    """
    sub = closes[-min(len(closes), window) :]
    if len(sub) < 25 or np.any(sub <= 0):
        return {
            "theta": 0.0,
            "half_life_bars": None,
            "equilibrium_price": _safe_round(float(closes[-1]), price_dec),
            "ou_zscore": 0.0,
            "ou_regime": "INSUFFICIENT_DATA",
        }

    log_p = np.log(sub)
    x_lag = log_p[:-1]
    dx = np.diff(log_p)

    # OLS: dx = a + b * x_lag
    x_mean = float(np.mean(x_lag))
    y_mean = float(np.mean(dx))
    dx_c = x_lag - x_mean
    dy_c = dx - y_mean
    denom = float(np.dot(dx_c, dx_c))
    if denom <= 1e-14:
        b = 0.0
    else:
        b = float(np.dot(dx_c, dy_c)) / denom
    a = y_mean - b * x_mean

    resid = dx - (a + b * x_lag)
    sigma_eta = float(np.std(resid, ddof=1)) if len(resid) >= 2 else 1e-6

    if -0.99 < b < -1e-4:
        theta = -b
        half_life = -math.log(2.0) / math.log(1.0 + b)
        mu_log = -a / b
        eq_price = math.exp(mu_log)
        # Stationary OU standard deviation: sigma_eq = sigma_eta / sqrt(1 - (1+b)^2)
        denom_eq = max(1.0 - (1.0 + b) ** 2, 1e-6)
        sigma_eq = max(sigma_eta / math.sqrt(denom_eq), 1e-6)
        ou_z = (float(log_p[-1]) - mu_log) / sigma_eq
        # Guard extreme extrapolated equilibrium prices when b is tiny
        if abs(ou_z) > 8.0 or eq_price <= 0 or eq_price > float(sub[-1]) * 3.0 or eq_price < float(sub[-1]) * 0.33:
            eq_price = float(np.mean(sub[-50:]))
            std_p = max(float(np.std(sub[-50:], ddof=1)), 1e-6)
            ou_z = (float(sub[-1]) - eq_price) / std_p
        if half_life <= 14.0:
            ou_regime = "FAST_MEAN_REVERSION"
        elif half_life <= 40.0:
            ou_regime = "MODERATE_MEAN_REVERSION"
        else:
            ou_regime = "SLOW_DRIFT_TRENDING"
    else:
        theta = 0.0
        half_life = None
        eq_price = float(np.mean(sub[-50:]))
        std_p = max(float(np.std(sub[-50:], ddof=1)), 1e-6)
        ou_z = (float(sub[-1]) - eq_price) / std_p
        ou_regime = "TRENDING_NON_STATIONARY"

    return {
        "theta": _safe_round(theta, 5),
        "half_life_bars": _safe_round(half_life, 1) if half_life is not None else None,
        "equilibrium_price": _safe_round(eq_price, price_dec),
        "ou_zscore": _safe_round(ou_z, 2),
        "ou_regime": ou_regime,
    }


def _simulate_garch_mc_paths(
    symbol: str,
    last_bar_time: int,
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    bias: str,
    entry_price: float,
    garch_info: dict[str, Any],
    kalman_info: dict[str, Any],
    ou_info: dict[str, Any],
    n_paths: int = 3000,
    horizon_bars: int = 36,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Generate deterministic vectorized GARCH(1,1) + Fat-Tail Bootstrap + Kalman/OU OHLC paths.

    Returns `(path_highs, path_lows, path_closes, sigma_1bar_raw)`.
    """
    log_rets = np.diff(np.log(np.maximum(closes, 1e-9)))
    tail_n = min(len(log_rets), 180)
    recent_rets = log_rets[-tail_n:] if tail_n >= 10 else np.array([0.001, -0.001])
    emp_std = max(float(np.std(recent_rets, ddof=1)), 1e-6)
    std_resids = (recent_rets - float(np.mean(recent_rets))) / emp_std

    w_n = min(len(closes), 180)
    o_sub = opens[-w_n:]
    h_sub = highs[-w_n:]
    l_sub = lows[-w_n:]
    c_sub = closes[-w_n:]
    bar_top = np.maximum(o_sub, c_sub)
    bar_bot = np.minimum(o_sub, c_sub)
    up_wicks = np.maximum((h_sub - bar_top) / np.maximum(c_sub, 1e-9), 0.0)
    dn_wicks = np.maximum((bar_bot - l_sub) / np.maximum(c_sub, 1e-9), 0.0)

    sig1 = float(garch_info.get("sigma_1bar_raw") or emp_std)
    sig_lr = float(garch_info.get("long_run_sigma_raw") or emp_std)
    persistence = float(garch_info.get("persistence") or 0.94)
    h1_var = sig1 * sig1
    lr_var = sig_lr * sig_lr
    k_idx = np.arange(horizon_bars, dtype=np.float64)
    step_sigmas = np.sqrt(np.maximum(lr_var + (persistence ** k_idx) * (h1_var - lr_var), 1e-12))

    k_vel = float(kalman_info.get("kalman_velocity") or 0.0)
    raw_drift = (k_vel / max(entry_price, 1e-9)) * 0.45
    raw_drift = max(-0.35 * sig1, min(0.35 * sig1, raw_drift))
    drift_curve = raw_drift * (0.85 ** k_idx)

    ou_hl = ou_info.get("half_life_bars")
    ou_eq = float(ou_info.get("equilibrium_price") or entry_price)
    ou_pull = 0.0
    if ou_hl is not None and float(ou_hl) > 1.0 and float(ou_hl) <= 40.0 and ou_eq > 0 and entry_price > 0:
        theta_eff = min(0.15, math.log(2.0) / float(ou_hl))
        ou_pull = theta_eff * math.log(ou_eq / entry_price)
        ou_pull = max(-0.30 * sig1, min(0.30 * sig1, ou_pull))
    total_drift = drift_curve + ou_pull * (0.90 ** k_idx)

    seed_bytes = hashlib.sha256(f"{symbol}:{last_bar_time}:{bias}:{entry_price:.4f}".encode()).digest()
    seed_int = int.from_bytes(seed_bytes[:8], "little") % (2**32 - 1)
    rng = np.random.default_rng(seed_int)

    idx_r = rng.integers(0, len(std_resids), size=(n_paths, horizon_bars))
    idx_w = rng.integers(0, len(up_wicks), size=(n_paths, horizon_bars))
    vol_scale = step_sigmas / max(emp_std, 1e-6)

    step_rets = std_resids[idx_r] * step_sigmas[None, :] + total_drift[None, :]
    cum_log = np.cumsum(step_rets, axis=1)
    path_closes = entry_price * np.exp(cum_log)

    path_opens = np.empty_like(path_closes)
    path_opens[:, 0] = entry_price
    path_opens[:, 1:] = path_closes[:, :-1]

    scaled_up = up_wicks[idx_w] * np.minimum(vol_scale[None, :], 2.2)
    scaled_dn = dn_wicks[idx_w] * np.minimum(vol_scale[None, :], 2.2)
    path_highs = np.maximum(path_opens, path_closes) * (1.0 + scaled_up)
    path_lows = np.minimum(path_opens, path_closes) * (1.0 - scaled_dn)
    return path_highs, path_lows, path_closes, sig1


def compute_math_tp_targets(
    symbol: str,
    last_bar_time: int,
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    bias: str,
    entry_price: float,
    stop_loss: float,
    atr_safe: float,
    market_structure: dict[str, Any],
    garch_info: dict[str, Any],
    kalman_info: dict[str, Any],
    ou_info: dict[str, Any],
    price_dec: int = 2,
    n_paths: int = 3000,
    horizon_bars: int = 36,
) -> dict[str, Any]:
    """Derive TP1 (Math Safe), TP2 (Math Structural Core), and TP Max (Math Ceiling) purely from
    Monte Carlo first-passage MFE quantiles + GARCH(1,1) volatility cones + OU equilibrium + S/R structure.
    No hardcoded fixed 1:2 / 1:3 R:R ratios.
    """
    is_long = bias == "LONG"
    sl_dist = abs(entry_price - stop_loss)
    if sl_dist <= 1e-9 or entry_price <= 0 or atr_safe <= 0:
        fallback_tp1 = entry_price + (sl_dist if is_long else -sl_dist)
        fallback_tp2 = entry_price + (2.0 * sl_dist if is_long else -2.0 * sl_dist)
        fallback_max = entry_price + (3.0 * sl_dist if is_long else -3.0 * sl_dist)
        return {
            "tp1_price": _safe_round(fallback_tp1, price_dec),
            "tp2_price": _safe_round(fallback_tp2, price_dec),
            "tp_max_price": _safe_round(fallback_max, price_dec),
            "tp1_r_multiple": 1.0,
            "tp2_r_multiple": 2.0,
            "tp_max_r_multiple": 3.0,
            "tp1_math_source": "FALLBACK_ATR",
            "tp2_math_source": "FALLBACK_ATR",
            "tp_max_math_source": "FALLBACK_ATR",
            "mfe_median_atr": 0.0,
            "mfe_p80_atr": 0.0,
            "_sim_cache": None,
        }

    path_highs, path_lows, path_closes, sig1 = _simulate_garch_mc_paths(
        symbol=symbol,
        last_bar_time=last_bar_time,
        opens=opens,
        highs=highs,
        lows=lows,
        closes=closes,
        bias=bias,
        entry_price=entry_price,
        garch_info=garch_info,
        kalman_info=kalman_info,
        ou_info=ou_info,
        n_paths=n_paths,
        horizon_bars=horizon_bars,
    )

    inf_step = horizon_bars + 1
    hit_sl_mat = path_lows <= stop_loss if is_long else path_highs >= stop_loss
    has_sl = np.any(hit_sl_mat, axis=1)
    t_sl = np.where(has_sl, np.argmax(hit_sl_mat, axis=1), inf_step)

    steps_grid = np.arange(horizon_bars)[None, :]
    before_sl = steps_grid < t_sl[:, None]
    if is_long:
        fav_steps = np.where(before_sl, np.maximum(path_highs - entry_price, 0.0), 0.0)
    else:
        fav_steps = np.where(before_sl, np.maximum(entry_price - path_lows, 0.0), 0.0)
    fav_before_sl = np.max(fav_steps, axis=1)

    # First-passage MFE quantiles across ALL paths before SL:
    # Q38 => ~62% of paths reach before SL (Safe TP1)
    # Q58 => ~42% of paths reach before SL (Core TP2)
    # Q80 => ~20% statistical upper envelope (TP Max)
    mc_tp1_dist = float(np.quantile(fav_before_sl, 0.38))
    mc_tp2_dist = float(np.quantile(fav_before_sl, 0.58))
    mc_tpmax_dist = float(np.quantile(fav_before_sl, 0.80))
    mfe_median = float(np.median(fav_before_sl))

    # GARCH(1,1) multi-bar volatility cones
    garch_4b = entry_price * sig1 * math.sqrt(4.0) * 1.15
    garch_12b = entry_price * sig1 * math.sqrt(12.0) * 1.15
    garch_24b = entry_price * sig1 * math.sqrt(24.0) * 1.25

    base_tp1 = 0.65 * mc_tp1_dist + 0.35 * garch_4b if mc_tp1_dist > 0 else garch_4b
    base_tp2 = 0.65 * mc_tp2_dist + 0.35 * garch_12b if mc_tp2_dist > 0 else garch_12b
    base_tpmax = 0.65 * mc_tpmax_dist + 0.35 * garch_24b if mc_tpmax_dist > 0 else garch_24b

    # Collect ALL structural opposing walls ("tembok pasar"): S/R, swings, FVG, and 20/50/100-bar walls
    opposing_levels: list[float] = []
    if is_long:
        nr = market_structure.get("nearest_resistance")
        if nr is not None and float(nr) > entry_price:
            opposing_levels.append(float(nr))
        for s in market_structure.get("recent_swing_highs") or []:
            p = float(s["price"])
            if p > entry_price:
                opposing_levels.append(p)
        bfvg = market_structure.get("nearest_bearish_fvg")
        if isinstance(bfvg, dict) and float(bfvg["low"]) > entry_price:
            opposing_levels.append(float(bfvg["low"]))
        for win in (20, 50, 100):
            if len(highs) >= win:
                w_high = float(np.max(highs[-win:]))
                if w_high > entry_price:
                    opposing_levels.append(w_high)
        raw_dists = sorted(lvl - entry_price for lvl in opposing_levels if lvl > entry_price)
    else:
        ns = market_structure.get("nearest_support")
        if ns is not None and float(ns) < entry_price:
            opposing_levels.append(float(ns))
        for s in market_structure.get("recent_swing_lows") or []:
            p = float(s["price"])
            if p < entry_price:
                opposing_levels.append(p)
        bfvg = market_structure.get("nearest_bullish_fvg")
        if isinstance(bfvg, dict) and float(bfvg["high"]) < entry_price:
            opposing_levels.append(float(bfvg["high"]))
        for win in (20, 50, 100):
            if len(lows) >= win:
                w_low = float(np.min(lows[-win:]))
                if w_low < entry_price:
                    opposing_levels.append(w_low)
        raw_dists = sorted(entry_price - lvl for lvl in opposing_levels if lvl < entry_price)

    # Deduplicate walls closer than 0.35 * ATR so each barrier is a distinct structural wall
    opposing_dists: list[float] = []
    for d in raw_dists:
        if not opposing_dists or (d - opposing_dists[-1]) >= 0.35 * atr_safe:
            opposing_dists.append(d)

    # --- TP1 (Tembok 1 / Rhythm Awal — ZERO sl_dist/RR!) ---
    tp1_floor = 0.80 * atr_safe
    tp1_ceil = 4.50 * atr_safe
    tp1_dist = max(tp1_floor, min(tp1_ceil, base_tp1))
    tp1_source = "MC_GARCH_RHYTHM_1"

    ou_regime = str(ou_info.get("ou_regime") or "")
    ou_eq = ou_info.get("equilibrium_price")
    if ou_regime in {"FAST_MEAN_REVERSION", "MODERATE_MEAN_REVERSION"} and ou_eq is not None:
        ou_dist = (float(ou_eq) - entry_price) if is_long else (entry_price - float(ou_eq))
        if tp1_floor <= ou_dist <= tp1_ceil:
            tp1_dist = 0.50 * tp1_dist + 0.50 * ou_dist
            tp1_source = "OU_EQUILIBRIUM_MAGNET"

    # Front-run Wall 1 (Tembok 1) so TP1 fills cleanly before rejection
    for d in opposing_dists:
        front_run = d - 0.10 * atr_safe
        if tp1_floor <= front_run <= tp1_dist + 0.65 * atr_safe:
            tp1_dist = front_run
            tp1_source = "TEMBOK_1_SR_FRONT_RUN"
            break

    # --- TP2 (Tembok Utama / Rhythm Inti — ZERO sl_dist/RR!) ---
    tp2_floor = tp1_dist + 0.70 * atr_safe
    tp2_ceil = 9.00 * atr_safe
    tp2_dist = max(tp2_floor, min(tp2_ceil, base_tp2))
    tp2_source = "MC_GARCH_RHYTHM_CORE"

    structural_tp2_candidates = [
        d - 0.10 * atr_safe
        for d in opposing_dists
        if tp2_floor <= (d - 0.10 * atr_safe) <= tp2_ceil
        and abs((d - 0.10 * atr_safe) - tp2_dist) <= 0.45 * max(tp2_dist, atr_safe)
    ]
    if structural_tp2_candidates:
        tp2_dist = min(structural_tp2_candidates, key=lambda x: abs(x - base_tp2))
        tp2_source = "TEMBOK_UTAMA_SWING_SR"

    # --- TP Max (Tembok Akhir / Batas Maksimal Ritme Matematika — ZERO sl_dist/RR!) ---
    tpmax_floor = tp2_dist + 0.90 * atr_safe
    tpmax_ceil = 15.0 * atr_safe
    tpmax_dist = max(tpmax_floor, min(tpmax_ceil, base_tpmax))
    tpmax_source = "MC_P80_GARCH_VOL_CONE"

    outer_candidates = [
        d - 0.10 * atr_safe
        for d in opposing_dists
        if tpmax_floor <= (d - 0.10 * atr_safe) <= tpmax_ceil
        and abs((d - 0.10 * atr_safe) - tpmax_dist) <= 0.45 * max(tpmax_dist, atr_safe)
    ]
    if outer_candidates:
        tpmax_dist = min(outer_candidates, key=lambda x: abs(x - base_tpmax))
        tpmax_source = "TEMBOK_AKHIR_OUTER_WALL"

    if is_long:
        tp1_price = entry_price + tp1_dist
        tp2_price = entry_price + tp2_dist
        tpmax_price = entry_price + tpmax_dist
    else:
        tp1_price = max(entry_price * 0.05, entry_price - tp1_dist)
        tp2_price = max(entry_price * 0.03, entry_price - tp2_dist)
        tpmax_price = max(entry_price * 0.01, entry_price - tpmax_dist)

    return {
        "tp1_price": _safe_round(tp1_price, price_dec),
        "tp2_price": _safe_round(tp2_price, price_dec),
        "tp_max_price": _safe_round(tpmax_price, price_dec),
        "tp1_r_multiple": _safe_round(abs(tp1_price - entry_price) / sl_dist, 2),
        "tp2_r_multiple": _safe_round(abs(tp2_price - entry_price) / sl_dist, 2),
        "tp_max_r_multiple": _safe_round(abs(tpmax_price - entry_price) / sl_dist, 2),
        "tp1_math_source": tp1_source,
        "tp2_math_source": tp2_source,
        "tp_max_math_source": tpmax_source,
        "mfe_median_atr": _safe_round(mfe_median / atr_safe, 2),
        "mfe_p80_atr": _safe_round(mc_tpmax_dist / atr_safe, 2),
        "_sim_cache": (path_highs, path_lows, path_closes),
    }


def compute_monte_carlo_first_passage(
    symbol: str,
    last_bar_time: int,
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    bias: str,
    entry_price: float,
    stop_loss: float,
    tp1_price: float,
    tp2_price: float,
    garch_info: dict[str, Any],
    kalman_info: dict[str, Any],
    ou_info: dict[str, Any],
    n_paths: int = 3000,
    horizon_bars: int = 36,
    tp1_weight: float = 0.60,
    be_buffer_r: float = 0.05,
    tp_max_price: float | None = None,
    precomputed_paths: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Vectorized 3,000-path Fat-Tail Bootstrap + GARCH Monte Carlo First-Passage Probability Engine.

    Simulates realistic intrabar wick excursions (empirical high/low ratios) and evaluates
    exact Minim-SL execution:
      - Hit TP1 first: bank `tp1_weight` (60%) at TP1 and move SL to Break-Even (`+be_buffer_r`).
      - Runner hits TP2 / TP Max: bank remaining `1 - tp1_weight` (40%).
      - Runner hits BE: exit remaining 40% at `+be_buffer_r` (overall trade is a WIN, 0% full SL).
      - Hit SL before TP1: full `-1.0R` stop loss.
    """
    is_long = bias == "LONG"
    sl_dist = abs(entry_price - stop_loss)
    tp1_dist = abs(tp1_price - entry_price)
    tp2_dist = abs(tp2_price - entry_price)
    tpmax_dist = abs(tp_max_price - entry_price) if tp_max_price is not None else tp2_dist * 1.5
    if sl_dist <= 1e-9 or entry_price <= 0:
        return {
            "n_paths": n_paths,
            "horizon_bars": horizon_bars,
            "prob_hit_tp1_pct": 0.0,
            "prob_hit_tp2_pct": 0.0,
            "prob_hit_tp_max_pct": 0.0,
            "prob_full_sl_pct": 100.0,
            "prob_timeout_pct": 0.0,
            "expected_value_r": -1.0,
            "prob_2_consec_sl_pct": 100.0,
            "prob_3_consec_sl_pct": 100.0,
            "tp1_r_multiple": 0.0,
            "tp2_r_multiple": 0.0,
            "tp_max_r_multiple": 0.0,
        }

    tp1_r = tp1_dist / sl_dist
    tp2_r = tp2_dist / sl_dist
    tpmax_r = tpmax_dist / sl_dist

    if precomputed_paths is not None:
        path_highs, path_lows, path_closes = precomputed_paths
        n_paths = int(path_closes.shape[0])
        horizon_bars = int(path_closes.shape[1])
    else:
        path_highs, path_lows, path_closes, _ = _simulate_garch_mc_paths(
            symbol=symbol,
            last_bar_time=last_bar_time,
            opens=opens,
            highs=highs,
            lows=lows,
            closes=closes,
            bias=bias,
            entry_price=entry_price,
            garch_info=garch_info,
            kalman_info=kalman_info,
            ou_info=ou_info,
            n_paths=n_paths,
            horizon_bars=horizon_bars,
        )

    # Vectorized First-Passage evaluation with TP1 (60% scale-out + BE stop) & TP2 / TP Max runner
    be_price = entry_price + (be_buffer_r * sl_dist if is_long else -be_buffer_r * sl_dist)
    eff_tpmax = tp_max_price if tp_max_price is not None else (
        entry_price + tpmax_dist if is_long else entry_price - tpmax_dist
    )

    if is_long:
        hit_sl_mat = path_lows <= stop_loss
        hit_tp1_mat = path_highs >= tp1_price
        hit_tp2_mat = path_highs >= tp2_price
        hit_tpmax_mat = path_highs >= eff_tpmax
        hit_be_mat = path_lows <= be_price
    else:
        hit_sl_mat = path_highs >= stop_loss
        hit_tp1_mat = path_lows <= tp1_price
        hit_tp2_mat = path_lows <= tp2_price
        hit_tpmax_mat = path_lows <= eff_tpmax
        hit_be_mat = path_highs >= be_price

    inf_step = horizon_bars + 1

    def _first_true_idx(mat: np.ndarray) -> np.ndarray:
        has_any = np.any(mat, axis=1)
        first = np.argmax(mat, axis=1)
        return np.where(has_any, first, inf_step)

    t_sl = _first_true_idx(hit_sl_mat)
    t_tp1 = _first_true_idx(hit_tp1_mat)

    # Conservative tie-breaker: if SL and TP1 both touched in same bar, SL wins (worst case)
    full_sl_mask = (t_sl <= t_tp1) & (t_sl < inf_step)
    tp1_first_mask = (t_tp1 < t_sl) & (t_tp1 < inf_step)
    timeout_mask = (~full_sl_mask) & (~tp1_first_mask)

    # For paths that hit TP1 first, check runner (TP2 / TP Max vs Break-Even) strictly after t_tp1
    steps_grid = np.arange(horizon_bars)[None, :]
    after_tp1 = steps_grid > t_tp1[:, None]
    t_tp2_after = _first_true_idx(hit_tp2_mat & after_tp1)
    t_tpmax_after = _first_true_idx(hit_tpmax_mat & after_tp1)
    t_be_after = _first_true_idx(hit_be_mat & after_tp1)

    tp2_win_mask = tp1_first_mask & (t_tp2_after < t_be_after) & (t_tp2_after < inf_step)
    tpmax_win_mask = tp1_first_mask & (t_tpmax_after < t_be_after) & (t_tpmax_after < inf_step)
    be_exit_mask = tp1_first_mask & (~tp2_win_mask) & (t_be_after < inf_step)
    tp1_open_end_mask = tp1_first_mask & (~tp2_win_mask) & (~be_exit_mask)

    # Compute exact R-multiple per path
    end_r = (
        (path_closes[:, -1] - entry_price) / sl_dist
        if is_long
        else (entry_price - path_closes[:, -1]) / sl_dist
    )
    end_r = np.clip(end_r, -1.0, tp2_r)

    path_r = np.zeros(n_paths, dtype=np.float64)
    path_r[full_sl_mask] = -1.0
    path_r[tp2_win_mask] = tp1_weight * tp1_r + (1.0 - tp1_weight) * tp2_r
    path_r[be_exit_mask] = tp1_weight * tp1_r + (1.0 - tp1_weight) * be_buffer_r
    path_r[tp1_open_end_mask] = tp1_weight * tp1_r + (1.0 - tp1_weight) * np.maximum(end_r[tp1_open_end_mask], be_buffer_r)
    path_r[timeout_mask] = end_r[timeout_mask]

    p_tp1 = float(np.mean(tp1_first_mask))
    p_tp2 = float(np.mean(tp2_win_mask))
    p_tpmax = float(np.mean(tpmax_win_mask))
    p_sl = float(np.mean(full_sl_mask))
    p_timeout = float(np.mean(timeout_mask))
    ev_r = float(np.mean(path_r))

    return {
        "n_paths": n_paths,
        "horizon_bars": horizon_bars,
        "tp1_scale_out_pct": round(tp1_weight * 100.0, 0),
        "tp1_r_multiple": _safe_round(tp1_r, 2),
        "tp2_r_multiple": _safe_round(tp2_r, 2),
        "tp_max_r_multiple": _safe_round(tpmax_r, 2),
        "prob_hit_tp1_pct": _safe_round(p_tp1 * 100.0, 1),
        "prob_hit_tp2_pct": _safe_round(p_tp2 * 100.0, 1),
        "prob_hit_tp_max_pct": _safe_round(p_tpmax * 100.0, 1),
        "prob_full_sl_pct": _safe_round(p_sl * 100.0, 1),
        "prob_timeout_pct": _safe_round(p_timeout * 100.0, 1),
        "expected_value_r": _safe_round(ev_r, 3),
        "prob_2_consec_sl_pct": _safe_round((p_sl ** 2) * 100.0, 1),
        "prob_3_consec_sl_pct": _safe_round((p_sl ** 3) * 100.0, 1),
    }


def compute_pca_factor_decomposition(
    matrix: dict[str, dict[str, float | None]],
    symbols: list[str],
) -> dict[str, Any]:
    """Eigenvalue PCA decomposition of cross-market correlation matrix using NumPy (`linalg.eigh`)."""
    k = len(symbols)
    if k < 2:
        return {
            "available": False,
            "reason": "Need at least 2 symbols for PCA decomposition.",
        }

    corr = np.eye(k, dtype=np.float64)
    for i, s1 in enumerate(symbols):
        for j, s2 in enumerate(symbols):
            if i == j:
                continue
            val = matrix.get(s1, {}).get(s2)
            corr[i, j] = float(val) if val is not None else 0.0

    # Symmetrize & clip eigenvalues for numerical stability
    corr = 0.5 * (corr + corr.T)
    eigvals, eigvecs = np.linalg.eigh(corr)
    order = np.argsort(eigvals)[::-1]
    eigvals = np.maximum(eigvals[order], 0.0)
    eigvecs = eigvecs[:, order]

    total_var = float(np.sum(eigvals))
    if total_var <= 1e-12:
        return {"available": False, "reason": "Degenerate correlation matrix."}

    var_ratios = (eigvals / total_var) * 100.0
    pc1_loadings = {sym: _safe_round(float(eigvecs[i, 0]), 3) for i, sym in enumerate(symbols)}
    pc2_loadings = (
        {sym: _safe_round(float(eigvecs[i, 1]), 3) for i, sym in enumerate(symbols)}
        if k >= 2
        else {}
    )

    # Gold macro vs idiosyncratic variance decomposition
    gold_driver = None
    if "XAUUSD" in symbols:
        g_idx = symbols.index("XAUUSD")
        g_pc1_sq = float(eigvecs[g_idx, 0] ** 2) * float(eigvals[0])
        g_macro_pct = min(100.0, max(0.0, g_pc1_sq * 100.0))
        g_idio_pct = max(0.0, 100.0 - g_macro_pct)
        gold_driver = {
            "macro_usd_factor_pct": _safe_round(g_macro_pct, 1),
            "idiosyncratic_safe_haven_pct": _safe_round(g_idio_pct, 1),
            "dominant_driver": (
                "PURE GOLD SAFE-HAVEN FLOW"
                if g_idio_pct >= 55.0
                else ("USD / MACRO RISK FACTOR" if g_macro_pct >= 55.0 else "BALANCED MACRO + GOLD FLOW")
            ),
        }

    return {
        "available": True,
        "pc1_variance_explained_pct": _safe_round(float(var_ratios[0]), 1),
        "pc2_variance_explained_pct": _safe_round(float(var_ratios[1]), 1) if k >= 2 else 0.0,
        "eigenvalues": [_safe_round(float(v), 3) for v in eigvals],
        "pc1_macro_loadings": pc1_loadings,
        "pc2_secondary_loadings": pc2_loadings,
        "gold_factor_attribution": gold_driver,
    }
