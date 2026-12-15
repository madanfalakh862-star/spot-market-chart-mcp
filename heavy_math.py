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
    volume_profile: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Derive TP1 (Math Safe), TP2 (Math Structural Core), and TP Max (Math Ceiling) purely from
    Monte Carlo first-passage MFE quantiles + GARCH(1,1) volatility cones + OU equilibrium + S/R & Volume Profile walls.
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

    # First-passage MFE quantiles across ALL paths before SL (v6.2 High-WR Wall-to-Wall):
    # Q36 => ~64% of paths reach before SL (TP1 Valid Utama — primary high-probability wall)
    # Q50 => ~50% median MFE before SL (TP2 Realistic Runner)
    # Q66 => ~34% realistic upper runner envelope (TP Max — reachable, no D1 dreamland trap)
    mc_tp1_dist = float(np.quantile(fav_before_sl, 0.36))
    mc_tp2_dist = float(np.quantile(fav_before_sl, 0.50))
    mc_tpmax_dist = float(np.quantile(fav_before_sl, 0.66))
    mfe_median = float(np.median(fav_before_sl))

    # GARCH(1,1) multi-bar volatility cones (calibrated for realistic intraday reach)
    garch_4b = entry_price * sig1 * math.sqrt(4.0) * 1.05
    garch_10b = entry_price * sig1 * math.sqrt(10.0) * 1.05
    garch_16b = entry_price * sig1 * math.sqrt(16.0) * 1.10

    base_tp1 = 0.68 * mc_tp1_dist + 0.32 * garch_4b if mc_tp1_dist > 0 else garch_4b
    base_tp2 = 0.68 * mc_tp2_dist + 0.32 * garch_10b if mc_tp2_dist > 0 else garch_10b
    base_tpmax = 0.68 * mc_tpmax_dist + 0.32 * garch_16b if mc_tpmax_dist > 0 else garch_16b

    # Collect ALL structural opposing walls ("tembok pasar"): KDE, S/R, swings, FVG, Volume Profile (VPOC/VAH/VAL/HVN), and 20/50/100-bar walls
    vp = volume_profile if isinstance(volume_profile, dict) else {}
    opposing_levels: list[float] = []
    if is_long:
        nr = market_structure.get("nearest_resistance")
        if nr is not None and float(nr) > entry_price:
            opposing_levels.append(float(nr))
        for z in market_structure.get("kde_resistance_zones") or []:
            if float(z["price"]) > entry_price:
                opposing_levels.append(float(z["price"]))
        for w in market_structure.get("resistance_walls") or []:
            if float(w) > entry_price:
                opposing_levels.append(float(w))
        for key in ("vpoc", "vah"):
            vl = vp.get(key)
            if vl is not None and float(vl) > entry_price:
                opposing_levels.append(float(vl))
        for w in vp.get("hvn_resistance_walls") or []:
            if float(w) > entry_price:
                opposing_levels.append(float(w))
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
        for z in market_structure.get("kde_support_zones") or []:
            if float(z["price"]) < entry_price:
                opposing_levels.append(float(z["price"]))
        for w in market_structure.get("support_walls") or []:
            if float(w) < entry_price:
                opposing_levels.append(float(w))
        for key in ("vpoc", "val"):
            vl = vp.get(key)
            if vl is not None and float(vl) < entry_price:
                opposing_levels.append(float(vl))
        for w in vp.get("hvn_support_walls") or []:
            if float(w) < entry_price:
                opposing_levels.append(float(w))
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

    # --- TP1 (TP Valid Utama / Tembok 1 SnR — ZERO sl_dist/RR!) ---
    tp1_floor = 0.75 * atr_safe
    tp1_ceil = 2.15 * atr_safe
    tp1_dist = max(tp1_floor, min(tp1_ceil, base_tp1))
    tp1_source = "MC_GARCH_RHYTHM_1"

    ou_regime = str(ou_info.get("ou_regime") or "")
    ou_eq = ou_info.get("equilibrium_price")
    if ou_regime in {"FAST_MEAN_REVERSION", "MODERATE_MEAN_REVERSION"} and ou_eq is not None:
        ou_dist = (float(ou_eq) - entry_price) if is_long else (entry_price - float(ou_eq))
        if tp1_floor <= ou_dist <= tp1_ceil:
            tp1_dist = 0.50 * tp1_dist + 0.50 * ou_dist
            tp1_source = "OU_EQUILIBRIUM_MAGNET"

    # Front-run Wall 1 (Tembok 1) by 0.16*ATR so TP1 fills cleanly before wall rejection
    for d in opposing_dists:
        front_run = d - 0.16 * atr_safe
        if tp1_floor <= front_run <= min(tp1_ceil, tp1_dist + 0.45 * atr_safe):
            tp1_dist = front_run
            tp1_source = "TEMBOK_1_SR_FRONT_RUN"
            break

    # --- TP2 (Tembok Lanjutan / Runner Realistis — ZERO sl_dist/RR!) ---
    tp2_floor = tp1_dist + 0.45 * atr_safe
    tp2_ceil = 3.60 * atr_safe
    tp2_dist = max(tp2_floor, min(tp2_ceil, base_tp2))
    tp2_source = "MC_GARCH_RHYTHM_CORE"

    structural_tp2_candidates = [
        d - 0.14 * atr_safe
        for d in opposing_dists
        if tp2_floor <= (d - 0.14 * atr_safe) <= tp2_ceil
        and abs((d - 0.14 * atr_safe) - tp2_dist) <= 0.45 * max(tp2_dist, atr_safe)
    ]
    if structural_tp2_candidates:
        tp2_dist = min(structural_tp2_candidates, key=lambda x: abs(x - base_tp2))
        tp2_source = "TEMBOK_UTAMA_SWING_SR"

    # --- TP Max (Tembok Akhir Realistis — ZERO sl_dist/RR!) ---
    tpmax_floor = tp2_dist + 0.55 * atr_safe
    tpmax_ceil = 4.80 * atr_safe
    tpmax_dist = max(tpmax_floor, min(tpmax_ceil, base_tpmax))
    tpmax_source = "MC_P66_GARCH_VOL_CONE"

    outer_candidates = [
        d - 0.14 * atr_safe
        for d in opposing_dists
        if tpmax_floor <= (d - 0.14 * atr_safe) <= tpmax_ceil
        and abs((d - 0.14 * atr_safe) - tpmax_dist) <= 0.45 * max(tpmax_dist, atr_safe)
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


def compute_volume_snr_profile(
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    volumes: np.ndarray,
    atr_safe: float,
    price_dec: int = 2,
    lookback: int = 120,
    n_bins: int = 36,
) -> dict[str, Any]:
    """Institutional NumPy Volume / Microstructure-Effort SnR Profile & Order-Flow Delta.

    - For real-volume symbols (e.g. BTCUSD via Binance): uses REAL exchange volume.
    - For OTC Spot FX / XAUUSD (where feed volume == 0): uses an honest OHLC microstructure
      effort-absorption proxy (normalized True Range weighted by rejection-wick absorption),
      explicitly tagged as `OHLC_EFFORT_PROXY`.

    Outputs:
    - `vpoc`: Volume Point of Control (strongest institutional SnR magnet/wall)
    - `vah` / `val`: 70% Value Area High / Low (upper & lower structural walls)
    - `hvn_support_walls` / `hvn_resistance_walls`: High-Volume Node liquidity walls for entry & anti-sweep SL
    - `vwap` / `vwap_zscore_atr`: Rolling 48-bar Volume/Effort-Weighted Average Price
    - `delta_5bar`: Normalized Close-Location-Value (CLV) signed order-flow pressure in [-1, +1]
    - `rvol_ratio`: Current 3-bar relative volume/effort vs 20-bar baseline
    """
    n = len(closes)
    if n < 10 or atr_safe <= 0:
        last_c = float(closes[-1]) if n else 0.0
        return {
            "available": False,
            "has_real_volume": False,
            "volume_source": "INSUFFICIENT_DATA",
            "vpoc": _safe_round(last_c, price_dec),
            "vah": _safe_round(last_c, price_dec),
            "val": _safe_round(last_c, price_dec),
            "vwap": _safe_round(last_c, price_dec),
            "vwap_zscore_atr": 0.0,
            "hvn_support_walls": [],
            "hvn_resistance_walls": [],
            "delta_5bar": 0.0,
            "rvol_ratio": 1.0,
            "order_flow_state": "BALANCED_FLOW",
        }

    w = min(lookback, n)
    op = opens[-w:]
    hi = highs[-w:]
    lo = lows[-w:]
    cl = closes[-w:]
    vol = volumes[-w:] if len(volumes) >= w else np.zeros(w, dtype=np.float64)
    last_close = float(cl[-1])

    has_real_volume = bool(np.sum(vol > 0.0) >= max(5, int(w * 0.25)))
    if has_real_volume:
        eff = np.maximum(vol, 1e-9)
        vol_source = "REAL_EXCHANGE_VOLUME"
    else:
        bar_rng = np.maximum(hi - lo, atr_safe * 0.05)
        body = np.abs(cl - op)
        wick = np.maximum(bar_rng - body, 0.0)
        eff = (bar_rng / max(atr_safe, 1e-9)) * (1.0 + 0.55 * (wick / bar_rng))
        eff = np.maximum(eff, 1e-6)
        vol_source = "OHLC_EFFORT_PROXY"

    p_min = float(np.min(lo))
    p_max = float(np.max(hi))
    span = p_max - p_min
    if span <= 1e-9:
        return {
            "available": False,
            "has_real_volume": has_real_volume,
            "volume_source": vol_source,
            "vpoc": _safe_round(last_close, price_dec),
            "vah": _safe_round(last_close, price_dec),
            "val": _safe_round(last_close, price_dec),
            "vwap": _safe_round(last_close, price_dec),
            "vwap_zscore_atr": 0.0,
            "hvn_support_walls": [],
            "hvn_resistance_walls": [],
            "delta_5bar": 0.0,
            "rvol_ratio": 1.0,
            "order_flow_state": "BALANCED_FLOW",
        }

    # Distribute each bar's volume/effort across the price bins spanned by [low, high]
    edges = np.linspace(p_min, p_max, n_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    profile = np.zeros(n_bins, dtype=np.float64)
    lo_idx = np.clip(np.floor((lo - p_min) / span * n_bins).astype(int), 0, n_bins - 1)
    hi_idx = np.clip(np.floor((hi - p_min) / span * n_bins).astype(int), 0, n_bins - 1)
    for k_i in range(w):
        a_idx = int(lo_idx[k_i])
        b_idx = int(hi_idx[k_i])
        cnt = b_idx - a_idx + 1
        profile[a_idx : b_idx + 1] += float(eff[k_i]) / cnt

    # 1. VPOC & 70% Value Area (VAH / VAL)
    poc_idx = int(np.argmax(profile))
    vpoc = float(centers[poc_idx])
    total_mass = float(np.sum(profile))
    target_mass = 0.70 * total_mass
    acc = float(profile[poc_idx])
    left = poc_idx
    right = poc_idx
    while acc < target_mass and (left > 0 or right < n_bins - 1):
        l_val = float(profile[left - 1]) if left > 0 else -1.0
        r_val = float(profile[right + 1]) if right < n_bins - 1 else -1.0
        if l_val >= r_val and left > 0:
            left -= 1
            acc += l_val
        elif right < n_bins - 1:
            right += 1
            acc += r_val
        else:
            break
    val_px = float(edges[left])
    vah_px = float(edges[right + 1])

    # 2. High-Volume Nodes (HVN institutional walls) separated by >= 0.45 * ATR
    mean_bin = total_mass / n_bins
    hvn_raw: list[tuple[float, float]] = []
    for idx in range(n_bins):
        cur_m = float(profile[idx])
        l_m = float(profile[idx - 1]) if idx > 0 else 0.0
        r_m = float(profile[idx + 1]) if idx < n_bins - 1 else 0.0
        if cur_m >= 1.25 * mean_bin and cur_m >= l_m and cur_m >= r_m:
            hvn_raw.append((float(centers[idx]), cur_m))
    hvn_raw.sort(key=lambda x: x[1], reverse=True)
    hvn_dedup: list[float] = []
    for px_lvl, _ in hvn_raw:
        if all(abs(px_lvl - ex) >= 0.45 * atr_safe for ex in hvn_dedup):
            hvn_dedup.append(px_lvl)
        if len(hvn_dedup) >= 6:
            break

    hvn_support = sorted([lvl for lvl in hvn_dedup if lvl < last_close], reverse=True)[:4]
    hvn_resistance = sorted([lvl for lvl in hvn_dedup if lvl > last_close])[:4]

    # 3. Rolling 48-bar Institutional VWAP
    vw = min(48, w)
    tp_vw = (hi[-vw:] + lo[-vw:] + cl[-vw:]) / 3.0
    eff_vw = eff[-vw:]
    vwap = float(np.sum(tp_vw * eff_vw) / max(float(np.sum(eff_vw)), 1e-9))
    vwap_z = (last_close - vwap) / max(atr_safe, 1e-9)

    # 4. Signed CLV Order-Flow Delta (5-bar) & Relative Volume (RVOL 3 vs 20)
    bar_span = np.maximum(hi - lo, 1e-9)
    clv = ((cl - lo) - (hi - cl)) / bar_span  # [-1, +1]
    signed_flow = clv * eff
    d_win = min(5, w)
    delta_5bar = float(np.sum(signed_flow[-d_win:]) / max(float(np.sum(eff[-d_win:])), 1e-9))
    rvol_short = float(np.mean(eff[-min(3, w):]))
    rvol_base = float(np.mean(eff[-min(20, w):]))
    rvol_ratio = rvol_short / max(rvol_base, 1e-9)

    if delta_5bar >= 0.35 and rvol_ratio >= 1.10:
        flow_state = "STRONG_BUY_PRESSURE"
    elif delta_5bar <= -0.35 and rvol_ratio >= 1.10:
        flow_state = "STRONG_SELL_PRESSURE"
    elif delta_5bar >= 0.15:
        flow_state = "BUY_ABSORPTION"
    elif delta_5bar <= -0.15:
        flow_state = "SELL_ABSORPTION"
    else:
        flow_state = "BALANCED_FLOW"

    return {
        "available": True,
        "has_real_volume": has_real_volume,
        "volume_source": vol_source,
        "vpoc": _safe_round(vpoc, price_dec),
        "vah": _safe_round(vah_px, price_dec),
        "val": _safe_round(val_px, price_dec),
        "vwap": _safe_round(vwap, price_dec),
        "vwap_zscore_atr": _safe_round(vwap_z, 2),
        "hvn_support_walls": [_safe_round(x, price_dec) for x in hvn_support],
        "hvn_resistance_walls": [_safe_round(x, price_dec) for x in hvn_resistance],
        "delta_5bar": _safe_round(delta_5bar, 3),
        "rvol_ratio": _safe_round(rvol_ratio, 2),
        "order_flow_state": flow_state,
    }


def compute_kde_snr_zones(
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    volumes: np.ndarray,
    market_unit: float,
    volume_profile: dict[str, Any] | None = None,
    price_dec: int = 2,
    lookback: int = 180,
) -> dict[str, Any]:
    """Institutional Gaussian Kernel Density Estimation (KDE) SnR Zone Detector & Strength Scorer.

    Replaces weak 1-touch minor fractals with mathematically clustered multi-touch SnR walls:
    1. Extracts 3-bar & 5-bar swing pivots + high-rejection wick extremes weighted by exponential
       recency decay, wick-rejection dominance, and volume/effort density.
    2. Evaluates a continuous Gaussian KDE curve f(p) = sum_k w_k * exp(-0.5 * ((p - x_k) / h)^2)
       using adaptive bandwidth h = 0.28 * market_unit (adapts live to market volatility, not rigid ATR).
    3. Scores every detected zone (0-100) by:
       - Independent touch count (>= 4 bars apart)
       - Wick-rejection bounces
       - S/R Polarity Flip (tested from both above & below)
       - Volume Profile confluence (overlap with VPOC / VAH / VAL / HVN)
    """
    n = len(closes)
    if n < 20 or market_unit <= 0:
        return {
            "available": False,
            "bandwidth": 0.0,
            "support_zones": [],
            "resistance_zones": [],
            "nearest_support_zone": None,
            "nearest_resistance_zone": None,
        }

    w = min(lookback, n)
    op = opens[-w:]
    hi = highs[-w:]
    lo = lows[-w:]
    cl = closes[-w:]
    vol = volumes[-w:] if len(volumes) >= w else np.zeros(w, dtype=np.float64)
    last_close = float(cl[-1])

    has_real_vol = bool(np.sum(vol > 0.0) >= max(5, int(w * 0.25)))
    bar_rng = np.maximum(hi - lo, market_unit * 0.05)
    body = np.abs(cl - op)
    if has_real_vol:
        vol_mean = max(float(np.mean(vol[vol > 0.0])), 1e-9)
        effort_norm = np.clip(vol / vol_mean, 0.4, 3.0)
    else:
        effort_norm = np.clip(bar_rng / max(market_unit, 1e-9), 0.4, 3.0)

    # 1. Collect weighted turning points (5-bar major pivots, 3-bar local pivots, strong wick rejections)
    piv_prices: list[float] = []
    piv_weights: list[float] = []
    for i in range(2, w - 2):
        age = (w - 1) - i
        recency = math.exp(-age / 80.0)
        upper_wick = hi[i] - max(op[i], cl[i])
        lower_wick = min(op[i], cl[i]) - lo[i]
        uw_ratio = upper_wick / bar_rng[i]
        lw_ratio = lower_wick / bar_rng[i]

        is_5h = hi[i] >= hi[i - 1] and hi[i] >= hi[i - 2] and hi[i] >= hi[i + 1] and hi[i] >= hi[i + 2]
        is_3h = hi[i] > hi[i - 1] and hi[i] > hi[i + 1]
        if is_5h or is_3h:
            base_w = 1.75 if is_5h else 0.90
            w_tot = base_w * recency * (1.0 + 0.75 * uw_ratio) * (0.65 + 0.35 * float(effort_norm[i]))
            piv_prices.append(float(hi[i]))
            piv_weights.append(w_tot)

        is_5l = lo[i] <= lo[i - 1] and lo[i] <= lo[i - 2] and lo[i] <= lo[i + 1] and lo[i] <= lo[i + 2]
        is_3l = lo[i] < lo[i - 1] and lo[i] < lo[i + 1]
        if is_5l or is_3l:
            base_w = 1.75 if is_5l else 0.90
            w_tot = base_w * recency * (1.0 + 0.75 * lw_ratio) * (0.65 + 0.35 * float(effort_norm[i]))
            piv_prices.append(float(lo[i]))
            piv_weights.append(w_tot)

    if len(piv_prices) < 3:
        # Pure parabolic ramp without 3-bar retracements: seed KDE with recency-weighted bar lows/highs
        step_k = max(1, w // 18)
        for i in range(0, w, step_k):
            rec = math.exp(-((w - 1) - i) / 80.0)
            piv_prices.append(float(lo[i]))
            piv_weights.append(0.8 * rec)
            piv_prices.append(float(hi[i]))
            piv_weights.append(0.8 * rec)

    # 2. Vectorized Gaussian KDE on adaptive 120-point grid
    p_min = float(np.min(lo))
    p_max = float(np.max(hi))
    span = p_max - p_min
    if span <= 1e-9:
        return {
            "available": False,
            "bandwidth": 0.0,
            "support_zones": [],
            "resistance_zones": [],
            "nearest_support_zone": None,
            "nearest_resistance_zone": None,
        }

    h = max(0.26 * market_unit, span / 95.0)
    grid = np.linspace(p_min, p_max, 120)
    xp = np.asarray(piv_prices, dtype=np.float64)[None, :]
    wp = np.asarray(piv_weights, dtype=np.float64)[None, :]
    diff = (grid[:, None] - xp) / h
    density = np.sum(wp * np.exp(-0.5 * diff * diff), axis=1)

    # Extract local density peaks
    peak_candidates: list[tuple[float, float]] = []
    mean_d = float(np.mean(density))
    for k in range(1, len(grid) - 1):
        if density[k] >= density[k - 1] and density[k] >= density[k + 1] and density[k] >= 0.85 * mean_d:
            peak_candidates.append((float(grid[k]), float(density[k])))
    peak_candidates.sort(key=lambda x: x[1], reverse=True)

    # Deduplicate peaks closer than 0.65 * market_unit
    selected_peaks: list[tuple[float, float]] = []
    for px_c, dens in peak_candidates:
        if all(abs(px_c - ex_p) >= 0.65 * market_unit for ex_p, _ in selected_peaks):
            selected_peaks.append((px_c, dens))
        if len(selected_peaks) >= 12:
            break

    # Volume profile confluence levels
    vp = volume_profile if isinstance(volume_profile, dict) and volume_profile.get("available") else {}
    vp_levels: list[float] = []
    for k_vp in ("vpoc", "vah", "val"):
        if vp.get(k_vp) is not None:
            vp_levels.append(float(vp[k_vp]))
    for hvn in (vp.get("hvn_support_walls") or []) + (vp.get("hvn_resistance_walls") or []):
        vp_levels.append(float(hvn))

    # 3. Score every KDE SnR zone objectively (touches, wick rejections, S/R polarity flip, Volume confluence)
    half_band = 0.25 * market_unit
    max_dens = max((d for _, d in selected_peaks), default=1.0)
    support_zones: list[dict[str, Any]] = []
    resistance_zones: list[dict[str, Any]] = []

    for center, dens in selected_peaks:
        z_lo = center - half_band
        z_hi = center + half_band
        touches = 0
        rejections = 0
        tested_from_above = False
        tested_from_below = False
        last_touch_i = -10

        for i in range(w):
            overlaps = (lo[i] <= z_hi) and (hi[i] >= z_lo)
            if not overlaps:
                continue
            if (i - last_touch_i) >= 4:
                touches += 1
                last_touch_i = i
            # Rejection & side classification
            if cl[i] >= z_lo and lo[i] <= z_hi:
                tested_from_above = True
                lw = min(op[i], cl[i]) - lo[i]
                if lw / bar_rng[i] >= 0.35:
                    rejections += 1
            if cl[i] <= z_hi and hi[i] >= z_lo:
                tested_from_below = True
                uw = hi[i] - max(op[i], cl[i])
                if uw / bar_rng[i] >= 0.35:
                    rejections += 1

        is_sr_flip = tested_from_above and tested_from_below and touches >= 2
        has_vol_conf = any(abs(center - v_lvl) <= 0.45 * market_unit for v_lvl in vp_levels)

        # Objective Strength Score 0..100
        score = (
            min(35.0, (dens / max(max_dens, 1e-9)) * 35.0)
            + min(30.0, touches * 8.5)
            + min(15.0, rejections * 4.5)
            + (12.0 if is_sr_flip else 0.0)
            + (10.0 if has_vol_conf else 0.0)
        )
        score = min(100.0, round(score, 1))
        grade = (
            "FORTRESS_WALL"
            if score >= 75.0
            else ("STRONG_SNR" if score >= 55.0 else "MODERATE_SNR")
        )
        zone_obj = {
            "price": _safe_round(center, price_dec),
            "zone_low": _safe_round(z_lo, price_dec),
            "zone_high": _safe_round(z_hi, price_dec),
            "touches": touches,
            "rejections": rejections,
            "is_sr_flip": is_sr_flip,
            "volume_confluence": has_vol_conf,
            "strength_score": score,
            "grade": grade,
            "distance_unit": _safe_round(abs(last_close - center) / market_unit, 2),
        }
        if center < last_close:
            support_zones.append(zone_obj)
        elif center > last_close:
            resistance_zones.append(zone_obj)

    support_zones.sort(key=lambda z: float(z["price"]), reverse=True)
    resistance_zones.sort(key=lambda z: float(z["price"]))

    # Strongest nearby walls (prefer strength >= 50 if available, else nearest)
    strong_sup = [z for z in support_zones if z["strength_score"] >= 50.0] or support_zones
    strong_res = [z for z in resistance_zones if z["strength_score"] >= 50.0] or resistance_zones

    return {
        "available": True,
        "bandwidth": _safe_round(h, price_dec + 1),
        "support_zones": support_zones[:5],
        "resistance_zones": resistance_zones[:5],
        "nearest_support_zone": strong_sup[0] if strong_sup else None,
        "nearest_resistance_zone": strong_res[0] if strong_res else None,
    }


