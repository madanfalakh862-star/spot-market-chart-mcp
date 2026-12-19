"""24/7 Lightweight Anti-Freeze Auto-Scanner & Telegram Alert Service (Quant Bot v4).

Features:
- Switchable closed-candle scan schedule (Option A):
  - `M15` (default): wakes 35s after every 15-minute close; verifies mandatory H1 + H4 alignment.
  - `H1`: wakes 65s after every hourly close; verifies mandatory H4 + D1 alignment.
- Runtime controls for Telegram 2-Way Remote Control & API:
  - Toggle ON/OFF, switch M15/H1, select active pairs, update account balance & risk %.
- Automatically skips FX/Gold during weekend & daily NY rollover closures (0 Twelve Data credits)
  while keeping BTCUSD monitored 24/7 via Binance (0 Twelve Data credits).
- Two-stage quota guard: fetches HTF confirmation & sizing ONLY when Stage 1 passes the strict
  NumPy Heavy-Math Minim-SL `binary_decision` (`EXECUTE_*_NOW` or `EXECUTE_*_LIMIT`).
- Pure Math-Derived TP1 / TP2 / TP Max (Monte Carlo MFE + GARCH cone + OU + S/R structure).
- Deduplicates Telegram alerts per `(symbol, timeframe, closed_bar_time, decision)` and stays
  100% silent when all pairs are `HARD_NO_TRADE` (zero spam).
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
import json
import math
import os
from pathlib import Path
import time
from typing import Any

import httpx

from config import SYMBOLS, TIMEFRAMES, normalize_symbol, normalize_timeframe
from market_data import MarketDataError, MarketDataService, _is_fx_market_closed, market_service

ALLOWED_SCAN_TIMEFRAMES = ("M15", "H1", "H4")


def _default_state_file() -> Path:
    """Locate the persistent scanner state file (prefers a Railway Volume so locks survive redeploys)."""
    env_path = os.getenv("SCANNER_STATE_FILE", "").strip()
    if env_path:
        return Path(env_path)
    for d in (os.getenv("RAILWAY_VOLUME_MOUNT_PATH", "").strip(), "/data"):
        if d and os.path.isdir(d) and os.access(d, os.W_OK):
            return Path(d) / "scanner_state.json"
    return Path(__file__).resolve().parent / "data" / "scanner_state.json"


def _iso_utc(ts: float | int | None) -> str | None:
    if ts is None:
        return None
    return (
        datetime.fromtimestamp(float(ts), tz=timezone.utc)
        .isoformat(timespec="seconds")
        .replace("+00:00", "Z")
    )


def _wib_str(ts: int | float) -> str:
    wib_tz = timezone(timedelta(hours=7))
    return datetime.fromtimestamp(float(ts), tz=wib_tz).strftime("%Y-%m-%d %H:%M WIB")


ALLOWED_SCAN_MODES = ("LIVE_5S", "CLOSED_BAR")


def is_scanner_enabled() -> bool:
    raw = os.getenv("SCANNER_ENABLED", "true").strip().lower()
    return raw not in {"0", "false", "no", "off"}


def get_default_scanner_timeframe() -> str:
    raw = os.getenv("SCANNER_TIMEFRAME", "M15").strip().upper()
    return raw if raw in ALLOWED_SCAN_TIMEFRAMES else "M15"


def get_default_scanner_mode() -> str:
    raw = os.getenv("SCANNER_MODE", "LIVE_5S").strip().upper()
    return raw if raw in ALLOWED_SCAN_MODES else "LIVE_5S"


def get_scanner_poll_seconds() -> float:
    try:
        val = float(os.getenv("SCANNER_POLL_SECONDS", "3").strip())
    except ValueError:
        val = 3.0
    return max(2.5, min(60.0, val))


_MIN_TP1_PCT: dict[str, float] = {
    "EURUSD": 0.00036,  # ~3.9 pips @ 1.07 (kills 2-pip dead-session noise)
    "GBPUSD": 0.00031,  # ~4.0 pips @ 1.27
    "USDJPY": 0.00025,  # ~4.0 pips @ 162
    "XAUUSD": 0.00068,  # ~$2.50 @ 3650
    "BTCUSD": 0.00125,  # ~$55 @ 44000
}

_MIN_SL_FLOOR: dict[str, float] = {
    "EURUSD": 0.00075,  # 7.5 pips floor (prevents 3.35-pip SL sweep!)
    "GBPUSD": 0.00075,  # 7.5 pips
    "USDJPY": 0.075,    # 7.5 pips
    "XAUUSD": 4.50,     # $4.50 floor
    "BTCUSD": 120.0,    # $120 floor
}

_MAX_SL_HARD_CAP: dict[str, float] = {
    "EURUSD": 0.00080,  # Hard cap 8.0 pips max
    "GBPUSD": 0.00080,  # Hard cap 8.0 pips max
    "USDJPY": 0.080,    # Hard cap 8.0 pips max
    "XAUUSD": 8.00,     # Hard cap $8.00 max (down from $10.5-$12.5)
    "BTCUSD": 150.0,    # Hard cap 150 pt max (zero 200-426 pt SLs ever!)
}


def _resolve_execution_entry_price(
    symbol: str | None,
    decision: str,
    trig_rep: dict[str, Any],
) -> float | None:
    """Resolve the single canonical execution price shared by Verifier, SL Optimizer, Telegram, and Trade Lock.

    For MARKET_NOW: uses real live Ask (LONG) / live Bid (SHORT) when available, falling back to live_price,
    so Telegram entry, broker market price, and locked trade are 100% synchronized.
    For LIMIT: uses preferred_limit_entry.
    """
    is_long = "LONG" in str(decision)
    is_now = str(decision).endswith("_NOW")
    sniper = trig_rep.get("sniper_execution_plan") or {}
    conf = trig_rep.get("candle_confirmation") or {}
    closed_raw = conf.get("closed_bar_close") or trig_rep.get("closed_bar_close")

    if is_now:
        live_exec = trig_rep.get("live_ask") if is_long else trig_rep.get("live_bid")
        entry_raw = (
            live_exec
            if live_exec is not None
            else (
                trig_rep.get("live_price")
                if trig_rep.get("live_price") is not None
                else (sniper.get("entry_price_active") or closed_raw)
            )
        )
    else:
        entry_raw = (
            sniper.get("preferred_limit_entry")
            or sniper.get("entry_price_active")
            or closed_raw
        )

    if entry_raw is None:
        return None
    sym_u = str(symbol or trig_rep.get("symbol") or "").upper()
    dec = int((SYMBOLS.get(sym_u) or {}).get("decimals", 2)) if sym_u in SYMBOLS else None
    val = float(entry_raw)
    return round(val, dec) if dec is not None else val


def verify_signal_safety(
    decision: str,
    trig_rep: dict[str, Any],
    first_tick_px: float | None = None,
) -> tuple[bool, str | None, str | None]:
    """Stage-3 Pre-Send Safety Verifier (Second-Opinion Risk Veto before Telegram emit).

    Eliminates desynced & silly algorithmic SLs caused by:
      1. Unsynced Twelve Data rollover gap (0-34s after M15 close before official bar refreshes).
      2. Early forming-bar micro-noise (< 8% progress in 3s real-time mode).
      3. Inverted/crossed TP1 or SL levels relative to exact live Bid/Ask execution price.
      4. Live-price drift (chasing >= 45% toward TP1 or bleeding >= 35% toward SL).
      5. Wide spread (>= 35% of TP1) or dead-session micro-TP1 (e.g. 2.15 pip EURUSD).
      6. Bloated SL distance (> 2.25x TP1 distance from actual entry).
      7. Extreme climax LIMIT orders (|score| >= 92) that fill late on violent V-reversals.
      8. Sharp live-tick adverse snap (>= 0.20x market unit) during the 2-tick confirmation window.
    """
    is_long = "LONG" in str(decision)
    is_now = str(decision).endswith("_NOW")
    sniper = trig_rep.get("sniper_execution_plan") or {}
    conf = trig_rep.get("candle_confirmation") or {}
    sym_u = str(trig_rep.get("symbol") or "").upper()

    # 0a. Twelve Data bar-rollover sync guard (blocks stale RAM bar during +0..+34s before official bar refresh)
    if trig_rep.get("bar_rollover_pending") is True:
        return (
            False,
            "VETO_ROLLOVER_SYNC_PENDING",
            "Stage-3 Verifier: menunggu sinkronisasi candle resmi Twelve Data (+35d) agar harga & wick 100% sinkron.",
        )

    # 0b. Early live-bar noise guard for 3s real-time mode (first ~72s of a brand-new M15 candle)
    prog_raw = conf.get("forming_bar_progress_pct")
    if (
        str(conf.get("evaluation_mode") or "") == "REALTIME_LIVE_5S"
        and prog_raw is not None
        and float(prog_raw) < 8.0
    ):
        return (
            False,
            "VETO_EARLY_LIVE_BAR_NOISE",
            f"Stage-3 Verifier: candle live baru terbentuk {float(prog_raw):.1f}% (< 8%) — tahan sebentar agar terhindar dari fakeout awal candle.",
        )

    sl_raw = sniper.get("structural_stop_loss")
    tp1_raw = sniper.get("tp1_math") or sniper.get("tp1_safe_1_1r")
    if sl_raw is None or tp1_raw is None:
        return True, None, None

    sl_px = float(sl_raw)
    tp1_px = float(tp1_raw)
    live_raw = trig_rep.get("live_price")
    closed_raw = conf.get("closed_bar_close") or trig_rep.get("closed_bar_close")

    entry_px = _resolve_execution_entry_price(sym_u or None, decision, trig_rep)
    if entry_px is None:
        return True, None, None

    # 1. Strict level geometry integrity (never emit inverted TP1 or already-crossed SL)
    if is_long:
        if not (sl_px < entry_px < tp1_px):
            return (
                False,
                "VETO_INVERTED_LEVELS",
                f"Stage-3 Verifier: level LONG tidak valid vs live entry {entry_px} (SL {sl_px}, TP1 {tp1_px}).",
            )
    else:
        if not (tp1_px < entry_px < sl_px):
            return (
                False,
                "VETO_INVERTED_LEVELS",
                f"Stage-3 Verifier: level SHORT tidak valid vs live entry {entry_px} (SL {sl_px}, TP1 {tp1_px}).",
            )

    # 2. Anti-Live-Drift check on MARKET_NOW (kills stale/chased/bleeding BTCUSD & FX entries!)
    if is_now and live_raw is not None and closed_raw is not None:
        live_px = float(live_raw)
        closed_px = float(closed_raw)
        ref_tp1_d = (tp1_px - closed_px) if is_long else (closed_px - tp1_px)
        ref_sl_d = (closed_px - sl_px) if is_long else (sl_px - closed_px)
        fav_drift = (live_px - closed_px) if is_long else (closed_px - live_px)
        adv_drift = -fav_drift
        if ref_tp1_d > 0 and fav_drift >= 0.45 * ref_tp1_d:
            return (
                False,
                "VETO_LIVE_PRICE_CHASED",
                f"Stage-3 Verifier: harga live ({live_px}) sudah lari {fav_drift/ref_tp1_d*100:.0f}% menuju TP1 dari close bar ({closed_px}) — anti kejar telat!",
            )
        if ref_sl_d > 0 and adv_drift >= 0.35 * ref_sl_d:
            return (
                False,
                "VETO_LIVE_PRICE_BLEEDING",
                f"Stage-3 Verifier: harga live ({live_px}) sudah mundur {adv_drift/ref_sl_d*100:.0f}% ke arah SL dari close bar ({closed_px}) — rawan SL!",
            )

    # 3. Anti-Bloated SL vs TP1 ratio guard + Spread & Dead-Session Micro-TP1 guards
    sl_dist = abs(entry_px - sl_px)
    tp1_dist = abs(tp1_px - entry_px)

    min_tp1_pct = _MIN_TP1_PCT.get(sym_u)
    if min_tp1_pct is not None and entry_px > 0:
        min_tp1 = min_tp1_pct * abs(entry_px)
        if tp1_dist < min_tp1:
            return (
                False,
                "VETO_DEAD_SESSION_MICRO_TP1",
                f"Stage-3 Verifier: TP1 terlalu kecil ({tp1_dist:.5g} < min {min_tp1:.5g}) — sesi sepi rawan sweep!",
            )

    bid_raw = trig_rep.get("live_bid")
    ask_raw = trig_rep.get("live_ask")
    if bid_raw is not None and ask_raw is not None and tp1_dist > 0:
        spread = max(0.0, float(ask_raw) - float(bid_raw))
        if spread >= 0.35 * tp1_dist:
            return (
                False,
                "VETO_SPREAD_TOO_WIDE",
                f"Stage-3 Verifier: spread live terlalu lebar ({spread:.5g} = {spread/tp1_dist*100:.0f}% dari TP1) — skip!",
            )

    if sl_dist <= 0 or tp1_dist <= 0 or (sl_dist / tp1_dist) > 2.25:
        ratio = (sl_dist / tp1_dist) if tp1_dist > 0 else 99.0
        return (
            False,
            "VETO_SL_TOO_WIDE_VS_TP1",
            f"Stage-3 Verifier: jarak SL terlalu bengkak ({ratio:.2f}× TP1 > 2.25×) — dibatalkan demi minim SL!",
        )

    # 4. v7.0 Root Conviction, Anti-Climax & OU Overextension Filters (87.9% 5-Pair WR, 5/5 pairs profitable!)
    raw_sc = trig_rep.get("composite_score")
    if raw_sc is not None:
        comp_score = abs(float(raw_sc))
        if comp_score >= 92.0:
            code = "VETO_CLIMAX_LIMIT_REVERSAL_TRAP" if not is_now else "VETO_CLIMAX_EXHAUSTION_TRAP"
            return (
                False,
                code,
                f"Stage-3 Verifier: skor ekstrem klimaks ({comp_score:.1f} >= 92) rawan balik arah tajam — dibatalkan!",
            )
        if comp_score < 45.0:
            return (
                False,
                "VETO_WEAK_SCORE_CONVICTION",
                f"Stage-3 Verifier: skor terlalu lemah ({comp_score:.1f} < 45) — hanya ambil sinyal presisi kuat!",
            )

    raw_cf = trig_rep.get("confidence_pct")
    if raw_cf is not None and float(raw_cf) < 55.0:
        return (
            False,
            "VETO_LOW_CONFIDENCE_CONVICTION",
            f"Stage-3 Verifier: confidence terlalu rendah ({float(raw_cf):.1f}% < 55%) — skip sinyal abu-abu!",
        )

    ou_z_raw = ((trig_rep.get("heavy_math") or {}).get("ornstein_uhlenbeck") or {}).get("ou_zscore")
    if ou_z_raw is not None:
        dir_sign = 1.0 if is_long else -1.0
        if (dir_sign * float(ou_z_raw)) >= 1.45:
            return (
                False,
                "VETO_OU_OVEREXTENDED",
                f"Stage-3 Verifier: harga terlalu melar dari keseimbangan OU (Z={float(ou_z_raw):+.2f} >= 1.45σ searah) — anti kejar pucuk/dasar!",
            )

    # 4b. v7.3 Precision XAU+BTC M15 Guards (85%+ real-spread WR with strict hard SL caps)
    tf_u = str(trig_rep.get("timeframe") or "M15").upper()
    if tf_u == "M15":
        if (not is_now) and sym_u in ("BTCUSD", "XAUUSD"):
            return (
                False,
                "VETO_LIMIT_ADVERSE_SELECTION",
                f"Stage-3 Verifier: order LIMIT {sym_u} M15 diblokir (39/45 tertinggal & adverse-selection) — fokus eksekusi NOW!",
            )
        unit_v = float(sniper.get("adaptive_market_unit") or trig_rep.get("atr_14") or 0.0)
        hard_cap_v = _MAX_SL_HARD_CAP.get(sym_u)
        if unit_v > 0 and hard_cap_v is not None and unit_v > 1.30 * float(hard_cap_v):
            return (
                False,
                "VETO_VOLATILITY_EXCEEDS_SL_CAP",
                f"Stage-3 Verifier: volatilitas {sym_u} sedang liar (ATR {unit_v:.4g} > 1.30× cap SL {hard_cap_v:.4g}) — skip daripada SL tercekik!",
            )
        cc_v = trig_rep.get("candle_confirmation") or {}
        if sym_u == "XAUUSD":
            bar_ts_raw = cc_v.get("closed_bar_time")
            if bar_ts_raw is not None:
                bar_hr = datetime.fromtimestamp(int(bar_ts_raw), tz=timezone.utc).hour
                if bar_hr in (0, 1, 2, 3):
                    return (
                        False,
                        "VETO_XAU_ROLLOVER_ASIAN_CHOP",
                        f"Stage-3 Verifier: jam sepi rollover/awal Asia XAUUSD ({bar_hr:02d}:00 UTC / {(bar_hr + 7) % 24:02d}:00 WIB) — rawan stop-hunt!",
                    )
            tr_dir = cc_v.get("trend_sma20_50_dir")
            if tr_dir is not None:
                want_dir = 1 if is_long else -1
                if int(tr_dir) != 0 and int(tr_dir) != want_dir:
                    return (
                        False,
                        "VETO_COUNTER_TREND_SMA20_50",
                        "Stage-3 Verifier: sinyal XAUUSD M15 melawan tren utama SMA20/SMA50 — skip counter-trend!",
                    )

    # 5. Live 2-tick adverse snap check during 3s confirmation window
    if is_now and first_tick_px is not None and live_raw is not None:
        live_px = float(live_raw)
        unit = float(sniper.get("adaptive_market_unit") or trig_rep.get("atr_14") or 0.0)
        tick_adv = (float(first_tick_px) - live_px) if is_long else (live_px - float(first_tick_px))
        if unit > 0 and tick_adv >= 0.20 * unit:
            return (
                False,
                "VETO_LIVE_TICK_REVERSAL",
                f"Stage-3 Verifier: live tick berbalik tajam melawan arah ({tick_adv/unit:.2f}× ATR) saat konfirmasi — dibatalkan!",
            )

    return True, None, None


def optimize_fair_sl_for_signal(
    symbol: str,
    decision: str,
    trig_rep: dict[str, Any],
) -> None:
    """v7.0 Precision Single-TP-Max & Standard Fair SL Calibrator + Live Bid/Ask Entry Sync:
    - Syncs `entry_price_active` to the exact live execution price (Ask for BUY / Bid for SELL) on *_NOW.
    - Calibrates standard fair anti-sweep SL (with FX minimum pip floor so SL is never choked to 3 pips).
    - Calibrates ONE crystal-clear Precision `TP MAX` (0.75 * math_tp1 clamped to [0.55u, 0.85u]) where
      100% profit is harvested cleanly on touch (backed by 58% -> +25% Profit Shield).
    Mutates trig_rep['sniper_execution_plan'] in place before Telegram emit & trade lock.
    """
    sniper = trig_rep.get("sniper_execution_plan")
    if not isinstance(sniper, dict):
        return
    sl_raw = sniper.get("structural_stop_loss")
    tp1_raw = sniper.get("tp1_math") or sniper.get("tp1_safe_1_1r")
    if sl_raw is None or tp1_raw is None:
        return

    sym_u = str(symbol or "").upper()
    is_long = "LONG" in str(decision)
    is_now = str(decision).endswith("_NOW")
    entry_px = _resolve_execution_entry_price(sym_u, decision, trig_rep)
    if entry_px is None:
        return

    dec = int((SYMBOLS.get(sym_u) or {}).get("decimals", 2))
    if is_now:
        sniper["entry_price_active"] = round(entry_px, dec)

    sl_px = float(sl_raw)
    tp1_px = float(tp1_raw)
    sl_d = abs(entry_px - sl_px)
    tp1_d = abs(tp1_px - entry_px)
    unit = float(sniper.get("adaptive_market_unit") or trig_rep.get("atr_14") or 0.0)
    if sl_d <= 0 or tp1_d <= 0 or unit <= 0:
        return

    if sym_u == "XAUUSD":
        max_ratio, max_u, min_u = 1.65, 1.85, 1.25
    else:
        max_ratio, max_u, min_u = 1.50, 1.65, 1.05

    min_sl_abs = float(_MIN_SL_FLOOR.get(sym_u, 0.0))
    target_cap = max(min_sl_abs, min(max_u * unit, max(min_u * unit, max_ratio * tp1_d)))
    max_sl_abs = _MAX_SL_HARD_CAP.get(sym_u)
    if max_sl_abs is not None:
        target_cap = min(target_cap, float(max_sl_abs))
    if sl_d > target_cap:
        new_sl = round((entry_px - target_cap) if is_long else (entry_px + target_cap), dec)
        new_dist = abs(entry_px - new_sl)
        sniper["structural_stop_loss"] = new_sl
        sniper["structural_sl_distance"] = round(new_dist, dec + 1)
        sniper["structural_sl_atr_mult"] = round(new_dist / unit, 2)
        sniper["structural_sl_source"] = f"{sniper.get('structural_sl_source') or 'SNR_SL'}_FAIR_OPT"

    # v7.3 Single Precision TP MAX (0.50x raw clamped 0.35u-0.50u; 85%+ real-spread WR on XAU+BTC with Hard SL Cap!)
    prec_tp_d = max(0.35 * unit, min(tp1_d * 0.50, 0.50 * unit))
    prec_tp_px = round((entry_px + prec_tp_d) if is_long else (entry_px - prec_tp_d), dec)
    shield_lock_px = round((entry_px + 0.30 * prec_tp_d) if is_long else (entry_px - 0.30 * prec_tp_d), dec)
    sniper["tp_max_math"] = prec_tp_px
    sniper["tp1_math"] = prec_tp_px
    sniper["tp2_math"] = prec_tp_px
    sniper["tp_max_math_source"] = "V7_PRECISION_SNR_TP_MAX"
    sniper["break_even_stop_after_tp1"] = shield_lock_px
    sniper["single_precision_tp_max"] = True


def get_default_scanner_symbols() -> list[str]:
    raw = os.getenv("SCANNER_PAIRS", "").strip()
    if not raw:
        return ["XAUUSD", "BTCUSD"]
    parsed: list[str] = []
    for part in raw.split(","):
        tok = part.strip().upper()
        if tok in SYMBOLS and tok not in parsed:
            parsed.append(tok)
    return parsed or ["XAUUSD", "BTCUSD"]


def get_telegram_config() -> tuple[str, str]:
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    return token, chat_id


def get_scanner_risk_config() -> tuple[float, float]:
    try:
        bal = float(os.getenv("SCANNER_ACCOUNT_BALANCE", "10000").strip())
        if bal <= 0:
            bal = 10000.0
    except ValueError:
        bal = 10000.0
    try:
        risk = float(os.getenv("SCANNER_RISK_PCT", "1.0").strip())
        if risk <= 0 or risk > 25.0:
            risk = 1.0
    except ValueError:
        risk = 1.0
    return bal, risk


def _seconds_until_next_scan(timeframe: str = "M15", now_ts: float | None = None) -> float:
    """Compute seconds until the next closed-bar scan (`M15` +35s, `H1` +65s, `H4` +65s)."""
    now = float(now_ts) if now_ts is not None else time.time()
    tf = timeframe.upper()
    if tf == "M15":
        period = 900
        offset = 35
    elif tf == "H4":
        period = 14400
        offset = 65
    else:
        period = 3600
        offset = 65
    next_boundary = (int(now) // period + 1) * period
    target = float(next_boundary + offset)
    return max(5.0, target - now)


def _seconds_until_next_h1_scan(now_ts: float | None = None, offset_sec: int = 65) -> float:
    """Backward-compatible helper for hourly H1 close offset calculation."""
    now = float(now_ts) if now_ts is not None else time.time()
    next_hour = (int(now) // 3600 + 1) * 3600
    target = float(next_hour + offset_sec)
    return max(5.0, target - now)


def _fmt_math_source(src: str | None) -> str:
    mapping = {
        "TEMBOK_1_SR_FRONT_RUN": "Tembok 1 (S/R Front-Run)",
        "OU_EQUILIBRIUM_MAGNET": "OU Equilibrium Magnet",
        "MC_GARCH_RHYTHM_1": "Ritme MC + GARCH",
        "TEMBOK_UTAMA_SWING_SR": "Tembok Utama (Swing/S-R)",
        "MC_GARCH_RHYTHM_CORE": "Ritme Inti MC + GARCH",
        "TEMBOK_AKHIR_OUTER_WALL": "Tembok Akhir (Outer Wall)",
        "MC_P65_GARCH_VOL_CONE": "MC P65 + GARCH Cone",
        "MC_P66_GARCH_VOL_CONE": "MC P66 + GARCH Cone",
        "MC_P80_GARCH_VOL_CONE": "MC P80 + GARCH Cone",
        "MC_P62_GARCH_CONE": "MC P62 + GARCH",
        "MC_P62_OU_EQUILIBRIUM": "MC P62 + OU Eq",
        "MC_P62_SR_FRONT_RUN": "MC P62 + S/R Front-Run",
        "MC_MEDIAN_GARCH_CONE": "MC Median + GARCH",
        "MC_MEDIAN_STRUCTURAL_SR": "MC Median + S/R Struktur",
        "MC_P80_OUTER_SWING_CONE": "MC P80 + Outer Swing",
    }
    return mapping.get(str(src or ""), str(src or "NumPy Math"))


def _fmt_delta(entry: Any, target: Any, price_dec: int = 2) -> str:
    try:
        diff = abs(float(target) - float(entry))
        return f"{diff:.{price_dec}f}"
    except (TypeError, ValueError):
        return "-"


def format_telegram_signal_message(
    symbol: str,
    timeframe: str,
    decision: str,
    quant_h1: dict[str, Any],
    sizing: dict[str, Any] | None = None,
    htf_summary: dict[str, Any] | None = None,
) -> str:
    """Format a pure Heavy-Math Telegram HTML signal card (Entry Area, SL, TP1/TP2/TP Max — no modal/RR clutter)."""
    is_long = "LONG" in decision
    is_now = decision.endswith("_NOW")
    badge = "🟢" if is_long else "🔴"
    if is_now:
        action_txt = "BUY SEKARANG (MARKET)" if is_long else "SELL SEKARANG (MARKET)"
    else:
        action_txt = "BUY LIMIT (PULLBACK)" if is_long else "SELL LIMIT (PULLBACK)"

    sniper = quant_h1.get("sniper_execution_plan") or {}
    hm = quant_h1.get("heavy_math") or {}
    mc = hm.get("monte_carlo_first_passage") or {}
    kalman = hm.get("kalman_filter") or {}
    garch = hm.get("garch_volatility") or {}
    ou = hm.get("ornstein_uhlenbeck") or {}
    conf = quant_h1.get("candle_confirmation") or {}
    htf_summary = htf_summary or {}

    price_dec = int((SYMBOLS.get(symbol) or {}).get("decimals", 2))
    closed_ts = conf.get("closed_bar_time") or int(time.time())
    time_wib = _wib_str(closed_ts)

    resolved_entry = _resolve_execution_entry_price(symbol, decision, quant_h1)
    entry_active = (
        resolved_entry
        if resolved_entry is not None
        else sniper.get("entry_price_active", sniper.get("preferred_limit_entry"))
    )
    sl_val = sniper.get("structural_stop_loss")
    tp1_val = sniper.get("tp1_math", sniper.get("tp1_safe_1_1r"))
    tp2_val = sniper.get("tp2_math", sniper.get("take_profit_2r"))
    tpmax_val = sniper.get("tp_max_math", sniper.get("take_profit_3r"))

    sl_pts = _fmt_delta(entry_active, sl_val, price_dec)
    tp1_pts = _fmt_delta(entry_active, tp1_val, price_dec)
    tp2_pts = _fmt_delta(entry_active, tp2_val, price_dec)
    tpmax_pts = _fmt_delta(entry_active, tpmax_val, price_dec)

    tp1_src = _fmt_math_source(sniper.get("tp1_math_source"))
    tp2_src = _fmt_math_source(sniper.get("tp2_math_source"))
    tpmax_src = _fmt_math_source(sniper.get("tp_max_math_source"))

    p_tp1 = mc.get("prob_hit_tp1_pct")
    p_tp2 = mc.get("prob_hit_tp2_pct")
    p_tpmax = mc.get("prob_hit_tp_max_pct")
    p_sl = mc.get("prob_full_sl_pct")

    regime_mode = quant_h1.get("regime_mode", "ADAPTIVE")
    conf_pct = quant_h1.get("confidence_pct", 0.0)

    eval_tag = (
        "⚡ Live Radar 5d"
        if str(conf.get("evaluation_mode") or "") == "REALTIME_LIVE_5S"
        else "Closed Bar"
    )

    lines = [
        f"{badge} <b>QUANT BOT v4 · HEAVY-MATH SIGNAL</b>",
        f"Pair: <b>{symbol}</b> | TF: <b>{timeframe}</b> ({eval_tag})",
        f"Aksi: <b>{action_txt}</b> (<code>{decision}</code>)",
        f"Waktu: <code>{time_wib}</code> | Regime: <code>{regime_mode}</code> ({conf_pct}%)",
        "",
        "<b>🎯 Area Entry &amp; SL (Anti-Sweep Heavy-Math)</b>",
    ]

    real_wall_px = sniper.get("real_wall_price")
    real_wall_src = sniper.get("real_wall_source") or sniper.get("anchor_source")
    real_wall_dist = sniper.get("dist_to_real_wall_atr")
    wall_touch_tag = " · Sentuh Tembok ✅" if sniper.get("wall_touched_recent") else ""
    kde_snr_top = (quant_h1.get("heavy_math") or {}).get("kde_snr_zones") or {}
    kde_entry_zone = (
        kde_snr_top.get("nearest_support_zone")
        if is_long
        else kde_snr_top.get("nearest_resistance_zone")
    ) if kde_snr_top.get("available") else None

    is_v7_single = bool(sniper.get("single_precision_tp_max"))

    if is_now:
        bid_v = quant_h1.get("live_bid")
        ask_v = quant_h1.get("live_ask")
        exec_side = "Ask Live" if (is_long and ask_v is not None) else ("Bid Live" if (not is_long and bid_v is not None) else "Live")
        quote_suffix = (
            f" | Bid/Ask: <code>{float(bid_v):.{price_dec}f}</code> / <code>{float(ask_v):.{price_dec}f}</code>"
            if (bid_v is not None and ask_v is not None)
            else ""
        )
        lines.append(
            f"• Entry Sekarang ({exec_side}): <code>{entry_active}</code> (Sync Tembok · {sniper.get('anchor_source')}){quote_suffix}"
        )
        if real_wall_px is not None:
            dist_txt = f" · Jarak {real_wall_dist}× ATR" if real_wall_dist is not None else ""
            lines.append(
                f"• 🧱 Tembok SnR Entry: <code>{real_wall_px}</code> ({real_wall_src}{dist_txt}{wall_touch_tag})"
            )
        if not is_v7_single:
            if isinstance(kde_entry_zone, dict) and kde_entry_zone.get("zone_low") is not None and kde_entry_zone.get("zone_high") is not None:
                k_grade = str(kde_entry_zone.get("grade") or "KDE_SNR").replace("_", " ")
                k_score = int(kde_entry_zone.get("strength_score") or 0)
                k_touch = int(kde_entry_zone.get("touches") or 0)
                lines.append(
                    f"• 🎯 <b>Zona Sniper Wick (KDE {k_grade} {k_score}/100 · {k_touch}× sentuh)</b>: "
                    f"<code>{kde_entry_zone.get('zone_low')} – {kde_entry_zone.get('zone_high')}</code> "
                    f"(pusat <code>{kde_entry_zone.get('price')}</code>)"
                )
            lines.append(
                f"• Zona Area Tembok: <code>{sniper.get('entry_zone_low')} – {sniper.get('entry_zone_high')}</code>"
            )
    else:
        lines.append(
            f"• Zona Limit: <code>{sniper.get('entry_zone_low')} – {sniper.get('entry_zone_high')}</code> ({sniper.get('anchor_source')})"
        )
        if real_wall_px is not None:
            lines.append(f"• 🧱 Tembok SnR Entry: <code>{real_wall_px}</code> ({real_wall_src})")
        lines.append(f"• Titik Ideal Limit: <code>{sniper.get('preferred_limit_entry')}</code>")

    if is_v7_single:
        lines.extend(
            [
                f"• 🛑 SL Standar Anti-Sweep: <code>{sl_val}</code> (Jarak {sl_pts} · {sniper.get('structural_sl_atr_mult')}× ATR)",
                "",
                "<b>🏆 Target Tunggal Presisi v7.3 (XAU+BTC 85%+ · Hard SL Cap)</b>",
                f"• <b>TP MAX Presisi (Close 100% Penuh)</b>: <code>{tpmax_val}</code> (+{tpmax_pts} · Akurasi Tinggi)",
                f"• 🔐 Profit Shield (+30% otomatis saat 60% menuju TP MAX): <code>{sniper.get('break_even_stop_after_tp1')}</code>",
            ]
        )
    else:
        lines.extend(
            [
                f"• Area SL Anti-Sweep: <code>{sl_val}</code> (Jarak {sl_pts} · {sniper.get('structural_sl_atr_mult')}× ATR)",
                "",
                "<b>🚀 Target TP Valid — Murni Matematika Berat (Non-RR)</b>",
                f"• <b>TP1 Safe (TP Valid Utama · Kunci 90%)</b>: <code>{tp1_val}</code> (+{tp1_pts} · Peluang <b>{p_tp1}%</b> · {tp1_src})",
                f"• 🛡️ Profit Shield (+42% saat 65% ke TP1): <code>{sniper.get('break_even_stop_after_tp1')}</code>",
                f"• <b>TP2 Core (Runner · Kunci 92%)</b>: <code>{tp2_val}</code> (+{tp2_pts} · Peluang <b>{p_tp2}%</b> · {tp2_src})",
                f"• <b>TP Max Realistis</b>: <code>{tpmax_val}</code> (+{tpmax_pts} · Peluang <b>{p_tpmax}%</b> · {tpmax_src})",
            ]
        )

    htf_parts: list[str] = []
    for key, label in (("h1", "H1"), ("h4", "H4"), ("d1", "D1")):
        sc = htf_summary.get(f"{key}_score")
        cf = htf_summary.get(f"{key}_conf")
        if sc is not None:
            htf_parts.append(f"{label} <code>{sc:+.1f}</code> ({cf}%)")
    htf_line = " | ".join(htf_parts) if htf_parts else f"Mode Murni <code>{timeframe}</code> (Tanpa Blokir HTF)"

    drivers = quant_h1.get("top_bullish_drivers" if is_long else "top_bearish_drivers") or []
    driver_names = ", ".join(str(d.get("name", "")) for d in drivers[:4] if isinstance(d, dict))

    vp = (quant_h1.get("heavy_math") or {}).get("volume_snr_profile") or {}
    lines.extend(
        [
            "",
            "<b>🧮 Verifikasi Heavy-Math (3.000 Monte Carlo)</b>",
            f"• Peluang TP1: <b>{p_tp1}%</b> | Risiko SL: <b>{p_sl}%</b>",
            f"• Kalman Filter: <code>{kalman.get('trend_state')}</code> (FV <code>{kalman.get('kalman_fair_value')}</code>)",
            f"• GARCH(1,1): <code>{garch.get('garch_regime')}</code> (1-bar σ <code>{garch.get('sigma_1bar_pct')}%</code>)",
            f"• OU Equilibrium: <code>{ou.get('equilibrium_price')}</code> (Half-Life <code>{ou.get('half_life_bars')} bar</code>)",
            f"• HTF Alignment: {htf_line}",
        ]
    )
    if vp.get("available"):
        vol_tag = "Real Vol" if vp.get("has_real_volume") else "Effort Proxy"
        lines.append(
            f"• Volume SnR ({vol_tag}): VPOC <code>{vp.get('vpoc')}</code> | VA <code>{vp.get('val')}–{vp.get('vah')}</code> | Flow <code>{vp.get('order_flow_state')}</code> (RVOL <code>{vp.get('rvol_ratio')}x</code>)"
        )
    kde_snr = (quant_h1.get("heavy_math") or {}).get("kde_snr_zones") or {}
    if kde_snr.get("available"):
        ksup = kde_snr.get("nearest_support_zone")
        kres = kde_snr.get("nearest_resistance_zone")
        parts: list[str] = []
        if isinstance(ksup, dict):
            flp = " Flip" if ksup.get("is_sr_flip") else ""
            parts.append(f"Sup <code>{ksup.get('price')}</code> ({ksup.get('touches')}×{flp} · Skor {int(ksup.get('strength_score') or 0)})")
        if isinstance(kres, dict):
            flp = " Flip" if kres.get("is_sr_flip") else ""
            parts.append(f"Res <code>{kres.get('price')}</code> ({kres.get('touches')}×{flp} · Skor {int(kres.get('strength_score') or 0)})")
        if parts:
            lines.append(f"• Tembok SnR KDE: {' | '.join(parts)}")
    if driver_names:
        lines.append(f"• Top Drivers: <code>{driver_names}</code>")

    lines.extend(
        [
            "",
            "🔒 <i>Sinyal otomatis DIKUNCI (anti-spam) + Proteksi v6.2: Profit Shield 42% di 65% TP1, High-Retention Lock 90% pasca TP1 (92% pasca TP2), Auto-Alert CLOSE jika Heavy-Math deteksi balik arah, Early-Cut sebelum SL, &amp; Anti-Revenge Cooldown (15m/30m)!</i>",
            "⚠️ <i>Cek berita High-Impact (FOMC/CPI/NFP) 2 jam ke depan sebelum eksekusi.</i>",
        ]
    )
    return "\n".join(lines)


def _fmt_duration(seconds: float) -> str:
    secs = max(0, int(seconds))
    mins, s = divmod(secs, 60)
    hrs, m = divmod(mins, 60)
    if hrs > 0:
        return f"{hrs}j {m}m"
    if m > 0:
        return f"{m}m {s}d"
    return f"{s}d"


def _format_trade_event_message(
    event_type: str,
    trade: dict[str, Any],
    px: float,
) -> str:
    """Format instant Telegram lifecycle alerts for LIMIT FILL, PROFIT SHIELD, TP1/TP2/TP MAX, 90% PROFIT LOCK, REVERSAL CLOSE, EARLY CUT, SL, or CANCEL."""
    sym = str(trade["symbol"])
    tf = str(trade["timeframe"])
    direction = str(trade["direction"])
    is_long = direction == "LONG"
    dir_txt = "BUY" if is_long else "SELL"
    dec = int((SYMBOLS.get(sym) or {}).get("decimals", 2))
    entry = float(trade["entry_price"])
    diff_signed = (px - entry) if is_long else (entry - px)
    pts = f"{abs(diff_signed):.{dec}f}"
    sign_pts = f"+{pts}" if diff_signed >= 0 else f"-{pts}"
    dur = _fmt_duration(time.time() - float(trade.get("opened_at") or time.time()))
    now_wib = _wib_str(time.time())

    is_v7_single = bool(trade.get("single_precision_tp_max"))

    if event_type == "LIMIT_FILLED":
        if is_v7_single:
            return (
                f"⚡ <b>LIMIT TERJEMPUT (POSISI AKTIF) — {sym} ({tf})</b>\n"
                f"Arah: <b>{dir_txt}</b> | Harga Jemput: <code>{px:.{dec}f}</code>\n"
                f"• 🛑 SL Standar    : <code>{trade['current_sl']:.{dec}f}</code>\n"
                f"• 🏆 TP MAX Presisi: <code>{trade['tp_max']:.{dec}f}</code> (Close 100% · 🔐 Shield +30% di 60%)\n"
                f"Waktu: <code>{now_wib}</code>"
            )
        return (
            f"⚡ <b>LIMIT TERJEMPUT (POSISI AKTIF) — {sym} ({tf})</b>\n"
            f"Arah: <b>{dir_txt}</b> | Harga Jemput: <code>{px:.{dec}f}</code>\n"
            f"• SL Anti-Sweep : <code>{trade['current_sl']:.{dec}f}</code>\n"
            f"• TP1 Valid     : <code>{trade['tp1']:.{dec}f}</code> (🛡️ Shield +42% di 65% TP1 · Kunci 90% di TP1)\n"
            f"• TP2 / TP Max  : <code>{trade['tp2']:.{dec}f}</code> / <code>{trade['tp_max']:.{dec}f}</code>\n"
            f"Waktu: <code>{now_wib}</code>"
        )

    if event_type == "PROFIT_SHIELD_ON":
        if is_v7_single:
            return (
                f"🔐 <b>PROFIT SHIELD AKTIF (60% MENUJU TP MAX) — {sym} ({tf})</b>\n"
                f"Arah: <b>{dir_txt}</b> | Entry: <code>{entry:.{dec}f}</code> → Live: <code>{px:.{dec}f}</code> (<b>{sign_pts}</b>)\n"
                f"🔒 <b>Geser SL ke Profit Shield (+30%):</b> <code>{trade['current_sl']:.{dec}f}</code> (kunci aman anti balik SL, beri ruang sentuh TP MAX!)\n"
                f"• Target TP MAX Presisi: <code>{trade['tp_max']:.{dec}f}</code>\n"
                f"Durasi: <code>{dur}</code> · <code>{now_wib}</code>"
            )
        return (
            f"🛡️ <b>PROFIT SHIELD AKTIF (65% MENUJU TP1) — {sym} ({tf})</b>\n"
            f"Arah: <b>{dir_txt}</b> | Entry: <code>{entry:.{dec}f}</code> → Live: <code>{px:.{dec}f}</code> (<b>{sign_pts}</b>)\n"
            f"🔒 <b>Segera geser SL ke Profit Shield (+42%):</b> <code>{trade['current_sl']:.{dec}f}</code> (profit besar tidak boleh berubah jadi SL!)\n"
            f"• Menuju TP1 Valid: <code>{trade['tp1']:.{dec}f}</code>\n"
            f"Durasi: <code>{dur}</code> · <code>{now_wib}</code>"
        )

    if event_type == "TP1_HIT":
        lock_sl = float(trade.get("profit_lock_sl") or trade["be_stop"])
        return (
            f"✅ <b>TP1 SAFE KENA (TP VALID UTAMA)! — {sym} ({tf})</b>\n"
            f"Arah: <b>{dir_txt}</b> | Entry: <code>{entry:.{dec}f}</code> → Hit: <code>{px:.{dec}f}</code> (<b>{sign_pts}</b>)\n"
            f"💰 <b>Amankan Profit Utama atau geser SL ke Profit Lock 90%:</b> <code>{lock_sl:.{dec}f}</code> (hampir penuh tanpa rugi pullback!)\n"
            f"• Runner jika lanjut: TP2 <code>{trade['tp2']:.{dec}f}</code> | TP Max <code>{trade['tp_max']:.{dec}f}</code>\n"
            f"Durasi: <code>{dur}</code> · <code>{now_wib}</code>"
        )

    if event_type == "TP2_HIT":
        lock_sl = float(trade.get("profit_lock_sl") or trade["tp1"])
        return (
            f"🎯 <b>TP2 CORE KENA! — {sym} ({tf})</b>\n"
            f"Arah: <b>{dir_txt}</b> | Entry: <code>{entry:.{dec}f}</code> → Hit: <code>{px:.{dec}f}</code> (<b>{sign_pts}</b>)\n"
            f"💰 <b>SL Profit Lock naik ke 92% (min TP1):</b> <code>{lock_sl:.{dec}f}</code>\n"
            f"• Target Akhir TP Max: <code>{trade['tp_max']:.{dec}f}</code>\n"
            f"Durasi: <code>{dur}</code> · <code>{now_wib}</code>"
        )

    if event_type == "TP_MAX_HIT":
        return (
            f"🏆 <b>TP MAX KENA (TEMBOK AKHIR)! — {sym} ({tf})</b>\n"
            f"Arah: <b>{dir_txt}</b> | Entry: <code>{entry:.{dec}f}</code> → Target: <code>{px:.{dec}f}</code> (<b>{sign_pts}</b>)\n"
            f"Durasi: <code>{dur}</code> · <code>{now_wib}</code>\n"
            "🔓 <i>Posisi selesai profit penuh &amp; kunci dibuka — radar kembali aktif memindai sinyal baru.</i>"
        )

    if event_type == "PROFIT_LOCK_HIT":
        return (
            f"💰 <b>PROFIT LOCK EXIT (PROFIT TP1+ DIAMANKAN!) — {sym} ({tf})</b>\n"
            f"Arah: <b>{dir_txt}</b> | Entry: <code>{entry:.{dec}f}</code> → Close Lock: <code>{px:.{dec}f}</code> (<b>{sign_pts}</b>)\n"
            f"<i>Harga tertahan di tembok TP1/TP2 lalu berbalik — profit otomatis dikunci di atas entry, tidak balik ke nol!</i>\n"
            f"Durasi: <code>{dur}</code> · <code>{now_wib}</code>\n"
            "🔓 <i>Kunci dibuka — radar kembali aktif mencari setup baru.</i>"
        )

    if event_type == "REVERSAL_PROFIT_CLOSE":
        reason = str(trade.get("reversal_reason") or "Kalman + 60 Rumus berbalik arah melawan posisi.")
        return (
            f"⚠️ <b>BALIK ARAH TERDETEKSI — CLOSE &amp; AMANKAN PROFIT SEKARANG! — {sym} ({tf})</b>\n"
            f"Arah: <b>{dir_txt}</b> | Entry: <code>{entry:.{dec}f}</code> → Harga Live: <code>{px:.{dec}f}</code> (<b>{sign_pts}</b>)\n"
            f"🧮 Alasan Heavy-Math: <code>{reason}</code>\n"
            f"Durasi: <code>{dur}</code> · <code>{now_wib}</code>\n"
            "🔓 <i>Posisi disarankan CLOSE profit sekarang &amp; kunci dibuka — radar kembali memindai.</i>"
        )

    if event_type == "EARLY_CUT_REVERSAL":
        reason = str(trade.get("reversal_reason") or "Struktur Heavy-Math rusak berat melawan arah entry.")
        full_sl_dist = abs(entry - float(trade["initial_sl"]))
        saved = max(0.0, full_sl_dist - abs(diff_signed))
        return (
            f"🚨 <b>BAHAYA BALIK ARAH — CUT LOSS LEBIH AWAL SEBELUM SL! — {sym} ({tf})</b>\n"
            f"Arah: <b>{dir_txt}</b> | Entry: <code>{entry:.{dec}f}</code> → Cut Live: <code>{px:.{dec}f}</code> (<b>{sign_pts}</b>)\n"
            f"🛡️ Hemat kerugian vs Full SL (<code>{trade['initial_sl']:.{dec}f}</code>): <b>±{saved:.{dec}f} poin terselamatkan</b>\n"
            f"🧮 Alasan Heavy-Math: <code>{reason}</code>\n"
            f"Durasi: <code>{dur}</code> · <code>{now_wib}</code>\n"
            "🔓 <i>Kunci dibuka — hindari kerugian penuh, radar menunggu struktur baru yang bersih.</i>"
        )

    if event_type == "BE_HIT":
        return (
            f"🔒 <b>BREAK-EVEN+ EXIT (PROFIT SHIELD AMAN — 0% RUGI) — {sym} ({tf})</b>\n"
            f"Arah: <b>{dir_txt}</b> | Entry: <code>{entry:.{dec}f}</code> → Exit BE+: <code>{px:.{dec}f}</code> (<b>{sign_pts}</b>)\n"
            f"Durasi: <code>{dur}</code> · <code>{now_wib}</code>\n"
            "🔓 <i>Posisi ditutup aman tanpa rugi &amp; kunci dibuka — radar kembali aktif.</i>"
        )

    if event_type == "SL_HIT":
        return (
            f"🛑 <b>STOP LOSS KENA — {sym} ({tf})</b>\n"
            f"Arah: <b>{dir_txt}</b> | Entry: <code>{entry:.{dec}f}</code> → SL: <code>{px:.{dec}f}</code> (<b>{sign_pts}</b>)\n"
            f"Durasi: <code>{dur}</code> · <code>{now_wib}</code>\n"
            "🔓 <i>Kunci dibuka — radar kembali aktif mencari setup SnR baru.</i>"
        )

    if event_type == "CANCEL_SL_BEFORE_FILL":
        return (
            f"🚫 <b>SETUP LIMIT DIBATALKAN — {sym} ({tf})</b>\n"
            f"Arah: <b>{dir_txt}</b> | Harga (<code>{px:.{dec}f}</code>) menembus batas invalidasi SL (<code>{trade['initial_sl']:.{dec}f}</code>) sebelum menjemput area limit.\n"
            "🔓 <i>Kunci dibuka — tidak ada posisi aktif, radar mencari setup baru.</i>"
        )

    if event_type == "CANCEL_TP1_MISSED":
        return (
            f"⏭️ <b>SETUP LIMIT DIBATALKAN (TERTINGGAL) — {sym} ({tf})</b>\n"
            f"Arah: <b>{dir_txt}</b> | Harga (<code>{px:.{dec}f}</code>) langsung menyentuh TP1 (<code>{trade['tp1']:.{dec}f}</code>) tanpa menjemput area limit.\n"
            "🔓 <i>Kunci dibuka — radar mencari peluang berikutnya.</i>"
        )

    if event_type == "CANCEL_EXPIRED":
        return (
            f"⌛ <b>SETUP LIMIT KEDALUWARSA — {sym} ({tf})</b>\n"
            f"Arah: <b>{dir_txt}</b> | Area limit tidak tersentuh dalam batas waktu struktur.\n"
            "🔓 <i>Kunci dibuka — radar kembali memindai.</i>"
        )

    return (
        f"🔓 <b>SINYAL DIBATALKAN MANUAL — {sym} ({tf})</b>\n"
        f"Arah: <b>{dir_txt}</b> | Harga terakhir: <code>{px:.{dec}f}</code>\n"
        "🔓 <i>Kunci dibuka — radar kembali aktif mencari sinyal baru.</i>"
    )


def format_quant_report_telegram(
    symbol: str,
    timeframe: str,
    report: dict[str, Any],
    sizing: dict[str, Any] | None = None,
) -> str:
    """Format an on-demand Telegram Quant Bot v4 analysis card (handles EXECUTE & HARD_NO_TRADE)."""
    bdec = report.get("binary_decision") or {}
    decision = str(bdec.get("decision") or "HARD_NO_TRADE")
    allow = bool(bdec.get("allow_trade", False))
    if allow:
        return format_telegram_signal_message(
            symbol=symbol,
            timeframe=timeframe,
            decision=decision,
            quant_h1=report,
            sizing=None,
            htf_summary={},
        )

    sniper = report.get("sniper_execution_plan") or {}
    hm = report.get("heavy_math") or {}
    mc = hm.get("monte_carlo_first_passage") or {}
    kalman = hm.get("kalman_filter") or {}
    garch = hm.get("garch_volatility") or {}
    ou = hm.get("ornstein_uhlenbeck") or {}
    conf = report.get("candle_confirmation") or {}
    closed_ts = conf.get("closed_bar_time") or int(time.time())
    time_wib = _wib_str(closed_ts)

    blockers = bdec.get("blockers") or ["Kondisi belum memenuhi kualitas Heavy-Math Minim-SL."]

    lines = [
        f"⏸️ <b>QUANT BOT v4 — {symbol} ({timeframe})</b>",
        "Keputusan: <b>HARD_NO_TRADE (TAHAN / BELUM LAYAK)</b>",
        f"Closed Bar: <code>{time_wib}</code> | Close: <code>{report.get('closed_bar_close')}</code>",
        f"Bias Mentah: <code>{report.get('bias')}</code> | Score: <code>{report.get('composite_score')}</code> ({report.get('confidence_pct')}%)",
        f"Regime: <code>{report.get('regime_mode')}</code> | Gate: <code>{(report.get('trade_gate') or {}).get('status')}</code>",
        "",
        "<b>🚫 Alasan Diblokir (Minim-SL Protection):</b>",
    ]
    for b in blockers[:4]:
        lines.append(f"• {b}")

    lines.extend(
        [
            "",
            "<b>🧮 Pembacaan Heavy-Math Saat Ini (3.000 Monte Carlo):</b>",
            f"• Peluang TP1: <b>{mc.get('prob_hit_tp1_pct')}%</b> | TP2: <b>{mc.get('prob_hit_tp2_pct')}%</b> | TP Max: <b>{mc.get('prob_hit_tp_max_pct')}%</b>",
            f"• Risiko SL: <b>{mc.get('prob_full_sl_pct')}%</b>",
            f"• Kalman: <code>{kalman.get('trend_state')}</code> (FV <code>{kalman.get('kalman_fair_value')}</code>)",
            f"• GARCH(1,1): <code>{garch.get('garch_regime')}</code> (1-bar σ <code>{garch.get('sigma_1bar_pct')}%</code>)",
            f"• OU Equilibrium: <code>{ou.get('equilibrium_price')}</code> (Half-Life <code>{ou.get('half_life_bars')} bar</code>)",
            f"• Referensi SL / TP1 / TP2 / TP Max: <code>{sniper.get('structural_stop_loss')}</code> | <code>{sniper.get('tp1_math')}</code> / <code>{sniper.get('tp2_math')}</code> / <code>{sniper.get('tp_max_math')}</code>",
            "",
            "<i>Tetap tahan dulu sampai probabilitas Heavy-Math kembali dominan &amp; aman dari SL.</i>",
        ]
    )
    return "\n".join(lines)


class AutoScannerService:
    """24/7 non-blocking background market scanner with runtime Telegram remote controls."""

    def __init__(
        self,
        service: MarketDataService | None = None,
        http_client: httpx.AsyncClient | None = None,
        inter_symbol_delay_sec: float = 1.5,
        per_symbol_timeout_sec: float = 45.0,
        persist_state: bool = False,
        state_file: str | Path | None = None,
    ) -> None:
        self._service = service or market_service
        self._persist_state = bool(persist_state or state_file)
        self._state_file: Path | None = (
            Path(state_file) if state_file else (_default_state_file() if persist_state else None)
        )
        self._state_restored = False
        self._external_http = http_client
        self._owned_http: httpx.AsyncClient | None = None
        self._inter_symbol_delay_sec = float(inter_symbol_delay_sec)
        self._per_symbol_timeout_sec = float(per_symbol_timeout_sec)

        self._task: asyncio.Task[None] | None = None
        self._scan_lock = asyncio.Lock()
        self._schedule_changed = asyncio.Event()
        self._running = False
        self._enabled = is_scanner_enabled()
        self._timeframe = get_default_scanner_timeframe()
        self._scan_mode = get_default_scanner_mode()
        self._poll_seconds = get_scanner_poll_seconds()
        self._active_symbols: list[str] = get_default_scanner_symbols()
        bal, risk = get_scanner_risk_config()
        self._account_balance = bal
        self._risk_pct = risk

        self._total_scans = 0
        self._live_ticks = 0
        self._alerts_sent = 0
        self._last_scan_ts: float | None = None
        self._next_scan_ts: float | None = None
        self._last_error: str | None = None
        self._latest_results: dict[str, dict[str, Any]] = {}
        self._last_alerted: dict[tuple[str, str], tuple[int, str]] = {}
        self._pending_confirm: dict[tuple[str, str], tuple[int, str, int]] = {}
        self._active_trades: dict[str, dict[str, Any]] = {}
        self._trade_history: list[dict[str, Any]] = []
        self._same_dir_cooldown: dict[str, tuple[str, float]] = {}

    def _get_http(self) -> httpx.AsyncClient:
        if self._external_http is not None:
            return self._external_http
        if self._owned_http is None or self._owned_http.is_closed:
            self._owned_http = httpx.AsyncClient(timeout=httpx.Timeout(12.0))
        return self._owned_http

    @property
    def timeframe(self) -> str:
        return self._timeframe

    @property
    def scan_mode(self) -> str:
        return self._scan_mode

    @property
    def poll_seconds(self) -> float:
        return self._poll_seconds

    @property
    def active_symbols(self) -> list[str]:
        return list(self._active_symbols)

    @property
    def risk_profile(self) -> tuple[float, float]:
        return self._account_balance, self._risk_pct

    async def start(self) -> None:
        """Start the 24/7 background scanner loop if enabled."""
        if not self._enabled:
            self._running = False
            return
        if self._task is not None and not self._task.done():
            return
        if not self._state_restored:
            self._state_restored = True
            self._load_state()
            for sym in list(self._active_trades.keys()):
                try:
                    await asyncio.wait_for(self._backfill_restored_trade(sym), timeout=30.0)
                except Exception:
                    pass
        self._running = True
        self._schedule_changed.clear()
        self._task = asyncio.create_task(self._run_loop(), name="quant_v4_auto_scanner")

    def _save_state(self) -> None:
        """Persist locked trades, history & dedup keys so a restart never forgets a running signal."""
        if not self._persist_state or self._state_file is None:
            return
        try:
            payload = {
                "version": 2,
                "saved_at": time.time(),
                "active_trades": self._active_trades,
                "trade_history": self._trade_history[:50],
                "last_alerted": [
                    [k[0], k[1], v[0], v[1]] for k, v in self._last_alerted.items()
                ],
                "same_dir_cooldown": {
                    sym: [d, ts] for sym, (d, ts) in self._same_dir_cooldown.items()
                },
            }
            self._state_file.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._state_file.with_suffix(".tmp")
            tmp.write_text(json.dumps(payload), encoding="utf-8")
            tmp.replace(self._state_file)
        except Exception as exc:  # pragma: no cover - disk issues must never stop the radar
            self._last_error = f"State save failed: {exc.__class__.__name__}: {exc}"

    def _load_state(self) -> None:
        if not self._persist_state or self._state_file is None or not self._state_file.exists():
            return
        try:
            data = json.loads(self._state_file.read_text(encoding="utf-8"))
            self._active_trades = {str(k): dict(v) for k, v in (data.get("active_trades") or {}).items()}
            self._trade_history = list(data.get("trade_history") or [])[:50]
            for row in data.get("last_alerted") or []:
                self._last_alerted[(str(row[0]), str(row[1]))] = (int(row[2]), str(row[3]))
            for sym, pair in (data.get("same_dir_cooldown") or {}).items():
                if isinstance(pair, list) and len(pair) == 2:
                    self._same_dir_cooldown[str(sym)] = (str(pair[0]), float(pair[1]))
        except Exception as exc:  # pragma: no cover
            self._last_error = f"State load failed: {exc.__class__.__name__}: {exc}"

    async def stop(self) -> None:
        """Gracefully cancel the background scanner task and close its HTTP client."""
        self._running = False
        self._schedule_changed.set()
        if self._task is not None and not self._task.done():
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        self._task = None
        self._next_scan_ts = None
        if self._owned_http is not None and not self._owned_http.is_closed:
            await self._owned_http.aclose()
            self._owned_http = None

    async def set_enabled(self, enabled: bool, notify_telegram: bool = False) -> dict[str, Any]:
        """Enable or disable the 24/7 background scanner loop at runtime."""
        self._enabled = bool(enabled)
        if self._enabled:
            await self.start()
            if notify_telegram:
                mode_txt = (
                    f"⚡ LIVE {int(self._poll_seconds)} DETIK (RAM Chart + Live Tick · 0 Kredit Extra)"
                    if self._scan_mode == "LIVE_5S"
                    else f"🕐 CLOSED BAR ({self._timeframe})"
                )
                await self.send_telegram_message(
                    "🟢 <b>AUTO-SCANNER QUANT BOT v4 — AKTIF</b>\n"
                    f"• Radar Mode: <b>{mode_txt}</b>\n"
                    f"• Timeframe: <b>{self._timeframe} Murni</b> (Tanpa Blokir HTF Tersembunyi)\n"
                    f"• Pair Aktif: <code>{', '.join(self._active_symbols)}</code>\n"
                    "• Mesin: <b>Pure Heavy-Math Tembok-ke-Tembok</b> (SL &amp; TP1/TP2/TP Max tanpa R:R)."
                )
        else:
            self._running = False
            self._schedule_changed.set()
            if self._task is not None and not self._task.done():
                self._task.cancel()
                try:
                    await self._task
                except asyncio.CancelledError:
                    pass
            self._task = None
            self._next_scan_ts = None
            if notify_telegram:
                await self.send_telegram_message(
                    "⏸️ <b>AUTO-SCANNER QUANT BOT v4 — DIMATIKAN</b>\n"
                    "Bot dalam mode Standby. Kamu tetap bisa cek analisa manual kapan saja lewat /menu."
                )
        return self.get_status()

    def set_timeframe(self, timeframe: str) -> dict[str, Any]:
        """Switch runtime scan timeframe between M15, H1, and H4 (pure single-TF mode)."""
        tf = normalize_timeframe(timeframe)
        if tf not in ALLOWED_SCAN_TIMEFRAMES:
            raise ValueError(f"Scanner timeframe must be one of {ALLOWED_SCAN_TIMEFRAMES}, got '{timeframe}'.")
        self._timeframe = tf
        self._pending_confirm.clear()
        self._schedule_changed.set()
        return self.get_status()

    def set_scan_mode(self, mode: str) -> dict[str, Any]:
        """Switch runtime scan mode between LIVE_5S (MT5-style 5s radar) and CLOSED_BAR."""
        norm = str(mode or "").strip().upper()
        if norm not in ALLOWED_SCAN_MODES:
            raise ValueError(f"Scanner mode must be one of {ALLOWED_SCAN_MODES}, got '{mode}'.")
        self._scan_mode = norm
        self._pending_confirm.clear()
        self._schedule_changed.set()
        return self.get_status()

    def toggle_symbol(self, symbol: str) -> dict[str, Any]:
        """Toggle a symbol on/off in the active auto-scan list (keeps at least 1 symbol)."""
        sym = normalize_symbol(symbol)
        if sym in self._active_symbols:
            if len(self._active_symbols) > 1:
                self._active_symbols.remove(sym)
        else:
            self._active_symbols.append(sym)
        return self.get_status()

    def set_active_symbols(self, symbols: list[str]) -> dict[str, Any]:
        """Replace active scan symbols with a validated non-empty list."""
        cleaned: list[str] = []
        for s in symbols:
            norm = normalize_symbol(s)
            if norm not in cleaned:
                cleaned.append(norm)
        if not cleaned:
            raise ValueError("At least one valid symbol must remain active.")
        self._active_symbols = cleaned
        return self.get_status()

    def set_risk_profile(self, account_balance: float, risk_pct: float) -> dict[str, Any]:
        """Update runtime account balance and risk percentage used in API/MCP lot calculations."""
        if account_balance <= 0:
            raise ValueError("Account balance must be positive.")
        if risk_pct <= 0 or risk_pct > 25.0:
            raise ValueError("Risk percentage must be between 0.01 and 25.0.")
        self._account_balance = float(account_balance)
        self._risk_pct = float(risk_pct)
        return self.get_status()

    async def _run_loop(self) -> None:
        """24/7 loop supporting MT5-style LIVE_5S radar (every 5s from RAM cache + free live ticks)
        and classic CLOSED_BAR mode, reacting immediately to mode/TF switches without freezing.
        """
        while self._running:
            try:
                self._schedule_changed.clear()
                is_live = self._scan_mode == "LIVE_5S"
                sleep_sec = (
                    self._poll_seconds
                    if is_live
                    else _seconds_until_next_scan(self._timeframe)
                )
                self._next_scan_ts = time.time() + sleep_sec
                try:
                    await asyncio.wait_for(self._schedule_changed.wait(), timeout=sleep_sec)
                    continue
                except asyncio.TimeoutError:
                    pass
                if not self._running:
                    break
                await self.scan_once(
                    timeframe=self._timeframe,
                    send_alerts=True,
                    realtime_tick=is_live,
                )
            except asyncio.CancelledError:
                break
            except Exception as exc:  # pragma: no cover - defensive self-healing guard
                self._last_error = f"{exc.__class__.__name__}: {exc}"
                await asyncio.sleep(10.0)

    async def send_telegram_message(
        self,
        text: str,
        reply_markup: dict[str, Any] | None = None,
        chat_id_override: str | None = None,
    ) -> dict[str, Any]:
        """Send an HTML-formatted message via Telegram Bot API."""
        token, default_chat_id = get_telegram_config()
        chat_id = str(chat_id_override or default_chat_id).strip()
        if not token or not chat_id:
            return {
                "ok": False,
                "sent": False,
                "reason": "TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID is not configured.",
            }

        url = f"https://api.telegram.org/bot{token}/sendMessage"
        payload: dict[str, Any] = {
            "chat_id": chat_id,
            "text": text,
            "parse_mode": "HTML",
            "disable_web_page_preview": True,
        }
        if reply_markup is not None:
            payload["reply_markup"] = reply_markup

        client = self._get_http()
        try:
            resp = await client.post(url, json=payload)
            data = resp.json() if resp.headers.get("content-type", "").startswith("application/json") else {}
            if resp.status_code == 200 and data.get("ok") is True:
                return {"ok": True, "sent": True, "message_id": (data.get("result") or {}).get("message_id")}
            desc = data.get("description") if isinstance(data, dict) else f"HTTP {resp.status_code}"
            return {"ok": False, "sent": False, "reason": str(desc)}
        except Exception as exc:
            return {"ok": False, "sent": False, "reason": f"{exc.__class__.__name__}: {exc}"}

    async def send_test_telegram(self) -> dict[str, Any]:
        """Send a test ping to verify Telegram Bot credentials."""
        now_wib = _wib_str(time.time())
        mode_txt = (
            f"⚡ LIVE {int(self._poll_seconds)} DETIK (MT5 Style · 0 Kredit Extra)"
            if self._scan_mode == "LIVE_5S"
            else f"🕐 CLOSED BAR ({self._timeframe})"
        )
        msg = (
            "✅ <b>Quant Bot v4 Auto-Scanner &amp; Remote Control Aktif!</b>\n"
            f"Waktu tes: <code>{now_wib}</code>\n"
            f"• Radar Mode: <b>{mode_txt}</b>\n"
            f"• Timeframe: <b>{self._timeframe} Murni</b> (Pilih M15 / H1 / H4 di /menu)\n"
            f"• Pair dipantau: <code>{', '.join(self._active_symbols)}</code>\n"
            "• Fitur: <b>Tembok-ke-Tembok Heavy-Math SL &amp; TP Max (Non-RR)</b> + <b>Remote /menu</b>."
        )
        return await self.send_telegram_message(msg)

    def _lock_trade_from_signal(
        self,
        symbol: str,
        timeframe: str,
        decision: str,
        quant_rep: dict[str, Any],
    ) -> dict[str, Any]:
        """Lock `symbol` onto the emitted signal so no duplicate alerts can fire until TP Max / BE+ / SL / Cancel."""
        sniper = quant_rep.get("sniper_execution_plan") or {}
        conf = quant_rep.get("candle_confirmation") or {}
        closed_bar_time = int(conf.get("closed_bar_time") or int(time.time()))
        direction = "LONG" if "LONG" in decision else "SHORT"
        is_now = decision.endswith("_NOW")

        resolved_entry = _resolve_execution_entry_price(symbol, decision, quant_rep)
        entry_px = float(resolved_entry if resolved_entry is not None else 0.0)
        zone_low = float(sniper.get("entry_zone_low") or entry_px)
        zone_high = float(sniper.get("entry_zone_high") or entry_px)
        initial_sl = float(sniper.get("structural_stop_loss") or entry_px)
        be_stop = float(sniper.get("break_even_stop_after_tp1") or entry_px)
        tp1 = float(sniper.get("tp1_math") or sniper.get("tp1_safe_1_1r") or entry_px)
        tp2 = float(sniper.get("tp2_math") or sniper.get("take_profit_2r") or tp1)
        tp_max = float(sniper.get("tp_max_math") or sniper.get("take_profit_3r") or tp2)
        now_ts = time.time()

        trade = {
            "id": f"{symbol}-{timeframe}-{closed_bar_time}",
            "symbol": symbol,
            "timeframe": timeframe,
            "direction": direction,
            "decision": decision,
            "entry_mode": "NOW" if is_now else "LIMIT",
            "status": "ACTIVE" if is_now else "PENDING_LIMIT",
            "entry_price": entry_px,
            "zone_low": min(zone_low, zone_high),
            "zone_high": max(zone_low, zone_high),
            "initial_sl": initial_sl,
            "current_sl": initial_sl,
            "be_stop": be_stop,
            "profit_lock_sl": None,
            "shield_active": False,
            "single_precision_tp_max": bool(sniper.get("single_precision_tp_max")),
            "peak_price": entry_px,
            "max_adverse_price": entry_px,
            "tp1": tp1,
            "tp2": tp2,
            "tp_max": tp_max,
            "tp1_hit": False,
            "tp2_hit": False,
            "last_price": float(quant_rep.get("live_price") or quant_rep.get("closed_bar_close") or entry_px),
            "opened_at": now_ts,
            "filled_at": now_ts if is_now else None,
            "closed_bar_time": closed_bar_time,
            "last_rev_check_ts": 0.0,
            "reversal_reason": None,
        }
        trade["wick_watermark"] = int(now_ts // 60) * 60 + 60
        trade["last_checked_ts"] = now_ts
        self._active_trades[symbol] = trade
        self._save_state()
        return trade

    def _close_locked_trade(
        self,
        symbol: str,
        outcome: str,
        exit_price: float,
    ) -> dict[str, Any] | None:
        trade = self._active_trades.pop(symbol, None)
        if trade is None:
            return None
        dec = int((SYMBOLS.get(symbol) or {}).get("decimals", 2))
        entry = float(trade["entry_price"])
        is_long = trade["direction"] == "LONG"
        diff = (exit_price - entry) if is_long else (entry - exit_price)
        peak_px = float(trade.get("peak_price") or entry)
        adv_px = float(trade.get("max_adverse_price") or entry)
        mfe_peak = max(0.0, (peak_px - entry) if is_long else (entry - peak_px))
        mae_adverse = max(0.0, (entry - adv_px) if is_long else (adv_px - entry))
        closed_at = time.time()
        record = {
            **trade,
            "status": "CLOSED",
            "outcome": outcome,
            "exit_price": round(float(exit_price), dec),
            "points_result": round(diff, dec),
            "mae_adverse": round(mae_adverse, dec),
            "mfe_peak": round(mfe_peak, dec),
            "closed_at": closed_at,
        }
        self._trade_history.insert(0, record)
        if len(self._trade_history) > 50:
            self._trade_history = self._trade_history[:50]
        self._pending_confirm.pop((symbol, str(trade["timeframe"])), None)
        # v6.2 Smart Anti-Revenge Cooldown:
        # - After SL_HIT / EARLY_CUT_REVERSAL: block same-direction re-entry for 2 full bars (30m M15 / 2h H1)
        # - After winning close: block same-direction re-entry for 1 full bar (15m M15 / 1h H1) to kill 1-minute intra-bar re-entries without blocking trend continuations!
        # - Opposite-direction signals remain immediately allowed; CANCEL_* / MANUAL_CANCEL never trigger cooldown.
        if not str(outcome).startswith("CANCEL") and outcome != "MANUAL_CANCEL":
            tf_sec = float(TIMEFRAMES.get(str(trade["timeframe"]), {"seconds": 900})["seconds"])
            cd_bars = 2.0 if outcome in {"SL_HIT", "EARLY_CUT_REVERSAL"} else 1.0
            self._same_dir_cooldown[symbol] = (str(trade["direction"]), closed_at + cd_bars * tf_sec)
        return record

    async def _deliver_lifecycle_alert(self, msg: str, ev_type: str) -> bool:
        """Send a lifecycle alert with 1 retry so TP/SL results are never silently lost."""
        res = await self.send_telegram_message(msg)
        if not res.get("sent"):
            await asyncio.sleep(1.0)
            res = await self.send_telegram_message(msg)
        if not res.get("sent"):
            self._last_error = f"Lifecycle alert {ev_type} not delivered: {res.get('reason')}"
            return False
        return True

    async def evaluate_active_trade_tick(
        self,
        symbol: str,
        live_px: float,
        send_alerts: bool = True,
        now_ts: float | None = None,
        bid: float | None = None,
        ask: float | None = None,
        bar_low: float | None = None,
        bar_high: float | None = None,
        note: str | None = None,
    ) -> dict[str, Any]:
        """Evaluate 1 locked trade against a live tick (and optional candle wick range).

        v6.2 High-Retention Protection Stack (conservative MT5 bid/ask semantics):
        - Pre-TP1 Profit Shield: at >= 65% of TP1 distance, locks >= 42% of peak MFE (at least BE+)
          so near-misses never turn into full SLs while banking stronger profit than v5.4's 35%.
        - Post-TP1 High-Retention 90% Profit Lock: once TP1 hits, immediately locks >= 90% of TP1 / peak MFE
          (banks 90%+ of full TP1 on stalls while still capturing big runners toward TP2 & TP Max!).
        - Post-TP2 Lock: locks max(100% TP1, 92% of peak MFE) while running to TP Max.
        """
        trade = self._active_trades.get(symbol)
        if trade is None:
            return {"locked": False, "event": None}

        now = float(now_ts) if now_ts is not None else time.time()
        px = float(live_px)
        is_long = trade["direction"] == "LONG"
        dec = int((SYMBOLS.get(symbol) or {}).get("decimals", 2))
        b = float(bid) if bid is not None else px
        a = float(ask) if ask is not None else px
        exit_px = b if is_long else a
        fill_px = a if is_long else b
        adverse = favorable = exit_px
        fill_touch = fill_px
        if bar_low is not None and bar_high is not None:
            lo, hi = float(bar_low), float(bar_high)
            if is_long:
                adverse, favorable, fill_touch = min(adverse, lo), max(favorable, hi), min(fill_touch, lo)
            else:
                adverse, favorable, fill_touch = max(adverse, hi), min(favorable, lo), max(fill_touch, hi)

        trade["last_price"] = px
        trade["last_checked_ts"] = now
        events: list[str] = []

        def _crossed_adverse(level: float) -> bool:
            return adverse <= level if is_long else adverse >= level

        def _crossed_favorable(level: float) -> bool:
            return favorable >= level if is_long else favorable <= level

        async def _emit(ev_type: str, level: float) -> None:
            events.append(ev_type)
            if send_alerts:
                msg = _format_trade_event_message(ev_type, trade, level)
                if note:
                    msg += f"\n<i>{note}</i>"
                await self._deliver_lifecycle_alert(msg, ev_type)

        async def _close(ev_type: str, level: float) -> dict[str, Any]:
            await _emit(ev_type, level)
            closed = self._close_locked_trade(symbol, ev_type, level)
            self._save_state()
            return {"locked": False, "event": ev_type, "trade": closed}

        entry = float(trade["entry_price"])
        tp1 = float(trade["tp1"])
        tp2 = float(trade["tp2"])
        tp_max = float(trade["tp_max"])
        tp1_dist = max(abs(tp1 - entry), 1e-9)

        if trade["status"] == "PENDING_LIMIT":
            tf_sec = TIMEFRAMES.get(str(trade["timeframe"]), {"seconds": 900})["seconds"]
            touched = (fill_touch <= entry) if is_long else (fill_touch >= entry)
            if not touched:
                # Auto-cancel fast if price already ran >= 60% toward TP1 or 4 bars elapsed (kills stale-limit SL traps!)
                runaway_lvl = (entry + 0.60 * tp1_dist) if is_long else (entry - 0.60 * tp1_dist)
                if _crossed_favorable(runaway_lvl):
                    return await _close("CANCEL_TP1_MISSED", px)
                if (now - float(trade["opened_at"])) >= (4 * float(tf_sec)):
                    return await _close("CANCEL_EXPIRED", px)
                self._save_state()
                return {"locked": True, "event": None, "trade": dict(trade)}
            # Limit fills at limit price; reset peak & adverse to entry
            trade["status"] = "ACTIVE"
            trade["filled_at"] = now
            trade["peak_price"] = entry
            trade["max_adverse_price"] = entry
            await _emit("LIMIT_FILLED", entry)

        # status == "ACTIVE": update peak MFE and max adverse MAE first
        prev_peak = float(trade.get("peak_price") or entry)
        new_peak = max(prev_peak, favorable) if is_long else min(prev_peak, favorable)
        trade["peak_price"] = new_peak
        prev_adv = float(trade.get("max_adverse_price") or entry)
        trade["max_adverse_price"] = min(prev_adv, adverse) if is_long else max(prev_adv, adverse)
        peak_fav = max(0.0, (new_peak - entry) if is_long else (entry - new_peak))

        def _compute_profit_lock_level() -> float:
            # v6.2 High-Retention Profit Lock: 90% post-TP1 (banks >=90% TP1 on stalls, keeps big runners alive!) -> 92% post-TP2 (min 100% TP1)
            if trade.get("tp2_hit"):
                lock_gain = max(tp1_dist, 0.92 * peak_fav)
            else:
                lock_gain = max(0.90 * tp1_dist, 0.90 * peak_fav)
            raw_lvl = (entry + lock_gain) if is_long else (entry - lock_gain)
            existing = trade.get("profit_lock_sl")
            if existing is not None:
                ex_f = float(existing)
                raw_lvl = max(raw_lvl, ex_f) if is_long else min(raw_lvl, ex_f)
            return round(raw_lvl, dec)

        is_v7_single = bool(trade.get("single_precision_tp_max"))

        def _compute_shield_lock_level() -> float:
            if is_v7_single:
                # v7.3 Balanced Profit Shield: locks +30% once price reaches 60% of Precision TP MAX (stops SL reversals cleanly!)
                raw_lvl = (entry + 0.30 * tp1_dist) if is_long else (entry - 0.30 * tp1_dist)
                cur = float(trade["current_sl"])
                if trade.get("shield_active"):
                    raw_lvl = max(raw_lvl, cur) if is_long else min(raw_lvl, cur)
                return round(raw_lvl, dec)
            be_lvl = float(trade["be_stop"])
            shield_gain = 0.42 * peak_fav
            raw_lvl = (entry + shield_gain) if is_long else (entry - shield_gain)
            # Always at least as protective as be_stop, and monotonically improving
            raw_lvl = max(raw_lvl, be_lvl) if is_long else min(raw_lvl, be_lvl)
            cur = float(trade["current_sl"])
            if trade.get("shield_active"):
                raw_lvl = max(raw_lvl, cur) if is_long else min(raw_lvl, cur)
            return round(raw_lvl, dec)

        # 1. Adverse stop check FIRST (conservative MT5 semantics: SL / Profit Shield Lock / 90% Profit Lock)
        if trade["tp1_hit"]:
            lock_lvl = trade.get("profit_lock_sl")
            if lock_lvl is not None:
                stop_lvl = float(lock_lvl)
                if _crossed_adverse(stop_lvl):
                    return await _close("PROFIT_LOCK_HIT", stop_lvl)
            elif _crossed_adverse(float(trade["be_stop"])):
                return await _close("BE_HIT", float(trade["be_stop"]))
        elif trade.get("shield_active"):
            shield_lvl = float(trade.get("current_sl") or trade["be_stop"])
            if _crossed_adverse(shield_lvl):
                ev_nm = "PROFIT_LOCK_HIT" if (
                    is_v7_single or ((shield_lvl > float(trade["be_stop"])) if is_long else (shield_lvl < float(trade["be_stop"])))
                ) else "BE_HIT"
                return await _close(ev_nm, shield_lvl)
        else:
            if _crossed_adverse(float(trade["initial_sl"])):
                return await _close("SL_HIT", float(trade["initial_sl"]))

        # 2. Favorable milestones: TP Max (100% full close!) -> TP1 -> Profit Shield -> TP2
        if _crossed_favorable(tp_max):
            trade["tp1_hit"] = True
            trade["tp2_hit"] = True
            return await _close("TP_MAX_HIT", tp_max)

        shield_trig_pct = 0.60 if is_v7_single else 0.65
        if not trade["tp1_hit"] and _crossed_favorable(tp1):
            trade["tp1_hit"] = True
            trade["shield_active"] = True
            lock_lvl = _compute_profit_lock_level()
            trade["profit_lock_sl"] = lock_lvl
            trade["current_sl"] = lock_lvl
            await _emit("TP1_HIT", tp1)
        elif (not trade["tp1_hit"]) and (not trade.get("shield_active")) and peak_fav >= shield_trig_pct * tp1_dist:
            trade["shield_active"] = True
            shield_lvl = _compute_shield_lock_level()
            trade["current_sl"] = shield_lvl
            trade["be_stop"] = shield_lvl
            await _emit("PROFIT_SHIELD_ON", favorable)
        elif trade["tp1_hit"]:
            lock_lvl = _compute_profit_lock_level()
            trade["profit_lock_sl"] = lock_lvl
            trade["current_sl"] = lock_lvl
        elif trade.get("shield_active"):
            shield_lvl = _compute_shield_lock_level()
            trade["current_sl"] = shield_lvl

        if not trade["tp2_hit"] and _crossed_favorable(tp2):
            trade["tp2_hit"] = True
            lock_lvl = _compute_profit_lock_level()
            trade["profit_lock_sl"] = lock_lvl
            trade["current_sl"] = lock_lvl
            await _emit("TP2_HIT", tp2)

        self._save_state()
        return {"locked": True, "event": events[-1] if events else None, "trade": dict(trade)}

    async def evaluate_active_trade_reversal(
        self,
        symbol: str,
        quant_rep: dict[str, Any],
        live_px: float,
        send_alerts: bool = True,
        now_ts: float | None = None,
    ) -> dict[str, Any]:
        """Run Heavy-Math Predictive Reversal & Early-Cut Guard on an ACTIVE locked trade (0 extra TD credits).

        - If in profit (>= 25% of TP1) AND Kalman + 60-formula composite / Volume / Live Candle flip against trade
          -> directly exits at live price near peak via REVERSAL_PROFIT_CLOSE (WITHOUT giving back profit!).
        - If in drawdown (-35% to -92% of SL distance) after >= 1 bar AND hard structural reversal hits
          -> sends EARLY_CUT_REVERSAL ("BAHAYA BALIK ARAH — CUT LOSS LEBIH AWAL SEBELUM SL!") and unlocks.
        """
        trade = self._active_trades.get(symbol)
        if trade is None or trade.get("status") != "ACTIVE":
            return {"locked": trade is not None, "event": None}

        now = float(now_ts) if now_ts is not None else time.time()
        filled_at = float(trade.get("filled_at") or trade.get("opened_at") or now)
        age_sec = max(0.0, now - filled_at)
        tf_sec = float(TIMEFRAMES.get(str(trade["timeframe"]), {"seconds": 900})["seconds"])
        trade["last_rev_check_ts"] = now

        is_long = trade["direction"] == "LONG"
        entry = float(trade["entry_price"])
        tp1_dist = max(abs(float(trade["tp1"]) - entry), 1e-9)
        sl_dist = max(abs(entry - float(trade["initial_sl"])), 1e-9)
        cur_pnl = (float(live_px) - entry) if is_long else (entry - float(live_px))

        l_sc = float(quant_rep.get("composite_score") or 0.0)
        hm = quant_rep.get("heavy_math") or {}
        kf = hm.get("kalman_filter") or {}
        vp = hm.get("volume_snr_profile") or {}
        cc = quant_rep.get("candle_confirmation") or {}
        l_kv = float(kf.get("kalman_velocity_atr") or 0.0)
        l_state = str(kf.get("trend_state") or "")
        l_delta = float(vp.get("delta_5bar") or 0.0)
        l_rvol = float(vp.get("rvol_ratio") or 1.0)
        l_body = float(cc.get("last_bar_body_atr") or 0.0)
        l_clv = float(cc.get("last_bar_clv") or 0.0)
        prog_raw = cc.get("forming_bar_progress_pct")
        bar_mature = (prog_raw is None) or (float(prog_raw) >= 35.0)
        vol_opp = (l_delta <= -0.45 and l_rvol >= 1.20) if is_long else (l_delta >= 0.45 and l_rvol >= 1.20)
        bar_opp = (l_body <= -0.50) if is_long else (l_body >= 0.50)
        ds = 1.0 if is_long else -1.0
        is_v7_single = bool(trade.get("single_precision_tp_max"))

        opp_rev = (
            ((l_sc <= -20.0 and l_kv <= -0.04) or (vol_opp and l_kv <= -0.02) or (bar_opp and (l_delta <= -0.20 or l_kv <= 0.0)))
            if is_long
            else ((l_sc >= 20.0 and l_kv >= 0.04) or (vol_opp and l_kv >= 0.02) or (bar_opp and (l_delta >= 0.20 or l_kv >= 0.0)))
        )
        hard_rev = (
            ((l_sc <= -35.0 and l_kv <= -0.07) or (l_sc <= -25.0 and l_kv <= -0.05 and vol_opp))
            if is_long
            else ((l_sc >= 35.0 and l_kv >= 0.07) or (l_sc >= 25.0 and l_kv >= 0.05 and vol_opp))
        )
        # v7.1 Pre-SL Guardian Sentinel: cuts confirmed structural reversals at -0.45R..-0.95R BEFORE full -1.00R SL!
        sentinel_cut = (
            (ds * l_sc <= -15.0 and ds * l_kv <= -0.03)
            or (bar_mature and ds * l_body <= -0.85 and ds * l_clv <= -0.60)
        )

        # Case 1: Predictive Live Reversal Exit in Profit
        # Legacy multi-TP: >=25% TP1; v7.1 single TP MAX: >=60% TP MAX (never chokes winners early!)
        min_rev_profit = (0.60 * tp1_dist) if is_v7_single else (0.25 * tp1_dist)
        if age_sec >= 60.0 and cur_pnl >= min_rev_profit and opp_rev and (not is_v7_single or (ds * l_sc <= -20.0)):
            trade["reversal_reason"] = (
                f"Score {l_sc:+.1f} | Kalman {l_kv:+.3f} ATR ({l_state}) | Bar {l_body:+.2f} ATR | Flow {l_delta:+.2f}"
            )
            if send_alerts:
                msg = _format_trade_event_message("REVERSAL_PROFIT_CLOSE", trade, float(live_px))
                await self._deliver_lifecycle_alert(msg, "REVERSAL_PROFIT_CLOSE")
            closed = self._close_locked_trade(symbol, "REVERSAL_PROFIT_CLOSE", float(live_px))
            self._save_state()
            return {"locked": False, "event": "REVERSAL_PROFIT_CLOSE", "trade": closed}

        # Case 2: Dedicated Pre-SL Guardian Sentinel Early-Cut BEFORE Full SL!
        if is_v7_single:
            can_cut = (
                (not trade.get("tp1_hit"))
                and (not trade.get("shield_active"))
                and age_sec >= 180.0
                and (-0.95 * sl_dist < cur_pnl <= -0.45 * sl_dist)
                and sentinel_cut
            )
        else:
            can_cut = (
                (not trade.get("tp1_hit"))
                and (not trade.get("shield_active"))
                and age_sec >= tf_sec
                and (-0.92 * sl_dist <= cur_pnl <= -0.35 * sl_dist)
                and hard_rev
            )
        if can_cut:
            trade["reversal_reason"] = (
                f"[Pre-SL Sentinel] Score {l_sc:+.1f} | Kalman {l_kv:+.3f} ATR ({l_state}) | Bar {l_body:+.2f} ATR (CLV {l_clv:+.2f})"
            )
            if send_alerts:
                msg = _format_trade_event_message("EARLY_CUT_REVERSAL", trade, float(live_px))
                await self._deliver_lifecycle_alert(msg, "EARLY_CUT_REVERSAL")
            closed = self._close_locked_trade(symbol, "EARLY_CUT_REVERSAL", float(live_px))
            self._save_state()
            return {"locked": False, "event": "EARLY_CUT_REVERSAL", "trade": closed}

        return {"locked": True, "event": None, "trade": dict(trade)}

    async def _check_locked_trade_wicks(self, symbol: str, send_alerts: bool, note: str | None = None, limit: int = 5) -> dict[str, Any] | None:
        """Replay free Binance M1 high/low bars since the lock watermark (catches spikes between 5s ticks)."""
        trade = self._active_trades.get(symbol)
        if trade is None or not hasattr(self._service, "get_recent_m1_wicks"):
            return None
        watermark = int(trade.get("wick_watermark") or (int(float(trade["opened_at"]) // 60) * 60 + 60))
        try:
            bars = await self._service.get_recent_m1_wicks(symbol, since_ts=watermark, limit=limit)
        except Exception:
            return None
        last_res: dict[str, Any] | None = None
        for bar in bars:
            if int(bar["time"]) < watermark:
                continue
            last_res = await self.evaluate_active_trade_tick(
                symbol=symbol,
                live_px=float(bar["close"]),
                send_alerts=send_alerts,
                bar_low=float(bar["low"]),
                bar_high=float(bar["high"]),
                note=note,
            )
            if not last_res.get("locked"):
                return last_res
            trade["wick_watermark"] = int(bar["time"])  # forming bar is re-checked next tick
        return last_res

    async def _backfill_restored_trade(self, symbol: str) -> None:
        """After a restart/redeploy, replay candles since the last check so missed TP/SL are reported."""
        trade = self._active_trades.get(symbol)
        if trade is None:
            return
        note = "⏪ Terdeteksi dari candle saat bot restart/redeploy (hasil tetap dilaporkan)."
        if (SYMBOLS.get(symbol) or {}).get("price_source") == "binance":
            await self._check_locked_trade_wicks(symbol, send_alerts=True, note=note, limit=1000)
            return
        since = int(float(trade.get("last_checked_ts") or trade["opened_at"]))
        try:
            data = await self._service.get_candles(symbol=symbol, timeframe="M5", count=300)
        except Exception:
            return
        start_bar = max(since - since % 300, int(float(trade["opened_at"])) // 300 * 300 + 300)
        for bar in data.get("candles") or []:
            if int(bar["time"]) < start_bar:
                continue
            res = await self.evaluate_active_trade_tick(
                symbol=symbol,
                live_px=float(bar["close"]),
                send_alerts=True,
                bar_low=float(bar["low"]),
                bar_high=float(bar["high"]),
                note=note,
            )
            if not res.get("locked"):
                return

    async def cancel_active_trade(
        self, symbol: str, notify_telegram: bool = True
    ) -> dict[str, Any]:
        """Manually cancel and unlock an active/pending signal lock for `symbol`."""
        norm_sym = normalize_symbol(symbol)
        trade = self._active_trades.get(norm_sym)
        if trade is None:
            return {"cancelled": False, "symbol": norm_sym, "reason": "No active locked signal."}
        px = float(trade.get("last_price") or trade["entry_price"])
        if notify_telegram:
            msg = _format_trade_event_message("CANCEL_MANUAL", trade, px)
            await self.send_telegram_message(msg)
        closed = self._close_locked_trade(norm_sym, "CANCEL_MANUAL", px)
        self._save_state()
        return {"cancelled": True, "symbol": norm_sym, "trade": closed}

    def get_active_trades_summary(self) -> dict[str, Any]:
        """Return currently locked active/pending signals and recent closed outcomes."""
        return {
            "active_count": len(self._active_trades),
            "active_trades": {k: dict(v) for k, v in self._active_trades.items()},
            "recent_history": list(self._trade_history[:30]),
        }

    async def _scan_single_symbol(
        self,
        symbol: str,
        timeframe: str,
        send_alerts: bool,
        account_balance: float,
        risk_pct: float,
        realtime_tick: bool = False,
    ) -> dict[str, Any]:
        """Evaluate 1 symbol: monitor active locked trade first (0 TD credits), else run two-stage Heavy-Math scan."""
        now_ts = int(time.time())
        if symbol != "BTCUSD":
            closed, reason = _is_fx_market_closed(symbol, now_ts, "LIVE")
            if closed:
                return {
                    "symbol": symbol,
                    "timeframe": timeframe,
                    "status": "MARKET_CLOSED_SKIPPED",
                    "binary_decision": "HARD_NO_TRADE",
                    "allow_trade": False,
                    "reason": reason or "Market closed",
                    "twelvedata_credit_used": False,
                    "alert_sent": False,
                }

        # 0. Active Signal Lock Guard: monitor SL/BE+/TP1/TP2/TP Max on live tick & skip new entry scan while locked!
        locked_trade = self._active_trades.get(symbol)
        if locked_trade is not None:
            live_px: float | None = None
            q_bid: float | None = None
            q_ask: float | None = None
            if hasattr(self._service, "get_live_price"):
                try:
                    q = await self._service.get_live_price(symbol)
                    if not q.get("market_closed") and q.get("mid") is not None:
                        live_px = float(q["mid"])
                        q_bid = float(q["bid"]) if q.get("bid") is not None else None
                        q_ask = float(q["ask"]) if q.get("ask") is not None else None
                except Exception:
                    live_px = None

            # Free Binance M1 wick replay (BTC) so an SL/TP spike between 5s ticks is never missed
            wick_res = await self._check_locked_trade_wicks(symbol, send_alerts=send_alerts)
            if wick_res is not None and not wick_res.get("locked"):
                return {
                    "symbol": symbol,
                    "timeframe": timeframe,
                    "status": f"CLOSED_{wick_res.get('event')}",
                    "binary_decision": "HARD_NO_TRADE",
                    "allow_trade": False,
                    "live_price": live_px,
                    "lifecycle_event": wick_res.get("event"),
                    "twelvedata_credit_used": False,
                    "alert_sent": False,
                }

            if live_px is None:
                tr = dict(locked_trade)
                return {
                    "symbol": symbol,
                    "timeframe": str(tr["timeframe"]),
                    "status": f"LOCKED_{tr['status']}",
                    "binary_decision": tr["decision"],
                    "allow_trade": False,
                    "entry_price_active": tr["entry_price"],
                    "live_price": tr["last_price"],
                    "structural_stop_loss": tr["current_sl"],
                    "tp1_math": tr["tp1"],
                    "tp2_math": tr["tp2"],
                    "tp_max_math": tr["tp_max"],
                    "locked_trade": tr,
                    "lifecycle_event": None,
                    "twelvedata_credit_used": False,
                    "alert_sent": False,
                }

            ev_res = await self.evaluate_active_trade_tick(
                symbol=symbol, live_px=live_px, send_alerts=send_alerts, bid=q_bid, ask=q_ask
            )
            if ev_res.get("locked"):
                tr = ev_res["trade"]
                # Every 15s on an ACTIVE trade, run Dedicated Pre-SL Guardian Sentinel & Reversal Exit (0 extra TD credits)
                now_f = time.time()
                if (
                    tr.get("status") == "ACTIVE"
                    and hasattr(self._service, "get_realtime_quant_snapshot")
                    and (now_f - float(tr.get("last_rev_check_ts") or 0.0)) >= 15.0
                ):
                    try:
                        live_qrep = await self._service.get_realtime_quant_snapshot(
                            symbol=symbol,
                            timeframe=str(tr["timeframe"]),
                            count=500,
                            include_live_bar=True,
                        )
                        rev_res = await self.evaluate_active_trade_reversal(
                            symbol=symbol,
                            quant_rep=live_qrep,
                            live_px=live_px,
                            send_alerts=send_alerts,
                            now_ts=now_f,
                        )
                        if not rev_res.get("locked"):
                            return {
                                "symbol": symbol,
                                "timeframe": timeframe,
                                "status": f"CLOSED_{rev_res.get('event')}",
                                "binary_decision": "HARD_NO_TRADE",
                                "allow_trade": False,
                                "live_price": live_px,
                                "lifecycle_event": rev_res.get("event"),
                                "twelvedata_credit_used": False,
                                "alert_sent": False,
                            }
                        tr = rev_res.get("trade") or tr
                    except Exception:
                        pass

                return {
                    "symbol": symbol,
                    "timeframe": str(tr["timeframe"]),
                    "status": f"LOCKED_{tr['status']}",
                    "binary_decision": tr["decision"],
                    "allow_trade": False,
                    "entry_price_active": tr["entry_price"],
                    "live_price": live_px,
                    "structural_stop_loss": tr["current_sl"],
                    "tp1_math": tr["tp1"],
                    "tp2_math": tr["tp2"],
                    "tp_max_math": tr["tp_max"],
                    "locked_trade": tr,
                    "lifecycle_event": ev_res.get("event"),
                    "twelvedata_credit_used": False,
                    "alert_sent": False,
                }
            # If the trade just closed (TP Max / Profit Lock / Reversal / SL / BE+ / Batal), allow fresh scan next tick!
            return {
                "symbol": symbol,
                "timeframe": timeframe,
                "status": f"CLOSED_{ev_res.get('event')}",
                "binary_decision": "HARD_NO_TRADE",
                "allow_trade": False,
                "live_price": live_px,
                "lifecycle_event": ev_res.get("event"),
                "twelvedata_credit_used": False,
                "alert_sent": False,
            }

        use_rt = realtime_tick and hasattr(self._service, "get_realtime_quant_snapshot")
        if use_rt:
            # v7.1 True 3s Real-Time Live Radar on 500 bars (full EMA200 warmup + richer GARCH(1,1); still 1 TD credit!)
            trig_rep = await self._service.get_realtime_quant_snapshot(
                symbol=symbol, timeframe=timeframe, count=500, include_live_bar=True
            )
        else:
            trig_rep = await self._service.get_quant_analysis(
                symbol=symbol, timeframe=timeframe, count=500
            )
        td_credit_used = bool(trig_rep.get("twelvedata_credit_used", not use_rt))

        trig_bin = trig_rep.get("binary_decision") or {}
        trig_allow = bool(trig_bin.get("allow_trade", False))
        decision = str(trig_bin.get("decision") or "HARD_NO_TRADE")
        closed_bar_time = int((trig_rep.get("candle_confirmation") or {}).get("closed_bar_time") or 0)
        mc = (trig_rep.get("heavy_math") or {}).get("monte_carlo_first_passage") or {}
        kalman = (trig_rep.get("heavy_math") or {}).get("kalman_filter") or {}
        sniper = trig_rep.get("sniper_execution_plan") or {}

        final_allow = False
        final_decision = "HARD_NO_TRADE"
        htf_status = f"SKIPPED_{timeframe}_BLOCKED"
        htf_summary: dict[str, Any] = {}
        blockers = list(trig_bin.get("blockers") or [])
        alert_sent = False

        # v6.8 Pure Single-Timeframe Mode: honor the user's chosen timeframe (M15 / H1 / H4) directly!
        # Zero hidden H1/H4/D1 counter-trend veto (eliminates 6-12h reversal lockouts & saves 66% TD credits).
        if trig_allow:
            direction = "LONG" if "LONG" in decision else "SHORT"
            cd_entry = self._same_dir_cooldown.get(symbol)
            now_cd = time.time()
            if cd_entry is not None and cd_entry[0] == direction and now_cd < cd_entry[1]:
                rem_min = max(1, int(math.ceil((cd_entry[1] - now_cd) / 60.0)))
                htf_status = "COOLDOWN_SAME_DIRECTION"
                blockers.append(
                    f"Anti-Revenge Cooldown: tunggu {rem_min}m sebelum re-entry {direction} lagi (arah berlawanan tetap boleh masuk)."
                )
            else:
                if cd_entry is not None and now_cd >= cd_entry[1]:
                    self._same_dir_cooldown.pop(symbol, None)
                dedup_key = (symbol, timeframe)
                prev_p = self._pending_confirm.get(dedup_key)
                first_tick_px = (
                    prev_p[3]
                    if (prev_p is not None and len(prev_p) >= 4 and prev_p[0] == closed_bar_time and prev_p[1] == direction)
                    else None
                )
                safe_ok, veto_code, veto_reason = verify_signal_safety(
                    decision=decision,
                    trig_rep=trig_rep,
                    first_tick_px=first_tick_px,
                )
                if not safe_ok:
                    htf_status = str(veto_code or "VETO_SAFETY_VERIFIER")
                    if veto_reason:
                        blockers.append(veto_reason)
                    self._pending_confirm.pop(dedup_key, None)
                else:
                    optimize_fair_sl_for_signal(symbol, decision, trig_rep)
                    htf_status = f"PURE_{timeframe}_WALL_TO_WALL_READY"
                    final_allow = True
                    final_decision = decision

                    if send_alerts:
                        should_fire = True
                        if realtime_tick:
                            # 2-tick (6s) anti-flash-wick stability & live-tick reversal confirmation in LIVE mode
                            live_tick_px = trig_rep.get("live_price")
                            if prev_p is not None and prev_p[0] == closed_bar_time and prev_p[1] == direction:
                                new_cnt = prev_p[2] + 1
                                saved_first_px = first_tick_px if first_tick_px is not None else live_tick_px
                            else:
                                new_cnt = 1
                                saved_first_px = live_tick_px
                            self._pending_confirm[dedup_key] = (closed_bar_time, direction, new_cnt, saved_first_px)
                            should_fire = new_cnt >= 2

                        prev_alert = self._last_alerted.get(dedup_key)
                        if should_fire and prev_alert != (closed_bar_time, direction):
                            msg = format_telegram_signal_message(
                                symbol=symbol,
                                timeframe=timeframe,
                                decision=final_decision,
                                quant_h1=trig_rep,
                                sizing=None,
                                htf_summary=htf_summary,
                            )
                            tg_res = await self.send_telegram_message(msg)
                            if tg_res.get("sent"):
                                self._last_alerted[dedup_key] = (closed_bar_time, direction)
                                self._lock_trade_from_signal(
                                    symbol=symbol,
                                    timeframe=timeframe,
                                    decision=final_decision,
                                    quant_rep=trig_rep,
                                )
                                self._alerts_sent += 1
                                alert_sent = True
        elif realtime_tick:
            # Reset pending confirmation if live signal vanished on this tick
            self._pending_confirm.pop((symbol, timeframe), None)

        return {
            "symbol": symbol,
            "timeframe": timeframe,
            "status": htf_status if trig_allow else str((trig_rep.get("trade_gate") or {}).get("status", "BLOCKED")),
            "binary_decision": final_decision,
            "allow_trade": final_allow,
            "entry_mode": sniper.get("recommended_entry_mode") if final_allow else "NO_ORDER",
            "entry_price_active": sniper.get("entry_price_active") if final_allow else None,
            "closed_bar_time": closed_bar_time,
            "closed_bar_close": trig_rep.get("closed_bar_close"),
            "live_price": trig_rep.get("live_price", trig_rep.get("closed_bar_close")),
            "composite_score": trig_rep.get("composite_score"),
            "confidence_pct": trig_rep.get("confidence_pct"),
            "kalman_state": kalman.get("trend_state"),
            "prob_hit_tp1_pct": mc.get("prob_hit_tp1_pct"),
            "prob_hit_tp2_pct": mc.get("prob_hit_tp2_pct"),
            "prob_hit_tp_max_pct": mc.get("prob_hit_tp_max_pct"),
            "prob_full_sl_pct": mc.get("prob_full_sl_pct"),
            "expected_value_r": mc.get("expected_value_r"),
            "sniper_entry_zone": (
                f"{sniper.get('entry_zone_low')} - {sniper.get('entry_zone_high')}"
                if final_allow
                else None
            ),
            "structural_stop_loss": sniper.get("structural_stop_loss") if final_allow else None,
            "tp1_safe_1_1r": sniper.get("tp1_math", sniper.get("tp1_safe_1_1r")) if final_allow else None,
            "tp1_math": sniper.get("tp1_math") if final_allow else None,
            "tp2_runner_2_0r": sniper.get("tp2_math", sniper.get("take_profit_2r")) if final_allow else None,
            "tp2_math": sniper.get("tp2_math") if final_allow else None,
            "tp_max_math": sniper.get("tp_max_math") if final_allow else None,
            "twelvedata_credit_used": td_credit_used,
            "blockers": blockers,
            "alert_sent": alert_sent,
        }

    async def scan_once(
        self,
        timeframe: str | None = None,
        send_alerts: bool = False,
        symbols: list[str] | None = None,
        realtime_tick: bool = False,
    ) -> dict[str, Any]:
        """Run one paced, timeout-protected scan across active (or requested) pairs."""
        norm_tf = normalize_timeframe(timeframe or self._timeframe)
        target_symbols = list(symbols) if symbols else list(self._active_symbols)
        bal, risk = self._account_balance, self._risk_pct

        async with self._scan_lock:
            results: dict[str, dict[str, Any]] = {}
            for idx, sym in enumerate(target_symbols):
                try:
                    item = await asyncio.wait_for(
                        self._scan_single_symbol(
                            symbol=sym,
                            timeframe=norm_tf,
                            send_alerts=send_alerts,
                            account_balance=bal,
                            risk_pct=risk,
                            realtime_tick=realtime_tick,
                        ),
                        timeout=self._per_symbol_timeout_sec,
                    )
                except asyncio.TimeoutError:
                    item = {
                        "symbol": sym,
                        "timeframe": norm_tf,
                        "status": "TIMEOUT_FAIL_CLOSED",
                        "binary_decision": "HARD_NO_TRADE",
                        "allow_trade": False,
                        "twelvedata_credit_used": False,
                        "blockers": [f"Scan timed out after {self._per_symbol_timeout_sec:.0f}s."],
                        "alert_sent": False,
                    }
                except (MarketDataError, ValueError) as exc:
                    detail = getattr(exc, "detail", str(exc))
                    item = {
                        "symbol": sym,
                        "timeframe": norm_tf,
                        "status": "DATA_ERROR_FAIL_CLOSED",
                        "binary_decision": "HARD_NO_TRADE",
                        "allow_trade": False,
                        "twelvedata_credit_used": False,
                        "blockers": [detail],
                        "alert_sent": False,
                    }
                except Exception as exc:
                    item = {
                        "symbol": sym,
                        "timeframe": norm_tf,
                        "status": "ERROR_FAIL_CLOSED",
                        "binary_decision": "HARD_NO_TRADE",
                        "allow_trade": False,
                        "twelvedata_credit_used": False,
                        "blockers": [f"{exc.__class__.__name__}: {exc}"],
                        "alert_sent": False,
                    }

                results[sym] = item
                # Pace ONLY when a real Twelve Data credit was actually spent (0 delay on RAM-cached 5s ticks!)
                if (
                    idx < len(target_symbols) - 1
                    and sym != "BTCUSD"
                    and item.get("status") != "MARKET_CLOSED_SKIPPED"
                    and item.get("twelvedata_credit_used", False)
                    and self._inter_symbol_delay_sec > 0
                ):
                    await asyncio.sleep(self._inter_symbol_delay_sec)

            self._latest_results = results
            self._last_scan_ts = time.time()
            self._total_scans += 1
            if realtime_tick:
                self._live_ticks += 1
            self._last_error = None
            return self.get_status()

    def get_status(self) -> dict[str, Any]:
        """Return compact scanner health, schedule, active locked trades, and latest scan results."""
        token, chat_id = get_telegram_config()
        active_signals = [
            item
            for item in self._latest_results.values()
            if item.get("allow_trade") is True
        ]
        if self._scan_mode == "LIVE_5S":
            sched_desc = (
                f"Real-time 3s pure {self._timeframe} radar from shared chart RAM cache + "
                f"free Swissquote/Binance ticks (0 extra Twelve Data credits, zero hidden HTF veto)"
            )
        elif self._timeframe == "M15":
            sched_desc = "Every 15m at :00/:15/:30/:45 +35s UTC (pure M15 bar; FX/Gold auto-skipped when closed; BTCUSD 24/7)"
        elif self._timeframe == "H4":
            sched_desc = "Every 4h at 00/04/08/12/16/20:01:05 UTC (pure H4 bar; FX/Gold auto-skipped when closed; BTCUSD 24/7)"
        else:
            sched_desc = "Hourly at HH:01:05 UTC (pure H1 bar; FX/Gold auto-skipped when closed; BTCUSD 24/7)"
        return {
            "engine_version": "quant_bot_v4_numpy_minim_sl",
            "scanner_enabled": self._enabled,
            "scanner_running": bool(self._running and self._task is not None and not self._task.done()),
            "scan_mode": self._scan_mode,
            "poll_seconds": self._poll_seconds,
            "scan_timeframe": self._timeframe,
            "active_symbols": list(self._active_symbols),
            "account_balance_usd": self._account_balance,
            "risk_pct": self._risk_pct,
            "telegram_configured": bool(token and chat_id),
            "schedule": sched_desc,
            "total_scans": self._total_scans,
            "live_ticks": self._live_ticks,
            "alerts_sent": self._alerts_sent,
            "last_scan_iso": _iso_utc(self._last_scan_ts),
            "next_scan_iso": _iso_utc(self._next_scan_ts),
            "last_error": self._last_error,
            "active_signals_count": len(active_signals),
            "active_signals": active_signals,
            "locked_trades_count": len(self._active_trades),
            "locked_trades": {k: dict(v) for k, v in self._active_trades.items()},
            "trade_history": list(self._trade_history[:10]),
            "latest_results": self._latest_results,
        }


auto_scanner = AutoScannerService(service=market_service, persist_state=True)
