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
import os
import time
from typing import Any

import httpx

from config import SYMBOLS, TIMEFRAMES, normalize_symbol, normalize_timeframe
from market_data import MarketDataError, MarketDataService, _is_fx_market_closed, market_service

ALLOWED_SCAN_TIMEFRAMES = ("M15", "H1")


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
        val = float(os.getenv("SCANNER_POLL_SECONDS", "5").strip())
    except ValueError:
        val = 5.0
    return max(3.0, min(60.0, val))


def get_default_scanner_symbols() -> list[str]:
    raw = os.getenv("SCANNER_PAIRS", "").strip()
    if not raw:
        return list(SYMBOLS.keys())
    parsed: list[str] = []
    for part in raw.split(","):
        tok = part.strip().upper()
        if tok in SYMBOLS and tok not in parsed:
            parsed.append(tok)
    return parsed or list(SYMBOLS.keys())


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
    """Compute seconds until the next closed-bar scan (`M15` at :00/:15/:30/:45 + 35s, `H1` at :01:05)."""
    now = float(now_ts) if now_ts is not None else time.time()
    tf = timeframe.upper()
    if tf == "M15":
        period = 900
        offset = 35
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

    entry_active = sniper.get("entry_price_active", sniper.get("preferred_limit_entry"))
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

    if is_now:
        lines.append(
            f"• Entry Sekarang: <code>{entry_active}</code> (Pas di Fair Value · {sniper.get('anchor_source')})"
        )
        lines.append(
            f"• Zona Pullback Cadangan: <code>{sniper.get('entry_zone_low')} – {sniper.get('entry_zone_high')}</code>"
        )
    else:
        lines.append(
            f"• Zona Limit: <code>{sniper.get('entry_zone_low')} – {sniper.get('entry_zone_high')}</code> ({sniper.get('anchor_source')})"
        )
        lines.append(f"• Titik Ideal Limit: <code>{sniper.get('preferred_limit_entry')}</code>")

    lines.extend(
        [
            f"• Area SL Anti-Sweep: <code>{sl_val}</code> (Jarak {sl_pts} · {sniper.get('structural_sl_atr_mult')}× ATR)",
            "",
            "<b>🚀 Target TP Murni Matematika Berat (Non-RR)</b>",
            f"• <b>TP1 Safe</b>: <code>{tp1_val}</code> (+{tp1_pts} · Peluang <b>{p_tp1}%</b> · {tp1_src})",
            f"• Geser SL ke BE+ pasca TP1: <code>{sniper.get('break_even_stop_after_tp1')}</code>",
            f"• <b>TP2 Core</b>: <code>{tp2_val}</code> (+{tp2_pts} · Peluang <b>{p_tp2}%</b> · {tp2_src})",
            f"• <b>TP Max</b> (Batas Statistik): <code>{tpmax_val}</code> (+{tpmax_pts} · Peluang <b>{p_tpmax}%</b> · {tpmax_src})",
        ]
    )

    htf_parts: list[str] = []
    for key, label in (("h1", "H1"), ("h4", "H4"), ("d1", "D1")):
        sc = htf_summary.get(f"{key}_score")
        cf = htf_summary.get(f"{key}_conf")
        if sc is not None:
            htf_parts.append(f"{label} <code>{sc:+.1f}</code> ({cf}%)")
    htf_line = " | ".join(htf_parts) if htf_parts else "Terverifikasi"

    drivers = quant_h1.get("top_bullish_drivers" if is_long else "top_bearish_drivers") or []
    driver_names = ", ".join(str(d.get("name", "")) for d in drivers[:4] if isinstance(d, dict))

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
    if driver_names:
        lines.append(f"• Top Drivers: <code>{driver_names}</code>")

    lines.extend(
        [
            "",
            "🔒 <i>Sinyal ini otomatis DIKUNCI (anti-spam) sampai menyentuh TP Max / BE+ / SL / Dibatalkan.</i>",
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
    """Format instant Telegram lifecycle alerts for LIMIT FILL, TP1, TP2, TP MAX, BE+, SL, or CANCEL."""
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

    if event_type == "LIMIT_FILLED":
        return (
            f"⚡ <b>LIMIT TERJEMPUT (POSISI AKTIF) — {sym} ({tf})</b>\n"
            f"Arah: <b>{dir_txt}</b> | Harga Jemput: <code>{px:.{dec}f}</code>\n"
            f"• SL Anti-Sweep : <code>{trade['current_sl']:.{dec}f}</code>\n"
            f"• TP1 Safe      : <code>{trade['tp1']:.{dec}f}</code> (geser SL ke BE+ <code>{trade['be_stop']:.{dec}f}</code>)\n"
            f"• TP2 Core      : <code>{trade['tp2']:.{dec}f}</code>\n"
            f"• TP Max        : <code>{trade['tp_max']:.{dec}f}</code>\n"
            f"Waktu: <code>{now_wib}</code>"
        )

    if event_type == "TP1_HIT":
        return (
            f"✅ <b>TP1 SAFE KENA! — {sym} ({tf})</b>\n"
            f"Arah: <b>{dir_txt}</b> | Entry: <code>{entry:.{dec}f}</code> → Hit: <code>{px:.{dec}f}</code> (<b>{sign_pts}</b>)\n"
            f"🔒 <b>SL otomatis digeser ke Break-Even+:</b> <code>{trade['be_stop']:.{dec}f}</code> (0% risiko rugi!)\n"
            f"• Lanjut menuju TP2: <code>{trade['tp2']:.{dec}f}</code> | TP Max: <code>{trade['tp_max']:.{dec}f}</code>\n"
            f"Durasi: <code>{dur}</code> · <code>{now_wib}</code>"
        )

    if event_type == "TP2_HIT":
        return (
            f"🎯 <b>TP2 CORE KENA! — {sym} ({tf})</b>\n"
            f"Arah: <b>{dir_txt}</b> | Entry: <code>{entry:.{dec}f}</code> → Hit: <code>{px:.{dec}f}</code> (<b>{sign_pts}</b>)\n"
            f"• SL Aman di BE+: <code>{trade['be_stop']:.{dec}f}</code>\n"
            f"• Target Akhir TP Max: <code>{trade['tp_max']:.{dec}f}</code>\n"
            f"Durasi: <code>{dur}</code> · <code>{now_wib}</code>"
        )

    if event_type == "TP_MAX_HIT":
        return (
            f"🏆 <b>TP MAX KENA (TEMBOK AKHIR)! — {sym} ({tf})</b>\n"
            f"Arah: <b>{dir_txt}</b> | Entry: <code>{entry:.{dec}f}</code> → Target: <code>{px:.{dec}f}</code> (<b>{sign_pts}</b>)\n"
            f"Durasi: <code>{dur}</code> · <code>{now_wib}</code>\n"
            "🔓 <i>Posisi selesai &amp; kunci dibuka — radar kembali aktif memindai sinyal baru.</i>"
        )

    if event_type == "BE_HIT":
        return (
            f"🔒 <b>BREAK-EVEN+ EXIT (AMAN — TP1 SUDAH KENA) — {sym} ({tf})</b>\n"
            f"Arah: <b>{dir_txt}</b> | Entry: <code>{entry:.{dec}f}</code> → Exit BE+: <code>{px:.{dec}f}</code> (<b>{sign_pts}</b>)\n"
            f"Durasi: <code>{dur}</code> · <code>{now_wib}</code>\n"
            "🔓 <i>Sisa posisi ditutup aman tanpa rugi &amp; kunci dibuka — radar kembali aktif.</i>"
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
    ) -> None:
        self._service = service or market_service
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
        self._running = True
        self._schedule_changed.clear()
        self._task = asyncio.create_task(self._run_loop(), name="quant_v4_auto_scanner")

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
                htf_txt = "H1 + H4" if self._timeframe == "M15" else "H4 + D1"
                mode_txt = (
                    f"⚡ LIVE {int(self._poll_seconds)} DETIK (RAM Chart + Live Tick · 0 Kredit Extra)"
                    if self._scan_mode == "LIVE_5S"
                    else f"🕐 CLOSED BAR ({self._timeframe})"
                )
                await self.send_telegram_message(
                    "🟢 <b>AUTO-SCANNER QUANT BOT v4 — AKTIF</b>\n"
                    f"• Radar Mode: <b>{mode_txt}</b>\n"
                    f"• Timeframe: <b>{self._timeframe}</b> (Filter HTF {htf_txt})\n"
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
        """Switch runtime scan timeframe between M15 and H1."""
        tf = normalize_timeframe(timeframe)
        if tf not in ALLOWED_SCAN_TIMEFRAMES:
            raise ValueError(f"Scanner timeframe must be one of {ALLOWED_SCAN_TIMEFRAMES}, got '{timeframe}'.")
        self._timeframe = tf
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
        htf_txt = "H1 + H4" if self._timeframe == "M15" else "H4 + D1"
        mode_txt = (
            f"⚡ LIVE {int(self._poll_seconds)} DETIK (MT5 Style · 0 Kredit Extra)"
            if self._scan_mode == "LIVE_5S"
            else f"🕐 CLOSED BAR ({self._timeframe})"
        )
        msg = (
            "✅ <b>Quant Bot v4 Auto-Scanner &amp; Remote Control Aktif!</b>\n"
            f"Waktu tes: <code>{now_wib}</code>\n"
            f"• Radar Mode: <b>{mode_txt}</b>\n"
            f"• Timeframe: <b>{self._timeframe}</b> (Filter HTF {htf_txt})\n"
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

        entry_px = float(
            (quant_rep.get("live_price") if is_now else None)
            or sniper.get("entry_price_active")
            or sniper.get("preferred_limit_entry")
            or quant_rep.get("closed_bar_close")
            or 0.0
        )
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
            "tp1": tp1,
            "tp2": tp2,
            "tp_max": tp_max,
            "tp1_hit": False,
            "tp2_hit": False,
            "last_price": float(quant_rep.get("live_price") or quant_rep.get("closed_bar_close") or entry_px),
            "opened_at": now_ts,
            "filled_at": now_ts if is_now else None,
            "closed_bar_time": closed_bar_time,
        }
        self._active_trades[symbol] = trade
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
        record = {
            **trade,
            "status": "CLOSED",
            "outcome": outcome,
            "exit_price": round(float(exit_price), dec),
            "points_result": round(diff, dec),
            "closed_at": time.time(),
        }
        self._trade_history.insert(0, record)
        if len(self._trade_history) > 20:
            self._trade_history = self._trade_history[:20]
        self._pending_confirm.pop((symbol, str(trade["timeframe"])), None)
        return record

    async def evaluate_active_trade_tick(
        self,
        symbol: str,
        live_px: float,
        send_alerts: bool = True,
        now_ts: float | None = None,
    ) -> dict[str, Any]:
        """Evaluate 1 locked trade against a live price tick for Limit Fill / TP1 / TP2 / TP Max / BE+ / SL / Cancel."""
        trade = self._active_trades.get(symbol)
        if trade is None:
            return {"locked": False, "event": None}

        now = float(now_ts) if now_ts is not None else time.time()
        px = float(live_px)
        trade["last_price"] = px
        is_long = trade["direction"] == "LONG"
        events: list[str] = []

        async def _emit(ev_type: str) -> None:
            events.append(ev_type)
            if send_alerts:
                msg = _format_trade_event_message(ev_type, trade, px)
                await self.send_telegram_message(msg)

        if trade["status"] == "PENDING_LIMIT":
            # 1. Check invalidation before fill (hit SL or ran straight to TP1 or expired)
            hit_sl_before = (px <= trade["initial_sl"]) if is_long else (px >= trade["initial_sl"])
            hit_tp1_missed = (px >= trade["tp1"]) if is_long else (px <= trade["tp1"])
            tf_sec = TIMEFRAMES.get(str(trade["timeframe"]), {"seconds": 900})["seconds"]
            expired = (now - float(trade["opened_at"])) >= (16 * float(tf_sec))

            if hit_sl_before:
                await _emit("CANCEL_SL_BEFORE_FILL")
                closed = self._close_locked_trade(symbol, "CANCEL_SL_BEFORE_FILL", px)
                return {"locked": False, "event": "CANCEL_SL_BEFORE_FILL", "trade": closed}
            if hit_tp1_missed:
                await _emit("CANCEL_TP1_MISSED")
                closed = self._close_locked_trade(symbol, "CANCEL_TP1_MISSED", px)
                return {"locked": False, "event": "CANCEL_TP1_MISSED", "trade": closed}
            if expired:
                await _emit("CANCEL_EXPIRED")
                closed = self._close_locked_trade(symbol, "CANCEL_EXPIRED", px)
                return {"locked": False, "event": "CANCEL_EXPIRED", "trade": closed}

            # 2. Check limit fill: require genuine pullback to preferred_limit_entry on the SnR wall
            filled = (px <= trade["entry_price"]) if is_long else (px >= trade["entry_price"])
            if filled:
                trade["status"] = "ACTIVE"
                trade["entry_price"] = px
                trade["filled_at"] = now
                await _emit("LIMIT_FILLED")
            return {"locked": True, "event": events[-1] if events else None, "trade": dict(trade)}

        # status == "ACTIVE": monitor SL / BE+ / TP1 / TP2 / TP Max
        if not trade["tp1_hit"]:
            hit_sl = (px <= trade["initial_sl"]) if is_long else (px >= trade["initial_sl"])
            if hit_sl:
                await _emit("SL_HIT")
                closed = self._close_locked_trade(symbol, "SL_HIT", px)
                return {"locked": False, "event": "SL_HIT", "trade": closed}
        else:
            hit_be = (px <= trade["be_stop"]) if is_long else (px >= trade["be_stop"])
            if hit_be:
                await _emit("BE_HIT")
                closed = self._close_locked_trade(symbol, "BE_HIT", px)
                return {"locked": False, "event": "BE_HIT", "trade": closed}

        hit_tp_max = (px >= trade["tp_max"]) if is_long else (px <= trade["tp_max"])
        if hit_tp_max:
            trade["tp1_hit"] = True
            trade["tp2_hit"] = True
            await _emit("TP_MAX_HIT")
            closed = self._close_locked_trade(symbol, "TP_MAX_HIT", px)
            return {"locked": False, "event": "TP_MAX_HIT", "trade": closed}

        hit_tp2 = (not trade["tp2_hit"]) and (
            (px >= trade["tp2"]) if is_long else (px <= trade["tp2"])
        )
        if hit_tp2:
            if not trade["tp1_hit"]:
                trade["tp1_hit"] = True
                trade["current_sl"] = trade["be_stop"]
            trade["tp2_hit"] = True
            await _emit("TP2_HIT")
            return {"locked": True, "event": "TP2_HIT", "trade": dict(trade)}

        hit_tp1 = (not trade["tp1_hit"]) and (
            (px >= trade["tp1"]) if is_long else (px <= trade["tp1"])
        )
        if hit_tp1:
            trade["tp1_hit"] = True
            trade["current_sl"] = trade["be_stop"]
            await _emit("TP1_HIT")
            return {"locked": True, "event": "TP1_HIT", "trade": dict(trade)}

        return {"locked": True, "event": None, "trade": dict(trade)}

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
        return {"cancelled": True, "symbol": norm_sym, "trade": closed}

    def get_active_trades_summary(self) -> dict[str, Any]:
        """Return currently locked active/pending signals and recent closed outcomes."""
        return {
            "active_count": len(self._active_trades),
            "active_trades": {k: dict(v) for k, v in self._active_trades.items()},
            "recent_history": list(self._trade_history[:10]),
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
            if hasattr(self._service, "get_live_price"):
                try:
                    q = await self._service.get_live_price(symbol)
                    if not q.get("market_closed") and q.get("mid") is not None:
                        live_px = float(q["mid"])
                except Exception:
                    live_px = None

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
                symbol=symbol, live_px=live_px, send_alerts=send_alerts
            )
            if ev_res.get("locked"):
                tr = ev_res["trade"]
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
            # If the trade just closed (TP Max / SL / BE+ / Batal), return cleanly and allow fresh scan next tick!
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
            trig_rep = await self._service.get_realtime_quant_snapshot(
                symbol=symbol, timeframe=timeframe, count=250, include_live_bar=True
            )
        else:
            trig_rep = await self._service.get_quant_analysis(
                symbol=symbol, timeframe=timeframe, count=300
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

        # Stage 2: ONLY fetch HTF confirmation when trigger TF already passed NumPy Heavy-Math gate!
        if trig_allow:
            htf_pair = ("H1", "H4") if timeframe == "M15" else ("H4", "D1")
            htf1_tf, htf2_tf = htf_pair
            if use_rt:
                htf1_rep = await self._service.get_realtime_quant_snapshot(
                    symbol=symbol, timeframe=htf1_tf, count=250, include_live_bar=False
                )
                if htf1_rep.get("twelvedata_credit_used") and symbol != "BTCUSD" and self._inter_symbol_delay_sec > 0:
                    await asyncio.sleep(min(self._inter_symbol_delay_sec, 1.0))
                htf2_rep = await self._service.get_realtime_quant_snapshot(
                    symbol=symbol, timeframe=htf2_tf, count=250, include_live_bar=False
                )
                td_credit_used = td_credit_used or bool(htf1_rep.get("twelvedata_credit_used")) or bool(htf2_rep.get("twelvedata_credit_used"))
            else:
                htf1_rep = await self._service.get_quant_analysis(symbol=symbol, timeframe=htf1_tf, count=250)
                if symbol != "BTCUSD" and self._inter_symbol_delay_sec > 0:
                    await asyncio.sleep(min(self._inter_symbol_delay_sec, 1.0))
                htf2_rep = await self._service.get_quant_analysis(symbol=symbol, timeframe=htf2_tf, count=250)

            trig_score = float(trig_rep.get("composite_score") or 0.0)
            htf1_score = float(htf1_rep.get("composite_score") or 0.0)
            htf2_score = float(htf2_rep.get("composite_score") or 0.0)
            htf1_conf = float(htf1_rep.get("confidence_pct") or 0.0)
            htf2_conf = float(htf2_rep.get("confidence_pct") or 0.0)
            htf1_gate = (htf1_rep.get("trade_gate") or {}).get("status", "CLEAR")
            htf2_gate = (htf2_rep.get("trade_gate") or {}).get("status", "CLEAR")
            htf_summary = {
                f"{htf1_tf.lower()}_score": htf1_score,
                f"{htf1_tf.lower()}_conf": htf1_conf,
                f"{htf2_tf.lower()}_score": htf2_score,
                f"{htf2_tf.lower()}_conf": htf2_conf,
            }

            if "NO_TRADE_VOLATILITY_SHOCK" in (htf1_gate, htf2_gate):
                htf_status = "NO_TRADE_HTF_VOLATILITY_SHOCK"
                blockers.append(f"{htf1_tf}/{htf2_tf} volatility shock active.")
            elif abs(htf1_score) >= 22.0 and abs(trig_score) >= 15.0 and (trig_score * htf1_score) < 0:
                htf_status = f"WAIT_COUNTER_TREND_TO_{htf1_tf}"
                blockers.append(f"{timeframe} ({trig_score:+.1f}) opposes strong {htf1_tf} ({htf1_score:+.1f}).")
            elif abs(htf2_score) >= 25.0 and abs(trig_score) >= 15.0 and (trig_score * htf2_score) < 0:
                htf_status = f"WAIT_COUNTER_TREND_TO_{htf2_tf}"
                blockers.append(f"{timeframe} ({trig_score:+.1f}) opposes strong {htf2_tf} ({htf2_score:+.1f}).")
            else:
                htf_status = (
                    "WALL_TO_WALL_RANGE_READY"
                    if (htf1_conf < 25.0 and htf2_conf < 25.0)
                    else "ALIGNED_WALL_TO_WALL_READY"
                )
                final_allow = True
                final_decision = decision

                if send_alerts:
                    dedup_key = (symbol, timeframe)
                    direction = "LONG" if "LONG" in final_decision else "SHORT"
                    should_fire = True
                    if realtime_tick:
                        # 2-tick (10s) anti-flash-wick stability confirmation in LIVE_5S mode
                        prev_p = self._pending_confirm.get(dedup_key)
                        if prev_p is not None and prev_p[0] == closed_bar_time and prev_p[1] == direction:
                            new_cnt = prev_p[2] + 1
                        else:
                            new_cnt = 1
                        self._pending_confirm[dedup_key] = (closed_bar_time, direction, new_cnt)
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
                f"Real-time MT5-style radar every {int(self._poll_seconds)}s from shared chart RAM cache + "
                f"free Swissquote/Binance ticks (0 extra Twelve Data credits between {self._timeframe} closes)"
            )
        elif self._timeframe == "M15":
            sched_desc = "Every 15m at :00/:15/:30/:45 +35s UTC (strict closed M15 bar + H1/H4 gate; FX/Gold auto-skipped when closed; BTCUSD 24/7)"
        else:
            sched_desc = "Hourly at HH:01:05 UTC (strict closed H1 bar + H4/D1 gate; FX/Gold auto-skipped when closed; BTCUSD 24/7)"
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


auto_scanner = AutoScannerService(service=market_service)
