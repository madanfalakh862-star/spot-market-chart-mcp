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

from config import SYMBOLS, normalize_symbol, normalize_timeframe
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


def is_scanner_enabled() -> bool:
    raw = os.getenv("SCANNER_ENABLED", "true").strip().lower()
    return raw not in {"0", "false", "no", "off"}


def get_default_scanner_timeframe() -> str:
    raw = os.getenv("SCANNER_TIMEFRAME", "M15").strip().upper()
    return raw if raw in ALLOWED_SCAN_TIMEFRAMES else "M15"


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
        "MC_P62_GARCH_CONE": "MC P62 + GARCH",
        "MC_P62_OU_EQUILIBRIUM": "MC P62 + OU Eq",
        "MC_P62_SR_FRONT_RUN": "MC P62 + S/R Front-Run",
        "MC_MEDIAN_GARCH_CONE": "MC Median + GARCH",
        "MC_MEDIAN_STRUCTURAL_SR": "MC Median + S/R Struktur",
        "MC_P80_GARCH_VOL_CONE": "MC P80 + GARCH Cone",
        "MC_P80_OUTER_SWING_CONE": "MC P80 + Outer Swing",
    }
    return mapping.get(str(src or ""), str(src or "NumPy Math"))


def format_telegram_signal_message(
    symbol: str,
    timeframe: str,
    decision: str,
    quant_h1: dict[str, Any],
    sizing: dict[str, Any] | None,
    htf_summary: dict[str, Any],
) -> str:
    """Format a clean, mobile-friendly Telegram HTML institutional alert for an EXECUTE signal."""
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

    closed_ts = conf.get("closed_bar_time") or int(time.time())
    time_wib = _wib_str(closed_ts)

    struct_sz = (sizing or {}).get("structural_sizing") or {}
    bal_usd = (sizing or {}).get("account_balance_usd")
    risk_usd = (sizing or {}).get("risk_amount_usd")
    req_risk_pct = (sizing or {}).get("requested_risk_pct")

    tp1_val = sniper.get("tp1_math", sniper.get("tp1_safe_1_1r"))
    tp2_val = sniper.get("tp2_math", sniper.get("take_profit_2r"))
    tpmax_val = sniper.get("tp_max_math", sniper.get("take_profit_3r"))
    tp1_r = sniper.get("tp1_r_multiple", mc.get("tp1_r_multiple"))
    tp2_r = sniper.get("tp2_r_multiple", mc.get("tp2_r_multiple"))
    tpmax_r = sniper.get("tp_max_r_multiple", mc.get("tp_max_r_multiple"))

    tp1_src = _fmt_math_source(sniper.get("tp1_math_source"))
    tp2_src = _fmt_math_source(sniper.get("tp2_math_source"))
    tpmax_src = _fmt_math_source(sniper.get("tp_max_math_source"))

    entry_active = sniper.get("entry_price_active", sniper.get("preferred_limit_entry"))
    regime_mode = quant_h1.get("regime_mode", "ADAPTIVE")
    conf_pct = quant_h1.get("confidence_pct", 0.0)

    lines = [
        f"{badge} <b>QUANT BOT v4 · INSTITUTIONAL SIGNAL</b>",
        f"Pair: <b>{symbol}</b> | TF: <b>{timeframe}</b> (Closed Bar)",
        f"Aksi: <b>{action_txt}</b> (<code>{decision}</code>)",
        f"Waktu: <code>{time_wib}</code> | Regime: <code>{regime_mode}</code> ({conf_pct}%)",
        "",
        "<b>🎯 Rencana Eksekusi Minim-SL (Math-Derived TP)</b>",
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
        lines.append(f"• Preferred Limit: <code>{sniper.get('preferred_limit_entry')}</code>")

    lines.extend(
        [
            f"• SL Anti-Sweep: <code>{sniper.get('structural_stop_loss')}</code> ({sniper.get('structural_sl_atr_mult')}× ATR)",
            f"• <b>TP1 Safe</b> (60% + BE+): <code>{tp1_val}</code> (~{tp1_r}R · {tp1_src})",
            f"• Break-Even SL pasca TP1: <code>{sniper.get('break_even_stop_after_tp1')}</code>",
            f"• <b>TP2 Core</b> (Sisa 40%): <code>{tp2_val}</code> (~{tp2_r}R · {tp2_src})",
            f"• <b>TP Max</b> (Batas Statistik): <code>{tpmax_val}</code> (~{tpmax_r}R · {tpmax_src})",
        ]
    )

    if struct_sz:
        lines.extend(
            [
                "",
                f"<b>💼 Ukuran Lot (Saldo ${bal_usd} · Risk {req_risk_pct}% = ${risk_usd})</b>",
                f"• Total Lot: <code>{struct_sz.get('structural_standard_lots')}</code> lot",
                f"• Scale-Out 60% di TP1: <code>{struct_sz.get('tp1_scale_out_lots_60pct')}</code> lot",
                f"• Runner 40% ke TP2/Max: <code>{struct_sz.get('tp2_runner_lots_40pct')}</code> lot",
            ]
        )

    ev_val = mc.get("expected_value_r")
    ev_txt = f"{ev_val:+}R" if isinstance(ev_val, (int, float)) else "N/A"
    p_tpmax = mc.get("prob_hit_tp_max_pct")
    tpmax_prob_str = f" | TP Max: <b>{p_tpmax}%</b>" if p_tpmax is not None else ""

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
            "<b>🧮 Heavy-Math &amp; Probabilitas (3.000 Monte Carlo)</b>",
            f"• TP1: <b>{mc.get('prob_hit_tp1_pct')}%</b> | TP2: <b>{mc.get('prob_hit_tp2_pct')}%</b>{tpmax_prob_str}",
            f"• Full-SL: <b>{mc.get('prob_full_sl_pct')}%</b> | EV: <b>{ev_txt}</b>",
            f"• Kalman: <code>{kalman.get('trend_state')}</code> (FV {kalman.get('kalman_fair_value')})",
            f"• GARCH(1,1): <code>{garch.get('garch_regime')}</code> (1-bar σ {garch.get('sigma_1bar_pct')}%)",
            f"• OU Half-Life: <code>{ou.get('half_life_bars')} bar</code> ({ou.get('ou_regime')})",
            f"• HTF Alignment: {htf_line}",
        ]
    )
    if driver_names:
        lines.append(f"• Top Drivers: <code>{driver_names}</code>")

    lines.extend(
        [
            "",
            "⚠️ <i>Cek berita High-Impact (FOMC/CPI/NFP) 2 jam ke depan sebelum eksekusi.</i>",
        ]
    )
    return "\n".join(lines)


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
            sizing=sizing,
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

    blockers = bdec.get("blockers") or ["Kondisi belum memenuhi standar Minim-SL."]
    ev_val = mc.get("expected_value_r")
    ev_txt = f"{ev_val:+}R" if isinstance(ev_val, (int, float)) else "N/A"

    lines = [
        f"⏸️ <b>QUANT BOT v4 — {symbol} ({timeframe})</b>",
        "Keputusan: <b>HARD_NO_TRADE (TAHAN / JANGAN MASUK)</b>",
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
            "<b>🧮 Pembacaan Heavy-Math Saat Ini:</b>",
            f"• MC Prob: TP1 <b>{mc.get('prob_hit_tp1_pct')}%</b> | Full-SL <b>{mc.get('prob_full_sl_pct')}%</b> | EV <b>{ev_txt}</b>",
            f"• Kalman: <code>{kalman.get('trend_state')}</code> (FV {kalman.get('kalman_fair_value')})",
            f"• GARCH(1,1): <code>{garch.get('garch_regime')}</code> (1-bar σ {garch.get('sigma_1bar_pct')}%)",
            f"• OU Half-Life: <code>{ou.get('half_life_bars')} bar</code> ({ou.get('ou_regime')})",
            f"• Referensi Math TP1/TP2/Max: <code>{sniper.get('tp1_math')}</code> / <code>{sniper.get('tp2_math')}</code> / <code>{sniper.get('tp_max_math')}</code>",
            "",
            "<i>Tetap flat sampai syarat Minim-SL &amp; Monte Carlo EV kembali hijau.</i>",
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
        self._active_symbols: list[str] = get_default_scanner_symbols()
        bal, risk = get_scanner_risk_config()
        self._account_balance = bal
        self._risk_pct = risk

        self._total_scans = 0
        self._alerts_sent = 0
        self._last_scan_ts: float | None = None
        self._next_scan_ts: float | None = None
        self._last_error: str | None = None
        self._latest_results: dict[str, dict[str, Any]] = {}
        self._last_alerted: dict[tuple[str, str], tuple[int, str]] = {}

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
                await self.send_telegram_message(
                    "🟢 <b>AUTO-SCANNER QUANT BOT v4 — AKTIF</b>\n"
                    f"• Mode Scan: <b>{self._timeframe}</b> (Filter Wajib {htf_txt})\n"
                    f"• Pair Aktif: <code>{', '.join(self._active_symbols)}</code>\n"
                    f"• Profil Risiko: Saldo <code>${self._account_balance:,.0f}</code> · Risk <code>{self._risk_pct:.2f}%</code>\n"
                    "• Aturan: DIAM saat <code>HARD_NO_TRADE</code>, kirim sinyal saat <b>EXECUTE (NOW/LIMIT)</b>."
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
        """Update runtime account balance and risk percentage used in Telegram lot calculations."""
        if account_balance <= 0:
            raise ValueError("Account balance must be positive.")
        if risk_pct <= 0 or risk_pct > 25.0:
            raise ValueError("Risk percentage must be between 0.01 and 25.0.")
        self._account_balance = float(account_balance)
        self._risk_pct = float(risk_pct)
        return self.get_status()

    async def _run_loop(self) -> None:
        """Sleep until each M15/H1 close, scan active pairs, and react immediately to schedule switches."""
        while self._running:
            try:
                self._schedule_changed.clear()
                sleep_sec = _seconds_until_next_scan(self._timeframe)
                self._next_scan_ts = time.time() + sleep_sec
                try:
                    await asyncio.wait_for(self._schedule_changed.wait(), timeout=sleep_sec)
                    # Schedule changed or stop requested -> loop immediately to recalculate
                    continue
                except asyncio.TimeoutError:
                    pass
                if not self._running:
                    break
                await self.scan_once(timeframe=self._timeframe, send_alerts=True)
            except asyncio.CancelledError:
                break
            except Exception as exc:  # pragma: no cover - defensive self-healing guard
                self._last_error = f"{exc.__class__.__name__}: {exc}"
                await asyncio.sleep(30.0)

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
        msg = (
            "✅ <b>Quant Bot v4 Auto-Scanner &amp; Remote Control Aktif!</b>\n"
            f"Waktu tes: <code>{now_wib}</code>\n"
            f"• Mode scan aktif: <b>{self._timeframe}</b> (Filter Wajib {htf_txt})\n"
            f"• Pair dipantau: <code>{', '.join(self._active_symbols)}</code>\n"
            "• Fitur: <b>Math-Derived TP1/TP2/TP Max</b> + <b>Entry NOW/LIMIT</b> + <b>Remote /menu</b>."
        )
        return await self.send_telegram_message(msg)

    async def _scan_single_symbol(
        self,
        symbol: str,
        timeframe: str,
        send_alerts: bool,
        account_balance: float,
        risk_pct: float,
    ) -> dict[str, Any]:
        """Evaluate 1 symbol using two-stage quota-saving HTF + NumPy Heavy-Math gating."""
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
                    "alert_sent": False,
                }

        trig_rep = await self._service.get_quant_analysis(
            symbol=symbol, timeframe=timeframe, count=300
        )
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
        sizing: dict[str, Any] | None = None
        alert_sent = False

        # Stage 2: ONLY fetch HTF confirmation when trigger TF already passed NumPy Heavy-Math gate!
        if trig_allow:
            htf_pair = ("H1", "H4") if timeframe == "M15" else ("H4", "D1")
            htf1_tf, htf2_tf = htf_pair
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
            elif htf1_conf < 25.0 and htf2_conf < 25.0:
                htf_status = "NO_TRADE_HTF_NO_DIRECTION"
                blockers.append(
                    f"Both {htf1_tf} ({htf1_conf:.1f}%) and {htf2_tf} ({htf2_conf:.1f}%) confidence < 25%."
                )
            elif abs(htf1_score) >= 15.0 and abs(trig_score) >= 15.0 and (trig_score * htf1_score) < 0:
                htf_status = f"WAIT_COUNTER_TREND_TO_{htf1_tf}"
                blockers.append(f"{timeframe} ({trig_score:+.1f}) opposes {htf1_tf} ({htf1_score:+.1f}).")
            elif (
                timeframe == "M15"
                and abs(htf2_score) >= 20.0
                and abs(trig_score) >= 15.0
                and (trig_score * htf2_score) < 0
            ):
                htf_status = f"WAIT_COUNTER_TREND_TO_{htf2_tf}"
                blockers.append(f"{timeframe} ({trig_score:+.1f}) opposes {htf2_tf} ({htf2_score:+.1f}).")
            else:
                htf_status = "ALIGNED_SWING_READY"
                final_allow = True
                final_decision = decision
                # Reuses cached 1000-bar data (0 extra Twelve Data credits!)
                sizing = await self._service.calculate_position_size(
                    symbol=symbol,
                    account_balance=account_balance,
                    risk_pct=risk_pct,
                    timeframe=timeframe,
                    strategy_mode="minim_sl",
                )

                if send_alerts:
                    dedup_key = (symbol, timeframe)
                    prev_alert = self._last_alerted.get(dedup_key)
                    if prev_alert != (closed_bar_time, final_decision):
                        msg = format_telegram_signal_message(
                            symbol=symbol,
                            timeframe=timeframe,
                            decision=final_decision,
                            quant_h1=trig_rep,
                            sizing=sizing,
                            htf_summary=htf_summary,
                        )
                        tg_res = await self.send_telegram_message(msg)
                        if tg_res.get("sent"):
                            self._last_alerted[dedup_key] = (closed_bar_time, final_decision)
                            self._alerts_sent += 1
                            alert_sent = True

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
            "structural_standard_lots": (
                ((sizing or {}).get("structural_sizing") or {}).get("structural_standard_lots")
                if final_allow
                else None
            ),
            "blockers": blockers,
            "alert_sent": alert_sent,
        }

    async def scan_once(
        self,
        timeframe: str | None = None,
        send_alerts: bool = False,
        symbols: list[str] | None = None,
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
                        "blockers": [f"{exc.__class__.__name__}: {exc}"],
                        "alert_sent": False,
                    }

                results[sym] = item
                # Pace requests to stay safely under Twelve Data's 8 req/min burst ceiling
                if (
                    idx < len(target_symbols) - 1
                    and sym != "BTCUSD"
                    and item.get("status") != "MARKET_CLOSED_SKIPPED"
                    and self._inter_symbol_delay_sec > 0
                ):
                    await asyncio.sleep(self._inter_symbol_delay_sec)

            self._latest_results = results
            self._last_scan_ts = time.time()
            self._total_scans += 1
            self._last_error = None
            return self.get_status()

    def get_status(self) -> dict[str, Any]:
        """Return compact scanner health, schedule, runtime config, and latest scan results."""
        token, chat_id = get_telegram_config()
        active_signals = [
            item
            for item in self._latest_results.values()
            if item.get("allow_trade") is True
        ]
        sched_desc = (
            "Every 15m at :00/:15/:30/:45 +35s UTC (strict closed M15 bar + mandatory H1/H4 gate; FX/Gold auto-skipped when closed; BTCUSD 24/7)"
            if self._timeframe == "M15"
            else "Hourly at HH:01:05 UTC (strict closed H1 bar + mandatory H4/D1 gate; FX/Gold auto-skipped when closed; BTCUSD 24/7)"
        )
        return {
            "engine_version": "quant_bot_v4_numpy_minim_sl",
            "scanner_enabled": self._enabled,
            "scanner_running": bool(self._running and self._task is not None and not self._task.done()),
            "scan_timeframe": self._timeframe,
            "active_symbols": list(self._active_symbols),
            "account_balance_usd": self._account_balance,
            "risk_pct": self._risk_pct,
            "telegram_configured": bool(token and chat_id),
            "schedule": sched_desc,
            "total_scans": self._total_scans,
            "alerts_sent": self._alerts_sent,
            "last_scan_iso": _iso_utc(self._last_scan_ts),
            "next_scan_iso": _iso_utc(self._next_scan_ts),
            "last_error": self._last_error,
            "active_signals_count": len(active_signals),
            "active_signals": active_signals,
            "latest_results": self._latest_results,
        }


auto_scanner = AutoScannerService(service=market_service)
