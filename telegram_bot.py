"""2-Way Interactive Telegram Remote Control Bot for Quant Bot v4.

Lightweight asyncio long-polling (`getUpdates`) running inside FastAPI lifespan (<2 MB RAM,
zero webhook setup required) and strictly locked to `TELEGRAM_CHAT_ID`.

Capabilities via one-tap Inline Keyboard buttons (mobile-friendly):
- Toggle 24/7 Auto-Scanner ON / OFF
- Switch scan timeframe between M15 (with H1+H4 gate) and H1 (with H4+D1 gate)
- Select/deselect monitored pairs (e.g. XAUUSD + BTCUSD only, or all 5 pairs)
- Trigger instant Scan Now across active pairs
- Run on-demand Quant Bot v4 analysis for any Symbol + Timeframe (M15/H1/H4/D1) or full MTF
- Check Live Bid/Ask Prices across all 5 pairs (Swissquote + Binance = 0 Twelve Data credits)
- Inspect 5-pair PCA & Pearson Correlation Matrix
- Update runtime Account Balance & Risk % via `/risk <balance> <risk_pct>`
"""

from __future__ import annotations

import asyncio
import html
import os
import time
from typing import Any

import httpx

from config import SYMBOLS, normalize_symbol, normalize_timeframe
from market_data import MarketDataError, MarketDataService, market_service
from scanner import (
    AutoScannerService,
    _wib_str,
    auto_scanner,
    format_quant_report_telegram,
    format_telegram_signal_message,
    get_telegram_config,
)


def is_telegram_remote_enabled() -> bool:
    raw = os.getenv("TELEGRAM_REMOTE_ENABLED", "true").strip().lower()
    return raw not in {"0", "false", "no", "off"}


def _esc(val: Any) -> str:
    return html.escape(str(val))


class TelegramRemoteBot:
    """Interactive 2-way Telegram remote controller locked to `TELEGRAM_CHAT_ID`."""

    def __init__(
        self,
        scanner: AutoScannerService | None = None,
        service: MarketDataService | None = None,
        http_client: httpx.AsyncClient | None = None,
        poll_timeout_sec: int = 25,
    ) -> None:
        self._scanner = scanner or auto_scanner
        self._service = service or market_service
        self._external_http = http_client
        self._owned_http: httpx.AsyncClient | None = None
        self._poll_timeout_sec = int(poll_timeout_sec)

        self._task: asyncio.Task[None] | None = None
        self._running = False
        self._offset = 0
        self._updates_processed = 0
        self._last_error: str | None = None

    def _get_http(self) -> httpx.AsyncClient:
        if self._external_http is not None:
            return self._external_http
        if self._owned_http is None or self._owned_http.is_closed:
            self._owned_http = httpx.AsyncClient(
                timeout=httpx.Timeout(float(self._poll_timeout_sec + 12))
            )
        return self._owned_http

    async def start(self) -> None:
        """Start Telegram long-polling loop if credentials are configured and remote is enabled."""
        token, chat_id = get_telegram_config()
        if not is_telegram_remote_enabled() or not token or not chat_id:
            self._running = False
            return
        if self._task is not None and not self._task.done():
            return
        self._running = True
        self._task = asyncio.create_task(self._poll_loop(), name="quant_v4_telegram_remote")

    async def stop(self) -> None:
        """Stop long-polling task cleanly and close owned HTTP client."""
        self._running = False
        if self._task is not None and not self._task.done():
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        self._task = None
        if self._owned_http is not None and not self._owned_http.is_closed:
            await self._owned_http.aclose()
            self._owned_http = None

    def get_status(self) -> dict[str, Any]:
        token, chat_id = get_telegram_config()
        return {
            "remote_enabled": is_telegram_remote_enabled(),
            "telegram_configured": bool(token and chat_id),
            "polling_running": bool(self._running and self._task is not None and not self._task.done()),
            "updates_processed": self._updates_processed,
            "last_error": self._last_error,
        }

    async def _tg_call(self, method: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        token, _ = get_telegram_config()
        if not token:
            return {"ok": False, "description": "TELEGRAM_BOT_TOKEN not configured"}
        url = f"https://api.telegram.org/bot{token}/{method}"
        client = self._get_http()
        try:
            resp = await client.post(url, json=payload or {})
            data = resp.json() if resp.headers.get("content-type", "").startswith("application/json") else {}
            return data if isinstance(data, dict) else {"ok": False, "description": f"HTTP {resp.status_code}"}
        except Exception as exc:
            return {"ok": False, "description": f"{exc.__class__.__name__}: {exc}"}

    async def _send(
        self,
        chat_id: str,
        text: str,
        reply_markup: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "chat_id": chat_id,
            "text": text,
            "parse_mode": "HTML",
            "disable_web_page_preview": True,
        }
        if reply_markup is not None:
            payload["reply_markup"] = reply_markup
        return await self._tg_call("sendMessage", payload)

    async def _edit_or_send(
        self,
        chat_id: str,
        message_id: int | None,
        text: str,
        reply_markup: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if message_id is not None:
            payload: dict[str, Any] = {
                "chat_id": chat_id,
                "message_id": message_id,
                "text": text,
                "parse_mode": "HTML",
                "disable_web_page_preview": True,
            }
            if reply_markup is not None:
                payload["reply_markup"] = reply_markup
            res = await self._tg_call("editMessageText", payload)
            if res.get("ok") is True:
                return res
            desc = str(res.get("description") or "").lower()
            if "message is not modified" in desc:
                return res
        return await self._send(chat_id, text, reply_markup=reply_markup)

    async def _answer_callback(self, callback_query_id: str, text: str = "") -> None:
        if not callback_query_id:
            return
        payload: dict[str, Any] = {"callback_query_id": callback_query_id}
        if text:
            payload["text"] = text[:180]
        await self._tg_call("answerCallbackQuery", payload)

    # ------------------------------------------------------------------
    # Menu & Keyboard Builders
    # ------------------------------------------------------------------
    def _build_main_menu(self) -> tuple[str, dict[str, Any]]:
        st = self._scanner.get_status()
        is_on = bool(st["scanner_running"] or st["scanner_enabled"])
        tf = str(st["scan_timeframe"])
        mode = str(st.get("scan_mode") or "LIVE_5S")
        poll_s = int(st.get("poll_seconds") or 3)
        active_pairs = st["active_symbols"]

        status_badge = "🟢 AKTIF" if is_on else "🔴 MATI (Standby)"
        toggle_btn = "🔴 Matikan Scanner" if is_on else "🟢 Nyalakan Scanner"
        mode_badge = (
            f"⚡ LIVE {poll_s} DETIK (RAM Chart · 0 Kredit Extra)"
            if mode == "LIVE_5S"
            else f"🕐 CLOSED BAR ({tf})"
        )
        mode_btn = "🕐 Pindah Closed Bar" if mode == "LIVE_5S" else f"⚡ Pindah Live {poll_s} Detik"

        locked_cnt = int(st.get("locked_trades_count") or 0)
        active_btn_lbl = f"📌 Sinyal Aktif ({locked_cnt})" if locked_cnt > 0 else "📌 Sinyal Aktif"

        text = (
            "🤖 <b>QUANT BOT v4 — HEAVY-MATH REMOTE</b>\n"
            f"• Status Auto-Scanner : <b>{status_badge}</b>\n"
            f"• Radar Kecepatan     : <b>{mode_badge}</b>\n"
            f"• Mode Timeframe      : <b>{tf} Murni</b> (Tanpa Blokir H1/H4 Tersembunyi)\n"
            f"• Pair Dipantau       : <code>{', '.join(active_pairs)}</code> ({len(active_pairs)}/{len(SYMBOLS)})\n"
            f"• Sinyal Terkunci     : <b>{locked_cnt} aktif</b> (1 sinyal/pair hingga TP Max/BE+/SL)\n"
            f"• Total Scan / Sinyal : <code>{st['total_scans']}</code> tick · <code>{st['alerts_sent']}</code> sinyal\n\n"
            "<i>Pilih mode TF (M15 / H1 / H4) atau aksi lewat tombol di bawah:</i>"
        )
        tf_row = [
            {
                "text": f"{'✅ ' if tf == opt else '⏱️ '}{opt}",
                "callback_data": f"cb:set_tf:{opt}",
            }
            for opt in ("M15", "H1", "H4")
        ]
        keyboard = {
            "inline_keyboard": [
                tf_row,
                [
                    {"text": toggle_btn, "callback_data": "cb:toggle_scanner"},
                    {"text": mode_btn, "callback_data": "cb:toggle_mode"},
                ],
                [
                    {"text": "🔎 Scan Sekarang", "callback_data": "cb:scan_now"},
                    {"text": active_btn_lbl, "callback_data": "cb:active_trades"},
                ],
                [
                    {"text": "🎯 Pilih Pair Scan", "callback_data": "cb:pairs"},
                    {"text": "📊 Analisa Quant", "callback_data": "cb:quant_pick"},
                ],
                [
                    {"text": "💵 Harga Live 5 Pair", "callback_data": "cb:prices"},
                    {"text": "🌐 Korelasi 5 Pair", "callback_data": "cb:corr"},
                ],
                [
                    {"text": "⚙️ Status Server", "callback_data": "cb:status"},
                ],
            ]
        }
        return text, keyboard

    def _build_pairs_menu(self) -> tuple[str, dict[str, Any]]:
        active = set(self._scanner.active_symbols)
        tf = self._scanner.timeframe
        fx_cnt = sum(1 for s in active if s != "BTCUSD")
        per_day = 92 if tf == "M15" else (23 if tf == "H1" else 6)
        est_daily = fx_cnt * per_day

        text = (
            "🎯 <b>PILIH PAIR AUTO-SCANNER</b>\n"
            f"Mode aktif: <b>{tf} Murni</b> | Estimasi kuota Twelve Data: <b>~{est_daily} kredit/hari</b> (batas gratis 800/hari; BTCUSD = 0 kredit).\n"
            "Tap pair untuk mengaktifkan / menonaktifkan:"
        )
        all_syms = list(SYMBOLS.keys())
        rows: list[list[dict[str, str]]] = []
        row: list[dict[str, str]] = []
        for sym in all_syms:
            mark = "✅" if sym in active else "⬜"
            row.append({"text": f"{mark} {sym}", "callback_data": f"cb:pair_toggle:{sym}"})
            if len(row) == 2:
                rows.append(row)
                row = []
        if row:
            rows.append(row)

        rows.append(
            [
                {"text": "⭐ XAU + BTC Saja", "callback_data": "cb:pair_preset:gold_btc"},
                {"text": "✅ Semua 5 Pair", "callback_data": "cb:pair_preset:all"},
            ]
        )
        rows.append([{"text": "⬅️ Kembali ke Menu", "callback_data": "cb:menu"}])
        return text, {"inline_keyboard": rows}

    def _build_quant_symbol_menu(self) -> tuple[str, dict[str, Any]]:
        text = (
            "📊 <b>ANALISA QUANT BOT v4 (60 Rumus + NumPy)</b>\n"
            "Pilih pair yang ingin dianalisa sekarang:"
        )
        rows = [
            [
                {"text": "🥇 XAUUSD (Gold)", "callback_data": "cb:qsym:XAUUSD"},
                {"text": "₿ BTCUSD (Crypto)", "callback_data": "cb:qsym:BTCUSD"},
            ],
            [
                {"text": "💶 EURUSD", "callback_data": "cb:qsym:EURUSD"},
                {"text": "💷 GBPUSD", "callback_data": "cb:qsym:GBPUSD"},
            ],
            [
                {"text": "💴 USDJPY", "callback_data": "cb:qsym:USDJPY"},
                {"text": "⬅️ Menu Utama", "callback_data": "cb:menu"},
            ],
        ]
        return text, {"inline_keyboard": rows}

    def _build_quant_tf_menu(self, symbol: str) -> tuple[str, dict[str, Any]]:
        text = (
            f"📊 <b>Analisa Quant — {symbol}</b>\n"
            "Pilih Timeframe yang ingin dicek (memakai shared cache chart, hemat kuota):"
        )
        rows = [
            [
                {"text": "⚡ M15 (Sniper)", "callback_data": f"cb:qrun:{symbol}:M15"},
                {"text": "🎯 H1 (Swing)", "callback_data": f"cb:qrun:{symbol}:H1"},
            ],
            [
                {"text": "🧭 H4 (Tren Besar)", "callback_data": f"cb:qrun:{symbol}:H4"},
                {"text": "🏛️ D1 (Makro)", "callback_data": f"cb:qrun:{symbol}:D1"},
            ],
            [
                {"text": "🔬 Cek MTF Lengkap (M15–D1)", "callback_data": f"cb:qmtf:{symbol}"},
            ],
            [
                {"text": "⬅️ Pilih Pair Lain", "callback_data": "cb:quant_pick"},
                {"text": "🏠 Menu", "callback_data": "cb:menu"},
            ],
        ]
        return text, {"inline_keyboard": rows}

    def _back_menu_keyboard(self, extra_btn: dict[str, str] | None = None) -> dict[str, Any]:
        row = []
        if extra_btn:
            row.append(extra_btn)
        row.append({"text": "🏠 Menu Utama", "callback_data": "cb:menu"})
        return {"inline_keyboard": [row]}

    # ------------------------------------------------------------------
    # Action Handlers
    # ------------------------------------------------------------------
    async def _render_live_prices(self) -> tuple[str, dict[str, Any]]:
        overview = await self._service.get_multi_market_overview()
        markets = overview.get("markets") or {}
        now_wib = _wib_str(time.time())
        lines = [
            "💵 <b>HARGA LIVE REAL-TIME (0 Kredit Twelve Data)</b>",
            f"Update: <code>{now_wib}</code>",
            "",
        ]
        for sym in SYMBOLS.keys():
            item = markets.get(sym) or {}
            if "error" in item:
                lines.append(f"• <b>{sym}</b>: ⚠️ <code>{_esc(item['error'])}</code>")
                continue
            bid = item.get("bid")
            ask = item.get("ask")
            spread = item.get("spread")
            src = item.get("source", "")
            closed = item.get("market_closed")
            tag = " 🌙 <i>Tutup</i>" if closed else ""
            lines.append(
                f"• <b>{sym}</b>: Bid <code>{bid}</code> | Ask <code>{ask}</code> (Spd {spread}){tag}\n"
                f"  <i>Sumber: {_esc(src)}</i>"
            )
        kb = {
            "inline_keyboard": [
                [
                    {"text": "🔄 Refresh Harga", "callback_data": "cb:prices"},
                    {"text": "🏠 Menu Utama", "callback_data": "cb:menu"},
                ]
            ]
        }
        return "\n".join(lines), kb

    async def _render_quant_single(self, symbol: str, timeframe: str) -> tuple[str, dict[str, Any]]:
        norm_sym = normalize_symbol(symbol)
        norm_tf = normalize_timeframe(timeframe)
        rep = await self._service.get_quant_analysis(symbol=norm_sym, timeframe=norm_tf, count=300)
        text = format_quant_report_telegram(
            symbol=norm_sym,
            timeframe=norm_tf,
            report=rep,
            sizing=None,
        )
        kb = {
            "inline_keyboard": [
                [
                    {"text": f"🔄 Refresh {norm_sym} {norm_tf}", "callback_data": f"cb:qrun:{norm_sym}:{norm_tf}"},
                    {"text": "🧭 Ganti TF", "callback_data": f"cb:qsym:{norm_sym}"},
                ],
                [
                    {"text": "📊 Pair Lain", "callback_data": "cb:quant_pick"},
                    {"text": "🏠 Menu Utama", "callback_data": "cb:menu"},
                ],
            ]
        }
        return text, kb

    async def _render_quant_mtf(self, symbol: str) -> tuple[str, dict[str, Any]]:
        norm_sym = normalize_symbol(symbol)
        mtf = await self._service.get_multi_timeframe_analysis(symbol=norm_sym)
        gate = mtf.get("htf_swing_gate") or {}
        tfs = mtf.get("timeframes") or {}
        lines = [
            f"🔬 <b>ANALISA MULTI-TIMEFRAME — {norm_sym}</b>",
            f"Keputusan HTF Gate: <b>{_esc(gate.get('binary_decision', 'HARD_NO_TRADE'))}</b>",
            f"Status: <code>{_esc(gate.get('status', 'N/A'))}</code>",
            f"Confluence Score: <code>{mtf.get('confluence_score')}</code> ({mtf.get('confluence_bias')})",
            "",
        ]
        for tf_name in ("M15", "H1", "H4", "D1"):
            d = tfs.get(tf_name)
            if not d:
                lines.append(f"• <b>{tf_name}</b>: ⚠️ Data tidak tersedia")
                continue
            b = (d.get("binary_decision") or {}).get("decision", "HARD_NO_TRADE")
            icon = "🟢" if "LONG" in b else ("🔴" if "SHORT" in b else "⏸️")
            lines.append(
                f"{icon} <b>{tf_name}</b>: <code>{b}</code> | Score <code>{d.get('composite_score')}</code> ({d.get('confidence_pct')}%) | <code>{d.get('regime_mode')}</code>"
            )
        if gate.get("reason"):
            lines.extend(["", f"<i>Catatan: {_esc(gate['reason'])}</i>"])
        kb = {
            "inline_keyboard": [
                [
                    {"text": f"🎯 Detail {norm_sym} M15", "callback_data": f"cb:qrun:{norm_sym}:M15"},
                    {"text": f"🎯 Detail {norm_sym} H1", "callback_data": f"cb:qrun:{norm_sym}:H1"},
                ],
                [{"text": "🏠 Menu Utama", "callback_data": "cb:menu"}],
            ]
        }
        return "\n".join(lines), kb

    async def _render_correlation(self) -> tuple[str, dict[str, Any]]:
        corr = await self._service.get_correlation_matrix(timeframe="H1", count=150)
        mat = corr.get("matrix") or {}
        xau_row = mat.get("XAUUSD") or {}
        pca = corr.get("pca_factors") or {}
        gold_attr = pca.get("gold_factor_attribution") or {}
        usd_proxy = corr.get("usd_divergence_proxy", "N/A")

        lines = [
            "🌐 <b>KORELASI 5 PAIR &amp; PCA MACRO (H1)</b>",
            f"USD Divergence Proxy: <code>{_esc(usd_proxy)}</code>",
            "",
            "<b>Korelasi XAUUSD terhadap Pair Lain:</b>",
        ]
        for sym in ("EURUSD", "GBPUSD", "USDJPY", "BTCUSD"):
            val = xau_row.get(sym)
            lines.append(f"• XAUUSD vs <b>{sym}</b>: <code>{val if val is not None else 'N/A'}</code>")

        if pca.get("available"):
            lines.extend(
                [
                    "",
                    "<b>🧮 NumPy PCA Eigenvalue Decomposition:</b>",
                    f"• PC1 (Faktor Makro): <code>{pca.get('pc1_variance_explained_pct')}%</code> varians",
                ]
            )
            if gold_attr:
                lines.append(
                    f"• Penggerak Emas: <b>{_esc(gold_attr.get('dominant_driver'))}</b> "
                    f"(Makro {gold_attr.get('macro_usd_factor_pct')}% · Safe-Haven {gold_attr.get('idiosyncratic_safe_haven_pct')}%)"
                )

        return "\n".join(lines), self._back_menu_keyboard(
            {"text": "🔄 Refresh Korelasi", "callback_data": "cb:corr"}
        )

    async def _run_scan_and_format(self, chat_id: str) -> tuple[str, dict[str, Any]]:
        is_live = self._scanner.scan_mode == "LIVE_5S"
        st = await self._scanner.scan_once(
            timeframe=self._scanner.timeframe,
            send_alerts=False,
            realtime_tick=is_live,
        )
        results = st.get("latest_results") or {}
        tf = st.get("scan_timeframe")
        now_wib = _wib_str(time.time())
        mode_lbl_hdr = "⚡ Live Radar 5d" if is_live else "Closed Bar"
        lines = [
            f"🔎 <b>HASIL SCAN LANGSUNG ({tf} · {mode_lbl_hdr})</b>",
            f"Waktu: <code>{now_wib}</code>",
            f"Sinyal Aktif: <b>{st.get('active_signals_count', 0)}</b> dari {len(results)} pair",
            "",
        ]
        actionable_syms: list[str] = []
        for sym, item in results.items():
            dec = str(item.get("binary_decision") or "HARD_NO_TRADE")
            allow = bool(item.get("allow_trade", False))
            status = str(item.get("status") or "")
            if status.startswith("LOCKED_"):
                tr = item.get("locked_trade") or {}
                t_dir = "BUY" if tr.get("direction") == "LONG" else "SELL"
                t_st = tr.get("status", "ACTIVE")
                lines.append(
                    f"🔒 <b>{sym}</b>: <b>DIKUNCI ({t_st} {t_dir})</b>\n"
                    f"  Entry <code>{tr.get('entry_price')}</code> | Live <code>{tr.get('last_price')}</code>\n"
                    f"  SL/BE <code>{tr.get('current_sl')}</code> | TP1 <code>{tr.get('tp1')}</code> | Max <code>{tr.get('tp_max')}</code>"
                )
            elif allow:
                actionable_syms.append(sym)
                icon = "🟢" if "LONG" in dec else "🔴"
                mode_lbl = "SEKARANG" if dec.endswith("_NOW") else "LIMIT"
                lines.append(
                    f"{icon} <b>{sym}</b>: <b>{dec}</b> ({mode_lbl})\n"
                    f"  Entry <code>{item.get('entry_price_active')}</code> | SL <code>{item.get('structural_stop_loss')}</code>\n"
                    f"  TP1 <code>{item.get('tp1_math')}</code> ({item.get('prob_hit_tp1_pct')}%) | "
                    f"TP2 <code>{item.get('tp2_math')}</code> | TP Max <code>{item.get('tp_max_math')}</code>"
                )
            elif status == "MARKET_CLOSED_SKIPPED":
                lines.append(f"🌙 <b>{sym}</b>: Pasar Tutup (0 kredit)")
            else:
                reason = (item.get("blockers") or [status])[0]
                lines.append(f"⏸️ <b>{sym}</b>: <code>HARD_NO_TRADE</code> — <i>{_esc(str(reason)[:75])}</i>")

        buttons: list[list[dict[str, str]]] = []
        if actionable_syms:
            buttons.append(
                [
                    {"text": f"🎯 Kartu Penuh {s}", "callback_data": f"cb:qrun:{s}:{tf}"}
                    for s in actionable_syms[:3]
                ]
            )
        buttons.append(
            [
                {"text": "🔄 Scan Ulang", "callback_data": "cb:scan_now"},
                {"text": "📌 Sinyal Aktif", "callback_data": "cb:active_trades"},
                {"text": "🏠 Menu", "callback_data": "cb:menu"},
            ]
        )
        return "\n".join(lines), {"inline_keyboard": buttons}

    def _render_active_trades(self) -> tuple[str, dict[str, Any]]:
        summary = self._scanner.get_active_trades_summary()
        active = summary.get("active_trades") or {}
        history = summary.get("recent_history") or []
        lines = [
            f"📌 <b>SINYAL AKTIF &amp; TERKUNCI ({len(active)})</b>",
            "<i>Setiap pair dikunci 1 sinyal hingga kena TP Max / BE+ / SL / Dibatalkan.</i>",
            "",
        ]
        cancel_row: list[dict[str, str]] = []
        if not active:
            lines.append("• <i>Tidak ada sinyal aktif yang terkunci saat ini — semua pair siap memindai.</i>")
        else:
            for sym, tr in active.items():
                dec = int((SYMBOLS.get(sym) or {}).get("decimals", 2))
                is_long = tr.get("direction") == "LONG"
                dir_lbl = "BUY" if is_long else "SELL"
                entry = float(tr["entry_price"])
                live = float(tr.get("last_price") or entry)
                diff = (live - entry) if is_long else (entry - live)
                diff_txt = f"{diff:+.{dec}f}"
                if tr.get("tp2_hit"):
                    tp_tag = " [TP2 ✅ · 💰 Profit Lock]"
                elif tr.get("tp1_hit"):
                    tp_tag = " [TP1 ✅ · 💰 Profit Lock 65%]"
                elif tr.get("shield_active"):
                    tp_tag = " [🛡️ Shield BE+]"
                else:
                    tp_tag = ""
                sl_lbl = "Profit Lock" if tr.get("tp1_hit") else ("Shield BE+" if tr.get("shield_active") else "SL")
                lines.append(
                    f"🔒 <b>{sym} ({tr.get('timeframe')})</b> — <b>{dir_lbl}</b> (<code>{tr.get('status')}</code>){tp_tag}\n"
                    f"• Entry: <code>{entry:.{dec}f}</code> | Live: <code>{live:.{dec}f}</code> (<code>{diff_txt}</code>)\n"
                    f"• {sl_lbl}: <code>{tr['current_sl']:.{dec}f}</code> | TP1 Valid: <code>{tr['tp1']:.{dec}f}</code>\n"
                    f"• TP2: <code>{tr['tp2']:.{dec}f}</code> | TP Max: <code>{tr['tp_max']:.{dec}f}</code>\n"
                )
                cancel_row.append(
                    {"text": f"❌ Batal {sym}", "callback_data": f"cb:cancel_trade:{sym}"}
                )

        if history:
            lines.extend(["<b>📜 Riwayat Terakhir:</b>"])
            for h in history[:5]:
                out = str(h.get("outcome") or "")
                pts = h.get("points_result")
                icon = (
                    "🏆"
                    if out == "TP_MAX_HIT"
                    else (
                        "💰"
                        if out in {"PROFIT_LOCK_HIT", "REVERSAL_PROFIT_CLOSE"}
                        else (
                            "🛡️"
                            if out == "BE_HIT"
                            else (
                                "🚨"
                                if out == "EARLY_CUT_REVERSAL"
                                else ("🛑" if out == "SL_HIT" else "🚫")
                            )
                        )
                    )
                )
                lines.append(
                    f"{icon} <b>{h.get('symbol')}</b> ({h.get('direction')}): <code>{out}</code> ({pts:+} poin)"
                    if isinstance(pts, (int, float))
                    else f"{icon} <b>{h.get('symbol')}</b>: <code>{out}</code>"
                )

        rows: list[list[dict[str, str]]] = []
        if cancel_row:
            rows.append(cancel_row[:3])
        rows.append(
            [
                {"text": "🔄 Refresh Posisi", "callback_data": "cb:active_trades"},
                {"text": "🏠 Menu Utama", "callback_data": "cb:menu"},
            ]
        )
        return "\n".join(lines), {"inline_keyboard": rows}

    def _render_status(self) -> tuple[str, dict[str, Any]]:
        st = self._scanner.get_status()
        bot_st = self.get_status()
        mode = str(st.get("scan_mode") or "LIVE_5S")
        poll_s = int(st.get("poll_seconds") or 5)
        mode_txt = f"⚡ LIVE {poll_s} DETIK (RAM Chart)" if mode == "LIVE_5S" else "🕐 CLOSED BAR"
        lines = [
            "⚙️ <b>STATUS QUANT BOT v4 &amp; REMOTE</b>",
            f"• Engine          : <code>{st['engine_version']}</code>",
            f"• Auto-Scanner    : <b>{'🟢 RUNNING' if st['scanner_running'] else '🔴 STOPPED'}</b>",
            f"• Radar Kecepatan : <b>{mode_txt}</b>",
            f"• Timeframe       : <b>{st['scan_timeframe']}</b>",
            f"• Pair Aktif      : <code>{', '.join(st['active_symbols'])}</code>",
            f"• Sinyal Terkunci : <b>{st.get('locked_trades_count', 0)}</b> aktif (anti-spam)",
            f"• Target Mode     : <b>SnR-ke-SnR Heavy-Math SL &amp; TP Max</b> (Non-RR)",
            f"• Total Tick Scan : <code>{st['total_scans']}</code> (Live 5d: <code>{st.get('live_ticks', 0)}</code>) | Sinyal: <code>{st['alerts_sent']}</code>",
            f"• Scan Terakhir   : <code>{st['last_scan_iso'] or 'Belum pernah'}</code>",
            f"• Scan Berikutnya : <code>{st['next_scan_iso'] or 'Standby'}</code>",
            f"• Remote Polling  : <b>{'🟢 AKTIF' if bot_st['polling_running'] else 'Standby'}</b> ({bot_st['updates_processed']} aksi)",
        ]
        return "\n".join(lines), self._back_menu_keyboard(
            {"text": "🔄 Refresh Status", "callback_data": "cb:status"}
        )

    # ------------------------------------------------------------------
    # Update Dispatcher (Commands + Inline Button Callbacks)
    # ------------------------------------------------------------------
    async def process_update(self, update: dict[str, Any]) -> dict[str, Any]:
        """Process a single Telegram update (message command or inline button callback)."""
        _, allowed_chat_id = get_telegram_config()
        if not allowed_chat_id:
            return {"handled": False, "reason": "TELEGRAM_CHAT_ID not configured"}

        self._updates_processed += 1

        if "callback_query" in update:
            cq = update["callback_query"] or {}
            cq_id = str(cq.get("id") or "")
            msg = cq.get("message") or {}
            chat_id = str((msg.get("chat") or {}).get("id") or "")
            message_id = msg.get("message_id")
            data = str(cq.get("data") or "")

            if chat_id != allowed_chat_id:
                await self._answer_callback(cq_id, "Akses ditolak: hanya pemilik bot yang diizinkan.")
                return {"handled": False, "reason": "unauthorized"}

            return await self._handle_callback(chat_id, message_id, cq_id, data)

        if "message" in update:
            msg = update["message"] or {}
            chat_id = str((msg.get("chat") or {}).get("id") or "")
            text = str(msg.get("text") or "").strip()
            if chat_id != allowed_chat_id:
                return {"handled": False, "reason": "unauthorized"}
            if not text:
                return {"handled": False, "reason": "empty"}
            return await self._handle_command(chat_id, text)

        return {"handled": False, "reason": "unsupported_update"}

    async def _handle_callback(
        self,
        chat_id: str,
        message_id: int | None,
        cq_id: str,
        data: str,
    ) -> dict[str, Any]:
        try:
            if data == "cb:menu":
                await self._answer_callback(cq_id)
                txt, kb = self._build_main_menu()
                await self._edit_or_send(chat_id, message_id, txt, reply_markup=kb)
                return {"handled": True, "action": "menu"}

            if data == "cb:toggle_scanner":
                st = self._scanner.get_status()
                new_state = not bool(st["scanner_running"] or st["scanner_enabled"])
                await self._scanner.set_enabled(new_state, notify_telegram=False)
                await self._answer_callback(
                    cq_id,
                    "🟢 Auto-Scanner DINYALAKAN" if new_state else "⏸️ Auto-Scanner DIMATIKAN",
                )
                txt, kb = self._build_main_menu()
                await self._edit_or_send(chat_id, message_id, txt, reply_markup=kb)
                return {"handled": True, "action": "toggle_scanner", "enabled": new_state}

            if data.startswith("cb:set_tf:"):
                req_tf = data.split(":", 2)[2].strip().upper()
                self._scanner.set_timeframe(req_tf)
                await self._answer_callback(cq_id, f"⏱️ Mode diganti ke {req_tf} Murni")
                txt, kb = self._build_main_menu()
                await self._edit_or_send(chat_id, message_id, txt, reply_markup=kb)
                return {"handled": True, "action": "set_tf", "timeframe": req_tf}

            if data == "cb:toggle_tf":
                cycle = ("M15", "H1", "H4")
                cur = self._scanner.timeframe
                new_tf = cycle[(cycle.index(cur) + 1) % len(cycle)] if cur in cycle else "M15"
                self._scanner.set_timeframe(new_tf)
                await self._answer_callback(cq_id, f"⏱️ Mode diganti ke {new_tf} Murni")
                txt, kb = self._build_main_menu()
                await self._edit_or_send(chat_id, message_id, txt, reply_markup=kb)
                return {"handled": True, "action": "toggle_tf", "timeframe": new_tf}

            if data == "cb:toggle_mode":
                new_mode = "CLOSED_BAR" if self._scanner.scan_mode == "LIVE_5S" else "LIVE_5S"
                self._scanner.set_scan_mode(new_mode)
                label = "⚡ Radar Live 5 Detik AKTIF" if new_mode == "LIVE_5S" else "🕐 Mode Closed Bar AKTIF"
                await self._answer_callback(cq_id, label)
                txt, kb = self._build_main_menu()
                await self._edit_or_send(chat_id, message_id, txt, reply_markup=kb)
                return {"handled": True, "action": "toggle_mode", "mode": new_mode}

            if data == "cb:active_trades":
                await self._answer_callback(cq_id)
                txt, kb = self._render_active_trades()
                await self._edit_or_send(chat_id, message_id, txt, reply_markup=kb)
                return {"handled": True, "action": "active_trades"}

            if data.startswith("cb:cancel_trade:"):
                sym = normalize_symbol(data.split(":", 2)[2])
                res = await self._scanner.cancel_active_trade(sym, notify_telegram=False)
                await self._answer_callback(
                    cq_id,
                    f"🔓 Kunci {sym} dibatalkan" if res.get("cancelled") else f"{sym} tidak sedang terkunci",
                )
                txt, kb = self._render_active_trades()
                await self._edit_or_send(chat_id, message_id, txt, reply_markup=kb)
                return {"handled": True, "action": "cancel_trade", "symbol": sym, "cancelled": res.get("cancelled")}

            if data == "cb:pairs":
                await self._answer_callback(cq_id)
                txt, kb = self._build_pairs_menu()
                await self._edit_or_send(chat_id, message_id, txt, reply_markup=kb)
                return {"handled": True, "action": "pairs"}

            if data.startswith("cb:pair_toggle:"):
                sym = data.split(":", 2)[2]
                self._scanner.toggle_symbol(sym)
                await self._answer_callback(cq_id, f"Update pair {sym}")
                txt, kb = self._build_pairs_menu()
                await self._edit_or_send(chat_id, message_id, txt, reply_markup=kb)
                return {"handled": True, "action": "pair_toggle", "symbol": sym}

            if data.startswith("cb:pair_preset:"):
                preset = data.split(":", 2)[2]
                if preset == "gold_btc":
                    self._scanner.set_active_symbols(["XAUUSD", "BTCUSD"])
                    await self._answer_callback(cq_id, "⭐ Fokus XAUUSD + BTCUSD")
                else:
                    self._scanner.set_active_symbols(list(SYMBOLS.keys()))
                    await self._answer_callback(cq_id, "✅ Semua 5 pair aktif")
                txt, kb = self._build_pairs_menu()
                await self._edit_or_send(chat_id, message_id, txt, reply_markup=kb)
                return {"handled": True, "action": "pair_preset", "preset": preset}

            if data == "cb:quant_pick":
                await self._answer_callback(cq_id)
                txt, kb = self._build_quant_symbol_menu()
                await self._edit_or_send(chat_id, message_id, txt, reply_markup=kb)
                return {"handled": True, "action": "quant_pick"}

            if data.startswith("cb:qsym:"):
                sym = normalize_symbol(data.split(":", 2)[2])
                await self._answer_callback(cq_id)
                txt, kb = self._build_quant_tf_menu(sym)
                await self._edit_or_send(chat_id, message_id, txt, reply_markup=kb)
                return {"handled": True, "action": "quant_tf_menu", "symbol": sym}

            if data.startswith("cb:qrun:"):
                parts = data.split(":")
                sym, tf = normalize_symbol(parts[2]), normalize_timeframe(parts[3])
                await self._answer_callback(cq_id, f"⏳ Menghitung 60 Rumus + NumPy {sym} {tf}...")
                txt, kb = await self._render_quant_single(sym, tf)
                await self._send(chat_id, txt, reply_markup=kb)
                return {"handled": True, "action": "quant_run", "symbol": sym, "timeframe": tf}

            if data.startswith("cb:qmtf:"):
                sym = normalize_symbol(data.split(":", 2)[2])
                await self._answer_callback(cq_id, f"⏳ Mengambil MTF M15–D1 {sym}...")
                txt, kb = await self._render_quant_mtf(sym)
                await self._send(chat_id, txt, reply_markup=kb)
                return {"handled": True, "action": "quant_mtf", "symbol": sym}

            if data == "cb:prices":
                await self._answer_callback(cq_id, "⏳ Mengambil harga live...")
                txt, kb = await self._render_live_prices()
                await self._edit_or_send(chat_id, message_id, txt, reply_markup=kb)
                return {"handled": True, "action": "prices"}

            if data == "cb:corr":
                await self._answer_callback(cq_id, "⏳ Menghitung korelasi & PCA...")
                txt, kb = await self._render_correlation()
                await self._send(chat_id, txt, reply_markup=kb)
                return {"handled": True, "action": "corr"}

            if data == "cb:scan_now":
                await self._answer_callback(cq_id, f"⏳ Scanning {len(self._scanner.active_symbols)} pair ({self._scanner.timeframe})...")
                txt, kb = await self._run_scan_and_format(chat_id)
                await self._send(chat_id, txt, reply_markup=kb)
                return {"handled": True, "action": "scan_now"}

            if data == "cb:status":
                await self._answer_callback(cq_id)
                txt, kb = self._render_status()
                await self._edit_or_send(chat_id, message_id, txt, reply_markup=kb)
                return {"handled": True, "action": "status"}

            await self._answer_callback(cq_id, "Tombol tidak dikenali.")
            return {"handled": False, "reason": "unknown_callback"}
        except (MarketDataError, ValueError) as exc:
            detail = getattr(exc, "detail", str(exc))
            await self._send(
                chat_id,
                f"⚠️ <b>Gagal memproses permintaan:</b>\n<code>{_esc(detail)}</code>",
                reply_markup=self._back_menu_keyboard(),
            )
            return {"handled": True, "error": detail}
        except Exception as exc:
            err = f"{exc.__class__.__name__}: {exc}"
            await self._send(
                chat_id,
                f"⚠️ <b>Error sistem:</b>\n<code>{_esc(err)}</code>",
                reply_markup=self._back_menu_keyboard(),
            )
            return {"handled": True, "error": err}

    async def _handle_command(self, chat_id: str, text: str) -> dict[str, Any]:
        parts = text.split()
        cmd = parts[0].split("@", 1)[0].lower()

        try:
            if cmd in {"/start", "/menu", "/help"}:
                txt, kb = self._build_main_menu()
                await self._send(chat_id, txt, reply_markup=kb)
                return {"handled": True, "action": "menu"}

            if cmd in {"/active", "/posisi", "/trades"}:
                txt, kb = self._render_active_trades()
                await self._send(chat_id, txt, reply_markup=kb)
                return {"handled": True, "action": "active_trades"}

            if cmd in {"/cancel", "/batal"}:
                if len(parts) < 2:
                    txt, kb = self._render_active_trades()
                    await self._send(chat_id, txt, reply_markup=kb)
                    return {"handled": True, "action": "active_trades"}
                sym = normalize_symbol(parts[1])
                res = await self._scanner.cancel_active_trade(sym, notify_telegram=True)
                if not res.get("cancelled"):
                    await self._send(
                        chat_id,
                        f"ℹ️ Tidak ada sinyal terkunci untuk <b>{sym}</b>.",
                        reply_markup=self._back_menu_keyboard(),
                    )
                return {"handled": True, "action": "cancel_trade", "symbol": sym}

            if cmd in {"/price", "/prices", "/harga"}:
                txt, kb = await self._render_live_prices()
                await self._send(chat_id, txt, reply_markup=kb)
                return {"handled": True, "action": "prices"}

            if cmd == "/scan":
                txt, kb = await self._run_scan_and_format(chat_id)
                await self._send(chat_id, txt, reply_markup=kb)
                return {"handled": True, "action": "scan_now"}

            if cmd == "/status":
                txt, kb = self._render_status()
                await self._send(chat_id, txt, reply_markup=kb)
                return {"handled": True, "action": "status"}

            if cmd == "/quant":
                if len(parts) == 1:
                    txt, kb = self._build_quant_symbol_menu()
                    await self._send(chat_id, txt, reply_markup=kb)
                    return {"handled": True, "action": "quant_pick"}
                sym = normalize_symbol(parts[1])
                tf = normalize_timeframe(parts[2]) if len(parts) >= 3 else self._scanner.timeframe
                txt, kb = await self._render_quant_single(sym, tf)
                await self._send(chat_id, txt, reply_markup=kb)
                return {"handled": True, "action": "quant_run", "symbol": sym, "timeframe": tf}

            if cmd == "/risk":
                if len(parts) < 3:
                    await self._send(
                        chat_id,
                        "⚙️ Format ubah saldo &amp; risk:\n<code>/risk 1000 1.0</code>\n(Saldo $1,000 dan Risk 1.0% per posisi)",
                        reply_markup=self._back_menu_keyboard(),
                    )
                    return {"handled": True, "action": "risk_help"}
                bal = float(parts[1].replace(",", ""))
                rk = float(parts[2].replace("%", ""))
                self._scanner.set_risk_profile(bal, rk)
                await self._send(
                    chat_id,
                    f"✅ <b>Profil Risiko Diperbarui!</b>\n"
                    f"• Saldo: <code>${bal:,.2f}</code>\n"
                    f"• Risk per Posisi: <code>{rk:.2f}%</code> (<code>${bal * rk / 100.0:,.2f}</code>)",
                    reply_markup=self._back_menu_keyboard(),
                )
                return {"handled": True, "action": "risk_updated", "balance": bal, "risk_pct": rk}

            if cmd == "/on":
                await self._scanner.set_enabled(True, notify_telegram=False)
                txt, kb = self._build_main_menu()
                await self._send(chat_id, txt, reply_markup=kb)
                return {"handled": True, "action": "scanner_on"}

            if cmd == "/off":
                await self._scanner.set_enabled(False, notify_telegram=False)
                txt, kb = self._build_main_menu()
                await self._send(chat_id, txt, reply_markup=kb)
                return {"handled": True, "action": "scanner_off"}

            # Friendly fallback: show main menu on unrecognized text
            txt, kb = self._build_main_menu()
            await self._send(chat_id, txt, reply_markup=kb)
            return {"handled": True, "action": "menu_fallback"}
        except (MarketDataError, ValueError) as exc:
            detail = getattr(exc, "detail", str(exc))
            await self._send(
                chat_id,
                f"⚠️ <b>Input / Data error:</b>\n<code>{_esc(detail)}</code>",
                reply_markup=self._back_menu_keyboard(),
            )
            return {"handled": True, "error": detail}

    async def _poll_loop(self) -> None:
        """Background Telegram `getUpdates` long-polling loop (self-healing, anti-freeze)."""
        # Ensure any previous webhook is cleared so getUpdates works immediately
        try:
            await self._tg_call("deleteWebhook", {"drop_pending_updates": False})
        except Exception:
            pass

        while self._running:
            try:
                res = await self._tg_call(
                    "getUpdates",
                    {
                        "offset": self._offset,
                        "timeout": self._poll_timeout_sec,
                        "allowed_updates": ["message", "callback_query"],
                    },
                )
                if not res.get("ok"):
                    self._last_error = str(res.get("description") or "getUpdates failed")
                    await asyncio.sleep(5.0)
                    continue

                self._last_error = None
                updates = res.get("result") or []
                for upd in updates:
                    upd_id = int(upd.get("update_id") or 0)
                    if upd_id >= self._offset:
                        self._offset = upd_id + 1
                    try:
                        await self.process_update(upd)
                    except Exception as exc:  # pragma: no cover - per-update guard
                        self._last_error = f"{exc.__class__.__name__}: {exc}"
            except asyncio.CancelledError:
                break
            except Exception as exc:  # pragma: no cover - defensive loop guard
                self._last_error = f"{exc.__class__.__name__}: {exc}"
                await asyncio.sleep(5.0)


telegram_remote_bot = TelegramRemoteBot(scanner=auto_scanner, service=market_service)
