"""Lightweight SQLite + CSV Trade Journal for long-term quantitative evaluation.

Pure Python standard library (`sqlite3`, `csv`, `io`, `datetime`, `pathlib`, `threading`)
with zero external dependencies so Railway RAM stays minimal.
"""

from __future__ import annotations

import csv
import io
import os
import sqlite3
import tempfile
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

WIB_TZ = timezone(timedelta(hours=7))

CSV_COLUMNS: tuple[str, ...] = (
    "trade_id",
    "symbol",
    "timeframe",
    "direction",
    "entry_mode",
    "decision",
    "opened_wib",
    "hour_wib",
    "closed_wib",
    "duration_sec",
    "entry_price",
    "initial_sl",
    "tp1",
    "tp2",
    "tp_max",
    "exit_price",
    "sl_dist",
    "tp1_dist",
    "sl_to_tp1_ratio",
    "mae_adverse",
    "mfe_peak",
    "points_result",
    "outcome",
    "is_win",
    "regime_mode",
    "confidence_pct",
    "composite_score",
    "kalman_state",
    "kalman_vel_atr",
    "garch_regime",
    "kde_wall_price",
    "kde_wall_score",
    "prob_tp1_pct",
    "prob_sl_pct",
    "anchor_source",
    "sl_source",
)


def _wib_dt(ts: float) -> datetime:
    return datetime.fromtimestamp(float(ts), tz=timezone.utc).astimezone(WIB_TZ)


def _format_wib(ts: float) -> str:
    return _wib_dt(ts).strftime("%Y-%m-%d %H:%M:%S WIB")


def _safe_float(val: Any, default: float | None = None) -> float | None:
    if val is None or val == "":
        return default
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def resolve_default_journal_db_path() -> tuple[Path, bool]:
    """Resolve SQLite path:
    1. `TRADE_JOURNAL_DB_PATH` env var if explicitly set.
    2. `/data/trade_journal.db` if `/data` (Railway Volume mount) exists and is writable.
    3. `<tempdir>/spot_market_trade_journal.db` fallback.

    Returns `(path, is_persistent_volume)`.
    """
    env_path = os.getenv("TRADE_JOURNAL_DB_PATH", "").strip()
    if env_path:
        p = Path(env_path)
        return p, not str(p).startswith(tempfile.gettempdir())

    data_dir = Path("/data")
    if data_dir.exists() and data_dir.is_dir() and os.access(data_dir, os.W_OK):
        return data_dir / "trade_journal.db", True

    return Path(tempfile.gettempdir()) / "spot_market_trade_journal.db", False


_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS trades (
    trade_id TEXT PRIMARY KEY,
    symbol TEXT NOT NULL,
    timeframe TEXT NOT NULL,
    direction TEXT NOT NULL,
    entry_mode TEXT NOT NULL,
    decision TEXT NOT NULL,
    opened_at REAL NOT NULL,
    opened_wib TEXT NOT NULL,
    hour_wib INTEGER NOT NULL,
    closed_at REAL NOT NULL,
    closed_wib TEXT NOT NULL,
    duration_sec REAL NOT NULL,
    entry_price REAL NOT NULL,
    initial_sl REAL NOT NULL,
    tp1 REAL NOT NULL,
    tp2 REAL NOT NULL,
    tp_max REAL NOT NULL,
    exit_price REAL NOT NULL,
    sl_dist REAL NOT NULL,
    tp1_dist REAL NOT NULL,
    sl_to_tp1_ratio REAL,
    mae_adverse REAL NOT NULL,
    mfe_peak REAL NOT NULL,
    points_result REAL NOT NULL,
    outcome TEXT NOT NULL,
    is_win INTEGER NOT NULL,
    regime_mode TEXT,
    confidence_pct REAL,
    composite_score REAL,
    kalman_state TEXT,
    kalman_vel_atr REAL,
    garch_regime TEXT,
    kde_wall_price REAL,
    kde_wall_score REAL,
    prob_tp1_pct REAL,
    prob_sl_pct REAL,
    anchor_source TEXT,
    sl_source TEXT
);
CREATE INDEX IF NOT EXISTS idx_trades_closed_at ON trades(closed_at DESC);
CREATE INDEX IF NOT EXISTS idx_trades_symbol ON trades(symbol, closed_at DESC);
"""


class TradeJournalStore:
    """Thread-safe SQLite store for closed live trades + quant entry context."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        self._lock = threading.Lock()
        self._mem_conn: sqlite3.Connection | None = None
        if db_path is None:
            resolved, is_persistent = resolve_default_journal_db_path()
            self._db_path: str = str(resolved)
            self._is_persistent_volume = is_persistent
        elif str(db_path) == ":memory:":
            self._db_path = ":memory:"
            self._is_persistent_volume = False
        else:
            p = Path(db_path)
            self._db_path = str(p)
            self._is_persistent_volume = not str(p).startswith(tempfile.gettempdir())

        self._init_db()

    @property
    def db_path(self) -> str:
        return self._db_path

    @property
    def is_persistent_volume(self) -> bool:
        return self._is_persistent_volume

    def _connect(self) -> sqlite3.Connection:
        if self._db_path == ":memory:":
            if self._mem_conn is None:
                self._mem_conn = sqlite3.connect(":memory:", check_same_thread=False)
                self._mem_conn.row_factory = sqlite3.Row
            return self._mem_conn
        parent = Path(self._db_path).parent
        parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self._db_path, timeout=5.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _close_if_needed(self, conn: sqlite3.Connection) -> None:
        if self._db_path != ":memory:":
            conn.close()

    def _init_db(self) -> None:
        with self._lock:
            conn = self._connect()
            try:
                if self._db_path != ":memory:":
                    conn.execute("PRAGMA journal_mode=WAL;")
                    conn.execute("PRAGMA synchronous=NORMAL;")
                conn.executescript(_SCHEMA_SQL)
                conn.commit()
            finally:
                self._close_if_needed(conn)

    def log_closed_trade(self, record: dict[str, Any]) -> bool:
        """Persist a closed live trade into SQLite.

        Skips `CANCEL_*` and `MANUAL_CANCEL` outcomes so WR/PnL metrics reflect
        real executed trades only. Idempotent on `trade_id` (INSERT OR REPLACE).
        """
        outcome = str(record.get("outcome") or "").strip().upper()
        if not outcome or outcome.startswith("CANCEL") or outcome == "MANUAL_CANCEL":
            return False

        trade_id = str(record.get("id") or record.get("trade_id") or "").strip()
        if not trade_id:
            trade_id = f"{record.get('symbol', 'UNK')}-{record.get('timeframe', 'M15')}-{int(record.get('closed_at') or 0)}"

        symbol = str(record.get("symbol") or "").strip().upper()
        timeframe = str(record.get("timeframe") or "M15").strip().upper()
        direction = str(record.get("direction") or "").strip().upper()
        entry_mode = str(record.get("entry_mode") or "NOW").strip().upper()
        decision = str(record.get("decision") or "").strip().upper()

        opened_at = float(record.get("filled_at") or record.get("opened_at") or 0.0)
        closed_at = float(record.get("closed_at") or opened_at)
        duration_sec = round(max(0.0, closed_at - opened_at), 2)
        opened_dt = _wib_dt(opened_at) if opened_at > 0 else _wib_dt(closed_at)
        opened_wib = opened_dt.strftime("%Y-%m-%d %H:%M:%S WIB")
        hour_wib = int(opened_dt.hour)
        closed_wib = _format_wib(closed_at) if closed_at > 0 else opened_wib

        entry_price = float(record.get("entry_price") or 0.0)
        initial_sl = float(record.get("initial_sl") or entry_price)
        tp1 = float(record.get("tp1") or entry_price)
        tp2 = float(record.get("tp2") or tp1)
        tp_max = float(record.get("tp_max") or tp2)
        exit_price = float(record.get("exit_price") or entry_price)
        points_result = float(record.get("points_result") or 0.0)

        sl_dist = round(abs(entry_price - initial_sl), 6)
        tp1_dist = round(abs(tp1 - entry_price), 6)
        sl_to_tp1_ratio = round(sl_dist / tp1_dist, 4) if tp1_dist > 1e-9 else None

        is_long = direction == "LONG"
        if record.get("mae_adverse") is not None:
            mae_adverse = round(max(0.0, float(record["mae_adverse"])), 6)
        else:
            adv_px = _safe_float(record.get("max_adverse_price"), entry_price)
            mae_adverse = round(
                max(0.0, (entry_price - adv_px) if is_long else (adv_px - entry_price)),
                6,
            )

        if record.get("mfe_peak") is not None:
            mfe_peak = round(max(0.0, float(record["mfe_peak"])), 6)
        else:
            pk_px = _safe_float(record.get("peak_price"), entry_price)
            mfe_peak = round(
                max(0.0, (pk_px - entry_price) if is_long else (entry_price - pk_px)),
                6,
            )

        if outcome == "SL_HIT":
            is_win = 0
        elif outcome in {"TP_MAX_HIT", "PROFIT_LOCK_HIT", "BE_HIT"}:
            is_win = 1 if points_result >= 0.0 else 0
        else:
            is_win = 1 if points_result > 0.0 else 0

        meta = record.get("entry_quant_meta") or {}
        row = (
            trade_id,
            symbol,
            timeframe,
            direction,
            entry_mode,
            decision,
            opened_at,
            opened_wib,
            hour_wib,
            closed_at,
            closed_wib,
            duration_sec,
            entry_price,
            initial_sl,
            tp1,
            tp2,
            tp_max,
            exit_price,
            sl_dist,
            tp1_dist,
            sl_to_tp1_ratio,
            mae_adverse,
            mfe_peak,
            points_result,
            outcome,
            is_win,
            meta.get("regime_mode"),
            _safe_float(meta.get("confidence_pct")),
            _safe_float(meta.get("composite_score")),
            meta.get("kalman_state"),
            _safe_float(meta.get("kalman_vel_atr")),
            meta.get("garch_regime"),
            _safe_float(meta.get("kde_wall_price")),
            _safe_float(meta.get("kde_wall_score")),
            _safe_float(meta.get("prob_tp1_pct")),
            _safe_float(meta.get("prob_sl_pct")),
            meta.get("anchor_source"),
            meta.get("sl_source"),
        )

        sql = """
        INSERT OR REPLACE INTO trades (
            trade_id, symbol, timeframe, direction, entry_mode, decision,
            opened_at, opened_wib, hour_wib, closed_at, closed_wib, duration_sec,
            entry_price, initial_sl, tp1, tp2, tp_max, exit_price,
            sl_dist, tp1_dist, sl_to_tp1_ratio, mae_adverse, mfe_peak,
            points_result, outcome, is_win,
            regime_mode, confidence_pct, composite_score,
            kalman_state, kalman_vel_atr, garch_regime,
            kde_wall_price, kde_wall_score, prob_tp1_pct, prob_sl_pct,
            anchor_source, sl_source
        ) VALUES (
            ?, ?, ?, ?, ?, ?,
            ?, ?, ?, ?, ?, ?,
            ?, ?, ?, ?, ?, ?,
            ?, ?, ?, ?, ?,
            ?, ?, ?,
            ?, ?, ?,
            ?, ?, ?,
            ?, ?, ?, ?,
            ?, ?
        )
        """
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(sql, row)
                conn.commit()
            finally:
                self._close_if_needed(conn)
        return True

    def _fetch_rows(self, symbol: str | None = None, limit: int | None = None) -> list[dict[str, Any]]:
        norm_sym = str(symbol).strip().upper() if symbol else None
        clauses: list[str] = []
        params: list[Any] = []
        if norm_sym:
            clauses.append("symbol = ?")
            params.append(norm_sym)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        limit_sql = f"LIMIT {int(limit)}" if limit is not None and int(limit) > 0 else ""
        query = f"SELECT * FROM trades {where_sql} ORDER BY closed_at DESC {limit_sql}"
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(query, params).fetchall()
                return [dict(r) for r in rows]
            finally:
                self._close_if_needed(conn)

    def query_summary(
        self,
        symbol: str | None = None,
        limit: int = 100,
    ) -> dict[str, Any]:
        """Return quantitative performance summary broken down by symbol, WIB hour, regime, and outcome."""
        norm_sym = str(symbol).strip().upper() if symbol else None
        safe_limit = max(1, min(int(limit), 1000))
        all_rows = self._fetch_rows(symbol=norm_sym, limit=None)
        total = len(all_rows)
        wins = sum(1 for r in all_rows if int(r.get("is_win") or 0) == 1)
        losses = total - wins
        wr = round((wins / total) * 100.0, 2) if total > 0 else 0.0

        ratios = [float(r["sl_to_tp1_ratio"]) for r in all_rows if r.get("sl_to_tp1_ratio") is not None]
        avg_dur_min = round(
            (sum(float(r.get("duration_sec") or 0.0) for r in all_rows) / total) / 60.0, 2
        ) if total > 0 else 0.0
        avg_ratio = round(sum(ratios) / len(ratios), 3) if ratios else None
        avg_mae = round(
            sum(float(r.get("mae_adverse") or 0.0) for r in all_rows) / total, 5
        ) if total > 0 else 0.0
        avg_mfe = round(
            sum(float(r.get("mfe_peak") or 0.0) for r in all_rows) / total, 5
        ) if total > 0 else 0.0

        by_symbol: dict[str, dict[str, Any]] = {}
        by_hour: dict[str, dict[str, Any]] = {}
        by_regime: dict[str, dict[str, Any]] = {}
        by_outcome: dict[str, int] = {}

        for r in all_rows:
            sym = str(r["symbol"])
            is_w = int(r.get("is_win") or 0)
            pts = float(r.get("points_result") or 0.0)
            mae = float(r.get("mae_adverse") or 0.0)
            mfe = float(r.get("mfe_peak") or 0.0)
            ratio = _safe_float(r.get("sl_to_tp1_ratio"))
            outcome = str(r.get("outcome") or "UNKNOWN")
            hour_key = f"{int(r.get('hour_wib') or 0):02d}:00 WIB"
            regime_key = str(r.get("regime_mode") or "UNKNOWN")

            by_outcome[outcome] = by_outcome.get(outcome, 0) + 1

            sb = by_symbol.setdefault(
                sym,
                {
                    "trades": 0,
                    "wins": 0,
                    "losses": 0,
                    "net_points": 0.0,
                    "_mae_sum": 0.0,
                    "_mfe_sum": 0.0,
                    "_ratio_sum": 0.0,
                    "_ratio_cnt": 0,
                },
            )
            sb["trades"] += 1
            sb["wins"] += is_w
            sb["losses"] += 1 - is_w
            sb["net_points"] += pts
            sb["_mae_sum"] += mae
            sb["_mfe_sum"] += mfe
            if ratio is not None:
                sb["_ratio_sum"] += ratio
                sb["_ratio_cnt"] += 1

            hb = by_hour.setdefault(
                hour_key, {"trades": 0, "wins": 0, "losses": 0, "net_points": 0.0}
            )
            hb["trades"] += 1
            hb["wins"] += is_w
            hb["losses"] += 1 - is_w
            hb["net_points"] += pts

            rb = by_regime.setdefault(
                regime_key, {"trades": 0, "wins": 0, "losses": 0, "net_points": 0.0}
            )
            rb["trades"] += 1
            rb["wins"] += is_w
            rb["losses"] += 1 - is_w
            rb["net_points"] += pts

        clean_by_symbol: dict[str, dict[str, Any]] = {}
        for sym in sorted(by_symbol.keys()):
            sb = by_symbol[sym]
            t = sb["trades"]
            clean_by_symbol[sym] = {
                "trades": t,
                "wins": sb["wins"],
                "losses": sb["losses"],
                "win_rate_pct": round((sb["wins"] / t) * 100.0, 2) if t else 0.0,
                "net_points": round(sb["net_points"], 5),
                "avg_mae_adverse": round(sb["_mae_sum"] / t, 5) if t else 0.0,
                "avg_mfe_peak": round(sb["_mfe_sum"] / t, 5) if t else 0.0,
                "avg_sl_to_tp1_ratio": round(sb["_ratio_sum"] / sb["_ratio_cnt"], 3)
                if sb["_ratio_cnt"]
                else None,
            }

        clean_by_hour: dict[str, dict[str, Any]] = {}
        for hk in sorted(by_hour.keys()):
            hb = by_hour[hk]
            t = hb["trades"]
            clean_by_hour[hk] = {
                "trades": t,
                "wins": hb["wins"],
                "losses": hb["losses"],
                "win_rate_pct": round((hb["wins"] / t) * 100.0, 2) if t else 0.0,
                "net_points": round(hb["net_points"], 5),
            }

        clean_by_regime: dict[str, dict[str, Any]] = {}
        for rk in sorted(by_regime.keys()):
            rb = by_regime[rk]
            t = rb["trades"]
            clean_by_regime[rk] = {
                "trades": t,
                "wins": rb["wins"],
                "losses": rb["losses"],
                "win_rate_pct": round((rb["wins"] / t) * 100.0, 2) if t else 0.0,
                "net_points": round(rb["net_points"], 5),
            }

        return {
            "storage": {
                "db_path": self._db_path,
                "is_persistent_volume": self._is_persistent_volume,
                "volume_hint": (
                    "Persistent volume active (/data)."
                    if self._is_persistent_volume
                    else "Using ephemeral /tmp storage — mount a Railway Volume at /data to retain journal across deploys."
                ),
            },
            "filter_symbol": norm_sym,
            "total_trades": total,
            "wins": wins,
            "losses": losses,
            "win_rate_pct": wr,
            "avg_duration_min": avg_dur_min,
            "avg_sl_to_tp1_ratio": avg_ratio,
            "avg_mae_adverse": avg_mae,
            "avg_mfe_peak": avg_mfe,
            "by_symbol": clean_by_symbol,
            "by_hour_wib": clean_by_hour,
            "by_regime": clean_by_regime,
            "by_outcome": by_outcome,
            "recent_trades": all_rows[:safe_limit],
        }

    def export_csv(self, symbol: str | None = None, limit: int = 1000) -> str:
        """Export recorded trades as RFC-4180 CSV text for Excel / Google Sheets / pandas."""
        norm_sym = str(symbol).strip().upper() if symbol else None
        safe_limit = max(1, min(int(limit), 10000))
        rows = self._fetch_rows(symbol=norm_sym, limit=safe_limit)
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=list(CSV_COLUMNS), extrasaction="ignore")
        writer.writeheader()
        for r in rows:
            writer.writerow({col: r.get(col, "") for col in CSV_COLUMNS})
        return buf.getvalue()
