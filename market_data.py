"""Async market data clients for Swissquote, Twelve Data, and Binance Public APIs."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
import time
from typing import Any

try:
    from zoneinfo import ZoneInfo, ZoneInfoNotFoundError
except ImportError:  # pragma: no cover
    ZoneInfo = None  # type: ignore[assignment]
    ZoneInfoNotFoundError = Exception  # type: ignore[assignment,misc]

import httpx

from config import (
    BINANCE_REST_URLS,
    CACHE_TTL_SECONDS,
    SWISSQUOTE_BASE_URL,
    SYMBOLS,
    TIMEFRAME_CACHE_TTL_SECONDS,
    TIMEFRAMES,
    TWELVEDATA_BASE_URL,
    get_twelvedata_api_keys,
    normalize_symbol,
    normalize_timeframe,
)
from quant_engine import (
    compute_correlation_matrix,
    compute_position_sizing,
    compute_quant_analysis,
    run_walk_forward_backtest,
)

_PREFERRED_SPREAD_PROFILES: tuple[str, ...] = ("prime", "elite", "premium", "standard")
_INTRADAY_TIMEFRAMES: frozenset[str] = frozenset({"M1", "M5", "M15", "H1"})
_DEAD_FLAT_EPS: dict[str, float] = {
    "XAUUSD": 0.15,
    "EURUSD": 0.00003,
    "GBPUSD": 0.00003,
    "USDJPY": 0.003,
}

try:
    _NY_TZ = ZoneInfo("America/New_York") if ZoneInfo is not None else None
except ZoneInfoNotFoundError:  # pragma: no cover - minimal Docker image without tzdata
    _NY_TZ = None


class MarketDataError(Exception):
    """Raised when an upstream market data provider cannot fulfill a request."""

    def __init__(self, detail: str, status_code: int = 502) -> None:
        super().__init__(detail)
        self.detail = detail
        self.status_code = status_code


def _iso_from_ms(timestamp_ms: int) -> str:
    return (
        datetime.fromtimestamp(timestamp_ms / 1000.0, tz=timezone.utc)
        .isoformat(timespec="milliseconds")
        .replace("+00:00", "Z")
    )


def _to_ny_datetime(ts: int) -> datetime:
    """Convert Unix epoch seconds to America/New_York local time (DST-aware with pure-Python fallback)."""
    utc_dt = datetime.fromtimestamp(ts, tz=timezone.utc)
    if _NY_TZ is not None:
        return utc_dt.astimezone(_NY_TZ)

    # Pure-Python US Eastern DST fallback (2nd Sunday of March 07:00 UTC -> 1st Sunday of Nov 06:00 UTC)
    year = utc_dt.year
    mar1 = datetime(year, 3, 1, tzinfo=timezone.utc)
    dst_start = mar1 + timedelta(days=(6 - mar1.weekday()) % 7 + 7, hours=7)
    nov1 = datetime(year, 11, 1, tzinfo=timezone.utc)
    dst_end = nov1 + timedelta(days=(6 - nov1.weekday()) % 7, hours=6)
    offset_hours = -4 if dst_start <= utc_dt < dst_end else -5
    return utc_dt.astimezone(timezone(timedelta(hours=offset_hours)))


def _parse_twelvedata_datetime(raw_dt: str) -> int:
    """Parse Twelve Data UTC datetime string into Unix epoch seconds."""
    text = str(raw_dt).strip()
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d"):
        try:
            dt = datetime.strptime(text, fmt).replace(tzinfo=timezone.utc)
            return int(dt.timestamp())
        except ValueError:
            continue
    # ISO 8601 fallback
    iso_text = text.replace("Z", "+00:00")
    dt = datetime.fromisoformat(iso_text)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return int(dt.astimezone(timezone.utc).timestamp())


def _is_fx_market_closed(
    symbol: str,
    ts: int,
    timeframe: str = "M15",
) -> tuple[bool, str | None]:
    """Return (is_closed, reason) for Spot FX/Gold weekend and daily rollover closures (America/New_York).

    - BTCUSD trades 24/7 (never closed).
    - D1 bars: Saturday & Sunday are dropped.
    - Weekend closure (DST-aware via America/New_York):
      - Spot FX (EURUSD, GBPUSD, USDJPY): Fri 17:00 NY -> Sun 17:00 NY.
      - Spot Gold (XAUUSD): Fri 17:00 NY -> Sun 18:00 NY.
    - Daily rollover/maintenance break (intraday M1/M5/M15/H1 and LIVE):
      - Spot Gold (XAUUSD): Mon-Thu 17:00-18:00 NY (22:00-23:00 UTC EST / 21:00-22:00 UTC EDT).
    """
    sym = symbol.upper()
    if sym == "BTCUSD":
        return False, None

    if timeframe == "D1":
        utc_dt = datetime.fromtimestamp(ts, tz=timezone.utc)
        if utc_dt.weekday() in (5, 6):
            return True, "Weekend market closure"
        return False, None

    ny_dt = _to_ny_datetime(ts)
    wd = ny_dt.weekday()  # Mon=0 .. Fri=4, Sat=5, Sun=6
    hour = ny_dt.hour

    # Weekend closure
    if wd == 5:
        return True, "Weekend market closure"
    if wd == 4 and hour >= 17:
        return True, "Weekend market closure"
    if wd == 6:
        reopen_hour = 18 if sym == "XAUUSD" else 17
        if hour < reopen_hour:
            return True, "Weekend market closure"

    # Spot Gold daily 1-hour rollover/maintenance break (17:00-18:00 NY, Mon-Thu)
    if sym == "XAUUSD" and (timeframe in _INTRADAY_TIMEFRAMES or timeframe == "LIVE"):
        if wd in (0, 1, 2, 3) and hour == 17:
            return True, "Daily Spot Gold rollover break (17:00–18:00 NY)"

    return False, None


def _is_fx_weekend_closed(ts: int, timeframe: str, symbol: str = "EURUSD") -> bool:
    """Backward-compatible helper returning True when timestamp falls inside closed Spot FX/Gold hours."""
    closed, _ = _is_fx_market_closed(symbol=symbol, ts=ts, timeframe=timeframe)
    return closed


def _filter_closed_flat_bars(
    candles: list[dict[str, Any]],
    timeframe: str = "M15",
    preserve_last_live: bool = True,
    symbol: str = "EURUSD",
) -> list[dict[str, Any]]:
    """Filter closed-market bars, zero-range flat bars, and dead-feed flat streaks for FX/XAUUSD.

    - Removes DST-aware weekend closure bars (Fri 17:00 NY – Sun 17:00/18:00 NY, Sat/Sun on D1).
    - Removes Spot Gold (XAUUSD) daily 1-hour maintenance/rollover break bars (17:00–18:00 NY)
      on intraday timeframes (M1, M5, M15, H1).
    - Removes zero-range flat bars (`high == low`), except optionally the very last currently
      forming live candle when the market is open (`preserve_last_live=True`).
    - Removes streaks of >=3 consecutive ultra-flat dead-market bars (holidays / feed freeze)
      on intraday timeframes where bar range <= sub-spread epsilon.
    - Never applied to 24/7 crypto symbols like BTCUSD.
    """
    if not candles:
        return candles

    sym = symbol.upper()
    if sym == "BTCUSD":
        return candles

    last_idx = len(candles) - 1
    stage1: list[dict[str, Any]] = []
    for idx, c in enumerate(candles):
        closed, _ = _is_fx_market_closed(sym, int(c["time"]), timeframe)
        if closed:
            continue
        is_flat = abs(float(c["high"]) - float(c["low"])) <= 1e-9
        if is_flat and not (preserve_last_live and idx == last_idx):
            continue
        stage1.append(c)

    if not stage1:
        return candles

    # Drop >=3 consecutive micro-flat dead-market bars (e.g. weekday holidays / paused feed)
    dead_eps = _DEAD_FLAT_EPS.get(sym)
    if dead_eps is not None and timeframe in _INTRADAY_TIMEFRAMES and len(stage1) >= 3:
        keep = [True] * len(stage1)
        run_start = 0
        n = len(stage1)
        while run_start < n:
            if (float(stage1[run_start]["high"]) - float(stage1[run_start]["low"])) <= dead_eps:
                run_end = run_start + 1
                while (
                    run_end < n
                    and (float(stage1[run_end]["high"]) - float(stage1[run_end]["low"])) <= dead_eps
                ):
                    run_end += 1
                if (run_end - run_start) >= 3:
                    for k in range(run_start, run_end):
                        keep[k] = False
                run_start = run_end
            else:
                run_start += 1
        cleaned = [bar for bar, ok in zip(stage1, keep) if ok]
        return cleaned if cleaned else stage1

    return stage1


def parse_swissquote_payload(payload: Any, symbol: str, decimals: int) -> dict[str, Any]:
    """Parse Swissquote bboquotes JSON payload into a normalized quote dict."""
    if not isinstance(payload, list) or not payload:
        raise MarketDataError(f"Swissquote returned empty payload for {symbol}.")

    chosen_entry: dict[str, Any] | None = None
    for entry in payload:
        if (
            isinstance(entry, dict)
            and isinstance(entry.get("topo"), dict)
            and entry["topo"].get("platform") == "SwissquoteLtd"
            and entry.get("spreadProfilePrices")
        ):
            chosen_entry = entry
            break

    if chosen_entry is None:
        for entry in payload:
            if isinstance(entry, dict) and entry.get("spreadProfilePrices"):
                chosen_entry = entry
                break

    if chosen_entry is None:
        raise MarketDataError(
            f"Swissquote response for {symbol} did not contain spreadProfilePrices."
        )

    profiles = chosen_entry.get("spreadProfilePrices") or []
    valid_profiles: list[dict[str, Any]] = []
    for p in profiles:
        if not isinstance(p, dict):
            continue
        try:
            bid_val = float(p["bid"])
            ask_val = float(p["ask"])
        except (KeyError, TypeError, ValueError):
            continue
        if bid_val > 0 and ask_val > 0:
            valid_profiles.append(
                {
                    "spreadProfile": str(p.get("spreadProfile", "unknown")),
                    "bid": bid_val,
                    "ask": ask_val,
                }
            )

    if not valid_profiles:
        raise MarketDataError(
            f"Swissquote response for {symbol} had no valid positive bid/ask quotes."
        )

    selected_profile: dict[str, Any] | None = None
    for preferred in _PREFERRED_SPREAD_PROFILES:
        for vp in valid_profiles:
            if vp["spreadProfile"].lower() == preferred:
                selected_profile = vp
                break
        if selected_profile is not None:
            break

    if selected_profile is None:
        selected_profile = valid_profiles[0]

    bid = selected_profile["bid"]
    ask = selected_profile["ask"]
    mid = round((bid + ask) / 2.0, 6)
    spread = round(ask - bid, 6)

    raw_ts = chosen_entry.get("ts")
    try:
        timestamp_ms = int(raw_ts) if raw_ts is not None else int(time.time() * 1000)
    except (TypeError, ValueError):
        timestamp_ms = int(time.time() * 1000)

    quote_ts_sec = timestamp_ms // 1000
    market_closed, closed_reason = _is_fx_market_closed(
        symbol=symbol, ts=quote_ts_sec, timeframe="LIVE"
    )

    return {
        "symbol": symbol,
        "bid": bid,
        "ask": ask,
        "mid": mid,
        "price": mid,
        "spread": spread,
        "spread_profile": selected_profile["spreadProfile"],
        "decimals": decimals,
        "source": "Swissquote Public Feed (Spot)",
        "timestamp_ms": timestamp_ms,
        "timestamp_iso": _iso_from_ms(timestamp_ms),
        "market_closed": market_closed,
        "market_status": "CLOSED" if market_closed else "OPEN",
        "market_closed_reason": closed_reason,
    }


class MarketDataService:
    """Service coordinating live quotes, OHLC candles, 45s caching, and live sync."""

    def __init__(
        self,
        http_client: httpx.AsyncClient | None = None,
        cache_ttl: float = CACHE_TTL_SECONDS,
    ) -> None:
        self._external_client = http_client
        self._owned_client: httpx.AsyncClient | None = None
        self.cache_ttl = float(cache_ttl)
        self._candle_cache: dict[tuple[str, str, int | None], dict[str, Any]] = {}
        self._rt_bar_cache: dict[tuple[str, str], dict[str, Any]] = {}
        self._cache_locks: dict[tuple[str, str, int | None], asyncio.Lock] = {}
        self._td_key_cooldowns: dict[str, float] = {}

    def _get_client(self) -> httpx.AsyncClient:
        if self._external_client is not None:
            return self._external_client
        if self._owned_client is None or self._owned_client.is_closed:
            self._owned_client = httpx.AsyncClient(
                timeout=httpx.Timeout(12.0),
                headers={"User-Agent": "spot-market-chart-mcp/1.0"},
                follow_redirects=True,
            )
        return self._owned_client

    async def close(self) -> None:
        if self._owned_client is not None and not self._owned_client.is_closed:
            await self._owned_client.aclose()
            self._owned_client = None

    def _lock_for(self, key: tuple[str, str, int | None]) -> asyncio.Lock:
        lock = self._cache_locks.get(key)
        if lock is None:
            lock = asyncio.Lock()
            self._cache_locks[key] = lock
        return lock

    async def _fetch_swissquote_price(self, symbol: str) -> dict[str, Any]:
        cfg = SYMBOLS[symbol]
        base, quote = cfg["swissquote_pair"]
        url = f"{SWISSQUOTE_BASE_URL}/{base}/{quote}"
        client = self._get_client()
        try:
            resp = await client.get(url)
        except httpx.HTTPError as exc:
            raise MarketDataError(
                f"Swissquote request failed for {symbol}: {exc.__class__.__name__}"
            ) from exc

        if resp.status_code != 200:
            raise MarketDataError(
                f"Swissquote returned HTTP {resp.status_code} for {symbol}.",
                status_code=502,
            )

        try:
            payload = resp.json()
        except ValueError as exc:
            raise MarketDataError(
                f"Swissquote returned invalid JSON for {symbol}."
            ) from exc

        parsed = parse_swissquote_payload(payload, symbol=symbol, decimals=cfg["decimals"])

        # For live production requests (no injected mock client), also check current UTC clock
        # for scheduled rollover/weekend closure and >180s stale feed freezes (e.g. bank holidays).
        if self._external_client is None and not parsed["market_closed"]:
            now_sec = int(time.time())
            now_closed, now_reason = _is_fx_market_closed(
                symbol=symbol, ts=now_sec, timeframe="LIVE"
            )
            if now_closed:
                parsed["market_closed"] = True
                parsed["market_status"] = "CLOSED"
                parsed["market_closed_reason"] = now_reason
            else:
                quote_age_sec = now_sec - (parsed["timestamp_ms"] // 1000)
                if quote_age_sec > 180:
                    parsed["market_closed"] = True
                    parsed["market_status"] = "CLOSED"
                    parsed["market_closed_reason"] = (
                        f"Market feed paused (last tick {int(quote_age_sec // 60)}m ago)"
                    )

        return parsed

    async def _binance_get(
        self, path: str, params: dict[str, Any]
    ) -> tuple[Any, str]:
        client = self._get_client()
        errors: list[str] = []
        for host in BINANCE_REST_URLS:
            url = f"{host}{path}"
            try:
                resp = await client.get(url, params=params)
            except httpx.HTTPError as exc:
                errors.append(f"{host}: {exc.__class__.__name__}")
                continue
            if resp.status_code == 200:
                try:
                    return resp.json(), host
                except ValueError:
                    errors.append(f"{host}: invalid JSON")
                    continue
            errors.append(f"{host}: HTTP {resp.status_code}")

        raise MarketDataError(
            f"All Binance Public API endpoints failed ({'; '.join(errors)}).",
            status_code=502,
        )

    async def _fetch_binance_price(self, symbol: str) -> dict[str, Any]:
        cfg = SYMBOLS[symbol]
        binance_symbol = cfg["binance_symbol"]
        data, host = await self._binance_get(
            "/api/v3/ticker/bookTicker", {"symbol": binance_symbol}
        )
        try:
            bid = float(data["bidPrice"])
            ask = float(data["askPrice"])
        except (KeyError, TypeError, ValueError) as exc:
            raise MarketDataError(
                f"Binance bookTicker returned malformed quote for {symbol}."
            ) from exc

        mid = round((bid + ask) / 2.0, 6)
        spread = round(ask - bid, 6)
        timestamp_ms = int(time.time() * 1000)

        return {
            "symbol": symbol,
            "bid": bid,
            "ask": ask,
            "mid": mid,
            "price": mid,
            "spread": spread,
            "spread_profile": "bookTicker",
            "decimals": cfg["decimals"],
            "source": f"Binance Public API ({host.replace('https://', '')})",
            "timestamp_ms": timestamp_ms,
            "timestamp_iso": _iso_from_ms(timestamp_ms),
        }

    async def _fetch_binance_candles(
        self,
        symbol: str,
        timeframe: str,
        count: int,
        before: int | None = None,
    ) -> dict[str, Any]:
        cfg = SYMBOLS[symbol]
        tf_cfg = TIMEFRAMES[timeframe]
        target = min(max(int(count), 1), 5000)

        by_time: dict[int, dict[str, Any]] = {}
        cursor_end_ms: int | None = ((int(before) - 1) * 1000) if before is not None else None
        last_host = "data-api.binance.vision"
        pages = 0
        max_pages = 5

        while len(by_time) < target and pages < max_pages:
            remaining = target - len(by_time)
            page_limit = min(remaining, 1000)
            params: dict[str, Any] = {
                "symbol": cfg["binance_symbol"],
                "interval": tf_cfg["binance"],
                "limit": page_limit,
            }
            if cursor_end_ms is not None:
                params["endTime"] = cursor_end_ms

            raw_klines, host = await self._binance_get("/api/v3/klines", params)
            last_host = host
            if not isinstance(raw_klines, list):
                raise MarketDataError(
                    f"Binance klines returned invalid format for {symbol}."
                )
            if not raw_klines:
                break

            oldest_ms: int | None = None
            added = 0
            for row in raw_klines:
                if not isinstance(row, (list, tuple)) or len(row) < 6:
                    continue
                try:
                    open_ms = int(row[0])
                    t = open_ms // 1000
                    if before is not None and t >= int(before):
                        continue
                    if oldest_ms is None or open_ms < oldest_ms:
                        oldest_ms = open_ms
                    if t not in by_time:
                        added += 1
                    by_time[t] = {
                        "time": t,
                        "open": float(row[1]),
                        "high": float(row[2]),
                        "low": float(row[3]),
                        "close": float(row[4]),
                        "volume": float(row[5]),
                    }
                except (TypeError, ValueError):
                    continue

            pages += 1
            if len(raw_klines) < page_limit or oldest_ms is None or added == 0:
                break
            cursor_end_ms = oldest_ms - 1

        candles = [by_time[t] for t in sorted(by_time.keys())][-target:]
        if not candles:
            if before is not None:
                return {
                    "symbol": symbol,
                    "timeframe": timeframe,
                    "count": 0,
                    "has_more": False,
                    "source": f"Binance Public API ({last_host.replace('https://', '')})",
                    "cached": False,
                    "cache_ttl_seconds": 0,
                    "synced_with_live": False,
                    "live_price": None,
                    "live_bid": None,
                    "live_ask": None,
                    "candles": [],
                }
            raise MarketDataError(f"Binance returned zero valid candles for {symbol}.")

        live_price = candles[-1]["close"]
        live_bid = None
        live_ask = None
        synced = False
        if before is None:
            try:
                quote = await self._fetch_binance_price(symbol)
                live_price = quote["mid"]
                live_bid = quote["bid"]
                live_ask = quote["ask"]
                synced = True
            except MarketDataError:
                synced = False

        has_volume = any(float(c.get("volume", 0.0)) > 0.0 for c in candles)
        return {
            "symbol": symbol,
            "timeframe": timeframe,
            "count": len(candles),
            "has_more": len(candles) >= min(target, 20),
            "has_volume": has_volume,
            "volume_type": "real" if has_volume else "none",
            "source": f"Binance Public API ({last_host.replace('https://', '')})",
            "cached": False,
            "cache_ttl_seconds": 0,
            "synced_with_live": synced,
            "live_price": live_price,
            "live_bid": live_bid,
            "live_ask": live_ask,
            "candles": candles,
        }

    def _effective_td_ttl(self, timeframe: str, before_key: int | None) -> float:
        """Return cache TTL: smart per-TF scaling in production (>=10s), exact self.cache_ttl in fast tests."""
        if before_key is not None:
            return 300.0
        if self.cache_ttl < 10.0:
            return self.cache_ttl
        return max(self.cache_ttl, float(TIMEFRAME_CACHE_TTL_SECONDS.get(timeframe, self.cache_ttl)))

    @staticmethod
    def _is_td_quota_error(status_code: int, message: str) -> bool:
        low = message.lower()
        return status_code == 429 or any(
            kw in low for kw in ("quota", "credit", "limit", "too many", "run out")
        )

    async def _fetch_twelvedata_candles(
        self,
        symbol: str,
        timeframe: str,
        count: int,
        before: int | None = None,
    ) -> dict[str, Any]:
        cfg = SYMBOLS[symbol]
        tf_cfg = TIMEFRAMES[timeframe]
        before_key = int(before) if before is not None else None
        cache_key = (symbol, timeframe, before_key)
        effective_ttl = self._effective_td_ttl(timeframe, before_key)
        now_mono = time.monotonic()

        required_buffer = max(int(count) + 120, int(count * 1.65))
        cached_entry = self._candle_cache.get(cache_key)
        cache_hit = (
            cached_entry is not None
            and (now_mono - cached_entry["fetched_at"]) < effective_ttl
            and (
                len(cached_entry["candles"]) >= count
                or cached_entry["fetched_outputsize"] >= 5000
                or cached_entry["fetched_outputsize"] >= required_buffer
            )
        )

        if not cache_hit:
            async with self._lock_for(cache_key):
                now_mono = time.monotonic()
                cached_entry = self._candle_cache.get(cache_key)
                if (
                    cached_entry is not None
                    and (now_mono - cached_entry["fetched_at"]) < effective_ttl
                    and (
                        len(cached_entry["candles"]) >= count
                        or cached_entry["fetched_outputsize"] >= 5000
                        or cached_entry["fetched_outputsize"] >= required_buffer
                    )
                ):
                    cache_hit = True
                else:
                    api_keys = get_twelvedata_api_keys()
                    if not api_keys:
                        raise MarketDataError(
                            "TWELVEDATA_API_KEY is not configured.",
                            status_code=503,
                        )

                    # Order keys: active keys first, cooled-down keys last (still tried as fallback)
                    now_m = time.monotonic()
                    ready_keys = [k for k in api_keys if self._td_key_cooldowns.get(k, 0.0) <= now_m]
                    cooled_keys = [k for k in api_keys if self._td_key_cooldowns.get(k, 0.0) > now_m]
                    ordered_keys = ready_keys + cooled_keys

                    # Fetch at least 1,000 raw bars on live requests (same 1 Twelve Data credit!)
                    # so MTF (250), Quant (300), Position Size (500), and Correlation (150) all share 1 cached call.
                    min_live_fetch = 1000 if before_key is None else 260
                    fetch_size = min(max(required_buffer, min_live_fetch), 5000)
                    params: dict[str, Any] = {
                        "symbol": cfg["twelvedata_symbol"],
                        "interval": tf_cfg["twelvedata"],
                        "outputsize": fetch_size,
                        "timezone": "UTC",
                    }
                    if before_key is not None:
                        end_dt = datetime.fromtimestamp(before_key - 1, tz=timezone.utc)
                        params["end_date"] = (
                            end_dt.strftime("%Y-%m-%d")
                            if timeframe == "D1"
                            else end_dt.strftime("%Y-%m-%d %H:%M:%S")
                        )

                    client = self._get_client()
                    stale_entry = self._candle_cache.get(cache_key)
                    resp: httpx.Response | None = None
                    payload: Any = None
                    last_error_msg = "Unknown Twelve Data error"
                    last_status = 502

                    for candidate_key in ordered_keys:
                        try:
                            resp = await client.get(
                                f"{TWELVEDATA_BASE_URL}/time_series",
                                params=params,
                                headers={"Authorization": f"apikey {candidate_key}"},
                            )
                        except httpx.HTTPError as exc:
                            last_error_msg = exc.__class__.__name__
                            last_status = 502
                            resp = None
                            continue

                        try:
                            payload = resp.json()
                        except ValueError:
                            payload = None

                        if (
                            resp.status_code == 200
                            and isinstance(payload, dict)
                            and payload.get("status") != "error"
                        ):
                            # Clear any prior cooldown on success
                            self._td_key_cooldowns.pop(candidate_key, None)
                            break

                        msg = (
                            payload.get("message")
                            if isinstance(payload, dict) and payload.get("message")
                            else f"HTTP {resp.status_code}"
                        )
                        if candidate_key and candidate_key in str(msg):
                            msg = str(msg).replace(candidate_key, "[REDACTED]")
                        last_error_msg = str(msg)
                        last_status = (
                            502
                            if resp.status_code >= 500 or resp.status_code == 200
                            else resp.status_code
                        )

                        if self._is_td_quota_error(resp.status_code, last_error_msg):
                            # Cool down exhausted key (15m if daily/quota unavailable, 65s if per-minute burst)
                            cd_sec = 900.0 if ("day" in last_error_msg.lower() or "not available" in last_error_msg.lower()) else 65.0
                            self._td_key_cooldowns[candidate_key] = time.monotonic() + cd_sec
                            resp = None
                            payload = None
                            continue

                        # Non-quota error (e.g. invalid symbol): stop rotating keys
                        resp = None
                        payload = None
                        break

                    if resp is None or not isinstance(payload, dict):
                        if stale_entry is not None and stale_entry.get("candles"):
                            cached_entry = stale_entry
                            cache_hit = True
                        else:
                            raise MarketDataError(
                                f"Twelve Data error for {symbol} ({timeframe}): {last_error_msg}",
                                status_code=last_status,
                            )
                    else:
                        if True:
                            raw_values = payload.get("values")
                            if not isinstance(raw_values, list) or not raw_values:
                                if before_key is not None:
                                    return {
                                        "symbol": symbol,
                                        "timeframe": timeframe,
                                        "count": 0,
                                        "has_more": False,
                                        "has_volume": False,
                                        "volume_type": "none",
                                        "source": "Twelve Data API",
                                        "cached": False,
                                        "cache_ttl_seconds": effective_ttl,
                                        "synced_with_live": False,
                                        "live_price": None,
                                        "live_bid": None,
                                        "live_ask": None,
                                        "candles": [],
                                    }
                                raise MarketDataError(
                                    f"Twelve Data returned no OHLC values for {symbol} ({timeframe}).",
                                    status_code=502,
                                )

                            by_time: dict[int, dict[str, Any]] = {}
                            for item in raw_values:
                                if not isinstance(item, dict) or "datetime" not in item:
                                    continue
                                try:
                                    ts = _parse_twelvedata_datetime(item["datetime"])
                                    if before_key is not None and ts >= before_key:
                                        continue
                                    vol_raw = item.get("volume")
                                    volume = (
                                        float(vol_raw)
                                        if vol_raw not in (None, "")
                                        else 0.0
                                    )
                                    by_time[ts] = {
                                        "time": ts,
                                        "open": float(item["open"]),
                                        "high": float(item["high"]),
                                        "low": float(item["low"]),
                                        "close": float(item["close"]),
                                        "volume": volume,
                                    }
                                except (KeyError, TypeError, ValueError):
                                    continue

                            now_closed = (
                                _is_fx_market_closed(symbol, int(time.time()), "LIVE")[0]
                                if self._external_client is None
                                else False
                            )
                            sorted_candles = _filter_closed_flat_bars(
                                [by_time[t] for t in sorted(by_time.keys())],
                                timeframe=timeframe,
                                preserve_last_live=(before_key is None and not now_closed),
                                symbol=symbol,
                            )
                            if not sorted_candles:
                                if before_key is not None:
                                    return {
                                        "symbol": symbol,
                                        "timeframe": timeframe,
                                        "count": 0,
                                        "has_more": False,
                                        "has_volume": False,
                                        "volume_type": "none",
                                        "source": "Twelve Data API",
                                        "cached": False,
                                        "cache_ttl_seconds": effective_ttl,
                                        "synced_with_live": False,
                                        "live_price": None,
                                        "live_bid": None,
                                        "live_ask": None,
                                        "candles": [],
                                    }
                                raise MarketDataError(
                                    f"Twelve Data returned zero parseable candles for {symbol}."
                                )

                            cached_entry = {
                                "fetched_at": time.monotonic(),
                                "fetched_outputsize": fetch_size,
                                "candles": sorted_candles,
                            }
                            self._candle_cache[cache_key] = cached_entry
                            cache_hit = False

        candles = [dict(c) for c in cached_entry["candles"][-count:]]

        synced_with_live = False
        live_price: float | None = candles[-1]["close"] if candles else None
        live_bid: float | None = None
        live_ask: float | None = None
        market_closed = False
        market_closed_reason: str | None = None

        if before_key is None:
            try:
                live_quote = await self._fetch_swissquote_price(symbol)
                live_mid = live_quote["mid"]
                live_bid = live_quote["bid"]
                live_ask = live_quote["ask"]
                live_price = live_mid
                market_closed = bool(live_quote.get("market_closed", False))
                market_closed_reason = live_quote.get("market_closed_reason")

                if market_closed:
                    # Drop any trailing zero-range bar if market is closed and skip overwriting
                    # the last active candle with a frozen/stale quote.
                    while len(candles) > 1 and abs(candles[-1]["high"] - candles[-1]["low"]) <= 1e-9:
                        candles.pop()
                    synced_with_live = False
                elif candles:
                    last = candles[-1]
                    last["close"] = live_mid
                    last["high"] = max(last["high"], live_mid)
                    last["low"] = min(last["low"], live_mid)
                    synced_with_live = True
            except MarketDataError:
                synced_with_live = False

        has_volume = any(float(c.get("volume", 0.0)) > 0.0 for c in candles)

        return {
            "symbol": symbol,
            "timeframe": timeframe,
            "count": len(candles),
            "has_more": len(candles) >= min(count, 20),
            "has_volume": has_volume,
            "volume_type": "real" if has_volume else "none",
            "market_closed": market_closed,
            "market_status": "CLOSED" if market_closed else "OPEN",
            "market_closed_reason": market_closed_reason,
            "source": (
                "Twelve Data API (Historical)"
                if before_key is not None
                else (
                    "Twelve Data API (Market Closed)"
                    if market_closed
                    else "Twelve Data API + Swissquote Live Sync"
                )
            ),
            "cached": cache_hit,
            "cache_ttl_seconds": effective_ttl,
            "synced_with_live": synced_with_live,
            "live_price": live_price,
            "live_bid": live_bid,
            "live_ask": live_ask,
            "candles": candles,
        }

    async def get_live_price(self, symbol: str) -> dict[str, Any]:
        """Return live bid/ask/mid quote for a supported spot market pair."""
        norm_symbol = normalize_symbol(symbol)
        source = SYMBOLS[norm_symbol]["price_source"]
        if source == "swissquote":
            return await self._fetch_swissquote_price(norm_symbol)
        return await self._fetch_binance_price(norm_symbol)

    async def get_candles(
        self,
        symbol: str,
        timeframe: str = "M15",
        count: int = 1000,
        before: int | None = None,
    ) -> dict[str, Any]:
        """Return chronological OHLC candles (up to 5000 bars) with optional historical pagination."""
        norm_symbol = normalize_symbol(symbol)
        norm_tf = normalize_timeframe(timeframe)
        clamped_count = min(max(int(count), 1), 5000)

        source = SYMBOLS[norm_symbol]["candle_source"]
        if source == "twelvedata":
            return await self._fetch_twelvedata_candles(
                norm_symbol, norm_tf, clamped_count, before=before
            )
        return await self._fetch_binance_candles(
            norm_symbol, norm_tf, clamped_count, before=before
        )

    @staticmethod
    def _split_forming_candle(
        candles: list[dict[str, Any]],
        timeframe: str,
        market_closed: bool = False,
    ) -> tuple[list[dict[str, Any]], dict[str, Any] | None, float | None, int | None]:
        """Separate an unclosed currently forming bar from strictly closed bars."""
        if not candles or market_closed or len(candles) <= 25:
            return candles, None, None, None
        tf_sec = TIMEFRAMES[timeframe]["seconds"]
        now_ts = int(time.time())
        last_bar_time = int(candles[-1]["time"])
        if last_bar_time <= now_ts < (last_bar_time + tf_sec):
            elapsed = max(0, now_ts - last_bar_time)
            progress = min(100.0, (elapsed / float(tf_sec)) * 100.0)
            remaining = max(0, (last_bar_time + tf_sec) - now_ts)
            return candles[:-1], candles[-1], progress, remaining
        return candles, None, None, None

    async def get_quant_analysis(
        self,
        symbol: str,
        timeframe: str = "H1",
        count: int = 300,
    ) -> dict[str, Any]:
        """Run the 60-formula v3 quantitative engine strictly on closed OHLC candles."""
        norm_symbol = normalize_symbol(symbol)
        norm_tf = normalize_timeframe(timeframe)
        lookback = min(max(int(count), 50), 2000)
        fetch_count = min(lookback + 1, 2000)

        candle_payload = await self.get_candles(
            norm_symbol, timeframe=norm_tf, count=fetch_count
        )
        raw_candles = candle_payload.get("candles") or []
        market_closed = bool(candle_payload.get("market_closed", False))
        closed_candles, forming_bar, progress_pct, sec_to_close = self._split_forming_candle(
            raw_candles, timeframe=norm_tf, market_closed=market_closed
        )
        if len(closed_candles) > lookback:
            closed_candles = closed_candles[-lookback:]

        decimals = SYMBOLS[norm_symbol]["decimals"]
        report = compute_quant_analysis(
            symbol=norm_symbol,
            timeframe=norm_tf,
            candles=closed_candles,
            decimals=decimals,
            forming_candle=forming_bar,
            bar_progress_pct=progress_pct,
            seconds_until_bar_close=sec_to_close,
        )
        report["source"] = candle_payload.get("source")
        report["has_volume"] = candle_payload.get("has_volume", False)
        report["volume_type"] = candle_payload.get("volume_type", "none")
        report["market_closed"] = market_closed
        report["market_status"] = candle_payload.get("market_status", "OPEN")
        report["synced_with_live"] = candle_payload.get("synced_with_live", False)
        report["live_bid"] = candle_payload.get("live_bid")
        report["live_ask"] = candle_payload.get("live_ask")
        return report

    async def get_realtime_quant_snapshot(
        self,
        symbol: str,
        timeframe: str = "M15",
        count: int = 250,
        include_live_bar: bool = True,
    ) -> dict[str, Any]:
        """MT5-style 5-second real-time quant snapshot reading shared chart cache in RAM + free live tick.

        Quota guarantee:
        - Between bar closes, consumes ZERO Twelve Data credits (reuses RAM chart bars + free Swissquote/Binance ticks).
        - Only refreshes Twelve Data once after a new bar boundary closes (+35s offset) or if RAM cache is empty.
        """
        norm_symbol = normalize_symbol(symbol)
        norm_tf = normalize_timeframe(timeframe)
        lookback = min(max(int(count), 60), 1000)
        tf_sec = TIMEFRAMES[norm_tf]["seconds"]
        now_ts = int(time.time())
        now_mono = time.monotonic()
        cur_bar_ts = (now_ts // tf_sec) * tf_sec

        rt_key = (norm_symbol, norm_tf)
        rt_entry = self._rt_bar_cache.get(rt_key)
        td_cache = self._candle_cache.get((norm_symbol, norm_tf, None))

        # If Web Chart already fetched fresher bars into _candle_cache, adopt them for FREE!
        if td_cache and td_cache.get("candles"):
            td_fetched = float(td_cache.get("fetched_at") or 0.0)
            if rt_entry is None or td_fetched > float(rt_entry.get("synced_mono") or 0.0):
                base_bars = [dict(c) for c in td_cache["candles"][-(lookback + 2) :]]
                rt_entry = {
                    "candles": base_bars,
                    "synced_bar_ts": cur_bar_ts,
                    "synced_mono": td_fetched,
                    "has_volume": any(float(c.get("volume", 0.0)) > 0.0 for c in base_bars),
                    "source": "Shared Chart RAM Cache + Live Tick",
                }
                self._rt_bar_cache[rt_key] = rt_entry

        is_td = SYMBOLS[norm_symbol]["candle_source"] == "twelvedata"
        needs_bar_refresh = False
        if rt_entry is None or len(rt_entry.get("candles") or []) < 60:
            needs_bar_refresh = True
        elif is_td:
            # Refresh Twelve Data ONLY once per bar close (after +35s publication delay)
            synced_bar = int(rt_entry.get("synced_bar_ts") or 0)
            if cur_bar_ts > synced_bar and now_ts >= (cur_bar_ts + 35):
                needs_bar_refresh = True
        else:
            # BTCUSD (Binance free): refresh klines every 30s
            if (now_mono - float(rt_entry.get("synced_mono") or 0.0)) >= 30.0:
                needs_bar_refresh = True

        td_credit_used = False
        if needs_bar_refresh:
            payload = await self.get_candles(
                norm_symbol, timeframe=norm_tf, count=lookback + 2
            )
            fresh_bars = [dict(c) for c in (payload.get("candles") or [])]
            if not fresh_bars:
                raise MarketDataError(
                    f"No candles available for {norm_symbol} ({norm_tf}).", status_code=502
                )
            rt_entry = {
                "candles": fresh_bars,
                "synced_bar_ts": cur_bar_ts,
                "synced_mono": time.monotonic(),
                "has_volume": bool(payload.get("has_volume", False)),
                "source": payload.get("source") or "Live Cache",
            }
            self._rt_bar_cache[rt_key] = rt_entry
            td_credit_used = is_td and not bool(payload.get("cached", False))

        # Fetch FREE live Bid/Ask/Mid quote (Swissquote or Binance = 0 Twelve Data credits!)
        live_quote = await self.get_live_price(norm_symbol)
        market_closed = bool(live_quote.get("market_closed", False))
        live_mid = float(live_quote["mid"])

        # Update or append the live forming bar in RAM (MT5-style real-time tick builder)
        bars = [dict(c) for c in rt_entry["candles"]]
        if not market_closed and bars:
            last_bar = bars[-1]
            last_t = int(last_bar["time"])
            if last_t == cur_bar_ts:
                last_bar["close"] = live_mid
                last_bar["high"] = max(float(last_bar["high"]), live_mid)
                last_bar["low"] = min(float(last_bar["low"]), live_mid)
                rt_entry["candles"][-1] = dict(last_bar)
            elif cur_bar_ts > last_t:
                open_px = float(last_bar["close"])
                new_bar = {
                    "time": cur_bar_ts,
                    "open": open_px,
                    "high": max(open_px, live_mid),
                    "low": min(open_px, live_mid),
                    "close": live_mid,
                    "volume": 0.0,
                }
                bars.append(new_bar)
                rt_entry["candles"].append(dict(new_bar))
                if len(rt_entry["candles"]) > lookback + 10:
                    rt_entry["candles"] = rt_entry["candles"][-(lookback + 10) :]

        if include_live_bar:
            eval_bars = bars[-lookback:]
            forming_bar = bars[-1] if bars else None
            elapsed = max(0, now_ts - cur_bar_ts)
            progress_pct = min(100.0, (elapsed / float(tf_sec)) * 100.0)
            sec_to_close = max(0, (cur_bar_ts + tf_sec) - now_ts)
        else:
            eval_bars, forming_bar, progress_pct, sec_to_close = self._split_forming_candle(
                bars, timeframe=norm_tf, market_closed=market_closed
            )
            if len(eval_bars) > lookback:
                eval_bars = eval_bars[-lookback:]

        decimals = SYMBOLS[norm_symbol]["decimals"]
        report = compute_quant_analysis(
            symbol=norm_symbol,
            timeframe=norm_tf,
            candles=eval_bars,
            decimals=decimals,
            forming_candle=forming_bar,
            bar_progress_pct=progress_pct,
            seconds_until_bar_close=sec_to_close,
        )
        if include_live_bar and isinstance(report.get("candle_confirmation"), dict):
            report["candle_confirmation"]["evaluation_mode"] = "REALTIME_LIVE_5S"
        report["source"] = "Shared Chart RAM Cache + Live Tick (0 Extra Credits)"
        report["has_volume"] = rt_entry["has_volume"]
        report["volume_type"] = "real" if rt_entry["has_volume"] else "none"
        report["market_closed"] = market_closed
        report["market_status"] = "CLOSED" if market_closed else "OPEN"
        report["synced_with_live"] = not market_closed
        report["live_price"] = live_mid
        report["live_bid"] = live_quote.get("bid")
        report["live_ask"] = live_quote.get("ask")
        report["twelvedata_credit_used"] = td_credit_used
        report["bar_rollover_pending"] = bool(
            is_td and not market_closed and int(rt_entry.get("synced_bar_ts") or 0) < cur_bar_ts
        )
        return report

    async def get_multi_timeframe_analysis(self, symbol: str) -> dict[str, Any]:
        """Run 60-formula v3 quantitative confluence & HTF swing gate across M15, H1, H4, and D1."""
        norm_symbol = normalize_symbol(symbol)
        tfs = ("M15", "H1", "H4", "D1")
        results = await asyncio.gather(
            *(self.get_quant_analysis(norm_symbol, timeframe=tf, count=250) for tf in tfs),
            return_exceptions=True,
        )

        summary_by_tf: dict[str, Any] = {}
        errors: dict[str, str] = {}
        scores: list[float] = []
        for tf, res in zip(tfs, results):
            if isinstance(res, Exception):
                errors[tf] = getattr(res, "detail", str(res))
            else:
                score = float(res["composite_score"])
                scores.append(score)
                # Extract key headline metrics for compact multi-TF matrix
                fmap = {f["key"]: f["value"] for f in res["formulas"]}
                summary_by_tf[tf] = {
                    "composite_score": res["composite_score"],
                    "confidence_pct": res["confidence_pct"],
                    "signal": res["signal"],
                    "raw_signal": res.get("raw_signal", res["signal"]),
                    "binary_decision": res.get("binary_decision"),
                    "heavy_math": res.get("heavy_math"),
                    "trade_gate": res.get("trade_gate"),
                    "candle_confirmation": res.get("candle_confirmation"),
                    "session_context": res.get("session_context"),
                    "regime": res["regime"],
                    "regime_mode": res["regime_mode"],
                    "last_price": res["last_price"],
                    "rsi_14": fmap.get("RSI_14"),
                    "adx_14": fmap.get("ADX_14"),
                    "hurst_exponent": fmap.get("HURST_EXPONENT"),
                    "atr_pct": fmap.get("ATR_PCT"),
                    "zscore_20": fmap.get("ZSCORE_20"),
                    "structure_bias": res.get("market_structure", {}).get("structure_bias"),
                    "latest_bos_choch": res.get("market_structure", {}).get("latest_bos_choch"),
                    "risk_plan": res["risk_plan"],
                    "sniper_execution_plan": res.get("sniper_execution_plan"),
                }

        avg_score = round(sum(scores) / len(scores), 1) if scores else 0.0
        if not summary_by_tf:
            confluence = "UNAVAILABLE (DATA ERROR)"
        elif avg_score >= 40:
            confluence = "STRONG BULLISH CONFLUENCE"
        elif avg_score >= 15:
            confluence = "BULLISH BIAS"
        elif avg_score <= -40:
            confluence = "STRONG BEARISH CONFLUENCE"
        elif avg_score <= -15:
            confluence = "BEARISH BIAS"
        else:
            confluence = "MIXED / NEUTRAL CONFLUENCE"

        # Higher-Timeframe (H4/D1/H1) Intraday Swing Gate + v4 Binary Math Gate (STRICT FAIL-CLOSED)
        h1_tf = summary_by_tf.get("H1") or {}
        h4_tf = summary_by_tf.get("H4") or {}
        d1_tf = summary_by_tf.get("D1") or {}
        h1_gate = (h1_tf.get("trade_gate") or {}).get("status", "NO_TRADE_DATA_UNAVAILABLE")
        h4_gate = (h4_tf.get("trade_gate") or {}).get("status", "NO_TRADE_DATA_UNAVAILABLE")
        d1_gate = (d1_tf.get("trade_gate") or {}).get("status", "CLEAR")
        h1_bin = h1_tf.get("binary_decision") or {}
        h4_conf = float(h4_tf.get("confidence_pct") or 0.0)
        d1_conf = float(d1_tf.get("confidence_pct") or 0.0)
        h1_score = float(h1_tf.get("composite_score") or 0.0)
        h4_score = float(h4_tf.get("composite_score") or 0.0)

        if not h1_tf or not h4_tf:
            missing_tfs = [tf for tf in ("H1", "H4") if tf not in summary_by_tf]
            htf_gate = {
                "status": "NO_TRADE_DATA_UNAVAILABLE",
                "binary_decision": "HARD_NO_TRADE",
                "allow_swing_trade": False,
                "reason": (
                    f"Required timeframe data unavailable ({', '.join(missing_tfs)}); "
                    "fail-closed HARD_NO_TRADE."
                ),
            }
        elif "NO_TRADE_VOLATILITY_SHOCK" in (h1_gate, h4_gate, d1_gate):
            htf_gate = {
                "status": "NO_TRADE_HTF_VOLATILITY_SHOCK",
                "binary_decision": "HARD_NO_TRADE",
                "allow_swing_trade": False,
                "reason": "Volatility shock detected on H1/H4/D1 (post-news climax); stand aside.",
            }
        elif d1_tf and h4_conf < 25.0 and d1_conf < 25.0:
            htf_gate = {
                "status": "NO_TRADE_HTF_NO_DIRECTION",
                "binary_decision": "HARD_NO_TRADE",
                "allow_swing_trade": False,
                "reason": f"Both H4 ({h4_conf:.1f}%) and D1 ({d1_conf:.1f}%) confidence are below 25%; no valid swing direction.",
            }
        elif abs(h4_score) >= 15.0 and abs(h1_score) >= 15.0 and (h1_score * h4_score) < 0:
            htf_gate = {
                "status": "WAIT_COUNTER_TREND_TO_H4",
                "binary_decision": "HARD_NO_TRADE",
                "allow_swing_trade": False,
                "reason": f"H1 ({h1_score:+.1f}) opposes H4 ({h4_score:+.1f}); wait for H1 to realign with H4.",
            }
        elif not h1_bin or not bool(h1_bin.get("allow_trade", False)):
            blockers_txt = "; ".join(
                h1_bin.get("blockers") or ["Monte Carlo / Kalman Minim-SL gate blocked."]
            )
            htf_gate = {
                "status": "HARD_NO_TRADE_HEAVY_MATH_BLOCK",
                "binary_decision": "HARD_NO_TRADE",
                "allow_swing_trade": False,
                "reason": blockers_txt,
            }
        elif h1_gate == "WAIT_PULLBACK":
            htf_gate = {
                "status": "WAIT_PULLBACK_SNIPER_ZONE",
                "binary_decision": h1_bin["decision"],
                "allow_swing_trade": True,
                "reason": "HTF + Heavy-Math Minim-SL gates passed; enter via H1 sniper_execution_plan limit pullback zone only.",
            }
        else:
            htf_gate = {
                "status": "ALIGNED_SWING_READY",
                "binary_decision": h1_bin["decision"],
                "allow_swing_trade": True,
                "reason": "H1 closed-candle + NumPy Heavy-Math (Kalman/GARCH/Monte Carlo) align with H4/D1; execute Minim-SL plan.",
            }

        return {
            "engine_version": "quant_bot_v4_numpy_minim_sl",
            "symbol": norm_symbol,
            "formula_count_per_timeframe": 60,
            "timeframes_analyzed": list(summary_by_tf.keys()),
            "average_composite_score": avg_score,
            "confluence_verdict": confluence,
            "htf_swing_gate": htf_gate,
            "timeframes": summary_by_tf,
            "errors": errors,
        }

    async def backtest_quant_strategy(
        self,
        symbol: str = "XAUUSD",
        timeframe: str = "H1",
        lookback: int = 500,
        risk_reward: float = 2.0,
        use_anti_chase_filter: bool = True,
        strategy_mode: str = "minim_sl",
    ) -> dict[str, Any]:
        """Run no-lookahead walk-forward backtest of the Quant Bot v4 (NumPy + Minim-SL) engine."""
        norm_symbol = normalize_symbol(symbol)
        norm_tf = normalize_timeframe(timeframe)
        if lookback < 100 or lookback > 2000:
            raise ValueError("lookback must be between 100 and 2000 candles.")
        if risk_reward <= 0.2 or risk_reward > 10.0:
            raise ValueError("risk_reward must be between 0.2 and 10.0.")
        mode = str(strategy_mode or "minim_sl").strip().lower()
        if mode not in {"minim_sl", "classic_rr"}:
            raise ValueError("strategy_mode must be 'minim_sl' or 'classic_rr'.")

        candle_payload = await self.get_candles(
            norm_symbol, timeframe=norm_tf, count=int(lookback)
        )
        raw_candles = candle_payload.get("candles") or []
        market_closed = bool(candle_payload.get("market_closed", False))
        closed_candles, _, _, _ = self._split_forming_candle(
            raw_candles, timeframe=norm_tf, market_closed=market_closed
        )
        decimals = SYMBOLS[norm_symbol]["decimals"]
        result = run_walk_forward_backtest(
            symbol=norm_symbol,
            timeframe=norm_tf,
            candles=closed_candles,
            risk_reward=float(risk_reward),
            decimals=decimals,
            use_anti_chase_filter=bool(use_anti_chase_filter),
            strategy_mode=mode,
        )
        result["source"] = candle_payload.get("source")
        result["has_volume"] = candle_payload.get("has_volume", False)
        result["volume_type"] = candle_payload.get("volume_type", "none")
        return result

    async def calculate_position_size(
        self,
        symbol: str = "XAUUSD",
        account_balance: float = 10000.0,
        risk_pct: float = 1.0,
        timeframe: str = "H1",
        risk_reward: float = 3.0,
        lookback: int = 500,
        use_anti_chase_filter: bool = True,
        strategy_mode: str = "minim_sl",
    ) -> dict[str, Any]:
        """Calculate institutional ATR & Minim-SL anti-sweep structural lot sizing, R:R, and empirical Half-Kelly."""
        norm_symbol = normalize_symbol(symbol)
        norm_tf = normalize_timeframe(timeframe)
        if account_balance <= 0:
            raise ValueError("account_balance must be greater than 0.")
        if risk_pct <= 0 or risk_pct > 25.0:
            raise ValueError("risk_pct must be between 0.01 and 25.0.")
        if risk_reward <= 0.2 or risk_reward > 10.0:
            raise ValueError("risk_reward must be between 0.2 and 10.0.")
        if lookback < 100 or lookback > 2000:
            raise ValueError("lookback must be between 100 and 2000 candles.")
        mode = str(strategy_mode or "minim_sl").strip().lower()
        if mode not in {"minim_sl", "classic_rr"}:
            raise ValueError("strategy_mode must be 'minim_sl' or 'classic_rr'.")

        candle_payload = await self.get_candles(
            norm_symbol, timeframe=norm_tf, count=int(lookback)
        )
        raw_candles = candle_payload.get("candles") or []
        market_closed = bool(candle_payload.get("market_closed", False))
        closed_candles, forming_bar, progress_pct, sec_to_close = self._split_forming_candle(
            raw_candles, timeframe=norm_tf, market_closed=market_closed
        )
        decimals = SYMBOLS[norm_symbol]["decimals"]

        quant_report = compute_quant_analysis(
            symbol=norm_symbol,
            timeframe=norm_tf,
            candles=closed_candles[-300:],
            decimals=decimals,
            forming_candle=forming_bar,
            bar_progress_pct=progress_pct,
            seconds_until_bar_close=sec_to_close,
        )
        backtest_report: dict[str, Any] | None = None
        if len(closed_candles) >= 80:
            backtest_report = run_walk_forward_backtest(
                symbol=norm_symbol,
                timeframe=norm_tf,
                candles=closed_candles,
                risk_reward=float(risk_reward),
                decimals=decimals,
                use_anti_chase_filter=bool(use_anti_chase_filter),
                strategy_mode=mode,
            )

        sizing = compute_position_sizing(
            symbol=norm_symbol,
            account_balance=float(account_balance),
            risk_pct=float(risk_pct),
            quant_report=quant_report,
            backtest_report=backtest_report,
            decimals=decimals,
            risk_reward=float(risk_reward),
        )
        sizing["source"] = candle_payload.get("source")
        sizing["has_volume"] = candle_payload.get("has_volume", False)
        sizing["volume_type"] = candle_payload.get("volume_type", "none")
        return sizing

    async def get_correlation_matrix(
        self,
        timeframe: str = "H1",
        count: int = 150,
    ) -> dict[str, Any]:
        """Compute rolling Pearson log-return correlation matrix across all 5 Spot pairs."""
        norm_tf = normalize_timeframe(timeframe)
        if count < 20 or count > 1000:
            raise ValueError("count for correlation matrix must be between 20 and 1000.")

        symbols_list = list(SYMBOLS.keys())
        results = await asyncio.gather(
            *(self.get_candles(sym, timeframe=norm_tf, count=int(count)) for sym in symbols_list),
            return_exceptions=True,
        )

        candles_by_symbol: dict[str, list[dict[str, Any]]] = {}
        errors: dict[str, str] = {}
        for sym, res in zip(symbols_list, results):
            if isinstance(res, Exception):
                errors[sym] = getattr(res, "detail", str(res))
            else:
                bars = res.get("candles") or []
                if len(bars) >= 5:
                    candles_by_symbol[sym] = bars
                else:
                    errors[sym] = "Insufficient candles for correlation"

        if not candles_by_symbol:
            raise MarketDataError(
                "Unable to fetch candle data for any symbol to compute correlation matrix.",
                status_code=502,
            )

        report = compute_correlation_matrix(
            candles_by_symbol=candles_by_symbol,
            timeframe=norm_tf,
        )
        report["requested_count"] = int(count)
        report["errors"] = errors
        return report

    async def get_multi_market_overview(self) -> dict[str, Any]:
        """Concurrently fetch live prices across all supported Spot symbols."""
        symbols_list = list(SYMBOLS.keys())
        results = await asyncio.gather(
            *(self.get_live_price(sym) for sym in symbols_list),
            return_exceptions=True,
        )

        markets: dict[str, Any] = {}
        errors: dict[str, str] = {}
        for sym, res in zip(symbols_list, results):
            if isinstance(res, Exception):
                errors[sym] = getattr(res, "detail", str(res))
            else:
                markets[sym] = res

        now_ms = int(time.time() * 1000)
        return {
            "timestamp_ms": now_ms,
            "timestamp_iso": _iso_from_ms(now_ms),
            "total_symbols": len(symbols_list),
            "available_symbols": len(markets),
            "markets": markets,
            "errors": errors,
        }


market_service = MarketDataService()
