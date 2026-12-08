"""Async market data clients for Swissquote, Twelve Data, and Binance Public APIs."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import time
from typing import Any

import httpx

from config import (
    BINANCE_REST_URLS,
    CACHE_TTL_SECONDS,
    SWISSQUOTE_BASE_URL,
    SYMBOLS,
    TIMEFRAMES,
    TWELVEDATA_BASE_URL,
    get_twelvedata_api_key,
    normalize_symbol,
    normalize_timeframe,
)

_PREFERRED_SPREAD_PROFILES: tuple[str, ...] = ("prime", "elite", "premium", "standard")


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
        self._candle_cache: dict[tuple[str, str], dict[str, Any]] = {}
        self._cache_locks: dict[tuple[str, str], asyncio.Lock] = {}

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

    def _lock_for(self, key: tuple[str, str]) -> asyncio.Lock:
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

        return parse_swissquote_payload(payload, symbol=symbol, decimals=cfg["decimals"])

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
        self, symbol: str, timeframe: str, count: int
    ) -> dict[str, Any]:
        cfg = SYMBOLS[symbol]
        tf_cfg = TIMEFRAMES[timeframe]
        limit = min(max(int(count), 1), 1000)
        raw_klines, host = await self._binance_get(
            "/api/v3/klines",
            {
                "symbol": cfg["binance_symbol"],
                "interval": tf_cfg["binance"],
                "limit": limit,
            },
        )
        if not isinstance(raw_klines, list):
            raise MarketDataError(f"Binance klines returned invalid format for {symbol}.")

        by_time: dict[int, dict[str, Any]] = {}
        for row in raw_klines:
            if not isinstance(row, (list, tuple)) or len(row) < 6:
                continue
            try:
                t = int(row[0]) // 1000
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

        candles = [by_time[t] for t in sorted(by_time.keys())][-limit:]
        if not candles:
            raise MarketDataError(f"Binance returned zero valid candles for {symbol}.")

        live_price = candles[-1]["close"]
        live_bid = None
        live_ask = None
        try:
            quote = await self._fetch_binance_price(symbol)
            live_price = quote["mid"]
            live_bid = quote["bid"]
            live_ask = quote["ask"]
        except MarketDataError:
            pass

        return {
            "symbol": symbol,
            "timeframe": timeframe,
            "count": len(candles),
            "source": f"Binance Public API ({host.replace('https://', '')})",
            "cached": False,
            "cache_ttl_seconds": 0,
            "synced_with_live": True,
            "live_price": live_price,
            "live_bid": live_bid,
            "live_ask": live_ask,
            "candles": candles,
        }

    async def _fetch_twelvedata_candles(
        self, symbol: str, timeframe: str, count: int
    ) -> dict[str, Any]:
        cfg = SYMBOLS[symbol]
        tf_cfg = TIMEFRAMES[timeframe]
        cache_key = (symbol, timeframe)
        now_mono = time.monotonic()

        cached_entry = self._candle_cache.get(cache_key)
        cache_hit = (
            cached_entry is not None
            and (now_mono - cached_entry["fetched_at"]) < self.cache_ttl
            and cached_entry["fetched_outputsize"] >= count
        )

        if not cache_hit:
            async with self._lock_for(cache_key):
                now_mono = time.monotonic()
                cached_entry = self._candle_cache.get(cache_key)
                if (
                    cached_entry is not None
                    and (now_mono - cached_entry["fetched_at"]) < self.cache_ttl
                    and cached_entry["fetched_outputsize"] >= count
                ):
                    cache_hit = True
                else:
                    api_key = get_twelvedata_api_key()
                    if not api_key:
                        raise MarketDataError(
                            "TWELVEDATA_API_KEY is not configured.",
                            status_code=503,
                        )

                    fetch_size = min(max(int(count), 150), 500)
                    client = self._get_client()
                    try:
                        resp = await client.get(
                            f"{TWELVEDATA_BASE_URL}/time_series",
                            params={
                                "symbol": cfg["twelvedata_symbol"],
                                "interval": tf_cfg["twelvedata"],
                                "outputsize": fetch_size,
                                "timezone": "UTC",
                            },
                            headers={"Authorization": f"apikey {api_key}"},
                        )
                    except httpx.HTTPError as exc:
                        raise MarketDataError(
                            f"Twelve Data request failed for {symbol}: {exc.__class__.__name__}"
                        ) from exc

                    try:
                        payload = resp.json()
                    except ValueError:
                        payload = None

                    if resp.status_code != 200:
                        msg = (
                            payload.get("message")
                            if isinstance(payload, dict) and payload.get("message")
                            else f"HTTP {resp.status_code}"
                        )
                        if api_key and api_key in str(msg):
                            msg = str(msg).replace(api_key, "[REDACTED]")
                        upstream_status = 502 if resp.status_code >= 500 else resp.status_code
                        raise MarketDataError(
                            f"Twelve Data error for {symbol} ({timeframe}): {msg}",
                            status_code=upstream_status,
                        )

                    if not isinstance(payload, dict) or payload.get("status") == "error":
                        msg = (
                            payload.get("message", "Unknown Twelve Data error")
                            if isinstance(payload, dict)
                            else "Invalid Twelve Data payload"
                        )
                        if api_key and api_key in str(msg):
                            msg = str(msg).replace(api_key, "[REDACTED]")
                        raise MarketDataError(
                            f"Twelve Data API error for {symbol}: {msg}",
                            status_code=502,
                        )

                    raw_values = payload.get("values")
                    if not isinstance(raw_values, list) or not raw_values:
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
                            vol_raw = item.get("volume")
                            volume = float(vol_raw) if vol_raw not in (None, "") else 0.0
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

                    sorted_candles = [by_time[t] for t in sorted(by_time.keys())]
                    if not sorted_candles:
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

        try:
            live_quote = await self._fetch_swissquote_price(symbol)
            live_mid = live_quote["mid"]
            live_bid = live_quote["bid"]
            live_ask = live_quote["ask"]
            live_price = live_mid
            if candles:
                last = candles[-1]
                last["close"] = live_mid
                last["high"] = max(last["high"], live_mid)
                last["low"] = min(last["low"], live_mid)
                synced_with_live = True
        except MarketDataError:
            synced_with_live = False

        return {
            "symbol": symbol,
            "timeframe": timeframe,
            "count": len(candles),
            "source": "Twelve Data API + Swissquote Live Sync",
            "cached": cache_hit,
            "cache_ttl_seconds": self.cache_ttl,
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
        self, symbol: str, timeframe: str = "M15", count: int = 100
    ) -> dict[str, Any]:
        """Return chronological OHLC candles synced with live price for the given pair."""
        norm_symbol = normalize_symbol(symbol)
        norm_tf = normalize_timeframe(timeframe)
        clamped_count = min(max(int(count), 1), 500)

        source = SYMBOLS[norm_symbol]["candle_source"]
        if source == "twelvedata":
            return await self._fetch_twelvedata_candles(
                norm_symbol, norm_tf, clamped_count
            )
        return await self._fetch_binance_candles(norm_symbol, norm_tf, clamped_count)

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
