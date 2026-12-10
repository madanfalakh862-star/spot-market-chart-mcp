"""Application configuration, supported instruments, timeframes, and normalization helpers."""

from __future__ import annotations

import os
from typing import Any

from dotenv import load_dotenv

load_dotenv()

CACHE_TTL_SECONDS: float = 45.0

SWISSQUOTE_BASE_URL: str = (
    "https://forex-data-feed.swissquote.com/public-quotes/bboquotes/instrument"
)
TWELVEDATA_BASE_URL: str = "https://api.twelvedata.com"
BINANCE_REST_URLS: tuple[str, ...] = (
    "https://data-api.binance.vision",
    "https://api.binance.com",
)
BINANCE_WS_URLS: tuple[str, ...] = (
    "wss://data-stream.binance.vision",
    "wss://stream.binance.com:9443",
    "wss://stream.binance.com:443",
)

SYMBOLS: dict[str, dict[str, Any]] = {
    "XAUUSD": {
        "symbol": "XAUUSD",
        "name": "Gold Spot / US Dollar",
        "asset_class": "Metals",
        "price_source": "swissquote",
        "candle_source": "twelvedata",
        "swissquote_pair": ("XAU", "USD"),
        "twelvedata_symbol": "XAU/USD",
        "decimals": 2,
        "min_move": 0.01,
    },
    "EURUSD": {
        "symbol": "EURUSD",
        "name": "Euro / US Dollar",
        "asset_class": "Forex",
        "price_source": "swissquote",
        "candle_source": "twelvedata",
        "swissquote_pair": ("EUR", "USD"),
        "twelvedata_symbol": "EUR/USD",
        "decimals": 5,
        "min_move": 0.00001,
    },
    "GBPUSD": {
        "symbol": "GBPUSD",
        "name": "British Pound / US Dollar",
        "asset_class": "Forex",
        "price_source": "swissquote",
        "candle_source": "twelvedata",
        "swissquote_pair": ("GBP", "USD"),
        "twelvedata_symbol": "GBP/USD",
        "decimals": 5,
        "min_move": 0.00001,
    },
    "USDJPY": {
        "symbol": "USDJPY",
        "name": "US Dollar / Japanese Yen",
        "asset_class": "Forex",
        "price_source": "swissquote",
        "candle_source": "twelvedata",
        "swissquote_pair": ("USD", "JPY"),
        "twelvedata_symbol": "USD/JPY",
        "decimals": 3,
        "min_move": 0.001,
    },
    "BTCUSD": {
        "symbol": "BTCUSD",
        "name": "Bitcoin / US Dollar",
        "asset_class": "Crypto",
        "price_source": "binance",
        "candle_source": "binance",
        "binance_symbol": "BTCUSDT",
        "decimals": 2,
        "min_move": 0.01,
    },
}

TIMEFRAMES: dict[str, dict[str, Any]] = {
    "M1": {"label": "M1", "seconds": 60, "twelvedata": "1min", "binance": "1m"},
    "M5": {"label": "M5", "seconds": 300, "twelvedata": "5min", "binance": "5m"},
    "M15": {"label": "M15", "seconds": 900, "twelvedata": "15min", "binance": "15m"},
    "H1": {"label": "H1", "seconds": 3600, "twelvedata": "1h", "binance": "1h"},
    "H4": {"label": "H4", "seconds": 14400, "twelvedata": "4h", "binance": "4h"},
    "D1": {"label": "D1", "seconds": 86400, "twelvedata": "1day", "binance": "1d"},
}

_TIMEFRAME_ALIASES: dict[str, str] = {
    "M1": "M1",
    "1M": "M1",
    "1MIN": "M1",
    "M5": "M5",
    "5M": "M5",
    "5MIN": "M5",
    "M15": "M15",
    "15M": "M15",
    "15MIN": "M15",
    "H1": "H1",
    "1H": "H1",
    "60M": "H1",
    "H4": "H4",
    "4H": "H4",
    "240M": "H4",
    "D1": "D1",
    "1D": "D1",
    "1DAY": "D1",
    "D": "D1",
}


TIMEFRAME_CACHE_TTL_SECONDS: dict[str, float] = {
    "M1": 45.0,
    "M5": 60.0,
    "M15": 90.0,
    "H1": 180.0,
    "H4": 300.0,
    "D1": 600.0,
}


def get_twelvedata_api_keys() -> list[str]:
    """Return all configured Twelve Data API keys (supports comma-separated multi-key rotation)."""
    raw_sources = [
        os.getenv("TWELVEDATA_API_KEY", ""),
        os.getenv("TWELVEDATA_API_KEYS", ""),
    ]
    keys: list[str] = []
    seen: set[str] = set()
    for raw in raw_sources:
        for part in raw.replace(";", ",").replace("\n", ",").split(","):
            k = part.strip()
            if k and k not in seen:
                seen.add(k)
                keys.append(k)
    return keys


def get_twelvedata_api_key() -> str:
    """Return the primary configured Twelve Data API key from environment variables."""
    keys = get_twelvedata_api_keys()
    return keys[0] if keys else ""


def normalize_symbol(symbol: str) -> str:
    """Normalize and validate trading pair symbol, rejecting PAXG substitutes."""
    if not symbol or not isinstance(symbol, str):
        raise ValueError(
            f"Invalid symbol. Supported symbols: {', '.join(SYMBOLS.keys())}."
        )
    cleaned = (
        symbol.strip()
        .upper()
        .replace("/", "")
        .replace("-", "")
        .replace("_", "")
        .replace(" ", "")
    )
    if cleaned.startswith("PAXG"):
        raise ValueError("PAXG is not supported. Use real Spot XAUUSD instead.")
    if cleaned == "BTCUSDT":
        cleaned = "BTCUSD"
    if cleaned not in SYMBOLS:
        raise ValueError(
            f"Unsupported symbol '{symbol}'. Supported symbols: {', '.join(SYMBOLS.keys())}."
        )
    return cleaned


def normalize_timeframe(timeframe: str) -> str:
    """Normalize and validate chart timeframe (M1, M5, M15, H1, H4, D1)."""
    if not timeframe or not isinstance(timeframe, str):
        raise ValueError(
            f"Invalid timeframe. Supported timeframes: {', '.join(TIMEFRAMES.keys())}."
        )
    cleaned = timeframe.strip().upper().replace(" ", "")
    resolved = _TIMEFRAME_ALIASES.get(cleaned)
    if not resolved or resolved not in TIMEFRAMES:
        raise ValueError(
            f"Unsupported timeframe '{timeframe}'. Supported timeframes: {', '.join(TIMEFRAMES.keys())}."
        )
    return resolved
