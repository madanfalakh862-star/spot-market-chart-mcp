# Spot Market Real-Time Chart & FastMCP Server

Real-time Spot financial market workstation and **FastMCP Streamable HTTP** server built with FastAPI, FastMCP, httpx, and TradingView Lightweight Charts v4.2.1.

## Features

- **True Spot XAUUSD (Never PAXG)**:
  - Live Bid/Ask/Mid/Spread for `XAUUSD`, `EURUSD`, `GBPUSD`, and `USDJPY` from **Swissquote Public Feed** (no API key required, polled every 2 seconds in the UI).
  - Historical & intraday OHLC candlesticks (`M1`, `M5`, `M15`, `H1`, `H4`, `D1`) from **Twelve Data API** using `Authorization: apikey <TWELVEDATA_API_KEY>`, cached in memory for **45 seconds**, strictly ordered chronologically, with the latest candle's close/high/low synchronized to the live Swissquote mid price.
- **BTCUSD Real-Time Crypto**:
  - Live `bookTicker` & `klines` from **Binance Public API** (`https://data-api.binance.vision` with automatic fallback to `https://api.binance.com`).
  - Frontend real-time streaming via Binance WebSocket (`wss://data-stream.binance.vision` with fallback hosts and automatic REST fallback).
- **FastMCP Streamable HTTP Server (`/ai/mcp`)**:
  - Mounted at `/ai` via `mcp.http_app(path="/mcp")` with `lifespan` integration.
  - Exposes 3 MCP tools:
    - `get_live_price(symbol)`
    - `get_candles(symbol, timeframe, count)`
    - `get_multi_market_overview()`
- **TradingView Lightweight Charts v4.2.1 UI**:
  - Pair & timeframe selectors (`M1`–`D1`), multi-market watchlist strip, crosshair OHLC HUD, and a one-click **Copy MCP Link** button (`<origin>/ai/mcp`).

## Project Structure

```text
spot-market-chart-mcp/
├── config.py           # Symbols, timeframes, endpoints, normalization
├── market_data.py      # Swissquote, Twelve Data (45s cache + live sync), Binance fallback
├── mcp_server.py       # FastMCP instance and 3 MCP tools
├── main.py             # FastAPI app, REST endpoints, static UI, mounted /ai/mcp
├── static/
│   ├── index.html      # Lightweight Charts v4.2.1 UI
│   ├── styles.css      # Terminal styling
│   └── app.js          # Live polling, Binance WS, chart & MCP copy logic
├── tests/
│   └── test_app.py     # Unit & integration tests (incl. FastMCP Streamable HTTP)
├── requirements.txt
├── Dockerfile
├── .env.example
├── .gitignore
└── .dockerignore
```

## Local Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
# Add your Twelve Data key to .env:
# TWELVEDATA_API_KEY=your_api_key_here

uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

Open `http://localhost:8000` in your browser, or connect an MCP client to `http://localhost:8000/ai/mcp`.

## API Endpoints

- `GET /` — Real-time web chart interface
- `GET /health` — Service health & configuration check
- `GET /api/symbols` — Supported pairs and timeframes
- `GET /api/price/{symbol}` — Live Bid/Ask/Mid quote
- `GET /api/candles/{symbol}?timeframe=M15&count=150` — Chronological OHLC candles
- `GET /api/overview` — Multi-market live overview across all 5 pairs
- `POST /ai/mcp` (and Streamable HTTP) — FastMCP endpoint

## Deploy to Render / Railway

This repository includes a production `Dockerfile` respecting `${PORT:-8000}`:

1. Push this repository to GitHub (never commit `.env`).
2. Create a new Web Service in **Render** or **Railway** connected to your GitHub repo (Docker runtime auto-detected).
3. Set environment variable `TWELVEDATA_API_KEY` in the platform dashboard.
4. Once deployed, your chart is available at `https://<your-app-domain>/` and your MCP server URL is `https://<your-app-domain>/ai/mcp`.
