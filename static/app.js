(() => {
  "use strict";

  const SYMBOL_META = {
    XAUUSD: { decimals: 2, minMove: 0.01, mode: "swissquote" },
    EURUSD: { decimals: 5, minMove: 0.00001, mode: "swissquote" },
    GBPUSD: { decimals: 5, minMove: 0.00001, mode: "swissquote" },
    USDJPY: { decimals: 3, minMove: 0.001, mode: "swissquote" },
    BTCUSD: { decimals: 2, minMove: 0.01, mode: "binance" },
  };

  const TF_SECONDS = {
    M1: 60,
    M5: 300,
    M15: 900,
    H1: 3600,
    H4: 14400,
    D1: 86400,
  };

  const BINANCE_INTERVAL = {
    M1: "1m",
    M5: "5m",
    M15: "15m",
    H1: "1h",
    H4: "4h",
    D1: "1d",
  };

  const BINANCE_WS_HOSTS = [
    "wss://data-stream.binance.vision",
    "wss://stream.binance.com:9443",
    "wss://stream.binance.com:443",
  ];

  const dom = {
    symbolSelect: document.getElementById("symbol-select"),
    timeframeSelect: document.getElementById("timeframe-select"),
    tfPills: Array.from(document.querySelectorAll(".tf-pill")),
    tickerCards: Array.from(document.querySelectorAll(".ticker-card")),
    quoteBid: document.getElementById("quote-bid"),
    quoteAsk: document.getElementById("quote-ask"),
    quoteMid: document.getElementById("quote-mid"),
    quoteSpread: document.getElementById("quote-spread"),
    feedDot: document.getElementById("feed-dot"),
    feedStatus: document.getElementById("feed-status"),
    mcpUrlDisplay: document.getElementById("mcp-url-display"),
    copyMcpBtn: document.getElementById("copy-mcp-btn"),
    chartContainer: document.getElementById("chart-container"),
    chartNotice: document.getElementById("chart-notice"),
    chartNoticeText: document.getElementById("chart-notice-text"),
    hudSymbol: document.getElementById("hud-symbol"),
    hudTf: document.getElementById("hud-tf"),
    hudSource: document.getElementById("hud-source"),
    hudO: document.getElementById("hud-o"),
    hudH: document.getElementById("hud-h"),
    hudL: document.getElementById("hud-l"),
    hudC: document.getElementById("hud-c"),
    hudChg: document.getElementById("hud-chg"),
    hudTime: document.getElementById("hud-time"),
    provenanceText: document.getElementById("provenance-text"),
    lastUpdatedText: document.getElementById("last-updated-text"),
  };

  const state = {
    symbol: "XAUUSD",
    timeframe: "M15",
    sessionToken: 0,
    abortController: null,
    candles: [],
    lastCandle: null,
    lastMid: null,
    pollTimerId: null,
    candleRefreshTimerId: null,
    overviewTimerId: null,
    ws: null,
    wsHostIdx: 0,
    wsReconnectTimerId: null,
    wsFallbackPollId: null,
    wsAttempt: 0,
    chart: null,
    candleSeries: null,
    crosshairActive: false,
  };

  function mcpEndpointUrl() {
    return `${window.location.origin}/ai/mcp`;
  }

  function formatPrice(value, symbol = state.symbol) {
    if (value === null || value === undefined || Number.isNaN(Number(value))) {
      return "--";
    }
    const decimals = SYMBOL_META[symbol]?.decimals ?? 2;
    return Number(value).toFixed(decimals);
  }

  function formatSpread(value, symbol = state.symbol) {
    if (value === null || value === undefined || Number.isNaN(Number(value))) {
      return "--";
    }
    const decimals = Math.min((SYMBOL_META[symbol]?.decimals ?? 2) + 1, 6);
    return Number(value).toFixed(decimals);
  }

  function formatUtcTime(epochSec) {
    if (!epochSec) return "--";
    const d = new Date(epochSec * 1000);
    return d.toISOString().replace("T", " ").slice(0, 16) + " UTC";
  }

  function setStatus(kind, text) {
    dom.feedDot.classList.remove("live", "error");
    if (kind === "live") dom.feedDot.classList.add("live");
    if (kind === "error") dom.feedDot.classList.add("error");
    dom.feedStatus.textContent = text;
  }

  function showNotice(message) {
    if (!message) {
      dom.chartNotice.classList.add("hidden");
      dom.chartNoticeText.textContent = "";
      return;
    }
    dom.chartNoticeText.textContent = message;
    dom.chartNotice.classList.remove("hidden");
  }

  function updateLegend(bar) {
    if (!bar) {
      dom.hudO.textContent = "--";
      dom.hudH.textContent = "--";
      dom.hudL.textContent = "--";
      dom.hudC.textContent = "--";
      dom.hudChg.textContent = "--";
      dom.hudChg.className = "hud-chg";
      dom.hudTime.textContent = "--";
      return;
    }
    dom.hudO.textContent = formatPrice(bar.open);
    dom.hudH.textContent = formatPrice(bar.high);
    dom.hudL.textContent = formatPrice(bar.low);
    dom.hudC.textContent = formatPrice(bar.close);
    const diff = bar.close - bar.open;
    const pct = bar.open ? (diff / bar.open) * 100 : 0;
    const sign = diff >= 0 ? "+" : "";
    dom.hudChg.textContent = `${sign}${formatPrice(diff)} (${sign}${pct.toFixed(2)}%)`;
    dom.hudChg.className = `hud-chg ${diff >= 0 ? "up" : "down"}`;
    dom.hudTime.textContent = formatUtcTime(bar.time);
  }

  function flashMidElement(el, nextVal, prevVal) {
    if (prevVal === null || prevVal === undefined || nextVal === prevVal) return;
    el.classList.remove("flash-up", "flash-down");
    void el.offsetWidth;
    el.classList.add(nextVal > prevVal ? "flash-up" : "flash-down");
    window.setTimeout(() => el.classList.remove("flash-up", "flash-down"), 350);
  }

  function updateQuoteUI(quote) {
    const sym = quote.symbol || state.symbol;
    if (sym !== state.symbol) return;
    const prevMid = state.lastMid;
    state.lastMid = quote.mid;

    dom.quoteBid.textContent = formatPrice(quote.bid, sym);
    dom.quoteAsk.textContent = formatPrice(quote.ask, sym);
    dom.quoteMid.textContent = formatPrice(quote.mid, sym);
    dom.quoteSpread.textContent = formatSpread(quote.spread, sym);
    flashMidElement(dom.quoteMid, quote.mid, prevMid);

    dom.lastUpdatedText.textContent = `Updated: ${new Date().toLocaleTimeString([], {
      hour12: false,
    })}`;
  }

  function updateWatchlistCard(sym, quote) {
    const card = dom.tickerCards.find((c) => c.dataset.symbol === sym);
    if (!card || !quote) return;
    const midEl = card.querySelector('[data-field="mid"]');
    const baEl = card.querySelector('[data-field="ba"]');
    if (midEl) midEl.textContent = formatPrice(quote.mid, sym);
    if (baEl) {
      baEl.textContent = `${formatPrice(quote.bid, sym)} / ${formatPrice(
        quote.ask,
        sym
      )}`;
    }
  }

  function syncActiveSelectors() {
    dom.symbolSelect.value = state.symbol;
    dom.timeframeSelect.value = state.timeframe;
    dom.tfPills.forEach((pill) => {
      pill.classList.toggle("active", pill.dataset.tf === state.timeframe);
    });
    dom.tickerCards.forEach((card) => {
      card.classList.toggle("active", card.dataset.symbol === state.symbol);
    });
    dom.hudSymbol.textContent = state.symbol;
    dom.hudTf.textContent = state.timeframe;

    if (state.symbol === "BTCUSD") {
      dom.hudSource.textContent = "Binance Public API + WebSocket";
      dom.provenanceText.textContent =
        "Live Stream: Binance WebSocket (with REST fallback) · OHLC: Binance Public API";
    } else {
      dom.hudSource.textContent = "Swissquote Spot + Twelve Data";
      dom.provenanceText.textContent =
        "Live Quotes: Swissquote Public Feed (2s) · Candles: Twelve Data API (45s cache + live close sync)";
    }
  }

  function initChart() {
    if (typeof window.LightweightCharts === "undefined") {
      showNotice(
        "TradingView Lightweight Charts v4.2.1 CDN failed to load. Check internet connectivity."
      );
      return;
    }

    const chart = window.LightweightCharts.createChart(dom.chartContainer, {
      layout: {
        background: { color: "#0a0d12" },
        textColor: "#9aa7bd",
        fontFamily: "'Inter', sans-serif",
      },
      grid: {
        vertLines: { color: "#151b26" },
        horzLines: { color: "#151b26" },
      },
      crosshair: {
        mode: window.LightweightCharts.CrosshairMode.Normal,
        vertLine: {
          color: "#475569",
          width: 1,
          style: window.LightweightCharts.LineStyle.Dashed,
          labelBackgroundColor: "#1d2636",
        },
        horzLine: {
          color: "#475569",
          width: 1,
          style: window.LightweightCharts.LineStyle.Dashed,
          labelBackgroundColor: "#1d2636",
        },
      },
      rightPriceScale: {
        borderColor: "#232d3f",
        scaleMargins: { top: 0.12, bottom: 0.1 },
      },
      timeScale: {
        borderColor: "#232d3f",
        timeVisible: true,
        secondsVisible: false,
        rightOffset: 6,
      },
      handleScroll: true,
      handleScale: true,
    });

    chart.subscribeCrosshairMove((param) => {
      if (!param || !param.time || !state.candleSeries) {
        state.crosshairActive = false;
        updateLegend(state.lastCandle);
        return;
      }
      const data = param.seriesData.get(state.candleSeries);
      if (data) {
        state.crosshairActive = true;
        updateLegend(data);
      } else {
        state.crosshairActive = false;
        updateLegend(state.lastCandle);
      }
    });

    const observer = new ResizeObserver((entries) => {
      for (const entry of entries) {
        const { width, height } = entry.contentRect;
        if (width > 0 && height > 0) {
          chart.applyOptions({ width, height });
        }
      }
    });
    observer.observe(dom.chartContainer);

    state.chart = chart;
    state.candleSeries = null;
    recreateCandleSeries(state.symbol);
  }

  function forceAutoScale(fit = false) {
    if (!state.chart) return;
    state.chart.priceScale("right").applyOptions({
      autoScale: true,
      scaleMargins: { top: 0.12, bottom: 0.1 },
    });
    if (fit) {
      state.chart.timeScale().fitContent();
    }
  }

  function recreateCandleSeries(symbol) {
    if (!state.chart) return;
    if (state.candleSeries) {
      try {
        state.chart.removeSeries(state.candleSeries);
      } catch (_) {
        // ignore if already removed
      }
      state.candleSeries = null;
    }

    const meta = SYMBOL_META[symbol] || { decimals: 2, minMove: 0.01 };
    state.candleSeries = state.chart.addCandlestickSeries({
      upColor: "#10b981",
      downColor: "#ef4444",
      borderUpColor: "#10b981",
      borderDownColor: "#ef4444",
      wickUpColor: "#10b981",
      wickDownColor: "#ef4444",
      priceFormat: {
        type: "price",
        precision: meta.decimals,
        minMove: meta.minMove,
      },
    });

    state.chart.timeScale().applyOptions({
      timeVisible: state.timeframe !== "D1",
      secondsVisible: state.timeframe === "M1",
    });
    forceAutoScale(false);
  }

  function applyLiveTickToSeries(midPrice, timestampSec, expectedSymbol = state.symbol) {
    if (
      !state.candleSeries ||
      midPrice === null ||
      midPrice === undefined ||
      expectedSymbol !== state.symbol
    ) {
      return;
    }
    const tfSec = TF_SECONDS[state.timeframe] || 900;
    const bucket = Math.floor(timestampSec / tfSec) * tfSec;

    if (!state.lastCandle) {
      const seed = {
        time: bucket,
        open: midPrice,
        high: midPrice,
        low: midPrice,
        close: midPrice,
      };
      state.candles = [seed];
      state.lastCandle = seed;
      state.candleSeries.setData(state.candles);
      forceAutoScale(true);
      if (!state.crosshairActive) updateLegend(seed);
      return;
    }

    if (bucket > state.lastCandle.time) {
      const prevClose = state.lastCandle.close;
      const nextBar = {
        time: bucket,
        open: prevClose,
        high: Math.max(prevClose, midPrice),
        low: Math.min(prevClose, midPrice),
        close: midPrice,
      };
      state.candles.push(nextBar);
      state.lastCandle = nextBar;
      state.candleSeries.update(nextBar);
    } else {
      const updated = {
        time: state.lastCandle.time,
        open: state.lastCandle.open,
        high: Math.max(state.lastCandle.high, midPrice),
        low: Math.min(state.lastCandle.low, midPrice),
        close: midPrice,
      };
      state.lastCandle = updated;
      if (state.candles.length) {
        state.candles[state.candles.length - 1] = updated;
      }
      state.candleSeries.update(updated);
    }

    if (!state.crosshairActive) {
      updateLegend(state.lastCandle);
    }
  }

  function stopLiveTransports() {
    if (state.abortController) {
      try {
        state.abortController.abort();
      } catch (_) {
        // ignore abort errors
      }
      state.abortController = null;
    }
    if (state.pollTimerId) {
      window.clearInterval(state.pollTimerId);
      state.pollTimerId = null;
    }
    if (state.candleRefreshTimerId) {
      window.clearInterval(state.candleRefreshTimerId);
      state.candleRefreshTimerId = null;
    }
    if (state.wsReconnectTimerId) {
      window.clearTimeout(state.wsReconnectTimerId);
      state.wsReconnectTimerId = null;
    }
    if (state.wsFallbackPollId) {
      window.clearInterval(state.wsFallbackPollId);
      state.wsFallbackPollId = null;
    }
    if (state.ws) {
      try {
        state.ws.onopen = null;
        state.ws.onmessage = null;
        state.ws.onerror = null;
        state.ws.onclose = null;
        state.ws.close();
      } catch (_) {
        // ignore close errors
      }
      state.ws = null;
    }
  }

  async function loadCandles(symbol, timeframe, token, fit = true) {
    try {
      const signal = state.abortController ? state.abortController.signal : undefined;
      const res = await fetch(
        `/api/candles/${encodeURIComponent(symbol)}?timeframe=${encodeURIComponent(
          timeframe
        )}&count=180`,
        { signal }
      );
      const payload = await res.json();
      if (token !== state.sessionToken || symbol !== state.symbol) return;

      if (!res.ok) {
        const detail = payload?.detail || `HTTP ${res.status}`;
        if (symbol !== "BTCUSD") {
          showNotice(
            `Historical OHLC unavailable (${detail}). Live Swissquote Spot Bid/Ask ticks continue streaming.`
          );
        } else {
          showNotice(`Historical OHLC unavailable (${detail}).`);
        }
        return;
      }

      const bars = Array.isArray(payload.candles) ? payload.candles : [];
      if (!bars.length) return;

      state.candles = bars;
      state.lastCandle = bars[bars.length - 1];
      if (state.candleSeries) {
        state.candleSeries.setData(bars);
        forceAutoScale(fit);
      }
      if (!state.crosshairActive) {
        updateLegend(state.lastCandle);
      }
      showNotice("");
    } catch (err) {
      if (err && err.name === "AbortError") return;
      if (token !== state.sessionToken || symbol !== state.symbol) return;
      showNotice(`Failed to load candles: ${err.message || "Network error"}`);
    }
  }

  async function pollLivePrice(symbol, token) {
    try {
      const signal = state.abortController ? state.abortController.signal : undefined;
      const res = await fetch(`/api/price/${encodeURIComponent(symbol)}`, { signal });
      const quote = await res.json();
      if (token !== state.sessionToken || symbol !== state.symbol) return;
      if (!res.ok) {
        setStatus("error", `${symbol} feed error`);
        return;
      }

      updateQuoteUI(quote);
      updateWatchlistCard(symbol, quote);

      const tsSec = Math.floor((quote.timestamp_ms || Date.now()) / 1000);
      applyLiveTickToSeries(quote.mid, tsSec, symbol);

      if (symbol === "BTCUSD") {
        setStatus("live", "Binance REST");
      } else {
        setStatus("live", "Swissquote Live");
      }
    } catch (err) {
      if (err && err.name === "AbortError") return;
      if (token !== state.sessionToken || symbol !== state.symbol) return;
      setStatus("error", "Feed unreachable");
    }
  }

  function startSwissquoteFeed(symbol, timeframe, token) {
    setStatus("connecting", "Connecting Swissquote...");
    pollLivePrice(symbol, token);
    state.pollTimerId = window.setInterval(() => {
      pollLivePrice(symbol, token);
    }, 2000);

    // Refresh historical Twelve Data candles every 45s matching backend cache TTL
    state.candleRefreshTimerId = window.setInterval(() => {
      loadCandles(symbol, timeframe, token, false);
    }, 45000);
  }

  function startBinanceWsFallbackPoll(token) {
    if (state.wsFallbackPollId) return;
    pollLivePrice("BTCUSD", token);
    state.wsFallbackPollId = window.setInterval(() => {
      pollLivePrice("BTCUSD", token);
    }, 2000);
  }

  function stopBinanceWsFallbackPoll() {
    if (state.wsFallbackPollId) {
      window.clearInterval(state.wsFallbackPollId);
      state.wsFallbackPollId = null;
    }
  }

  function connectBinanceWs(timeframe, token) {
    if (token !== state.sessionToken) return;

    const interval = BINANCE_INTERVAL[timeframe] || "15m";
    const host = BINANCE_WS_HOSTS[state.wsHostIdx % BINANCE_WS_HOSTS.length];
    const url = `${host}/stream?streams=btcusdt@kline_${interval}/btcusdt@bookTicker`;

    setStatus("connecting", "Connecting Binance WS...");
    let ws;
    try {
      ws = new WebSocket(url);
    } catch (_) {
      startBinanceWsFallbackPoll(token);
      scheduleWsReconnect(timeframe, token);
      return;
    }

    state.ws = ws;

    ws.onopen = () => {
      if (token !== state.sessionToken) {
        ws.close();
        return;
      }
      state.wsAttempt = 0;
      stopBinanceWsFallbackPoll();
      const shortHost = host.replace("wss://", "").split(":")[0];
      setStatus("live", `Binance WS (${shortHost})`);
    };

    ws.onmessage = (event) => {
      if (token !== state.sessionToken) return;
      let msg;
      try {
        msg = JSON.parse(event.data);
      } catch (_) {
        return;
      }

      const stream = msg?.stream || "";
      const data = msg?.data || msg;

      if (stream.includes("@bookTicker") || (data && data.b && data.a && !data.k)) {
        const bid = parseFloat(data.b);
        const ask = parseFloat(data.a);
        if (!Number.isFinite(bid) || !Number.isFinite(ask)) return;
        const mid = (bid + ask) / 2;
        const quote = {
          symbol: "BTCUSD",
          bid,
          ask,
          mid,
          spread: ask - bid,
        };
        updateQuoteUI(quote);
        updateWatchlistCard("BTCUSD", quote);
        return;
      }

      if (data && data.k) {
        const k = data.k;
        const barTime = Math.floor(Number(k.t) / 1000);
        const bar = {
          time: barTime,
          open: parseFloat(k.o),
          high: parseFloat(k.h),
          low: parseFloat(k.l),
          close: parseFloat(k.c),
        };
        if (state.lastCandle && bar.time < state.lastCandle.time) {
          return;
        }
        const wasEmpty = !state.lastCandle;
        if (wasEmpty || bar.time > state.lastCandle.time) {
          state.candles.push(bar);
        } else if (state.candles.length) {
          state.candles[state.candles.length - 1] = bar;
        }
        state.lastCandle = bar;
        if (state.candleSeries) {
          if (wasEmpty) {
            state.candleSeries.setData(state.candles);
            forceAutoScale(true);
          } else {
            state.candleSeries.update(bar);
          }
        }
        if (!state.crosshairActive) {
          updateLegend(bar);
        }
      }
    };

    ws.onerror = () => {
      // onclose handles fallback & reconnect
    };

    ws.onclose = () => {
      if (token !== state.sessionToken) return;
      state.ws = null;
      startBinanceWsFallbackPoll(token);
      scheduleWsReconnect(timeframe, token);
    };
  }

  function scheduleWsReconnect(timeframe, token) {
    if (token !== state.sessionToken || state.wsReconnectTimerId) return;
    state.wsHostIdx = (state.wsHostIdx + 1) % BINANCE_WS_HOSTS.length;
    const delayMs = Math.min(1500 * Math.pow(1.5, state.wsAttempt), 8000);
    state.wsAttempt += 1;
    state.wsReconnectTimerId = window.setTimeout(() => {
      state.wsReconnectTimerId = null;
      connectBinanceWs(timeframe, token);
    }, delayMs);
  }

  async function refreshOverview() {
    try {
      const res = await fetch("/api/overview");
      if (!res.ok) return;
      const data = await res.json();
      const markets = data?.markets || {};
      for (const [sym, quote] of Object.entries(markets)) {
        updateWatchlistCard(sym, quote);
      }
    } catch (_) {
      // silent background overview retry
    }
  }

  async function switchMarket(nextSymbol, nextTimeframe) {
    state.symbol = nextSymbol;
    state.timeframe = nextTimeframe;
    state.sessionToken += 1;
    const token = state.sessionToken;

    stopLiveTransports();
    state.abortController = new AbortController();
    state.candles = [];
    state.lastCandle = null;
    state.lastMid = null;
    state.crosshairActive = false;
    state.wsAttempt = 0;

    dom.quoteBid.textContent = "--";
    dom.quoteAsk.textContent = "--";
    dom.quoteMid.textContent = "--";
    dom.quoteSpread.textContent = "--";
    updateLegend(null);
    showNotice("");
    syncActiveSelectors();
    recreateCandleSeries(nextSymbol);

    if (nextSymbol === "BTCUSD") {
      pollLivePrice("BTCUSD", token);
      await loadCandles("BTCUSD", nextTimeframe, token, true);
      if (token !== state.sessionToken) return;
      connectBinanceWs(nextTimeframe, token);
    } else {
      startSwissquoteFeed(nextSymbol, nextTimeframe, token);
      await loadCandles(nextSymbol, nextTimeframe, token, true);
    }
  }

  async function copyMcpLink() {
    const url = mcpEndpointUrl();
    try {
      if (navigator.clipboard && window.isSecureContext) {
        await navigator.clipboard.writeText(url);
      } else {
        throw new Error("Fallback copy");
      }
    } catch (_) {
      const ta = document.createElement("textarea");
      ta.value = url;
      ta.setAttribute("readonly", "");
      ta.style.position = "fixed";
      ta.style.opacity = "0";
      document.body.appendChild(ta);
      ta.select();
      document.execCommand("copy");
      document.body.removeChild(ta);
    }

    dom.copyMcpBtn.textContent = "Copied!";
    dom.copyMcpBtn.classList.add("copied");
    window.setTimeout(() => {
      dom.copyMcpBtn.textContent = "Copy MCP Link";
      dom.copyMcpBtn.classList.remove("copied");
    }, 2000);
  }

  function bindEvents() {
    dom.symbolSelect.addEventListener("change", (e) => {
      switchMarket(e.target.value, state.timeframe);
    });

    dom.timeframeSelect.addEventListener("change", (e) => {
      switchMarket(state.symbol, e.target.value);
    });

    dom.tfPills.forEach((pill) => {
      pill.addEventListener("click", () => {
        const tf = pill.dataset.tf;
        if (tf && tf !== state.timeframe) {
          switchMarket(state.symbol, tf);
        }
      });
    });

    dom.tickerCards.forEach((card) => {
      card.addEventListener("click", () => {
        const sym = card.dataset.symbol;
        if (sym && sym !== state.symbol) {
          switchMarket(sym, state.timeframe);
        }
      });
    });

    dom.copyMcpBtn.addEventListener("click", copyMcpLink);
  }

  function bootstrap() {
    dom.mcpUrlDisplay.textContent = mcpEndpointUrl();
    initChart();
    bindEvents();
    switchMarket(state.symbol, state.timeframe);
    refreshOverview();
    state.overviewTimerId = window.setInterval(refreshOverview, 4000);
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", bootstrap);
  } else {
    bootstrap();
  }
})();
