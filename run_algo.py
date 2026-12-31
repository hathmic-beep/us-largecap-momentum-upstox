import gzip
import json
import os
import time
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import requests
import yfinance as yf

import config

STATE_FILE = "state.json"


# ---------------------------------------------------------------------------
# Upstox US Stocks API Helpers (/v2/us/*)
# ---------------------------------------------------------------------------
def upstox_headers():
    return {
        "Accept": "application/json",
        "Content-Type": "application/json",
        "Authorization": f"Bearer {config.UPSTOX_ACCESS_TOKEN}",
    }


def get_market_status():
    url = f"{config.UPSTOX_US_BASE_URL}/market/status"
    r = requests.get(url, headers=upstox_headers(), timeout=15)
    r.raise_for_status()
    return r.json().get("data", {})


def get_us_funds():
    url = f"{config.UPSTOX_US_BASE_URL}/funds"
    r = requests.get(url, headers=upstox_headers(), timeout=15)
    r.raise_for_status()
    return r.json().get("data", {})


def get_us_holdings():
    url = f"{config.UPSTOX_US_BASE_URL}/portfolio/holdings"
    r = requests.get(url, headers=upstox_headers(), timeout=15)
    r.raise_for_status()
    return r.json().get("data", [])


def load_fractionable_map():
    """Optional: loads fractionable flags from Upstox US instruments file."""
    if not config.UPSTOX_US_INSTRUMENTS_URL:
        return {}
    try:
        r = requests.get(config.UPSTOX_US_INSTRUMENTS_URL, timeout=30)
        r.raise_for_status()
        raw = gzip.decompress(r.content) if r.content[:2] == b"\x1f\x8b" else r.content
        items = json.loads(raw.decode("utf-8"))
        return {
            item["trading_symbol"]: {
                "instrument_key": item["instrument_key"],
                "fractionable": bool(item.get("fractionable", False)),
                "tradable": bool(item.get("tradable", True)),
            }
            for item in items
            if item.get("segment") == "US_EQ"
        }
    except Exception as exc:
        print(f"[WARN] Could not load US instruments file: {exc}")
        return {}


def place_us_order(symbol: str, side: str, amount_usd: float = None, qty: float = None):
    """Places a DAY order on Upstox US API (uses US_EQ|TICKER format)."""
    instrument_key = f"US_EQ|{symbol.replace('-', '.')}"
    payload = {
        "instrument_key": instrument_key,
        "transaction_type": side.upper(),
        "order_type": "MARKET",
        "validity": "DAY",
        "tag": config.STRATEGY_TAG,
    }
    if amount_usd is not None:
        payload["amount"] = round(float(amount_usd), 2)
    elif qty is not None:
        payload["quantity"] = round(float(qty), 6)
    else:
        raise ValueError("Either amount_usd or qty must be provided.")

    if not config.LIVE_TRADING:
        print(f"[DRY-RUN] Would send POST /v2/us/order/place: {json.dumps(payload)}")
        return {"status": "dry_run", "payload": payload}

    url = f"{config.UPSTOX_US_BASE_URL}/order/place"
    r = requests.post(url, json=payload, headers=upstox_headers(), timeout=15)
    print(f"[ORDER {side}] {symbol} -> HTTP {r.status_code}: {r.text}")
    time.sleep(0.4)  # Stay under 3 req/sec limit
    return r.json()


# ---------------------------------------------------------------------------
# State Persistence (Tracks Peak Close for Trailing Stops)
# ---------------------------------------------------------------------------
def load_state():
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"positions": {}, "last_run": None}


def save_state(state):
    state["last_run"] = datetime.now(timezone.utc).isoformat()
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)


# ---------------------------------------------------------------------------
# Signal Generation & Execution Logic
# ---------------------------------------------------------------------------
def fetch_price_history(tickers):
    all_tickers = list(set(tickers + [config.BENCHMARK_SYMBOL]))
    df = yf.download(
        all_tickers,
        period="1y",
        interval="1d",
        auto_adjust=True,
        progress=False,
    )["Close"]
    if isinstance(df, pd.Series):
        df = df.to_frame()
    return df.dropna(axis=1, how="all")


def compute_signals(prices: pd.DataFrame):
    # 1. Benchmark regime filter
    spy = prices[config.BENCHMARK_SYMBOL].dropna()
    spy_last = float(spy.iloc[-1])
    spy_dma = float(spy.rolling(config.BENCHMARK_DMA).mean().iloc[-1])
    regime_bullish = spy_last > spy_dma

    # 2. Per-stock momentum & DMA
    rows = []
    for sym in config.UNIVERSE:
        if sym not in prices.columns:
            continue
        s = prices[sym].dropna()
        if len(s) < max(config.LOOKBACK_MOMENTUM_DAYS, config.STOCK_DMA) + 5:
            continue

        last = float(s.iloc[-1])
        dma = float(s.rolling(config.STOCK_DMA).mean().iloc[-1])
        mom = (last / float(s.iloc[-config.LOOKBACK_MOMENTUM_DAYS])) - 1.0

        rows.append({
            "symbol": sym,
            "close": last,
            "dma": dma,
            "above_dma": last > dma,
            "momentum": mom,
        })

    sig_df = pd.DataFrame(rows)
    if sig_df.empty:
        return regime_bullish, spy_last, spy_dma, sig_df

    sig_df["rank_pct"] = sig_df["momentum"].rank(pct=True)
    sig_df = sig_df.sort_values("momentum", ascending=False).reset_index(drop=True)
    return regime_bullish, spy_last, spy_dma, sig_df


def main():
    print(f"=== US Large-Cap Momentum Algo | LIVE_TRADING={config.LIVE_TRADING} ===")
    state = load_state()
    positions = state.get("positions", {})

    # Optional: check Upstox API connectivity if token is present
    available_usd = 10000.0  # fallback for dry-run without token
    if config.UPSTOX_ACCESS_TOKEN:
        try:
            status = get_market_status()
            print(f"[UPSTOX] US Market Status: {status}")
            funds = get_us_funds()
            print(f"[UPSTOX] US Funds Snapshot: {funds}")
            available_usd = float(funds.get("buying_power", funds.get("available_balance", 0.0)))
        except Exception as exc:
            print(f"[WARN] Upstox API check failed: {exc}")
            if config.LIVE_TRADING:
                raise
    else:
        print("[INFO] No UPSTOX_ACCESS_TOKEN set; running in pure signal / dry-run mode.")

    # Fetch daily closes and compute signals
    prices = fetch_price_history(config.UNIVERSE)
    regime_bullish, spy_last, spy_dma, sig_df = compute_signals(prices)
    print(f"[REGIME] SPY={spy_last:.2f} vs {config.BENCHMARK_DMA}DMA={spy_dma:.2f} -> Bullish={regime_bullish}")

    if sig_df.empty:
        print("[ERROR] No valid signal data returned.")
        return

    sig_map = sig_df.set_index("symbol").to_dict("index")

    # 1. Check Exits (Trailing Stop OR Rank + DMA breakdown)
    to_exit = []
    for sym, pos in list(positions.items()):
        info = sig_map.get(sym)
        if not info:
            continue
        close = info["close"]
        peak = max(pos.get("peak_close", close), close)
        pos["peak_close"] = peak

        stop_price = peak * (1.0 - config.TRAILING_STOP_PCT)
        hit_stop = close < stop_price
        lost_trend = (info["rank_pct"] < config.RANK_EXIT_PERCENTILE) and (not info["above_dma"])

        if hit_stop or lost_trend:
            reason = f"TRAILING_STOP ({close:.2f} < {stop_price:.2f})" if hit_stop else "RANK_AND_DMA_EXIT"
            to_exit.append((sym, pos, reason))

    for sym, pos, reason in to_exit:
        print(f"[EXIT] {sym}: {reason}")
        place_us_order(sym, "SELL", qty=pos.get("qty", 0))
        positions.pop(sym, None)

    # 2. Check New Entries (Only if SPY regime is bullish)
    open_slots = config.TOP_N_HOLDINGS - len(positions)
    if regime_bullish and open_slots > 0:
        candidates = sig_df[
            (sig_df["above_dma"]) & (~sig_df["symbol"].isin(positions.keys()))
        ].head(open_slots)

        for _, row in candidates.iterrows():
            sym = row["symbol"]
            alloc_usd = min(config.MAX_POSITION_USD, available_usd / max(open_slots, 1))
            if alloc_usd < config.MIN_ORDER_USD:
                print(f"[SKIP] Insufficient USD for {sym} (${alloc_usd:.2f})")
                continue

            print(f"[BUY] {sym} | Mom={row['momentum']*100:.1f}% | Close=${row['close']:.2f} | Alloc=${alloc_usd:.2f}")
            place_us_order(sym, "BUY", amount_usd=alloc_usd)
            est_qty = alloc_usd / row["close"]
            positions[sym] = {
                "entry_price": round(row["close"], 2),
                "peak_close": round(row["close"], 2),
                "qty": round(est_qty, 6),
                "entry_date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
            }
            available_usd = max(0.0, available_usd - alloc_usd)
            open_slots -= 1

    print("\n--- Top 10 Momentum Leaders ---")
    print(sig_df[["symbol", "close", "momentum", "rank_pct", "above_dma"]].head(10).to_string(index=False))

    state["positions"] = positions
    save_state(state)
    print(f"\n[DONE] Saved {len(positions)} active positions to {STATE_FILE}.")


if __name__ == "__main__":
    main()
