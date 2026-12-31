import os

# --- API & Safety ---
UPSTOX_ACCESS_TOKEN = os.getenv("UPSTOX_ACCESS_TOKEN", "")
UPSTOX_US_BASE_URL = "https://api.upstox.com/v2/us"
LIVE_TRADING = os.getenv("LIVE_TRADING", "false").lower() == "true"

# Set this to the exact gzipped JSON URL from Upstox US Instruments docs if auto-loading
UPSTOX_US_INSTRUMENTS_URL = os.getenv("UPSTOX_US_INSTRUMENTS_URL", "")

# --- Strategy Parameters (US Large-Cap Tuned) ---
BENCHMARK_SYMBOL = "SPY"          # Regime filter ticker
BENCHMARK_DMA = 200               # Pause new buys if SPY < 200 DMA

STOCK_DMA = 100                   # Trend filter for individual stocks
LOOKBACK_MOMENTUM_DAYS = 126      # ~6 months relative strength
TOP_N_HOLDINGS = 10               # Max concurrent positions
RANK_EXIT_PERCENTILE = 0.70       # Exit if momentum drops below 70th percentile
TRAILING_STOP_PCT = 0.15          # 15% trailing stop from peak close

MAX_POSITION_USD = 4000.0         # Per-position cap (Upstox US limit is $1–$40,000)
MIN_ORDER_USD = 50.0              # Skip tiny dust rebalances
STRATEGY_TAG = "us-lgcap-mom-v1"

# --- Liquid US Large-Cap Universe (extend as needed) ---
UNIVERSE = [
    "AAPL", "MSFT", "NVDA", "AMZN", "META", "GOOGL", "AVGO", "TSLA", "BRK-B", "LLY",
    "JPM", "V", "MA", "UNH", "XOM", "COST", "HD", "PG", "NFLX", "JNJ",
    "ABBV", "CRM", "AMD", "BAC", "ORCL", "KO", "PEP", "WMT", "MRK", "TMO",
    "CSCO", "ACN", "ADBE", "LIN", "MCD", "ABT", "GE", "TXN", "ISRG", "QCOM",
    "INTU", "AMGN", "NOW", "CAT", "BKNG", "GS", "UBER", "SPGI", "BLK", "RTX"
]
