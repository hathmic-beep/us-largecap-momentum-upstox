import os

# --- API & Safety ---
UPSTOX_ACCESS_TOKEN = os.getenv("UPSTOX_ACCESS_TOKEN", "")
UPSTOX_US_BASE_URL = "https://api.upstox.com/v2/us"
LIVE_TRADING = os.getenv("LIVE_TRADING", "false").lower() == "true"

# Optional gzipped JSON URL from Upstox US Instruments docs
UPSTOX_US_INSTRUMENTS_URL = os.getenv("UPSTOX_US_INSTRUMENTS_URL", "")

# --- Strategy Parameters (S&P 500 Sector ETF Rotation) ---
BENCHMARK_SYMBOL = "SPY"          # Regime filter ticker
BENCHMARK_DMA = 200               # Pause new buys if SPY < 200 DMA

STOCK_DMA = 100                   # Trend filter for each Sector ETF
LOOKBACK_MOMENTUM_DAYS = 126      # ~6 months relative strength
TOP_N_HOLDINGS = 3                # Hold top 3 sectors (~33.3% each)
RANK_EXIT_PERCENTILE = 0.55       # Exit if sector drops to bottom half & < 100DMA
TRAILING_STOP_PCT = 0.12          # 12% trailing stop from peak close

MAX_POSITION_USD = 40000.0        # Upstox US per-order max is $40,000
MIN_ORDER_USD = 50.0              # Skip tiny dust rebalances
STRATEGY_TAG = "us-sector-rot-v1"

# --- 11 S&P 500 Select Sector SPDR ETFs ---
UNIVERSE = [
    "XLK",   # Technology
    "XLV",   # Health Care
    "XLE",   # Energy
    "XLF",   # Financials
    "XLI",   # Industrials
    "XLP",   # Consumer Staples
    "XLY",   # Consumer Discretionary
    "XLU",   # Utilities
    "XLB",   # Materials
    "XLRE",  # Real Estate
    "XLC",   # Communication Services
]
