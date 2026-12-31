import math
from datetime import datetime, timedelta
import pandas as pd
import yfinance as yf

import config

# --- Backtest Settings ---
INITIAL_CAPITAL_USD = 10000.0
TEST_YEARS = 5
SLIPPAGE_BPS_PER_SIDE = 5.0       # 0.05% per buy/sell to model spreads & fees
COOLDOWN_TRADING_DAYS = 10        # ~2-week re-entry cooldown after trailing stop
PARTIAL_REGIME_SLOT_CAP = 1       # Max new slots per rebalance in SPY 50DMA recovery
CSV_EQUITY = "backtest_equity.csv"
CSV_TRADES = "backtest_trades.csv"


def download_prices(tickers, start_date: str, end_date: str) -> pd.DataFrame:
    all_tickers = sorted(set(tickers + [config.BENCHMARK_SYMBOL]))
    print(f"[DATA] Downloading {len(all_tickers)} tickers from {start_date} to {end_date}...")
    raw = yf.download(
        all_tickers,
        start=start_date,
        end=end_date,
        interval="1d",
        auto_adjust=True,
        progress=False,
    )
    closes = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw[["Close"]]
    if isinstance(closes, pd.Series):
        closes = closes.to_frame(name=all_tickers[0])
    return closes.dropna(axis=1, how="all").sort_index()


def compute_metrics(equity: pd.Series, rf_annual: float = 0.04) -> dict:
    equity = equity.dropna()
    n_years = (equity.index[-1] - equity.index[0]).days / 365.25
    total_ret = (equity.iloc[-1] / equity.iloc[0]) - 1.0
    cagr = (equity.iloc[-1] / equity.iloc[0]) ** (1.0 / n_years) - 1.0 if n_years > 0 else 0.0

    running_max = equity.cummax()
    dd = (equity / running_max) - 1.0
    max_dd = float(dd.min())

    daily_ret = equity.pct_change().dropna()
    ann_vol = float(daily_ret.std() * math.sqrt(252))
    sharpe = (cagr - rf_annual) / ann_vol if ann_vol > 0 else 0.0
    calmar = cagr / abs(max_dd) if max_dd < 0 else 0.0

    return {
        "final_value": float(equity.iloc[-1]),
        "total_return": total_ret,
        "cagr": cagr,
        "max_dd": max_dd,
        "ann_vol": ann_vol,
        "sharpe": sharpe,
        "calmar": calmar,
    }


def add_trading_days(dates: pd.DatetimeIndex, idx: int, days: int) -> pd.Timestamp:
    target_idx = min(idx + days, len(dates) - 1)
    return dates[target_idx]


def run_backtest():
    end_dt = datetime.utcnow().date()
    start_test_dt = end_dt - timedelta(days=int(TEST_YEARS * 365.25))
    # Warm-up buffer so 200DMA, 126-day momentum, and 20-day lows are ready on Day 1
    download_start_dt = start_test_dt - timedelta(days=400)

    prices = download_prices(
        config.UNIVERSE,
        download_start_dt.strftime("%Y-%m-%d"),
        end_dt.strftime("%Y-%m-%d"),
    )

    if config.BENCHMARK_SYMBOL not in prices.columns:
        raise RuntimeError(f"Benchmark {config.BENCHMARK_SYMBOL} missing from downloaded data.")

    # Precompute indicators
    spy_close = prices[config.BENCHMARK_SYMBOL]
    spy_200 = spy_close.rolling(config.BENCHMARK_DMA).mean()
    spy_50 = spy_close.rolling(50).mean()
    spy_20d_low = spy_close.rolling(20).min()

    asset_dma = prices.rolling(config.STOCK_DMA).mean()
    asset_mom = prices.pct_change(config.LOOKBACK_MOMENTUM_DAYS)

    sim_dates = prices.index[prices.index >= pd.Timestamp(start_test_dt)]
    if len(sim_dates) < 20:
        raise RuntimeError("Not enough trading days in the 5-year window.")

    # Weekly rebalance on the last trading day of each ISO week
    week_groups = pd.Series(sim_dates, index=sim_dates).groupby(
        [sim_dates.isocalendar().year, sim_dates.isocalendar().week]
    )
    rebalance_dates = set(week_groups.max().values)

    slip = SLIPPAGE_BPS_PER_SIDE / 10000.0
    cash = INITIAL_CAPITAL_USD
    positions = {}      # sym -> {qty, entry_price, entry_date, peak_close}
    cooldowns = {}      # sym -> unlock_date
    trades = []
    equity_rows = []

    for i, dt in enumerate(sim_dates):
        # 1. Mark-to-market & update peak closes
        port_value = cash
        for sym, pos in positions.items():
            px = prices.at[dt, sym]
            if pd.notna(px):
                px = float(px)
                if px > pos["peak_close"]:
                    pos["peak_close"] = px
                port_value += pos["qty"] * px

        # 2. Weekly rebalance
        if dt in rebalance_dates:
            spy_px = float(spy_close.at[dt])
            spy_200_val = float(spy_200.at[dt]) if pd.notna(spy_200.at[dt]) else spy_px
            spy_50_val = float(spy_50.at[dt]) if pd.notna(spy_50.at[dt]) else spy_px
            spy_low_val = float(spy_20d_low.at[dt]) if pd.notna(spy_20d_low.at[dt]) else spy_px

            rebound_from_low = (spy_px / spy_low_val - 1.0) if spy_low_val > 0 else 0.0
            full_regime = (spy_px > spy_200_val) or (
                (spy_px > spy_50_val) and (rebound_from_low >= 0.05)
            )
            partial_regime = (not full_regime) and (spy_px > spy_50_val)

            snapshot = []
            for sym in config.UNIVERSE:
                if sym not in prices.columns:
                    continue
                px = prices.at[dt, sym]
                dma = asset_dma.at[dt, sym]
                mom = asset_mom.at[dt, sym]
                if pd.notna(px) and pd.notna(dma) and pd.notna(mom):
                    snapshot.append({
                        "symbol": sym,
                        "close": float(px),
                        "above_dma": float(px) > float(dma),
                        "momentum": float(mom),
                    })

            sig_df = pd.DataFrame(snapshot)
            if not sig_df.empty:
                sig_df["rank_pct"] = sig_df["momentum"].rank(pct=True)
                sig_df = sig_df.sort_values("momentum", ascending=False).reset_index(drop=True)
                sig_map = sig_df.set_index("symbol").to_dict("index")

                # Exits
                to_exit = []
                for sym, pos in positions.items():
                    info = sig_map.get(sym)
                    if not info:
                        continue
                    px = info["close"]
                    stop_px = pos["peak_close"] * (1.0 - config.TRAILING_STOP_PCT)
                    hit_stop = px < stop_px
                    lost_trend = (info["rank_pct"] < config.RANK_EXIT_PERCENTILE) and (not info["above_dma"])
                    if hit_stop or lost_trend:
                        reason = "TRAILING_STOP" if hit_stop else "RANK_AND_DMA"
                        to_exit.append((sym, px, reason))

                for sym, px, reason in to_exit:
                    pos = positions.pop(sym)
                    fill_px = px * (1.0 - slip)
                    proceeds = pos["qty"] * fill_px
                    cash += proceeds
                    pnl_pct = (fill_px / pos["entry_price"]) - 1.0
                    if reason == "TRAILING_STOP":
                        cooldowns[sym] = add_trading_days(sim_dates, i, COOLDOWN_TRADING_DAYS)

                    trades.append({
                        "symbol": sym,
                        "entry_date": pos["entry_date"].strftime("%Y-%m-%d"),
                        "exit_date": dt.strftime("%Y-%m-%d"),
                        "entry_price": round(pos["entry_price"], 2),
                        "exit_price": round(fill_px, 2),
                        "pnl_pct": round(pnl_pct * 100, 2),
                        "reason": reason,
                    })

                # Recompute equity for slot sizing
                invested = sum(
                    pos["qty"] * float(prices.at[dt, sym])
                    for sym, pos in positions.items()
                    if pd.notna(prices.at[dt, sym])
                )
                total_equity = cash + invested
                target_slot_usd = min(total_equity / config.TOP_N_HOLDINGS, config.MAX_POSITION_USD)
                if partial_regime:
                    target_slot_usd *= 0.5

                # Entries with tiered regime + stop-out cooldown
                active_cooldowns = {k for k, unlock_dt in cooldowns.items() if unlock_dt > dt}
                open_slots = config.TOP_N_HOLDINGS - len(positions)

                if open_slots > 0 and (full_regime or partial_regime):
                    slot_cap = open_slots if full_regime else min(open_slots, PARTIAL_REGIME_SLOT_CAP)
                    candidates = sig_df[
                        (sig_df["above_dma"])
                        & (~sig_df["symbol"].isin(positions.keys()))
                        & (~sig_df["symbol"].isin(active_cooldowns))
                    ].head(slot_cap)

                    for _, row in candidates.iterrows():
                        sym = row["symbol"]
                        alloc = min(target_slot_usd, cash)
                        if alloc < config.MIN_ORDER_USD:
                            continue
                        fill_px = row["close"] * (1.0 + slip)
                        qty = alloc / fill_px
                        cash -= alloc
                        positions[sym] = {
                            "qty": qty,
                            "entry_price": fill_px,
                            "entry_date": dt,
                            "peak_close": row["close"],
                        }

            # Refresh end-of-day portfolio value
            invested = sum(
                pos["qty"] * float(prices.at[dt, sym])
                for sym, pos in positions.items()
                if pd.notna(prices.at[dt, sym])
            )
            port_value = cash + invested

        cash_pct = (cash / port_value * 100.0) if port_value > 0 else 100.0
        equity_rows.append({
            "date": dt,
            "algo_equity": port_value,
            "cash_usd": cash,
            "cash_pct": round(cash_pct, 2),
            "spy_close": float(spy_close.at[dt]),
            "n_positions": len(positions),
            "holdings": ",".join(sorted(positions.keys())),
        })

    eq_df = pd.DataFrame(equity_rows).set_index("date")
    eq_df["spy_equity"] = INITIAL_CAPITAL_USD * (eq_df["spy_close"] / eq_df["spy_close"].iloc[0])

    algo_m = compute_metrics(eq_df["algo_equity"])
    spy_m = compute_metrics(eq_df["spy_equity"])

    eq_df.to_csv(CSV_EQUITY)
    trades_df = pd.DataFrame(trades)
    trades_df.to_csv(CSV_TRADES, index=False)

    print("\n" + "=" * 64)
    print(f"5-YEAR BACKTEST SUMMARY ({eq_df.index[0].date()} -> {eq_df.index[-1].date()})")
    print("=" * 64)
    print(f"{'Metric':<24} {'Algo (Patched)':>18} {'SPY Buy & Hold':>18}")
    print("-" * 64)
    print(f"{'Final Value ($)':<24} ${algo_m['final_value']:>17,.2f} ${spy_m['final_value']:>17,.2f}")
    print(f"{'Total Return':<24} {algo_m['total_return']*100:>17.2f}% {spy_m['total_return']*100:>17.2f}%")
    print(f"{'CAGR':<24} {algo_m['cagr']*100:>17.2f}% {spy_m['cagr']*100:>17.2f}%")
    print(f"{'Max Drawdown':<24} {algo_m['max_dd']*100:>17.2f}% {spy_m['max_dd']*100:>17.2f}%")
    print(f"{'Annualized Vol':<24} {algo_m['ann_vol']*100:>17.2f}% {spy_m['ann_vol']*100:>17.2f}%")
    print(f"{'Sharpe (rf=4%)':<24} {algo_m['sharpe']:>18.2f} {spy_m['sharpe']:>18.2f}")
    print(f"{'Calmar Ratio':<24} {algo_m['calmar']:>18.2f} {spy_m['calmar']:>18.2f}")
    print(f"{'Avg Cash %':<24} {eq_df['cash_pct'].mean():>17.2f}% {'0.00%':>18}")

    if not trades_df.empty:
        wins = (trades_df["pnl_pct"] > 0).mean() * 100
        avg_win = trades_df.loc[trades_df["pnl_pct"] > 0, "pnl_pct"].mean()
        avg_loss = trades_df.loc[trades_df["pnl_pct"] <= 0, "pnl_pct"].mean()
        print("-" * 64)
        print(f"Closed Trades: {len(trades_df)} | Win Rate: {wins:.1f}% | Avg Win: {avg_win:.1f}% | Avg Loss: {avg_loss:.1f}%")

    print("\n--- Calendar Year Returns ---")
    ye_algo = eq_df["algo_equity"].resample("YE").last()
    ye_spy = eq_df["spy_equity"].resample("YE").last()
    yr_algo = ye_algo.pct_change()
    yr_spy = ye_spy.pct_change()
    yr_algo.iloc[0] = (ye_algo.iloc[0] / INITIAL_CAPITAL_USD) - 1.0
    yr_spy.iloc[0] = (ye_spy.iloc[0] / INITIAL_CAPITAL_USD) - 1.0
    for idx in yr_algo.index:
        print(f"{idx.year}:  Algo = {yr_algo.loc[idx]*100:>6.2f}%  |  SPY = {yr_spy.loc[idx]*100:>6.2f}%")

    print(f"\n[DONE] Saved {CSV_EQUITY} and {CSV_TRADES}.")


if __name__ == "__main__":
    run_backtest()
