import pandas as pd
import numpy as np
import os
import warnings
warnings.filterwarnings("ignore")

DATA_DIR = "data"
EMA_PERIOD = 100
SD_WINDOW = 100
SD_MULT = 2.0
TOP_N = 10
INITIAL_CAPITAL = 100_000

TICKERS = [
    "SPY", "QQQ", "IWM", "DIA", "EEM", "GLD", "TLT", "HYG", "XLF", "XLE",
    "TQQQ", "SQQQ", "SOXL", "UVXY", "ARKK", "AAPL", "MSFT", "AMZN", "GOOGL",
    "META", "NVDA", "TSLA", "NFLX", "AMD", "INTC", "PLTR", "MSTR", "COIN",
    "GME", "BABA", "SMCI", "SOFI", "HOOD", "RIVN", "NIO", "BAC", "GS", "JPM",
    "C", "WFC", "XOM", "CVX", "BA", "DIS", "UBER", "MARA", "RIOT", "LCID", "F",
]


def load_ticker(ticker):
    path = os.path.join(DATA_DIR, f"{ticker}_1h.csv")
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    df.index = pd.to_datetime(df.index, utc=True).tz_convert("America/New_York")
    df = df[["Close"]].rename(columns={"Close": ticker})
    return df


print("Loading data...")
frames = []
for t in TICKERS:
    df = load_ticker(t)
    if df is not None:
        frames.append(df)

prices = pd.concat(frames, axis=1).sort_index()
prices = prices.dropna(how="all")

ema100 = pd.DataFrame(index=prices.index)
rolling_std = pd.DataFrame(index=prices.index)
for ticker in prices.columns:
    s = prices[ticker].dropna()
    ema100[ticker] = s.ewm(span=EMA_PERIOD, adjust=False).mean().reindex(prices.index)
    rolling_std[ticker] = s.rolling(SD_WINDOW).std().reindex(prices.index)

above_ema = prices > ema100
ema_distance = (prices - ema100) / ema100
eligible_score = ema_distance.where(above_ema)

def get_top_n(row, n):
    valid = row.dropna()
    return valid.nlargest(n).index.tolist() if len(valid) else []


print("Running backtest with per-ticker tracking...\n")
capital = INITIAL_CAPITAL
positions = {}

# Per-ticker trade log
trade_log = []

for i, ts in enumerate(prices.index):
    if i < EMA_PERIOD:
        continue

    current_prices = prices.loc[ts]

    for ticker, pos in list(positions.items()):
        cp = current_prices.get(ticker)
        if pd.isna(cp) or cp <= 0:
            continue

        entry_price = pos["entry_price"]
        position_return = (cp - entry_price) / entry_price
        e100 = ema100.loc[ts, ticker] if ticker in ema100.columns else np.nan
        std = rolling_std.loc[ts, ticker] if ticker in rolling_std.columns else np.nan

        if pd.isna(e100) or pd.isna(std):
            continue

        stop_level = entry_price - SD_MULT * std
        sell = False
        reason = ""

        if position_return < 0 and cp < stop_level:
            sell = True
            reason = "2SD stop"
        elif position_return > 0 and cp < e100:
            sell = True
            reason = "EMA cross (winner)"

        if sell:
            pnl = (cp - entry_price) * pos["shares"]
            pnl_pct = position_return * 100
            capital += pos["shares"] * cp
            trade_log.append({
                "ticker": ticker,
                "entry_price": round(entry_price, 4),
                "exit_price": round(cp, 4),
                "pnl_pct": round(pnl_pct, 2),
                "pnl_$": round(pnl, 2),
                "exit_reason": reason,
                "entry_time": pos["entry_time"],
                "exit_time": ts,
            })
            del positions[ticker]

    slots = TOP_N - len(positions)
    if slots > 0:
        top = get_top_n(eligible_score.loc[ts], TOP_N)
        new_buys = [t for t in top if t not in positions][:slots]
        if new_buys and capital > 0:
            alloc_per = capital / len(new_buys)
            for ticker in new_buys:
                cp = current_prices.get(ticker, 0)
                if cp and cp > 0:
                    shares = alloc_per / cp
                    positions[ticker] = {
                        "shares": shares,
                        "entry_price": cp,
                        "entry_time": ts,
                    }
                    capital -= shares * cp

# Close any remaining open positions at last price
last_ts = prices.index[-1]
for ticker, pos in positions.items():
    cp = prices.loc[last_ts, ticker]
    if pd.notna(cp) and cp > 0:
        pnl = (cp - pos["entry_price"]) * pos["shares"]
        trade_log.append({
            "ticker": ticker,
            "entry_price": round(pos["entry_price"], 4),
            "exit_price": round(cp, 4),
            "pnl_pct": round((cp - pos["entry_price"]) / pos["entry_price"] * 100, 2),
            "pnl_$": round(pnl, 2),
            "exit_reason": "end of data",
            "entry_time": pos["entry_time"],
            "exit_time": last_ts,
        })

trades = pd.DataFrame(trade_log)
trades.to_csv("data/trade_log.csv", index=False)

# --- Per-ticker summary ---
summary = trades.groupby("ticker").agg(
    trades=("pnl_$", "count"),
    win_rate=("pnl_pct", lambda x: (x > 0).mean() * 100),
    avg_return_pct=("pnl_pct", "mean"),
    total_pnl=("pnl_$", "sum"),
    best_trade_pct=("pnl_pct", "max"),
    worst_trade_pct=("pnl_pct", "min"),
).round(2).sort_values("total_pnl", ascending=False)

print("=" * 75)
print("  TOP PERFORMERS  (sorted by total P&L)")
print("=" * 75)
print(f"{'Ticker':<8} {'Trades':>6} {'Win%':>7} {'Avg Ret%':>9} {'Total P&L':>12} {'Best%':>8} {'Worst%':>8}")
print("-" * 75)
for ticker, row in summary.head(15).iterrows():
    print(f"{ticker:<8} {int(row.trades):>6} {row.win_rate:>7.1f} {row.avg_return_pct:>9.2f} "
          f"${row.total_pnl:>11,.0f} {row.best_trade_pct:>8.1f} {row.worst_trade_pct:>8.1f}")

print("\n")
print("=" * 75)
print("  WORST PERFORMERS")
print("=" * 75)
print(f"{'Ticker':<8} {'Trades':>6} {'Win%':>7} {'Avg Ret%':>9} {'Total P&L':>12} {'Best%':>8} {'Worst%':>8}")
print("-" * 75)
for ticker, row in summary.tail(10).iterrows():
    print(f"{ticker:<8} {int(row.trades):>6} {row.win_rate:>7.1f} {row.avg_return_pct:>9.2f} "
          f"${row.total_pnl:>11,.0f} {row.best_trade_pct:>8.1f} {row.worst_trade_pct:>8.1f}")

print(f"\nTotal trades across all tickers: {len(trades)}")
print("Full trade log saved to data/trade_log.csv")
