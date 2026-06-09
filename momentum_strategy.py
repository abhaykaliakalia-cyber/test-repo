import pandas as pd
import numpy as np
import os
import warnings
warnings.filterwarnings("ignore")

# --- Parameters ---
DATA_DIR = "data"
TOP_N = 10
EMA_PERIOD = 100
SD_WINDOW = 100      # rolling window for std dev used in 2SD stop
SD_MULT = 2.0        # number of standard deviations for stop loss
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


# --- Load and align all tickers ---
print("Loading data...")
frames = []
for t in TICKERS:
    df = load_ticker(t)
    if df is not None:
        frames.append(df)

prices = pd.concat(frames, axis=1).sort_index()
prices = prices.dropna(how="all")
print(f"Loaded {prices.shape[1]} tickers, {len(prices)} hourly bars\n")

# --- Pre-compute EMA100 and rolling std for all tickers ---
ema100 = pd.DataFrame(index=prices.index)
rolling_std = pd.DataFrame(index=prices.index)

for ticker in prices.columns:
    s = prices[ticker].dropna()
    ema100[ticker] = s.ewm(span=EMA_PERIOD, adjust=False).mean().reindex(prices.index)
    rolling_std[ticker] = s.rolling(SD_WINDOW).std().reindex(prices.index)

# Entry: price above EMA100
above_ema = prices > ema100

# Rank eligible tickers by distance above EMA (strongest momentum first)
ema_distance = (prices - ema100) / ema100
eligible_score = ema_distance.where(above_ema)

def get_top_n(row, n):
    valid = row.dropna()
    if len(valid) == 0:
        return []
    return valid.nlargest(n).index.tolist()


# --- Portfolio simulation ---
print("Running backtest...")
capital = INITIAL_CAPITAL
portfolio_value = []

# Track per-position state: entry_price, shares
positions = {}  # ticker -> {"shares": float, "entry_price": float}

for i, ts in enumerate(prices.index):
    if i < EMA_PERIOD:
        portfolio_value.append(capital)
        continue

    current_prices = prices.loc[ts]

    # --- Check exits for all open positions ---
    to_sell = []
    for ticker, pos in positions.items():
        cp = current_prices.get(ticker)
        if pd.isna(cp) or cp <= 0:
            continue

        entry_price = pos["entry_price"]
        position_return = (cp - entry_price) / entry_price

        e100 = ema100.loc[ts, ticker] if ticker in ema100.columns else np.nan
        std = rolling_std.loc[ts, ticker] if ticker in rolling_std.columns else np.nan

        if pd.isna(e100) or pd.isna(std):
            continue

        # Exit rule 1: return is negative AND price < entry - 2*SD
        stop_level = entry_price - SD_MULT * std
        if position_return < 0 and cp < stop_level:
            to_sell.append(ticker)
            continue

        # Exit rule 2: return is positive AND price crosses below EMA100
        if position_return > 0 and cp < e100:
            to_sell.append(ticker)

    for ticker in to_sell:
        cp = current_prices.get(ticker, 0)
        capital += positions.pop(ticker)["shares"] * cp

    # --- Entry: top N eligible tickers not already held ---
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
                    positions[ticker] = {"shares": shares, "entry_price": cp}
                    capital -= shares * cp

    # Mark to market
    port_val = capital + sum(
        pos["shares"] * current_prices.get(t, 0)
        for t, pos in positions.items()
    )
    portfolio_value.append(port_val)

# --- Results ---
pv = pd.Series(portfolio_value, index=prices.index)
pv = pv[pv > 0]

total_return = (pv.iloc[-1] / INITIAL_CAPITAL - 1) * 100
peak = pv.cummax()
drawdown = (pv - peak) / peak
max_dd = drawdown.min() * 100

hours_per_year = 6.5 * 252
n_hours = len(pv)
cagr = ((pv.iloc[-1] / INITIAL_CAPITAL) ** (hours_per_year / n_hours) - 1) * 100

hourly_returns = pv.pct_change().dropna()
sharpe = (hourly_returns.mean() / hourly_returns.std()) * np.sqrt(hours_per_year)

print("=" * 50)
print("  EMA100 + 2SD / EMA Cross Momentum Strategy")
print("=" * 50)
print(f"  Entry:           Price crosses above EMA({EMA_PERIOD})")
print(f"  Exit (losing):   Price < entry - {SD_MULT}*SD (2SD stop)")
print(f"  Exit (winning):  Price crosses below EMA({EMA_PERIOD})")
print(f"  Top N held:      {TOP_N}")
print("-" * 50)
print(f"  Period:          {pv.index[0].date()} -> {pv.index[-1].date()}")
print(f"  Initial capital: ${INITIAL_CAPITAL:,.0f}")
print(f"  Final value:     ${pv.iloc[-1]:,.0f}")
print(f"  Total return:    {total_return:.1f}%")
print(f"  CAGR:            {cagr:.1f}%")
print(f"  Max drawdown:    {max_dd:.1f}%")
print(f"  Sharpe ratio:    {sharpe:.2f}")
print("=" * 50)

pv.to_csv("data/portfolio_value.csv", header=["portfolio_value"])
print("\nPortfolio value series saved to data/portfolio_value.csv")
