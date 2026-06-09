import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings("ignore")

DATA_DIR = "data"
EMA_PERIOD = 100
SD_WINDOW = 100
SD_MULT = 2.0
TOP_N = 2
INITIAL_CAPITAL = 100_000
TICKERS = ["SPY", "NFLX"]


def load_ticker(t):
    df = pd.read_csv(f"{DATA_DIR}/{t}_1h.csv", index_col=0, parse_dates=True)
    df.index = pd.to_datetime(df.index, utc=True).tz_convert("America/New_York")
    return df[["Close"]].rename(columns={"Close": t})


frames = [load_ticker(t) for t in TICKERS]
prices = pd.concat(frames, axis=1).sort_index().dropna(how="all")

ema100 = pd.DataFrame(index=prices.index)
rolling_std = pd.DataFrame(index=prices.index)
for t in prices.columns:
    s = prices[t].dropna()
    ema100[t] = s.ewm(span=EMA_PERIOD, adjust=False).mean().reindex(prices.index)
    rolling_std[t] = s.rolling(SD_WINDOW).std().reindex(prices.index)

eligible_score = ((prices - ema100) / ema100).where(prices > ema100)


def get_top_n(row, n):
    v = row.dropna()
    return v.nlargest(n).index.tolist() if len(v) else []


capital = INITIAL_CAPITAL
positions = {}
portfolio_value = []
trade_log = []

for i, ts in enumerate(prices.index):
    if i < EMA_PERIOD:
        portfolio_value.append(capital)
        continue

    cp = prices.loc[ts]

    # Check exits
    for t, pos in list(positions.items()):
        p = cp.get(t)
        if pd.isna(p) or p <= 0:
            continue
        ret = (p - pos["entry_price"]) / pos["entry_price"]
        e = ema100.loc[ts, t]
        std = rolling_std.loc[ts, t]
        if pd.isna(e) or pd.isna(std):
            continue

        sell, reason = False, ""
        if ret < 0 and p < pos["entry_price"] - SD_MULT * std:
            sell, reason = True, "2SD stop"
        elif ret > 0 and p < e:
            sell, reason = True, "EMA cross (winner)"

        if sell:
            pnl = (p - pos["entry_price"]) * pos["shares"]
            trade_log.append({
                "ticker": t,
                "entry_time": pos["entry_time"],
                "exit_time": ts,
                "entry_price": round(pos["entry_price"], 4),
                "exit_price": round(p, 4),
                "pnl_pct": round(ret * 100, 2),
                "pnl_usd": round(pnl, 2),
                "reason": reason,
            })
            capital += pos["shares"] * p
            del positions[t]

    # Check entries
    slots = TOP_N - len(positions)
    if slots > 0:
        top = get_top_n(eligible_score.loc[ts], TOP_N)
        new_buys = [t for t in top if t not in positions][:slots]
        if new_buys and capital > 0:
            alloc = capital / len(new_buys)
            for t in new_buys:
                p = cp.get(t, 0)
                if p > 0:
                    shares = alloc / p
                    positions[t] = {"shares": shares, "entry_price": p, "entry_time": ts}
                    capital -= shares * p

    port_val = capital + sum(pos["shares"] * cp.get(t, 0) for t, pos in positions.items())
    portfolio_value.append(port_val)

# Close open positions at last bar
last_ts = prices.index[-1]
for t, pos in positions.items():
    p = prices.loc[last_ts, t]
    if pd.notna(p) and p > 0:
        pnl = (p - pos["entry_price"]) * pos["shares"]
        trade_log.append({
            "ticker": t,
            "entry_time": pos["entry_time"],
            "exit_time": last_ts,
            "entry_price": round(pos["entry_price"], 4),
            "exit_price": round(p, 4),
            "pnl_pct": round((p - pos["entry_price"]) / pos["entry_price"] * 100, 2),
            "pnl_usd": round(pnl, 2),
            "reason": "end of data",
        })

pv = pd.Series(portfolio_value, index=prices.index)
pv = pv[pv > 0]

total_ret = (pv.iloc[-1] / INITIAL_CAPITAL - 1) * 100
cagr = ((pv.iloc[-1] / INITIAL_CAPITAL) ** (6.5 * 252 / len(pv)) - 1) * 100
max_dd = ((pv - pv.cummax()) / pv.cummax()).min() * 100
sharpe = (pv.pct_change().dropna().mean() / pv.pct_change().dropna().std()) * np.sqrt(6.5 * 252)

trades = pd.DataFrame(trade_log)

print("=" * 52)
print("   SPY + NFLX  |  EMA100 + 2SD Strategy")
print("=" * 52)
print(f"  Period:          {pv.index[0].date()} -> {pv.index[-1].date()}")
print(f"  Initial capital: $100,000")
print(f"  Final value:     ${pv.iloc[-1]:,.0f}")
print(f"  Total return:    {total_ret:.1f}%")
print(f"  CAGR:            {cagr:.1f}%")
print(f"  Max drawdown:    {max_dd:.1f}%")
print(f"  Sharpe ratio:    {sharpe:.2f}")
print(f"  Total trades:    {len(trades)}")
print("-" * 52)

for t in TICKERS:
    td = trades[trades["ticker"] == t]
    if len(td):
        win_rate = (td["pnl_pct"] > 0).mean() * 100
        print(f"  {t:<6}  {len(td):>3} trades | win {win_rate:.0f}% | "
              f"avg {td['pnl_pct'].mean():.2f}% | P&L ${td['pnl_usd'].sum():,.0f}")

print("=" * 52)

trades.to_csv("data/spy_nflx_trades.csv", index=False)
print("\nTrade log saved to data/spy_nflx_trades.csv")
