import pandas as pd
import numpy as np
from scipy.stats import norm
import warnings
warnings.filterwarnings("ignore")

# --- Parameters ---
DATA_DIR       = "data"
BB_PERIOD      = 50
BB_STD         = 2.0
DTE            = 45          # days to expiration at purchase
OTM_OFFSET_PCT = 0.05        # ~5% OTM strike
RISK_FREE      = 0.05        # annual risk-free rate
HV_WINDOW      = 30          # bars for historical vol estimate (hourly)
HOURS_PER_YEAR = 6.5 * 252
CONTRACT_MULT  = 100         # 1 contract = 100 shares
INITIAL_CAPITAL = 100_000
CAPITAL_PER_TRADE_PCT = 0.10  # use 10% of current capital per trade


# --- Black-Scholes call price ---
def bs_call(S, K, T, r, sigma):
    """S=spot, K=strike, T=years to expiry, r=rate, sigma=annualised vol"""
    if T <= 0 or sigma <= 0 or S <= 0:
        return max(S - K, 0)
    d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)


def bs_delta(S, K, T, r, sigma):
    if T <= 0 or sigma <= 0 or S <= 0:
        return 1.0 if S > K else 0.0
    d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    return norm.cdf(d1)


# --- Load SPY 1h data ---
df = pd.read_csv(f"{DATA_DIR}/SPY_1h.csv", index_col=0, parse_dates=True)
df.index = pd.to_datetime(df.index, utc=True).tz_convert("America/New_York")
df = df[["Close", "High", "Low"]].sort_index()
print(f"Loaded {len(df)} hourly bars  [{df.index[0].date()} -> {df.index[-1].date()}]\n")

# --- Bollinger Bands (50 SMA, 3 SD) ---
df["sma"]    = df["Close"].rolling(BB_PERIOD).mean()
df["std"]    = df["Close"].rolling(BB_PERIOD).std()
df["upper"]  = df["sma"] + BB_STD * df["std"]
df["lower"]  = df["sma"] - BB_STD * df["std"]

# --- Historical volatility (annualised, rolling) ---
log_ret = np.log(df["Close"] / df["Close"].shift(1))
df["hv"] = log_ret.rolling(HV_WINDOW).std() * np.sqrt(HOURS_PER_YEAR)

# --- Signals ---
# Buy when close touches or crosses below lower band
df["touch_lower"] = df["Close"] <= df["lower"]
# Sell when close touches or crosses above upper band
df["touch_upper"] = df["Close"] >= df["upper"]

df = df.dropna()

# --- Backtest ---
print("Running backtest...")
capital   = INITIAL_CAPITAL
position  = None   # dict when in trade
trade_log = []
portfolio_value = []

for ts, row in df.iterrows():
    S     = row["Close"]
    hv    = row["hv"] if row["hv"] > 0.01 else 0.15  # floor at 15% vol

    # Mark-to-market open position
    if position is not None:
        T_remaining = max(position["T_entry"] - (1 / HOURS_PER_YEAR), 0)
        position["T_remaining"] = T_remaining
        current_price = bs_call(S, position["strike"], T_remaining, RISK_FREE, hv)
        position["current_value"] = current_price * CONTRACT_MULT * position["contracts"]

    port_val = capital + (position["current_value"] if position else 0)
    portfolio_value.append({"ts": ts, "portfolio": port_val, "spy": S})

    # --- Exit: upper band hit OR option expiring (T <= 0) ---
    if position is not None:
        expired = position["T_remaining"] <= 0
        hit_upper = row["touch_upper"]

        if hit_upper or expired:
            exit_price = bs_call(S, position["strike"], position["T_remaining"], RISK_FREE, hv)
            exit_value = exit_price * CONTRACT_MULT * position["contracts"]
            pnl = exit_value - position["cost"]
            capital += exit_value

            trade_log.append({
                "entry_time":   position["entry_time"],
                "exit_time":    ts,
                "spy_entry":    round(position["spy_entry"], 2),
                "spy_exit":     round(S, 2),
                "strike":       round(position["strike"], 2),
                "entry_premium": round(position["cost"] / CONTRACT_MULT, 4),
                "exit_premium":  round(exit_price, 4),
                "pnl_usd":      round(pnl, 2),
                "pnl_pct":      round(pnl / position["cost"] * 100, 2),
                "reason":       "upper band" if hit_upper else "expiry",
            })
            position = None

    # --- Entry: lower band hit AND no open position ---
    if position is None and row["touch_lower"]:
        strike    = round(S * (1 + OTM_OFFSET_PCT), 0)   # ~5% OTM
        T_entry   = DTE / 365
        premium   = bs_call(S, strike, T_entry, RISK_FREE, hv)
        alloc = capital * CAPITAL_PER_TRADE_PCT
        contracts = max(1, int(alloc / (premium * CONTRACT_MULT)))
        cost = premium * CONTRACT_MULT * contracts

        if cost > 0 and capital >= cost:
            capital -= cost
            position = {
                "entry_time":    ts,
                "spy_entry":     S,
                "strike":        strike,
                "T_entry":       T_entry,
                "T_remaining":   T_entry,
                "cost":          cost,
                "contracts":     contracts,
                "current_value": cost,
            }

# --- Results ---
pv = pd.DataFrame(portfolio_value).set_index("ts")
series = pv["portfolio"]

total_ret = (series.iloc[-1] / INITIAL_CAPITAL - 1) * 100
cagr      = ((series.iloc[-1] / INITIAL_CAPITAL) ** (HOURS_PER_YEAR / len(series)) - 1) * 100
max_dd    = ((series - series.cummax()) / series.cummax()).min() * 100
sharpe    = (series.pct_change().dropna().mean() / series.pct_change().dropna().std()) * np.sqrt(HOURS_PER_YEAR)

trades = pd.DataFrame(trade_log)
wins   = trades[trades["pnl_usd"] > 0]
losses = trades[trades["pnl_usd"] <= 0]

print("=" * 54)
print("  SPY Long Call  |  BB(50, 2SD)  |  5% OTM  |  45 DTE")
print("=" * 54)
print(f"  Period:          {series.index[0].date()} -> {series.index[-1].date()}")
print(f"  Initial capital: $100,000")
print(f"  Final value:     ${series.iloc[-1]:,.0f}")
print(f"  Total return:    {total_ret:.1f}%")
print(f"  CAGR:            {cagr:.1f}%")
print(f"  Max drawdown:    {max_dd:.1f}%")
print(f"  Sharpe ratio:    {sharpe:.2f}")
print("-" * 54)
print(f"  Total trades:    {len(trades)}")
if len(trades):
    print(f"  Win rate:        {len(wins)/len(trades)*100:.1f}%")
    print(f"  Avg P&L/trade:   ${trades['pnl_usd'].mean():,.0f}")
    print(f"  Avg win:         ${wins['pnl_usd'].mean():,.0f}  ({wins['pnl_pct'].mean():.1f}%)")
    print(f"  Avg loss:        ${losses['pnl_usd'].mean():,.0f}  ({losses['pnl_pct'].mean():.1f}%)")
    print(f"  Best trade:      ${trades['pnl_usd'].max():,.0f}  ({trades['pnl_pct'].max():.1f}%)")
    print(f"  Worst trade:     ${trades['pnl_usd'].min():,.0f}  ({trades['pnl_pct'].min():.1f}%)")
    upper_exits = trades[trades["reason"] == "upper band"]
    expiry_exits = trades[trades["reason"] == "expiry"]
    print(f"  Exits - upper band: {len(upper_exits)}  |  expired: {len(expiry_exits)}")
print("=" * 54)

trades.to_csv("data/spy_call_trades.csv", index=False)
series.to_csv("data/spy_call_portfolio.csv", header=["portfolio"])
print("\nTrade log  -> data/spy_call_trades.csv")
print("Portfolio  -> data/spy_call_portfolio.csv")
