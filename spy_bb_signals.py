import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings("ignore")

DATA_DIR  = "data"
BB_PERIOD = 50
BB_STD    = 3.0

# Load SPY
df = pd.read_csv(f"{DATA_DIR}/SPY_1h.csv", index_col=0, parse_dates=True)
df.index = pd.to_datetime(df.index, utc=True).tz_convert("America/New_York")
df = df[["Close", "High", "Low", "Open"]].sort_index()

# Bollinger Bands
df["sma"]   = df["Close"].rolling(BB_PERIOD).mean()
df["std"]   = df["Close"].rolling(BB_PERIOD).std()
df["upper"] = df["sma"] + BB_STD * df["std"]
df["lower"] = df["sma"] - BB_STD * df["std"]
df = df.dropna()

# --- Signal logic (like TradingView: fires every time band is touched) ---
# Entry  : close <= lower band
# Exit   : close >= upper band
df["entry_signal"] = df["Close"] <= df["lower"]
df["exit_signal"]  = df["Close"] >= df["upper"]

entries = df[df["entry_signal"]][["Close", "lower", "upper", "sma"]]
exits   = df[df["exit_signal"]][["Close", "lower", "upper", "sma"]]

print(f"SPY  |  Bollinger Bands (SMA {BB_PERIOD}, {BB_STD} SD)  |  1H")
print(f"Data range: {df.index[0].strftime('%Y-%m-%d')} -> {df.index[-1].strftime('%Y-%m-%d')}\n")

print("=" * 72)
print(f"  ENTRY SIGNALS (close <= lower band)   —  {len(entries)} signals")
print("=" * 72)
print(f"  {'Date/Time':<22} {'Close':>8} {'Lower Band':>12} {'Mid (SMA)':>11}")
print("-" * 72)
for ts, row in entries.iterrows():
    print(f"  {ts.strftime('%Y-%m-%d  %H:%M'):<22} {row.Close:>8.2f} {row.lower:>12.2f} {row.sma:>11.2f}")

print(f"\n{'=' * 72}")
print(f"  EXIT SIGNALS  (close >= upper band)   —  {len(exits)} signals")
print("=" * 72)
print(f"  {'Date/Time':<22} {'Close':>8} {'Upper Band':>12} {'Mid (SMA)':>11}")
print("-" * 72)
for ts, row in exits.iterrows():
    print(f"  {ts.strftime('%Y-%m-%d  %H:%M'):<22} {row.Close:>8.2f} {row.upper:>12.2f} {row.sma:>11.2f}")

# --- Paired trades (entry -> next exit) ---
print(f"\n{'=' * 72}")
print("  PAIRED TRADES  (entry -> next exit)")
print("=" * 72)
print(f"  {'Entry Time':<22} {'Entry $':>8}  {'Exit Time':<22} {'Exit $':>8}  {'P&L %':>7}")
print("-" * 72)

entry_times = entries.index.tolist()
exit_times  = exits.index.tolist()
trades = []

for et in entry_times:
    # find the first exit AFTER this entry
    future_exits = [x for x in exit_times if x > et]
    if future_exits:
        xt = future_exits[0]
        ep = entries.loc[et, "Close"]
        xp = exits.loc[xt, "Close"]
        pnl = (xp - ep) / ep * 100
        trades.append({"entry_time": et, "entry_price": ep, "exit_time": xt, "exit_price": xp, "pnl_pct": pnl})
        print(f"  {et.strftime('%Y-%m-%d  %H:%M'):<22} {ep:>8.2f}  "
              f"{xt.strftime('%Y-%m-%d  %H:%M'):<22} {xp:>8.2f}  {pnl:>+7.2f}%")
    else:
        ep = entries.loc[et, "Close"]
        print(f"  {et.strftime('%Y-%m-%d  %H:%M'):<22} {ep:>8.2f}  {'(no exit yet)':<22} {'':>8}  {'':>7}")

if trades:
    t = pd.DataFrame(trades)
    wins = t[t.pnl_pct > 0]
    print(f"\n  Total paired trades : {len(t)}")
    print(f"  Win rate            : {len(wins)/len(t)*100:.0f}%")
    print(f"  Avg return          : {t.pnl_pct.mean():.2f}%")
    print(f"  Best trade          : {t.pnl_pct.max():.2f}%")
    print(f"  Worst trade         : {t.pnl_pct.min():.2f}%")

print("=" * 72)

df[["Close","sma","upper","lower","entry_signal","exit_signal"]].to_csv("data/spy_bb_signals.csv")
print("\nFull signal data saved to data/spy_bb_signals.csv")
