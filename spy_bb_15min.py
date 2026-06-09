import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import warnings
warnings.filterwarnings("ignore")

DATA_DIR  = "data"
BB_PERIOD = 50
BB_STD    = 3.0

# Load SPY 15-min
df = pd.read_csv(f"{DATA_DIR}/SPY_15min.csv", index_col=0, parse_dates=True)
df.index = pd.to_datetime(df.index, utc=True).tz_convert("America/New_York")
df = df[["Close"]].sort_index()

# Bollinger Bands
df["sma"]   = df["Close"].rolling(BB_PERIOD).mean()
df["std"]   = df["Close"].rolling(BB_PERIOD).std()
df["upper"] = df["sma"] + BB_STD * df["std"]
df["lower"] = df["sma"] - BB_STD * df["std"]
df = df.dropna()

entries = df[df["Close"] <= df["lower"]]
exits   = df[df["Close"] >= df["upper"]]

# --- Paired trades ---
entry_times = entries.index.tolist()
exit_times  = exits.index.tolist()
trades = []
for et in entry_times:
    future = [x for x in exit_times if x > et]
    if future:
        xt = future[0]
        ep, xp = entries.loc[et, "Close"], exits.loc[xt, "Close"]
        trades.append({"entry_time": et, "entry_price": ep,
                       "exit_time": xt, "exit_price": xp,
                       "pnl_pct": (xp - ep) / ep * 100})

# --- Print signals ---
print(f"SPY  |  Bollinger Bands (SMA {BB_PERIOD}, {BB_STD} SD)  |  15-min")
print(f"Data: {df.index[0].strftime('%Y-%m-%d')} -> {df.index[-1].strftime('%Y-%m-%d')}")
print(f"\n{'='*68}")
print(f"  ENTRY SIGNALS — {len(entries)} total")
print(f"{'='*68}")
print(f"  {'Date/Time':<22} {'Close':>8} {'Lower Band':>12}")
print(f"  {'-'*44}")
for ts, row in entries.iterrows():
    print(f"  {ts.strftime('%Y-%m-%d  %H:%M'):<22} {row.Close:>8.2f} {row.lower:>12.2f}")

print(f"\n{'='*68}")
print(f"  EXIT SIGNALS — {len(exits)} total")
print(f"{'='*68}")
print(f"  {'Date/Time':<22} {'Close':>8} {'Upper Band':>12}")
print(f"  {'-'*44}")
for ts, row in exits.iterrows():
    print(f"  {ts.strftime('%Y-%m-%d  %H:%M'):<22} {row.Close:>8.2f} {row.upper:>12.2f}")

if trades:
    t = pd.DataFrame(trades)
    wins = t[t.pnl_pct > 0]
    print(f"\n{'='*68}")
    print(f"  PAIRED TRADES")
    print(f"{'='*68}")
    print(f"  {'Entry':<22} {'Entry$':>7}  {'Exit':<22} {'Exit$':>7}  {'P&L%':>7}")
    print(f"  {'-'*64}")
    for _, r in t.iterrows():
        print(f"  {r.entry_time.strftime('%Y-%m-%d  %H:%M'):<22} {r.entry_price:>7.2f}  "
              f"{r.exit_time.strftime('%Y-%m-%d  %H:%M'):<22} {r.exit_price:>7.2f}  {r.pnl_pct:>+7.2f}%")
    print(f"\n  Trades: {len(t)}  |  Win rate: {len(wins)/len(t)*100:.0f}%  |  "
          f"Avg: {t.pnl_pct.mean():.2f}%  |  Best: {t.pnl_pct.max():.2f}%  |  Worst: {t.pnl_pct.min():.2f}%")

# --- Plot ---
fig, (ax1, ax2) = plt.subplots(
    2, 1, figsize=(22, 11),
    gridspec_kw={"height_ratios": [3, 1]},
    sharex=True
)
fig.patch.set_facecolor("#0e1117")
for ax in (ax1, ax2):
    ax.set_facecolor("#0e1117")
    ax.tick_params(colors="white")
    ax.spines[:].set_color("#333")

ax1.plot(df.index, df["Close"], color="#e0e0e0", linewidth=0.8, label="SPY Close", zorder=2)
ax1.plot(df.index, df["sma"],   color="#f0c040", linewidth=1.0, linestyle="--", label="SMA 50", zorder=2)
ax1.plot(df.index, df["upper"], color="#4fc3f7", linewidth=0.8, label="Upper Band (+3SD)", zorder=2)
ax1.plot(df.index, df["lower"], color="#ef9a9a", linewidth=0.8, label="Lower Band (−3SD)", zorder=2)
ax1.fill_between(df.index, df["upper"], df["lower"], color="#ffffff", alpha=0.03)

ax1.scatter(entries.index, entries["Close"], marker="^", color="#00e676", s=80, zorder=5, label=f"BUY ({len(entries)})")
ax1.scatter(exits.index,   exits["Close"],   marker="v", color="#ff1744", s=80, zorder=5, label=f"SELL ({len(exits)})")

for ts, row in entries.iterrows():
    ax1.annotate(f"{row.Close:.0f}", xy=(ts, row.Close),
                 xytext=(0, -13), textcoords="offset points",
                 color="#00e676", fontsize=6, ha="center")
for ts, row in exits.iterrows():
    ax1.annotate(f"{row.Close:.0f}", xy=(ts, row.Close),
                 xytext=(0, 7), textcoords="offset points",
                 color="#ff1744", fontsize=6, ha="center")

ax1.set_title("SPY  |  Bollinger Bands (SMA 50, ±3 SD)  |  15-min",
              color="white", fontsize=14, pad=10)
ax1.set_ylabel("Price ($)", color="white")
ax1.legend(loc="upper left", facecolor="#1a1a2e", labelcolor="white", fontsize=8, framealpha=0.8)
ax1.yaxis.label.set_color("white")

for ts in entries.index:
    ax1.axvline(ts, color="#00e676", alpha=0.07, linewidth=0.5)
    ax2.axvline(ts, color="#00e676", alpha=0.07, linewidth=0.5)
for ts in exits.index:
    ax1.axvline(ts, color="#ff1744", alpha=0.10, linewidth=0.5)
    ax2.axvline(ts, color="#ff1744", alpha=0.10, linewidth=0.5)

df["bandwidth"] = (df["upper"] - df["lower"]) / df["sma"] * 100
ax2.fill_between(df.index, df["bandwidth"], color="#7e57c2", alpha=0.5, label="Band Width %")
ax2.plot(df.index, df["bandwidth"], color="#b39ddb", linewidth=0.6)
ax2.set_ylabel("Band Width %", color="white")
ax2.set_xlabel("Date", color="white")
ax2.yaxis.label.set_color("white")
ax2.legend(loc="upper left", facecolor="#1a1a2e", labelcolor="white", fontsize=8, framealpha=0.8)

ax2.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
ax2.xaxis.set_major_locator(mdates.WeekdayLocator(interval=1))
plt.setp(ax2.xaxis.get_majorticklabels(), rotation=30, ha="right", color="white")

plt.tight_layout()
out = "data/spy_bb_15min.png"
plt.savefig(out, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
print(f"\nChart saved to {out}")
plt.show()
