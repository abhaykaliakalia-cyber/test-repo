import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import warnings
warnings.filterwarnings("ignore")

DATA_DIR  = "data"
BB_PERIOD = 50
BB_STD    = 3.0

# Load SPY
df = pd.read_csv(f"{DATA_DIR}/SPY_1h.csv", index_col=0, parse_dates=True)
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

# --- Plot ---
fig, (ax1, ax2) = plt.subplots(
    2, 1, figsize=(20, 11),
    gridspec_kw={"height_ratios": [3, 1]},
    sharex=True
)
fig.patch.set_facecolor("#0e1117")
for ax in (ax1, ax2):
    ax.set_facecolor("#0e1117")
    ax.tick_params(colors="white")
    ax.spines[:].set_color("#333")

# --- Top panel: price + bands ---
ax1.plot(df.index, df["Close"], color="#e0e0e0", linewidth=0.9, label="SPY Close", zorder=2)
ax1.plot(df.index, df["sma"],   color="#f0c040", linewidth=1.0, linestyle="--", label="SMA 50", zorder=2)
ax1.plot(df.index, df["upper"], color="#4fc3f7", linewidth=0.8, linestyle="-",  label="Upper Band (+3SD)", zorder=2)
ax1.plot(df.index, df["lower"], color="#ef9a9a", linewidth=0.8, linestyle="-",  label="Lower Band (−3SD)", zorder=2)
ax1.fill_between(df.index, df["upper"], df["lower"], color="#ffffff", alpha=0.03)

# Entry markers (green triangle up)
ax1.scatter(entries.index, entries["Close"],
            marker="^", color="#00e676", s=90, zorder=5, label=f"BUY ({len(entries)})")

# Exit markers (red triangle down)
ax1.scatter(exits.index, exits["Close"],
            marker="v", color="#ff1744", s=90, zorder=5, label=f"SELL ({len(exits)})")

# Annotate entry prices
for ts, row in entries.iterrows():
    ax1.annotate(f"{row.Close:.0f}",
                 xy=(ts, row.Close),
                 xytext=(0, -14), textcoords="offset points",
                 color="#00e676", fontsize=6.5, ha="center")

# Annotate exit prices
for ts, row in exits.iterrows():
    ax1.annotate(f"{row.Close:.0f}",
                 xy=(ts, row.Close),
                 xytext=(0, 8), textcoords="offset points",
                 color="#ff1744", fontsize=6.5, ha="center")

ax1.set_title("SPY  |  Bollinger Bands (SMA 50, ±3 SD)  |  1H",
              color="white", fontsize=14, pad=10)
ax1.set_ylabel("Price ($)", color="white")
ax1.legend(loc="upper left", facecolor="#1a1a2e", labelcolor="white", fontsize=8, framealpha=0.8)
ax1.yaxis.label.set_color("white")

# --- Bottom panel: band width (volatility) ---
df["bandwidth"] = (df["upper"] - df["lower"]) / df["sma"] * 100
ax2.fill_between(df.index, df["bandwidth"], color="#7e57c2", alpha=0.5, label="Band Width %")
ax2.plot(df.index, df["bandwidth"], color="#b39ddb", linewidth=0.6)
ax2.set_ylabel("Band Width %", color="white")
ax2.set_xlabel("Date", color="white")
ax2.yaxis.label.set_color("white")
ax2.legend(loc="upper left", facecolor="#1a1a2e", labelcolor="white", fontsize=8, framealpha=0.8)

# Shade entry/exit verticals across both panels
for ts in entries.index:
    ax1.axvline(ts, color="#00e676", alpha=0.07, linewidth=0.6)
    ax2.axvline(ts, color="#00e676", alpha=0.07, linewidth=0.6)
for ts in exits.index:
    ax1.axvline(ts, color="#ff1744", alpha=0.10, linewidth=0.6)
    ax2.axvline(ts, color="#ff1744", alpha=0.10, linewidth=0.6)

# X-axis formatting
ax2.xaxis.set_major_formatter(mdates.DateFormatter("%b '%y"))
ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
plt.setp(ax2.xaxis.get_majorticklabels(), rotation=30, ha="right", color="white")

plt.tight_layout()
out = "data/spy_bb_signals.png"
plt.savefig(out, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
print(f"Chart saved to {out}")
plt.show()
