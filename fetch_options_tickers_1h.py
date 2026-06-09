import yfinance as yf
import pandas as pd
import os
from datetime import datetime, timedelta

# Top 50 most active options tickers by volume
TICKERS = [
    # Index ETFs
    "SPY", "QQQ", "IWM", "DIA", "EEM",
    "GLD", "TLT", "HYG", "XLF", "XLE",
    "TQQQ", "SQQQ", "SOXL", "UVXY", "ARKK",
    # Mega-cap tech
    "AAPL", "MSFT", "AMZN", "GOOGL", "META",
    "NVDA", "TSLA", "NFLX", "AMD", "INTC",
    # High-vol / meme / crypto-adjacent
    "PLTR", "MSTR", "COIN", "GME", "BABA",
    "SMCI", "SOFI", "HOOD", "RIVN", "NIO",
    # Finance / energy / other large-cap
    "BAC", "GS", "JPM", "C", "WFC",
    "XOM", "CVX", "BA", "DIS", "UBER",
    # Crypto miners / high-beta
    "MARA", "RIOT", "LCID", "F", "ARM",
]

os.makedirs("data", exist_ok=True)

print(f"Fetching 1h data (last 730 days) for {len(TICKERS)} tickers\n")

summary = []

for ticker in TICKERS:
    print(f"  {ticker} ...", end=" ")
    try:
        df = yf.download(
            ticker,
            period="730d",
            interval="1h",
            progress=False,
            auto_adjust=True,
        )
        if df.empty:
            print("no data")
            summary.append({"ticker": ticker, "rows": 0, "start": None, "end": None})
            continue

        # Flatten multi-level columns if present
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        out_path = f"data/{ticker}_1h.csv"
        df.to_csv(out_path)
        print(f"{len(df)} rows  [{df.index[0].date()} -> {df.index[-1].date()}]")
        summary.append({"ticker": ticker, "rows": len(df), "start": df.index[0].date(), "end": df.index[-1].date()})

    except Exception as e:
        print(f"error: {e}")
        summary.append({"ticker": ticker, "rows": 0, "start": None, "end": None})

summary_df = pd.DataFrame(summary)
summary_df.to_csv("data/summary.csv", index=False)

print(f"\nDone. Files saved to ./data/")
print(f"\n{summary_df.to_string(index=False)}")
