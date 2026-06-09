import yfinance as yf
import pandas as pd

print("Fetching SPY 15-min data (last 60 days)...")
df = yf.download("SPY", period="60d", interval="15m", progress=False, auto_adjust=True)

if isinstance(df.columns, pd.MultiIndex):
    df.columns = df.columns.get_level_values(0)

df.to_csv("data/SPY_15min.csv")
print(f"Saved {len(df)} rows  [{df.index[0]} -> {df.index[-1]}]")
