import yfinance as yf
import pandas as pd
from datetime import datetime, timedelta
import time

end_date = datetime.today()
start_date = end_date - timedelta(days=2 * 365)

all_chunks = []
chunk_end = end_date

print(f"Fetching SPY 5-min data from {start_date.date()} to {end_date.date()}...")
print("Note: yfinance only returns 5-min data for the last 60 days. Older chunks will be empty.\n")

while chunk_end > start_date:
    chunk_start = max(chunk_end - timedelta(days=59), start_date)

    print(f"  Fetching {chunk_start.date()} -> {chunk_end.date()} ...", end=" ")
    try:
        df = yf.download(
            "SPY",
            start=chunk_start.strftime("%Y-%m-%d"),
            end=chunk_end.strftime("%Y-%m-%d"),
            interval="5m",
            progress=False,
            auto_adjust=True,
        )
        if not df.empty:
            all_chunks.append(df)
            print(f"{len(df)} rows")
        else:
            print("no data (outside 60-day window)")
    except Exception as e:
        print(f"error: {e}")

    chunk_end = chunk_start
    time.sleep(1)  # be polite to the API

if not all_chunks:
    print("\nNo data retrieved. yfinance does not provide 5-min data older than ~60 days.")
else:
    result = pd.concat(all_chunks).sort_index()
    result = result[~result.index.duplicated(keep="first")]

    # Flatten multi-level columns if present
    if isinstance(result.columns, pd.MultiIndex):
        result.columns = result.columns.get_level_values(0)

    out_path = "SPY_5min.csv"
    result.to_csv(out_path)
    print(f"\nSaved {len(result)} rows to {out_path}")
    print(f"Date range in data: {result.index[0]} -> {result.index[-1]}")
