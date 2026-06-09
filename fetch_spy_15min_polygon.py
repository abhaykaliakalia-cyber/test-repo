import requests
import pandas as pd
from datetime import datetime, timedelta
import time

API_KEY   = "h8Cd4c2WoJbsp9BQPVil8w3jmSgyqSi0"
TICKER    = "SPY"
FROM_DATE = (datetime.today() - timedelta(days=730)).strftime("%Y-%m-%d")
TO_DATE   = datetime.today().strftime("%Y-%m-%d")
TIMESPAN  = "minute"
MULTIPLIER = 15

print(f"Fetching SPY 15-min data from {FROM_DATE} to {TO_DATE} via Polygon...")

all_results = []
url = (
    f"https://api.polygon.io/v2/aggs/ticker/{TICKER}/range/{MULTIPLIER}/{TIMESPAN}"
    f"/{FROM_DATE}/{TO_DATE}"
    f"?adjusted=true&sort=asc&limit=50000&apiKey={API_KEY}"
)

while url:
    resp = requests.get(url)
    data = resp.json()

    if data.get("status") not in ("OK", "DELAYED"):
        print(f"Error: {data}")
        break

    results = data.get("results", [])
    all_results.extend(results)
    print(f"  Fetched {len(all_results)} bars so far...")

    url = data.get("next_url")
    if url:
        url += f"&apiKey={API_KEY}"
        time.sleep(0.2)

if not all_results:
    print("No data returned.")
else:
    df = pd.DataFrame(all_results)
    df["datetime"] = pd.to_datetime(df["t"], unit="ms", utc=True).dt.tz_convert("America/New_York")
    df = df.set_index("datetime").sort_index()
    df = df.rename(columns={"o": "Open", "h": "High", "l": "Low", "c": "Close", "v": "Volume"})
    df = df[["Open", "High", "Low", "Close", "Volume"]]

    out = "data/SPY_15min.csv"
    df.to_csv(out)
    print(f"\nSaved {len(df)} rows to {out}")
    print(f"Range: {df.index[0].strftime('%Y-%m-%d')} -> {df.index[-1].strftime('%Y-%m-%d')}")
