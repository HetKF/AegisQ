"""
stock_collector.py
------------------
Purpose : Download historical stock data using yfinance and save it to CSV.
Location: AegisQ/data_pipeline/stock_collector.py

How it works:
  1. We define a list of stock ticker symbols (e.g. "AAPL" = Apple).
  2. For each ticker, we download the last 30 days of price data.
  3. We save each stock's data as a separate CSV file inside the /data folder.
"""
import sys
sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")

import yfinance as yf      # for downloading stock data
import pandas as pd        # for handling and saving data as tables
import os                  # for creating folders if they don't exist
from datetime import datetime  # for timestamps in filenames

# ── 1. Configuration ──────────────────────────────────────────────────────────

# List of stocks you want to track.
# These are called "ticker symbols" — the short codes used on stock exchanges.
# Feel free to add or remove any symbols here.
TICKERS = [
    "AAPL",   # Apple
    "TSLA",   # Tesla
    "MSFT",   # Microsoft
    "GOOGL",  # Google (Alphabet)
    "AMZN",   # Amazon
    "GLD",    # Gold ETF
    "SPY",    # S&P 500 ETF (tracks the overall US market)
]

# How far back in time to fetch data.
# "1mo" = 1 month, "3mo" = 3 months, "1y" = 1 year
PERIOD = "1mo"

# The folder where we will save our CSV files.
# This path is relative to wherever you run the script FROM.
# Best practice: always run from your project root (AegisQ/).
DATA_DIR = "data/stocks"

# ── 2. Ensure the output folder exists ───────────────────────────────────────

def ensure_directory(path: str):
    """
    Create the directory if it doesn't already exist.
    os.makedirs with exist_ok=True will NOT raise an error if the folder exists.
    """
    os.makedirs(path, exist_ok=True)
    print(f"[✓] Output directory ready: {path}")

# ── 3. Download data for a single ticker ─────────────────────────────────────

def fetch_stock_data(ticker: str, period: str) -> pd.DataFrame | None:
    """
    Download OHLCV data for one stock ticker.

    OHLCV stands for:
      Open   - price when trading started that day
      High   - highest price reached that day
      Low    - lowest price reached that day
      Close  - price when trading ended that day
      Volume - number of shares traded

    Returns a pandas DataFrame (a table), or None if the download fails.
    """
    print(f"  → Fetching data for: {ticker} ...")

    try:
        # yf.download() is the main function in yfinance.
        # auto_adjust=True automatically adjusts prices for stock splits/dividends.
        df = yf.download(ticker, period=period, auto_adjust=True, progress=False)

        if df.empty:
            # This means yfinance returned nothing — maybe the ticker is wrong.
            print(f"  [!] No data returned for {ticker}. Check the ticker symbol.")
            return None

        # Add a column for the ticker symbol so we know which stock this is.
        df["Ticker"] = ticker

        # Reset the index so "Date" becomes a regular column (easier to read in CSV).
        df.reset_index(inplace=True)

        print(f"  [✓] Got {len(df)} rows for {ticker}.")
        return df

    except Exception as e:
        # If anything goes wrong (network error, bad ticker, etc.), print the error.
        print(f"  [✗] Failed to fetch {ticker}: {e}")
        return None

# ── 4. Save data to CSV ───────────────────────────────────────────────────────

def save_to_csv(df: pd.DataFrame, ticker: str, output_dir: str):
    """
    Save a DataFrame to a CSV file.

    File naming convention: AAPL_2024-01-15.csv
    Including the date makes it easy to track when data was collected.
    """
    today = datetime.today().strftime("%Y-%m-%d")  # e.g. "2024-01-15"
    filename = f"{ticker}_{today}.csv"
    filepath = os.path.join(output_dir, filename)

    df.to_csv(filepath, index=False)  # index=False means don't write row numbers
    print(f"  [✓] Saved to: {filepath}")

# ── 5. Main function — runs everything ───────────────────────────────────────

def collect_all_stocks():
    """
    Main entry point.
    Loops through all tickers, fetches data, and saves each one to CSV.
    """
    print("\n" + "="*50)
    print("  AegisQ — Stock Data Collector")
    print("="*50)

    # Step A: Make sure our output folder exists.
    ensure_directory(DATA_DIR)

    successful = 0
    failed = 0

    # Step B: Loop through each ticker in our list.
    for ticker in TICKERS:
        df = fetch_stock_data(ticker, PERIOD)

        if df is not None:
            save_to_csv(df, ticker, DATA_DIR)
            successful += 1
        else:
            failed += 1

    # Step C: Print a summary.
    print("\n" + "-"*50)
    print(f"  Done! ✓ {successful} stocks saved   ✗ {failed} failed")
    print(f"  Files are in: {DATA_DIR}/")
    print("-"*50 + "\n")

# ── 6. Run the script ─────────────────────────────────────────────────────────

# This block only runs when you execute this file directly.
# It will NOT run if another file imports this module.
if __name__ == "__main__":
    collect_all_stocks()