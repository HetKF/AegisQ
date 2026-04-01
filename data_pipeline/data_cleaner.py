"""
data_cleaner.py
---------------
Purpose : Clean and standardize raw stock and news data
          so it is ready for the AI and quantum layers.
Location: AegisQ/data_pipeline/data_cleaner.py

What this file does:
  1. Reads all raw stock CSVs from data/stocks/
  2. Cleans stock data: removes nulls, adds daily_return and volatility columns
  3. Reads the latest raw news CSV from data/news/
  4. Cleans news data: removes empties, builds a text_for_ai column
  5. Saves cleaned versions to data/cleaned/
"""

import pandas as pd          # for reading and manipulating data tables
import os                    # for folder and file operations
import sys                   # for Windows UTF-8 encoding fix
import re                    # for cleaning text using regular expressions
from pathlib import Path     # for building file paths cleanly
from datetime import datetime

# ── Fix Windows terminal encoding ─────────────────────────────────────────────
if sys.stdout.encoding != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# ── 1. Configuration ──────────────────────────────────────────────────────────

# Where raw data lives (written by stock_collector.py and news_fetcher.py)
RAW_STOCKS_DIR = "data/stocks"
RAW_NEWS_DIR   = "data/news"

# Where cleaned data will be saved (AI layer reads from here)
CLEAN_DIR = "data/cleaned"

# ── 2. Utility helpers ────────────────────────────────────────────────────────

def ensure_directory(path: str):
    """Create folder if it doesn't exist."""
    os.makedirs(path, exist_ok=True)

def print_section(title: str):
    """Print a neat section header."""
    print(f"\n{'='*55}")
    print(f"  {title}")
    print(f"{'='*55}")

def print_step(message: str):
    print(f"  -> {message}")

def print_ok(message: str):
    print(f"  [OK] {message}")

def print_warn(message: str):
    print(f"  [!] {message}")

def print_err(message: str):
    print(f"  [X] {message}")

# ── 3. Stock data cleaner ─────────────────────────────────────────────────────

def clean_stock_file(filepath: str) -> pd.DataFrame | None:
    """
    Clean a single stock CSV file.

    Steps:
      a) Load the CSV
      b) Standardize column names to lowercase
      c) Parse the Date column properly
      d) Drop rows where price data is missing
      e) Add daily_return: how much % the price changed each day
         Formula: (today's close - yesterday's close) / yesterday's close * 100
      f) Add volatility: rolling 5-day standard deviation of daily returns
         This tells us how "jumpy" the stock has been recently
      g) Fill any NaN values created by the rolling calculations
      h) Return the cleaned DataFrame
    """
    try:
        # yfinance now writes 2 junk header rows (original header + ticker-name row)
        # We skip both and manually assign the correct column names
        df = pd.read_csv(filepath, skiprows=2, header=None,
                         names=["date","close","high","low","open","volume","ticker"])

        if df.empty:
            print_warn(f"Empty file, skipping: {filepath}")
            return None

        # ── a) Standardize column names ───────────────────────────────────────
        # Some yfinance versions return 'Close', others return 'close'.
        # We make everything lowercase to avoid confusion.
        df.columns = [str(col).strip().lower() for col in df.columns]

        # ── b) Make sure we have the columns we need ──────────────────────────
        required = ["date", "close", "volume"]
        missing_cols = [c for c in required if c not in df.columns]
        if missing_cols:
            print_warn(f"Missing columns {missing_cols} in {filepath}, skipping.")
            return None

        # ── c) Parse dates ────────────────────────────────────────────────────
        # pd.to_datetime converts string dates like "2024-01-15" into proper
        # Python date objects, which makes sorting and filtering much easier.
        df["date"] = pd.to_datetime(df["date"], errors="coerce")

        # Drop rows where the date couldn't be parsed
        df.dropna(subset=["date"], inplace=True)

        # Sort by date oldest to newest (important for return calculations)
        df.sort_values("date", inplace=True)
        df.reset_index(drop=True, inplace=True)

        # ── d) Drop rows with missing close price ─────────────────────────────
        before = len(df)
        df.dropna(subset=["close"], inplace=True)
        dropped = before - len(df)
        if dropped > 0:
            print_warn(f"Dropped {dropped} rows with missing close price.")

        # ── e) Add daily return column ────────────────────────────────────────
        # pct_change() automatically calculates the % change row by row.
        # We multiply by 100 to get a percentage (e.g. 1.5 instead of 0.015).
        # round(4) keeps 4 decimal places: e.g. 1.2345%
        df["daily_return"] = df["close"].pct_change() * 100
        df["daily_return"] = df["daily_return"].round(4)

        # ── f) Add volatility column ──────────────────────────────────────────
        # Volatility = standard deviation of daily returns over last 5 days.
        # A high number means the stock is moving a lot = higher risk.
        # min_periods=1 means it still calculates even if we have fewer than 5 rows.
        df["volatility_5d"] = df["daily_return"].rolling(window=5, min_periods=1).std()
        df["volatility_5d"] = df["volatility_5d"].round(4)

        # ── g) Fill remaining NaN values ──────────────────────────────────────
        # The first row will always have NaN for daily_return (no previous day).
        # We fill it with 0 so there are no empty cells.
        df["daily_return"].fillna(0, inplace=True)
        df["volatility_5d"].fillna(0, inplace=True)

        # ── h) Format date as clean string for CSV output ─────────────────────
        df["date"] = df["date"].dt.strftime("%Y-%m-%d")

        return df

    except Exception as e:
        print_err(f"Failed to clean {filepath}: {e}")
        return None


def clean_all_stocks():
    """
    Loop through all stock CSV files, clean each one,
    combine them into a single DataFrame, and save.
    """
    print_section("Cleaning Stock Data")

    # Find all CSV files in the stocks folder
    stock_files = list(Path(RAW_STOCKS_DIR).glob("*.csv"))

    if not stock_files:
        print_err(f"No stock CSV files found in {RAW_STOCKS_DIR}/")
        print_err("Run stock_collector.py first.")
        return

    print_ok(f"Found {len(stock_files)} stock files.")

    all_cleaned = []

    for filepath in stock_files:
        ticker = filepath.stem.split("_")[0]  # extract "AAPL" from "AAPL_2026-03-28.csv"
        print_step(f"Cleaning {ticker} ...")

        df = clean_stock_file(str(filepath))

        if df is not None:
            all_cleaned.append(df)
            print_ok(f"{ticker}: {len(df)} rows cleaned. "
                     f"Return range: {df['daily_return'].min():.2f}% to {df['daily_return'].max():.2f}%")

    if not all_cleaned:
        print_err("No stock data could be cleaned.")
        return

    # Combine all tickers into one master DataFrame
    combined = pd.concat(all_cleaned, ignore_index=True)

    # Sort by ticker then date for readability
    combined.sort_values(["ticker", "date"], inplace=True)
    combined.reset_index(drop=True, inplace=True)

    # Save to cleaned folder
    output_path = os.path.join(CLEAN_DIR, "stocks_cleaned.csv")
    combined.to_csv(output_path, index=False, encoding="utf-8-sig")

    print_ok(f"Saved {len(combined)} total rows -> {output_path}")
    print(f"\n  -- Preview --")
    print(combined[["ticker", "date", "close", "daily_return", "volatility_5d"]].head(5).to_string(index=False))

# ── 4. News data cleaner ──────────────────────────────────────────────────────

def clean_text(text: str) -> str:
    """
    Clean a single piece of text.

    Steps:
      - Strip leading/trailing whitespace
      - Remove multiple spaces in a row
      - Remove special characters that confuse AI models
        (keeps letters, numbers, basic punctuation)
    """
    if not isinstance(text, str):
        return ""

    text = text.strip()

    # Replace multiple whitespace (spaces, tabs, newlines) with single space
    text = re.sub(r"\s+", " ", text)

    # Remove characters that aren't letters, numbers, or basic punctuation
    # We keep: letters, digits, spaces, . , ! ? ' " - : ( )
    text = re.sub(r"[^\w\s.,!?'\"\-:()\%\$]", "", text)

    return text.strip()


def clean_news_file(filepath: str) -> pd.DataFrame | None:
    """
    Clean the news CSV file.

    Steps:
      a) Load the CSV
      b) Drop rows with missing title or description
      c) Clean title and description text
      d) Create text_for_ai: combines title + description into one string
         This is what the Hugging Face AI model will read in Step 4
      e) Add risk_score placeholder column (AI fills this in Step 4)
      f) Add risk_category placeholder column
      g) Drop duplicates
    """
    try:
        df = pd.read_csv(filepath, encoding="utf-8-sig")

        if df.empty:
            print_warn("News file is empty.")
            return None

        print_ok(f"Loaded {len(df)} raw articles from {filepath}")

        # ── a) Drop rows missing title ────────────────────────────────────────
        before = len(df)
        df.dropna(subset=["title"], inplace=True)
        df = df[df["title"].str.strip() != ""]
        print_ok(f"Dropped {before - len(df)} rows with missing titles.")

        # ── b) Clean the text columns ─────────────────────────────────────────
        df["title"]       = df["title"].apply(clean_text)
        df["description"] = df["description"].apply(clean_text)

        # Replace "N/A" description strings with empty string
        df["description"] = df["description"].replace("N/A", "")

        # ── c) Build text_for_ai column ───────────────────────────────────────
        # This is the single most important column for our AI layer.
        # We combine title and description into one clean paragraph.
        # Format: "TITLE. DESCRIPTION"
        # If description is empty, we just use the title.
        def build_ai_text(row):
            title = row["title"].strip()
            desc  = row["description"].strip()

            if desc and desc != title:
                return f"{title}. {desc}"
            return title

        df["text_for_ai"] = df.apply(build_ai_text, axis=1)

        # ── d) Add placeholder columns for AI layer ───────────────────────────
        # The AI (sentiment.py in Step 4) will fill these in.
        # For now we set them to -1 and "unscored" as clear placeholders.
        df["risk_score"]    = -1       # will be 0.0 to 1.0 after AI scoring
        df["risk_category"] = "unscored"  # will be: low / medium / high / critical

        # ── e) Clean up the date column ───────────────────────────────────────
        if "published_at" in df.columns:
            df["published_at"] = pd.to_datetime(
                df["published_at"], errors="coerce", utc=True
            )
            df["published_at"] = df["published_at"].dt.strftime("%Y-%m-%d %H:%M")
            df["published_at"] = df["published_at"].fillna("unknown")

        # ── f) Drop duplicate titles ──────────────────────────────────────────
        before = len(df)
        df.drop_duplicates(subset=["title"], inplace=True)
        print_ok(f"Dropped {before - len(df)} duplicate titles.")

        # ── g) Reset index ────────────────────────────────────────────────────
        df.reset_index(drop=True, inplace=True)

        return df

    except Exception as e:
        print_err(f"Failed to clean news file: {e}")
        return None


def clean_all_news():
    """
    Find the latest news CSV, clean it, and save to cleaned folder.
    """
    print_section("Cleaning News Data")

    # Find all news CSV files and pick the most recent one
    news_files = sorted(Path(RAW_NEWS_DIR).glob("news_*.csv"))

    if not news_files:
        print_err(f"No news CSV files found in {RAW_NEWS_DIR}/")
        print_err("Run news_fetcher.py first.")
        return

    # Use the last file in sorted order = most recent date
    latest_file = news_files[-1]
    print_ok(f"Using latest news file: {latest_file.name}")

    df = clean_news_file(str(latest_file))

    if df is None:
        return

    # Save cleaned news
    output_path = os.path.join(CLEAN_DIR, "news_cleaned.csv")
    df.to_csv(output_path, index=False, encoding="utf-8-sig")

    print_ok(f"Saved {len(df)} cleaned articles -> {output_path}")

    print(f"\n  -- Preview (text_for_ai column) --")
    for i, row in df.head(3).iterrows():
        # Truncate long text for display
        preview = row["text_for_ai"][:100] + "..." if len(row["text_for_ai"]) > 100 else row["text_for_ai"]
        print(f"  [{i+1}] {preview}")

# ── 5. Main function ──────────────────────────────────────────────────────────

def clean_all():
    """
    Master function — cleans both stock and news data in one go.
    """
    print("\n" + "="*55)
    print("  AegisQ - Data Cleaner")
    print("="*55)

    # Make sure our output folder exists
    ensure_directory(CLEAN_DIR)
    print_ok(f"Output directory ready: {CLEAN_DIR}")

    # Clean stocks
    clean_all_stocks()

    # Clean news
    clean_all_news()

    print("\n" + "-"*55)
    print("  Data cleaning complete!")
    print(f"  Cleaned files are in: {CLEAN_DIR}/")
    print("  Next: run ai/sentiment.py to score the news articles.")
    print("-"*55 + "\n")

# ── 6. Entry point ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    clean_all()