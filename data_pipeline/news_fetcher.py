"""
news_fetcher.py
---------------
Purpose : Fetch the latest global news headlines using NewsAPI
          and save them as CSV files inside /data/news/.
Location: AegisQ/data_pipeline/news_fetcher.py
"""

import requests
import pandas as pd
import os
import sys
from datetime import datetime, timedelta
from dotenv import load_dotenv
from pathlib import Path

# ── Fix Windows terminal encoding ─────────────────────────────────────────────
# Windows terminals use cp1252 by default which can't print special characters.
# This line forces Python to use UTF-8 for all print output.
if sys.stdout.encoding != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# ── 1. Load environment variables ─────────────────────────────────────────────

# Build exact path to .env file: goes up 2 levels from this file -> AegisQ/.env
# This works no matter where you run the script from.
env_path = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(dotenv_path=env_path)

NEWS_API_KEY = os.getenv("NEWS_API_KEY")

# Safety check — only rejects if key is truly missing or still a placeholder
if not NEWS_API_KEY or NEWS_API_KEY == "paste_your_newsapi_key_here":
    raise ValueError(
        "\n[X] NEWS_API_KEY not set!\n"
        "    1. Go to https://newsapi.org/register\n"
        "    2. Open AegisQ/.env\n"
        "    3. Add: NEWS_API_KEY=your_actual_key\n"
    )

print("[OK] API key loaded successfully.")

# ── 2. Configuration ──────────────────────────────────────────────────────────

NEWSAPI_BASE_URL = "https://newsapi.org/v2/everything"

# Topics that matter for financial risk analysis
SEARCH_TOPICS = [
    "inflation interest rates",
    "stock market crash recession",
    "war conflict geopolitical",
    "oil price energy crisis",
    "federal reserve central bank",
    "cryptocurrency bitcoin",
    "trade war tariffs sanctions",
]

ARTICLES_PER_TOPIC = 20   # max 100 on free plan
LANGUAGE           = "en"
SORT_BY            = "publishedAt"  # most recent first
DAYS_BACK          = 7
DATA_DIR           = "data/news"

# ── 3. Ensure the output folder exists ───────────────────────────────────────

def ensure_directory(path: str):
    """Create the folder if it doesn't already exist."""
    os.makedirs(path, exist_ok=True)
    print(f"[OK] Output directory ready: {path}")

# ── 4. Fetch news for a single topic ─────────────────────────────────────────

def fetch_news_for_topic(topic: str) -> list[dict]:
    """
    Call NewsAPI and return a list of raw article dictionaries.
    Returns empty list if anything goes wrong.
    """
    print(f"  -> Fetching: '{topic}' ...")

    from_date = (datetime.today() - timedelta(days=DAYS_BACK)).strftime("%Y-%m-%d")

    params = {
        "q":        topic,
        "language": LANGUAGE,
        "sortBy":   SORT_BY,
        "pageSize": ARTICLES_PER_TOPIC,
        "from":     from_date,
        "apiKey":   NEWS_API_KEY,
    }

    try:
        response = requests.get(NEWSAPI_BASE_URL, params=params, timeout=10)
        response.raise_for_status()
        data = response.json()

        if data.get("status") != "ok":
            print(f"  [!] NewsAPI error: {data.get('message', 'unknown')}")
            return []

        articles = data.get("articles", [])
        print(f"  [OK] Got {len(articles)} articles.")
        return articles

    except requests.exceptions.ConnectionError:
        print("  [X] No internet connection.")
        return []
    except requests.exceptions.Timeout:
        print("  [X] Request timed out.")
        return []
    except requests.exceptions.HTTPError as e:
        print(f"  [X] HTTP error: {e}")
        return []
    except Exception as e:
        print(f"  [X] Unexpected error: {e}")
        return []

# ── 5. Parse and clean articles ───────────────────────────────────────────────

def parse_articles(articles: list[dict], topic: str) -> list[dict]:
    """
    Extract only the fields we need from raw NewsAPI response.
    Skips articles with no title or removed articles.
    """
    cleaned = []

    for article in articles:
        title       = article.get("title", "").strip()
        description = article.get("description", "").strip()

        # Skip empty or removed articles
        if not title or title == "[Removed]":
            continue

        cleaned.append({
            "topic":        topic,
            "title":        title,
            "description":  description if description else "N/A",
            "source":       article.get("source", {}).get("name", "Unknown"),
            "published_at": article.get("publishedAt", ""),
            "url":          article.get("url", ""),
            "fetched_at":   datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        })

    return cleaned

# ── 6. Save to CSV ────────────────────────────────────────────────────────────

def save_to_csv(all_articles: list[dict], output_dir: str):
    """
    Save all collected articles into a single CSV file.
    utf-8-sig encoding ensures it opens correctly in Excel on Windows.
    """
    if not all_articles:
        print("\n[!] No articles to save. Check your API key and internet.")
        return

    df = pd.DataFrame(all_articles)

    # Remove duplicate headlines that appeared across multiple topics
    before = len(df)
    df.drop_duplicates(subset=["title"], inplace=True)
    after = len(df)
    if before != after:
        print(f"  [OK] Removed {before - after} duplicate headlines.")

    today    = datetime.today().strftime("%Y-%m-%d")
    filename = f"news_{today}.csv"
    filepath = os.path.join(output_dir, filename)

    df.to_csv(filepath, index=False, encoding="utf-8-sig")
    print(f"\n  [SAVED] {len(df)} articles -> {filepath}")

    print("\n  -- Preview (first 3 rows) --")
    print(df[["topic", "source", "title"]].head(3).to_string(index=False))

# ── 7. Main function ──────────────────────────────────────────────────────────

def fetch_all_news():
    """Main entry point — loops through all topics and saves results."""
    print("\n" + "="*55)
    print("  AegisQ - News Fetcher")
    print("="*55)

    ensure_directory(DATA_DIR)

    all_articles = []

    for topic in SEARCH_TOPICS:
        raw    = fetch_news_for_topic(topic)
        parsed = parse_articles(raw, topic)
        all_articles.extend(parsed)

    save_to_csv(all_articles, DATA_DIR)

    print("\n" + "-"*55)
    print(f"  Done! Total unique articles: {len(all_articles)}")
    print(f"  Saved in: {DATA_DIR}/")
    print("-"*55 + "\n")

# ── 8. Entry point ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    fetch_all_news()