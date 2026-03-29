"""
sentiment.py
------------
Purpose : Use the FinBERT AI model to analyze news headlines,
          generate sentiment scores, and assign financial risk categories.
Location: AegisQ/ai/sentiment.py

How it works:
  1. Load the cleaned news CSV from data/cleaned/news_cleaned.csv
  2. Load the FinBERT model from Hugging Face (downloads automatically first time)
  3. For each headline in text_for_ai column, run it through FinBERT
  4. FinBERT returns: positive / negative / neutral + a confidence score
  5. We convert that into a risk_score (0.0 to 1.0)
  6. We assign a risk_category: low / medium / high / critical
  7. Save the scored news back to data/cleaned/news_scored.csv
"""

import pandas as pd
import os
import sys
import time
from pathlib import Path

# ── Fix Windows terminal encoding ─────────────────────────────────────────────
if sys.stdout.encoding != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# ── 1. Configuration ──────────────────────────────────────────────────────────

# Input: cleaned news file from data_cleaner.py
NEWS_CLEANED_PATH = "data/cleaned/news_cleaned.csv"

# Output: same data but with risk_score and risk_category filled in
NEWS_SCORED_PATH = "data/cleaned/news_scored.csv"

# The AI model we are using.
# FinBERT = Financial BERT — trained specifically on financial news text.
# It will be downloaded from Hugging Face automatically on first run (~500MB).
# After first download it is cached locally, so subsequent runs are fast.
MODEL_NAME = "ProsusAI/finbert"

# How many headlines to process at once.
# Higher = faster but uses more RAM.
# 8 is safe for most laptops. Reduce to 4 if you get memory errors.
BATCH_SIZE = 8

# Maximum text length the model can handle (FinBERT limit = 512 tokens)
# We truncate anything longer — this is normal and expected.
MAX_LENGTH = 512

# ── 2. Risk scoring logic ─────────────────────────────────────────────────────

def sentiment_to_risk_score(label: str, confidence: float) -> float:
    """
    Convert FinBERT's output into a financial risk score between 0.0 and 1.0.

    FinBERT returns one of three labels:
      - "positive" : good news for markets (low risk)
      - "neutral"  : neither good nor bad (moderate risk)
      - "negative" : bad news for markets (high risk)

    The confidence score (0.0 to 1.0) tells us HOW positive/negative it is.
    We combine both to get a final risk score.

    Examples:
      positive + confidence 0.95  ->  risk = 1 - 0.95 = 0.05  (very low risk)
      neutral  + confidence 0.80  ->  risk = 0.40              (moderate)
      negative + confidence 0.90  ->  risk = 0.90              (very high risk)
    """
    if label == "positive":
        # High confidence positive news = very low risk
        return round(1.0 - confidence, 4)

    elif label == "negative":
        # High confidence negative news = very high risk
        return round(confidence, 4)

    else:
        # Neutral news = moderate risk, scaled by confidence
        return round(0.5 * confidence, 4)


def risk_score_to_category(score: float) -> str:
    """
    Convert a numeric risk score into a human-readable category.

    Thresholds:
      0.00 - 0.29  ->  low       (safe, normal market conditions)
      0.30 - 0.59  ->  medium    (watch closely, some concern)
      0.60 - 0.79  ->  high      (significant risk, consider hedging)
      0.80 - 1.00  ->  critical  (major risk event, immediate attention)
    """
    if score < 0.30:
        return "low"
    elif score < 0.60:
        return "medium"
    elif score < 0.80:
        return "high"
    else:
        return "critical"

# ── 3. Load the AI model ──────────────────────────────────────────────────────

def load_finbert_model():
    """
    Load the FinBERT model and tokenizer from Hugging Face.

    What is a tokenizer?
      Before the AI can read text, it needs to convert words into numbers.
      The tokenizer does exactly that — it splits text into "tokens" and
      maps each token to a number the model understands.

    What is a pipeline?
      A pipeline bundles the tokenizer + model + post-processing into
      one simple function call. You give it text, it gives you a label.

    First run: downloads ~500MB model files to your local cache.
    Subsequent runs: loads instantly from cache (no internet needed).
    """
    print("  -> Loading FinBERT model (first run downloads ~500MB, please wait)...")

    try:
        # We import here (not at top) so that if transformers isn't installed,
        # the error message points to the right place.
        from transformers import pipeline

        # device=-1 means use CPU (works on all machines)
        # device=0 would use GPU if available (much faster)
        classifier = pipeline(
            task="text-classification",
            model=MODEL_NAME,
            tokenizer=MODEL_NAME,
            device=-1,          # CPU mode — safe for all machines
            truncation=True,    # cut text longer than MAX_LENGTH tokens
            max_length=MAX_LENGTH,
        )

        print("  [OK] FinBERT model loaded successfully.")
        return classifier

    except ImportError:
        print("\n  [X] transformers library not found!")
        print("      Run: pip install transformers torch")
        sys.exit(1)

    except Exception as e:
        print(f"\n  [X] Failed to load model: {e}")
        print("      Check your internet connection for first-time download.")
        sys.exit(1)

# ── 4. Score a batch of headlines ─────────────────────────────────────────────

def score_headlines(texts: list[str], classifier) -> list[dict]:
    """
    Run a list of headline texts through FinBERT and return results.

    We process in batches for efficiency.
    Each result is a dict: {"label": "negative", "score": 0.9231}

    We catch errors per-batch so one bad headline doesn't crash everything.
    """
    results = []

    # Split texts into batches of BATCH_SIZE
    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i : i + BATCH_SIZE]
        batch_num = (i // BATCH_SIZE) + 1
        total_batches = (len(texts) + BATCH_SIZE - 1) // BATCH_SIZE

        print(f"  -> Processing batch {batch_num}/{total_batches} "
              f"({len(batch)} headlines)...")

        try:
            # This is the actual AI inference call.
            # The classifier reads each text and returns label + confidence.
            batch_results = classifier(batch)
            results.extend(batch_results)

        except Exception as e:
            print(f"  [!] Batch {batch_num} failed: {e}")
            # Fill with neutral fallback so we don't lose the row
            results.extend([{"label": "neutral", "score": 0.5}] * len(batch))

    return results

# ── 5. Main analysis function ─────────────────────────────────────────────────

def analyze_news_sentiment():
    """
    Main function:
      1. Load cleaned news data
      2. Load FinBERT
      3. Score every headline
      4. Save results
    """
    print("\n" + "="*55)
    print("  AegisQ - AI Sentiment Analyzer")
    print("="*55)

    # ── Step A: Load cleaned news ──────────────────────────────────────────
    print_step = lambda m: print(f"  -> {m}")
    print_ok   = lambda m: print(f"  [OK] {m}")
    print_err  = lambda m: print(f"  [X] {m}")

    if not Path(NEWS_CLEANED_PATH).exists():
        print(f"\n  [X] Cleaned news file not found: {NEWS_CLEANED_PATH}")
        print("      Run data_pipeline/data_cleaner.py first.")
        sys.exit(1)

    df = pd.read_csv(NEWS_CLEANED_PATH, encoding="utf-8-sig")
    print_ok(f"Loaded {len(df)} articles from {NEWS_CLEANED_PATH}")

    # Make sure the text_for_ai column exists
    if "text_for_ai" not in df.columns:
        print("  [X] 'text_for_ai' column missing. Re-run data_cleaner.py.")
        sys.exit(1)

    # Drop rows with empty text (can't score them)
    df = df[df["text_for_ai"].str.strip() != ""].reset_index(drop=True)
    print_ok(f"Articles ready to score: {len(df)}")

    # ── Step B: Load the AI model ──────────────────────────────────────────
    classifier = load_finbert_model()

    # ── Step C: Score all headlines ────────────────────────────────────────
    print_step("Running sentiment analysis on all headlines...")
    start_time = time.time()

    texts = df["text_for_ai"].tolist()
    raw_results = score_headlines(texts, classifier)

    elapsed = round(time.time() - start_time, 2)
    print_ok(f"Scored {len(raw_results)} headlines in {elapsed} seconds.")

    # ── Step D: Convert results to risk scores ─────────────────────────────
    print_step("Converting sentiment scores to risk scores...")

    risk_scores     = []
    risk_categories = []
    sentiments      = []
    confidences     = []

    for result in raw_results:
        label      = result["label"].lower()    # "positive", "negative", "neutral"
        confidence = round(result["score"], 4)  # e.g. 0.9231

        risk_score    = sentiment_to_risk_score(label, confidence)
        risk_category = risk_score_to_category(risk_score)

        sentiments.append(label)
        confidences.append(confidence)
        risk_scores.append(risk_score)
        risk_categories.append(risk_category)

    # ── Step E: Add columns to DataFrame ──────────────────────────────────
    df["sentiment"]      = sentiments      # positive / negative / neutral
    df["confidence"]     = confidences     # how sure the AI is (0.0 - 1.0)
    df["risk_score"]     = risk_scores     # 0.0 (safe) to 1.0 (critical)
    df["risk_category"]  = risk_categories # low / medium / high / critical

    # ── Step F: Save results ───────────────────────────────────────────────
    os.makedirs(Path(NEWS_SCORED_PATH).parent, exist_ok=True)
    df.to_csv(NEWS_SCORED_PATH, index=False, encoding="utf-8-sig")
    print_ok(f"Saved scored news -> {NEWS_SCORED_PATH}")

    # ── Step G: Print summary statistics ──────────────────────────────────
    print("\n" + "-"*55)
    print("  RISK ANALYSIS SUMMARY")
    print("-"*55)

    # Count articles by risk category
    category_counts = df["risk_category"].value_counts()
    total = len(df)

    for cat in ["critical", "high", "medium", "low"]:
        count = category_counts.get(cat, 0)
        pct   = round(count / total * 100, 1)
        bar   = "#" * int(pct / 5)   # simple ASCII bar chart
        print(f"  {cat:10s} : {count:3d} articles ({pct:5.1f}%)  {bar}")

    # Show top 5 most risky headlines
    print("\n  TOP 5 HIGHEST RISK HEADLINES:")
    top5 = df.nlargest(5, "risk_score")[["risk_score", "risk_category", "title"]]
    for _, row in top5.iterrows():
        title_preview = row["title"][:70] + "..." if len(row["title"]) > 70 else row["title"]
        print(f"  [{row['risk_score']:.2f} | {row['risk_category']:8s}] {title_preview}")

    # Overall market risk level
    avg_risk = round(df["risk_score"].mean(), 4)
    overall  = risk_score_to_category(avg_risk)
    print(f"\n  OVERALL MARKET RISK: {avg_risk} -> {overall.upper()}")
    print("-"*55)
    print("  Next: run quantum/qaoa_optimizer.py")
    print("-"*55 + "\n")

# ── 6. Entry point ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    analyze_news_sentiment()