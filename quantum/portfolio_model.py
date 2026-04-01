"""
portfolio_model.py
──────────────────
Classical portfolio math helper for AegisQ.

This module reads our cleaned stock + news data and produces:
  1. A risk-adjusted score for each stock (higher = better to hold)
  2. A cost matrix that QAOA will minimize

Think of it as the "prep kitchen" before the quantum algorithm cooks.
"""
import sys
sys.stdout.reconfigure(encoding="utf-8")

import pandas as pd
import numpy as np
from pathlib import Path

# ── Paths to our cleaned data ──────────────────────────────────────────────
ROOT        = Path(__file__).resolve().parent.parent   # AegisQ/
STOCKS_CSV  = ROOT / "data" / "cleaned" / "stocks_cleaned.csv"
NEWS_CSV    = ROOT / "data" / "cleaned" / "news_scored.csv"


def load_stock_metrics() -> pd.DataFrame:
    """
    Reads stocks_cleaned.csv and computes per-ticker summary stats.

    Returns a DataFrame with columns:
        ticker | avg_return | avg_volatility
    """
    df = pd.read_csv(STOCKS_CSV)

    # Make sure the date column is parsed correctly
    df["date"] = pd.to_datetime(df["date"], errors="coerce")

    # Group by ticker and compute averages
    summary = (
        df.groupby("ticker")
        .agg(
            avg_return=("daily_return", "mean"),        # average daily % gain
            avg_volatility=("volatility_5d", "mean"),   # average 5-day volatility
        )
        .reset_index()
    )

    # Fill any NaN volatility values with a safe default (1.0 = neutral)
    summary["avg_volatility"] = summary["avg_volatility"].fillna(1.0)

    return summary


def load_news_risk() -> pd.DataFrame:
    """
    Reads news_scored.csv (output of sentiment.py) and computes
    a per-ticker average risk score.

    Since news headlines are not tagged to specific tickers,
    we use keyword matching: if the headline mentions 'AAPL' or 'Apple',
    it counts toward AAPL's risk. Otherwise it contributes to all stocks
    equally (market-wide risk).

    Returns a DataFrame with columns:
        ticker | news_risk
    """
    df = pd.read_csv(NEWS_CSV)

    # These are the tickers we track
    tickers = ["AAPL", "TSLA", "MSFT", "GOOGL", "AMZN", "GLD", "SPY"]

    # Keyword map: ticker → words that suggest this stock
    keyword_map = {
        "AAPL":  ["apple", "iphone", "mac", "aapl"],
        "TSLA":  ["tesla", "elon", "musk", "ev ", "electric vehicle", "tsla"],
        "MSFT":  ["microsoft", "azure", "msft", "windows"],
        "GOOGL": ["google", "alphabet", "googl", "youtube", "gemini"],
        "AMZN":  ["amazon", "aws", "amzn", "bezos"],
        "GLD":   ["gold", "gld", "safe-haven", "safe haven"],
        "SPY":   ["s&p", "spy", "market", "nasdaq", "dow"],
    }

    # Compute the overall market average risk (used as fallback)
    market_avg_risk = df["risk_score"].mean() if "risk_score" in df.columns else 0.5

    results = []
    for ticker in tickers:
        keywords = keyword_map[ticker]

        # Build a filter: does any keyword appear in title or description?
        mask = df["text_for_ai"].str.lower().str.contains(
            "|".join(keywords), na=False
        )

        relevant = df[mask]

        if len(relevant) > 0:
            # Use the average risk of headlines that mention this ticker
            risk = relevant["risk_score"].mean()
        else:
            # No specific news → use market-wide risk as a proxy
            risk = market_avg_risk

        results.append({"ticker": ticker, "news_risk": round(risk, 4)})

    return pd.DataFrame(results)


def compute_risk_adjusted_scores() -> pd.DataFrame:
    """
    Combines stock metrics + news risk into a single score per ticker.

    Formula:
        risk_adjusted_score = avg_return / (avg_volatility × news_risk + ε)

    Higher score = better stock to include in the portfolio.
    ε (epsilon) prevents division by zero.

    Returns a DataFrame with columns:
        ticker | avg_return | avg_volatility | news_risk | score
    """
    stocks  = load_stock_metrics()
    news    = load_news_risk()

    # Merge the two tables on ticker
    merged = pd.merge(stocks, news, on="ticker", how="left")
    merged["news_risk"] = merged["news_risk"].fillna(0.5)   # safe default

    # Small constant to avoid divide-by-zero
    epsilon = 1e-6

    # Core formula: reward return, penalize volatility AND news risk
    merged["score"] = merged["avg_return"] / (
        merged["avg_volatility"] * merged["news_risk"] + epsilon
    )

    # Normalize scores to the range [0, 1] so QAOA can work with them
    min_s = merged["score"].min()
    max_s = merged["score"].max()
    if max_s > min_s:
        merged["score"] = (merged["score"] - min_s) / (max_s - min_s)
    else:
        # All scores equal → equal weights
        merged["score"] = 0.5

    return merged.sort_values("score", ascending=False).reset_index(drop=True)


def build_cost_matrix(scores: pd.Series) -> np.ndarray:
    """
    Converts scores into a QUBO (Quadratic Unconstrained Binary Optimization)
    cost matrix that QAOA will minimize.

    QUBO is the mathematical language quantum algorithms understand.
    We want to MAXIMIZE scores, so we MINIMIZE the negative scores.

    Matrix diagonal   → individual stock costs (negative score = reward)
    Matrix off-diagonal → penalty for picking too many stocks at once
                          (encourages diversification)

    Returns:
        A (n × n) numpy matrix where n = number of stocks
    """
    n = len(scores)

    # Start with all zeros
    Q = np.zeros((n, n))

    # Diagonal: penalize low-score stocks (we minimize, so high score = negative cost)
    for i in range(n):
        Q[i][i] = -scores.iloc[i]   # negative → QAOA wants to include this stock

    # Off-diagonal: small penalty for pairs (discourages over-concentration)
    # This is a simple diversification nudge
    diversification_penalty = 0.1
    for i in range(n):
        for j in range(i + 1, n):
            Q[i][j] = diversification_penalty
            Q[j][i] = diversification_penalty

    return Q


if __name__ == "__main__":
    """Quick test — run this file directly to see computed scores."""
    print("\n=== Portfolio Model — Risk-Adjusted Scores ===\n")

    scores_df = compute_risk_adjusted_scores()

    for _, row in scores_df.iterrows():
        bar = "█" * int(row["score"] * 20)
        print(
            f"  {row['ticker']:<6} score={row['score']:.3f}  "
            f"return={row['avg_return']:+.3f}%  "
            f"vol={row['avg_volatility']:.3f}  "
            f"news_risk={row['news_risk']:.3f}  {bar}"
        )

    print("\n✅ Portfolio model ready.\n")