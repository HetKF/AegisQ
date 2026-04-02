"""
news.py
-------
API routes for news and sentiment data.

Endpoints:
  GET /news                    → all scored news articles
  GET /news?category=critical  → filter by risk category
  GET /news?limit=10           → limit number of results
"""

import sys
sys.stdout.reconfigure(encoding="utf-8")

import pandas as pd
from fastapi import APIRouter, HTTPException, Query
from backend.core.config import NEWS_CSV

router = APIRouter()


def load_news() -> pd.DataFrame:
    """Load the scored news CSV. Raises 404 if file doesn't exist."""
    if not NEWS_CSV.exists():
        raise HTTPException(
            status_code=404,
            detail="news_scored.csv not found. Run sentiment.py first."
        )
    return pd.read_csv(NEWS_CSV)


@router.get("/news")
def get_news(
    category: str = Query(None, description="Filter by: low, medium, high, critical"),
    limit:    int  = Query(50,  description="Max number of articles to return")
):
    """
    Returns scored news articles sorted by risk score (highest first).

    Optional filters:
      ?category=critical  → only critical risk articles
      ?limit=10           → only first 10 results
    """
    df = load_news()

    # Sort by risk score descending (most dangerous news first)
    df = df.sort_values("risk_score", ascending=False)

    # Filter by category if provided
    if category:
        valid = ["low", "medium", "high", "critical"]
        if category not in valid:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid category '{category}'. Choose from: {valid}"
            )
        df = df[df["risk_category"] == category]

    # Apply limit
    df = df.head(limit)
    df = df.where(pd.notna(df), None)

    return {
        "count":    len(df),
        "category": category or "all",
        "articles": df.to_dict(orient="records")
    }


@router.get("/risk-summary")
def get_risk_summary():
    """
    Returns a high-level market risk summary.

    Response format:
    {
      "overall_risk_score": 0.581,
      "overall_risk_level": "medium",
      "total_articles": 110,
      "breakdown": { "low": 30, "medium": 45, "high": 25, "critical": 10 },
      "top_risks": [ { "title": "...", "risk_score": 0.97 }, ... ]
    }
    """
    df = load_news()

    # Calculate overall market risk (average of all article scores)
    overall_score = round(df["risk_score"].mean(), 3)

    # Determine risk level using same thresholds as sentiment.py
    if overall_score < 0.30:
        level = "low"
    elif overall_score < 0.60:
        level = "medium"
    elif overall_score < 0.80:
        level = "high"
    else:
        level = "critical"

    # Count articles in each category
    breakdown = df["risk_category"].value_counts().to_dict()

    # Top 5 most dangerous headlines
    top5 = (
        df.nlargest(5, "risk_score")[["title", "risk_score", "risk_category", "topic"]]
        .where(pd.notna(df.nlargest(5, "risk_score")[["title", "risk_score", "risk_category", "topic"]]), None)
        .to_dict(orient="records")
    )

    return {
        "overall_risk_score": overall_score,
        "overall_risk_level": level,
        "total_articles":     len(df),
        "breakdown":          breakdown,
        "top_risks":          top5
    }