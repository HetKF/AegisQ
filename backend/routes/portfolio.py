"""
portfolio.py
------------
API route for quantum-optimized portfolio weights.

Endpoints:
  GET /portfolio → returns QAOA portfolio allocation
"""

import sys
sys.stdout.reconfigure(encoding="utf-8")

import json
from fastapi import APIRouter, HTTPException
from backend.core.config import PORTFOLIO_JSON

router = APIRouter()


@router.get("/portfolio")
def get_portfolio():
    """
    Returns the quantum-optimized portfolio weights.

    Response format:
    {
      "weights": { "AMZN": 0.31, "GOOGL": 0.214, ... },
      "selected": ["AMZN", "GOOGL", "AAPL", "SPY", "TSLA", "GLD"],
      "excluded": ["MSFT"],
      "best_bits": "1111110"
    }
    """
    if not PORTFOLIO_JSON.exists():
        raise HTTPException(
            status_code=404,
            detail="portfolio_weights.json not found. Run qaoa_optimizer.py first."
        )

    with open(PORTFOLIO_JSON, "r", encoding="utf-8") as f:
        data = json.load(f)

    weights  = data.get("weights", {})

    # Split into selected (weight > 0) and excluded (weight = 0)
    selected = [t for t, w in weights.items() if w > 0]
    excluded = [t for t, w in weights.items() if w == 0]

    # Sort selected by weight descending for display
    sorted_weights = dict(
        sorted(weights.items(), key=lambda x: -x[1])
    )

    return {
        "weights":   sorted_weights,
        "selected":  selected,
        "excluded":  excluded,
        "best_bits": data.get("best_bits", ""),
        "tickers":   data.get("tickers", []),
        "scores":    data.get("scores", [])
    }