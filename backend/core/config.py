"""
config.py
---------
Central configuration for the AegisQ backend.

All file paths and settings live here.
If you move a file, you only need to update it in ONE place.
"""

import sys
sys.stdout.reconfigure(encoding="utf-8")

from pathlib import Path

# ── Root of the project (two levels up from this file) ─────────────────────
ROOT = Path(__file__).resolve().parent.parent.parent  # AegisQ/

# ── Data file paths ────────────────────────────────────────────────────────
STOCKS_CSV         = ROOT / "data" / "cleaned" / "stocks_cleaned.csv"
NEWS_CSV           = ROOT / "data" / "cleaned" / "news_scored.csv"
PORTFOLIO_JSON     = ROOT / "data" / "cleaned" / "portfolio_weights.json"

# ── Pipeline script paths (used by /refresh endpoint) ──────────────────────
STOCK_COLLECTOR    = ROOT / "data_pipeline" / "stock_collector.py"
NEWS_FETCHER       = ROOT / "data_pipeline" / "news_fetcher.py"
DATA_CLEANER       = ROOT / "data_pipeline" / "data_cleaner.py"
SENTIMENT_SCRIPT   = ROOT / "ai" / "sentiment.py"
QAOA_SCRIPT        = ROOT / "quantum" / "qaoa_optimizer.py"

# ── API settings ───────────────────────────────────────────────────────────
API_TITLE          = "AegisQ API"
API_VERSION        = "1.0.0"
API_DESCRIPTION    = "Quantum-powered portfolio optimizer with AI risk analysis"