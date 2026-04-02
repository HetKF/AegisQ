"""
main.py
-------
AegisQ FastAPI backend — entry point.

Starts the API server and registers all route modules.
Run with: uvicorn backend.main:app --reload
"""

import sys
sys.stdout.reconfigure(encoding="utf-8")

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from backend.core.config import API_TITLE, API_VERSION, API_DESCRIPTION
from backend.routes import stocks, news, portfolio, refresh

# ── Create the FastAPI app ─────────────────────────────────────────────────
app = FastAPI(
    title=API_TITLE,
    version=API_VERSION,
    description=API_DESCRIPTION
)

# ── CORS middleware ────────────────────────────────────────────────────────
# This allows the React frontend (running on port 3000) to call our API
# (running on port 8000) without getting blocked by the browser.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://localhost:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Register all route modules ─────────────────────────────────────────────
app.include_router(stocks.router,    tags=["Stocks"])
app.include_router(news.router,      tags=["News"])
app.include_router(portfolio.router, tags=["Portfolio"])
app.include_router(refresh.router,   tags=["Refresh"])


# ── Root endpoint ──────────────────────────────────────────────────────────
@app.get("/")
def root():
    """Health check — confirms the API is running."""
    return {
        "app":     "AegisQ",
        "status":  "running",
        "version": API_VERSION,
        "endpoints": [
            "GET  /stocks",
            "GET  /stocks/{ticker}",
            "GET  /news",
            "GET  /risk-summary",
            "GET  /portfolio",
            "POST /refresh"
        ]
    }