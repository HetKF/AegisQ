import sys
sys.stdout.reconfigure(encoding="utf-8")

import subprocess
from fastapi import APIRouter
from backend.core.config import (
    STOCK_COLLECTOR, NEWS_FETCHER, DATA_CLEANER,
    SENTIMENT_SCRIPT, QAOA_SCRIPT
)

router = APIRouter()


def run_script(script_path, label: str) -> dict:
    try:
        result = subprocess.run(
            [sys.executable, "-X", "utf8", str(script_path)],
            capture_output=True,
            text=True,
            timeout=300
        )
        if result.returncode != 0:
            return {"step": label, "status": "error",
                    "message": result.stderr[-500:] if result.stderr else "Unknown error"}
        return {"step": label, "status": "ok"}
    except subprocess.TimeoutExpired:
        return {"step": label, "status": "error", "message": "Timed out"}
    except Exception as e:
        return {"step": label, "status": "error", "message": str(e)}


@router.post("/refresh")
def refresh_all():
    steps = [
        (STOCK_COLLECTOR,  "Stock Collector"),
        (NEWS_FETCHER,     "News Fetcher"),
        (DATA_CLEANER,     "Data Cleaner"),
        (SENTIMENT_SCRIPT, "AI Sentiment Scorer"),
        (QAOA_SCRIPT,      "Quantum Optimizer"),
    ]
    results = []
    for script, label in steps:
        result = run_script(script, label)
        results.append(result)
        if result["status"] == "error":
            return {"status": "failed", "failed_at": label, "steps": results}
    return {"status": "success", "message": "All data refreshed.", "steps": results}