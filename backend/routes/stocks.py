import sys
sys.stdout.reconfigure(encoding="utf-8")

import pandas as pd
from fastapi import APIRouter, HTTPException
from backend.core.config import STOCKS_CSV

router = APIRouter()


def load_stocks() -> pd.DataFrame:
    if not STOCKS_CSV.exists():
        raise HTTPException(
            status_code=404,
            detail="stocks_cleaned.csv not found. Run the data pipeline first."
        )
    df = pd.read_csv(STOCKS_CSV)
    # Fill NaN values so JSON serialization doesn't crash
    df["daily_return"]  = df["daily_return"].fillna(0)
    df["volatility_5d"] = df["volatility_5d"].fillna(0)
    return df


@router.get("/stocks")
def get_all_stocks():
    df = load_stocks()
    df = df.where(pd.notna(df), None)
    return {
        "count":   len(df),
        "tickers": sorted(df["ticker"].unique().tolist()),
        "data":    df.to_dict(orient="records")
    }


@router.get("/stocks/{ticker}")
def get_stock_by_ticker(ticker: str):
    df = load_stocks()
    ticker = ticker.upper()
    df_ticker = df[df["ticker"] == ticker]
    if df_ticker.empty:
        raise HTTPException(
            status_code=404,
            detail=f"Ticker '{ticker}' not found. Available: {sorted(df['ticker'].unique().tolist())}"
        )
    df_ticker = df_ticker.where(pd.notna(df_ticker), None)
    return {
        "ticker":         ticker,
        "count":          len(df_ticker),
        "latest_close":   df_ticker["close"].iloc[-1],
        "avg_return":     round(df_ticker["daily_return"].mean(), 4),
        "avg_volatility": round(df_ticker["volatility_5d"].mean(), 4),
        "data":           df_ticker.to_dict(orient="records")
    }