from datetime import datetime
import pandas as pd
import yfinance as yf
from sqlalchemy import select
from sqlalchemy.orm import Session
from .models import DailyPrice

def fetch_history(ticker: str, period: str = "5y") -> pd.DataFrame:
    df = yf.download(ticker, period=period, interval="1d", auto_adjust=False,
                     progress=False, threads=False)
    if df is None or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    needed = ["Open", "High", "Low", "Close", "Adj Close", "Volume"]
    if "Adj Close" not in df.columns and "Close" in df.columns:
        df["Adj Close"] = df["Close"]
    return df[[c for c in needed if c in df.columns]].dropna(subset=["Close"])

def save_history(db: Session, ticker: str, df: pd.DataFrame) -> int:
    count = 0
    for idx, row in df.iterrows():
        trade_date = pd.Timestamp(idx).date()
        existing = db.scalar(select(DailyPrice).where(
            DailyPrice.ticker == ticker, DailyPrice.trade_date == trade_date))
        values = dict(
            open_price=float(row["Open"]) if pd.notna(row.get("Open")) else None,
            high_price=float(row["High"]) if pd.notna(row.get("High")) else None,
            low_price=float(row["Low"]) if pd.notna(row.get("Low")) else None,
            close_price=float(row["Close"]) if pd.notna(row.get("Close")) else None,
            adj_close=float(row["Adj Close"]) if pd.notna(row.get("Adj Close")) else None,
            volume=int(row["Volume"]) if pd.notna(row.get("Volume")) else None,
        )
        if existing:
            for key, value in values.items():
                setattr(existing, key, value)
        else:
            db.add(DailyPrice(ticker=ticker, trade_date=trade_date, **values))
        count += 1
    db.commit()
    return count
