from datetime import date
from fastapi import FastAPI, Depends, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import select, desc, text
from sqlalchemy.orm import Session
from .database import Base, engine, get_db, SessionLocal
from .config import settings
from .models import Prediction, DailyPrice
from .stocks import STOCKS

Base.metadata.create_all(bind=engine)
app = FastAPI(title="NSE AI Stock Predictor", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[x.strip() for x in settings.frontend_origins.split(",") if x.strip()],
    allow_credentials=True, allow_methods=["*"], allow_headers=["*"],
)

@app.get("/")
def root():
    return {"message": "NSE AI Stock Predictor API", "docs": "/docs"}

@app.get("/health")
def health(db: Session = Depends(get_db)):
    try:
        db.execute(text("SELECT 1"))
        return {"api": "ok", "database": "ok"}
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Database unavailable: {exc}")

@app.get("/api/stocks")
def stocks():
    return [{"ticker": t, "symbol": t.replace(".NS", "")} for t in STOCKS]

@app.get("/api/predictions")
def predictions(limit: int = 50, db: Session = Depends(get_db)):
    limit = max(1, min(limit, 50))
    latest_date = db.scalar(select(Prediction.as_of_date).order_by(desc(Prediction.as_of_date)).limit(1))
    if latest_date is None:
        return []
    rows = db.scalars(select(Prediction).where(
        Prediction.as_of_date == latest_date).order_by(
        desc(Prediction.predicted_return_pct)).limit(limit)).all()
    return [{
        "ticker": r.ticker, "symbol": r.ticker.replace(".NS", ""),
        "as_of_date": r.as_of_date.isoformat(),
        "prediction_date": r.estimated_prediction_date.isoformat(),
        "last_close": r.last_close, "predicted_close": r.predicted_close,
        "predicted_return_pct": r.predicted_return_pct,
        "holdout_mae": r.holdout_mae, "model_version": r.model_version,
    } for r in rows]

@app.get("/api/stocks/{ticker}/history")
def history(ticker: str, limit: int = 100, db: Session = Depends(get_db)):
    if ticker not in STOCKS:
        raise HTTPException(status_code=404, detail="Ticker is not in configured universe.")
    rows = db.scalars(select(DailyPrice).where(
        DailyPrice.ticker == ticker).order_by(desc(DailyPrice.trade_date)).limit(
        max(1, min(limit, 500)))).all()
    return [{"date": r.trade_date.isoformat(), "close": r.close_price,
             "adj_close": r.adj_close, "volume": r.volume} for r in reversed(rows)]

def _run_pipeline():
    from .pipeline import run
    run()

@app.post("/api/run-pipeline", status_code=202)
def run_pipeline(background_tasks: BackgroundTasks):
    background_tasks.add_task(_run_pipeline)
    return {"message": "Pipeline started. Check backend logs for progress."}
