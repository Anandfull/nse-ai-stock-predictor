import argparse
from datetime import datetime
from sqlalchemy import delete
from .database import SessionLocal
from .models import ModelMetric, Prediction
from .stocks import STOCKS
from .services import fetch_history, save_history
from .ml import train_and_predict, MODEL_VERSION

def run(period="5y", tickers=None, skip_predict=False):
    db = SessionLocal()
    ok, failed = 0, []
    try:
        for ticker in (tickers or STOCKS):
            try:
                print(f"\n[{ticker}] Downloading {period}...")
                raw = fetch_history(ticker, period)
                if raw.empty:
                    raise ValueError("No market data returned.")
                saved = save_history(db, ticker, raw)
                print(f"[{ticker}] Stored/updated {saved} daily rows.")
                if skip_predict:
                    ok += 1
                    continue
                result = train_and_predict(ticker, raw)
                db.add(ModelMetric(
                    ticker=ticker, trained_at=datetime.utcnow(),
                    train_rows=result["train_rows"], test_rows=result["test_rows"],
                    holdout_mae=result["mae"], model_version=MODEL_VERSION))
                old = db.query(Prediction).filter_by(
                    ticker=ticker, as_of_date=result["as_of_date"],
                    model_version=MODEL_VERSION).first()
                values = dict(
                    estimated_prediction_date=result["prediction_date"],
                    last_close=result["last_close"],
                    predicted_close=result["predicted_close"],
                    predicted_return_pct=(result["predicted_close"] / result["last_close"] - 1) * 100,
                    holdout_mae=result["mae"], created_at=datetime.utcnow())
                if old:
                    for k, v in values.items():
                        setattr(old, k, v)
                else:
                    db.add(Prediction(ticker=ticker, as_of_date=result["as_of_date"],
                                      model_version=MODEL_VERSION, **values))
                db.commit()
                ok += 1
                print(f"[{ticker}] Forecast ₹{result['predicted_close']:.2f}; holdout MAE ₹{result['mae']:.2f}")
            except Exception as exc:
                db.rollback()
                failed.append((ticker, str(exc)))
                print(f"[{ticker}] SKIPPED: {exc}")
    finally:
        db.close()
    print(f"\nCompleted: {ok}; skipped/failed: {len(failed)}")
    for ticker, reason in failed:
        print(f" - {ticker}: {reason}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--period", default="5y")
    parser.add_argument("--ticker", help="One Yahoo Finance ticker, e.g. RELIANCE.NS")
    parser.add_argument("--skip-predict", action="store_true")
    args = parser.parse_args()
    run(args.period, [args.ticker] if args.ticker else None, args.skip_predict)
