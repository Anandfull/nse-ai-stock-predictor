from datetime import datetime, date
from sqlalchemy import Date, DateTime, Float, Integer, BigInteger, String, UniqueConstraint, Index
from sqlalchemy.orm import Mapped, mapped_column
from .database import Base

class DailyPrice(Base):
    __tablename__ = "daily_prices"
    __table_args__ = (UniqueConstraint("ticker", "trade_date", name="uq_ticker_date"),
                      Index("ix_daily_ticker_date", "ticker", "trade_date"))
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    ticker: Mapped[str] = mapped_column(String(32), nullable=False)
    trade_date: Mapped[date] = mapped_column(Date, nullable=False)
    open_price: Mapped[float | None] = mapped_column(Float)
    high_price: Mapped[float | None] = mapped_column(Float)
    low_price: Mapped[float | None] = mapped_column(Float)
    close_price: Mapped[float | None] = mapped_column(Float)
    adj_close: Mapped[float | None] = mapped_column(Float)
    volume: Mapped[int | None] = mapped_column(BigInteger)

class ModelMetric(Base):
    __tablename__ = "model_metrics"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    ticker: Mapped[str] = mapped_column(String(32), nullable=False)
    trained_at: Mapped[datetime] = mapped_column(DateTime, nullable=False)
    train_rows: Mapped[int] = mapped_column(Integer, nullable=False)
    test_rows: Mapped[int] = mapped_column(Integer, nullable=False)
    holdout_mae: Mapped[float | None] = mapped_column(Float)
    model_version: Mapped[str] = mapped_column(String(64), nullable=False)

class Prediction(Base):
    __tablename__ = "predictions"
    __table_args__ = (UniqueConstraint("ticker", "as_of_date", "model_version",
                                       name="uq_prediction_ticker_date_version"),)
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    ticker: Mapped[str] = mapped_column(String(32), nullable=False)
    as_of_date: Mapped[date] = mapped_column(Date, nullable=False)
    estimated_prediction_date: Mapped[date] = mapped_column(Date, nullable=False)
    last_close: Mapped[float] = mapped_column(Float, nullable=False)
    predicted_close: Mapped[float] = mapped_column(Float, nullable=False)
    predicted_return_pct: Mapped[float] = mapped_column(Float, nullable=False)
    holdout_mae: Mapped[float | None] = mapped_column(Float)
    model_version: Mapped[str] = mapped_column(String(64), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False)
