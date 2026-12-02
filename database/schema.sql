CREATE DATABASE IF NOT EXISTS nse_ai_predictor
  CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
USE nse_ai_predictor;

CREATE TABLE IF NOT EXISTS daily_prices (
  id BIGINT AUTO_INCREMENT PRIMARY KEY,
  ticker VARCHAR(32) NOT NULL,
  trade_date DATE NOT NULL,
  open_price DOUBLE NULL,
  high_price DOUBLE NULL,
  low_price DOUBLE NULL,
  close_price DOUBLE NULL,
  adj_close DOUBLE NULL,
  volume BIGINT NULL,
  created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
  UNIQUE KEY uq_ticker_date (ticker, trade_date),
  KEY ix_daily_ticker_date (ticker, trade_date)
);

CREATE TABLE IF NOT EXISTS model_metrics (
  id BIGINT AUTO_INCREMENT PRIMARY KEY,
  ticker VARCHAR(32) NOT NULL,
  trained_at DATETIME NOT NULL,
  train_rows INT NOT NULL,
  test_rows INT NOT NULL,
  holdout_mae DOUBLE NULL,
  model_version VARCHAR(64) NOT NULL,
  KEY ix_metrics_ticker (ticker, trained_at)
);

CREATE TABLE IF NOT EXISTS predictions (
  id BIGINT AUTO_INCREMENT PRIMARY KEY,
  ticker VARCHAR(32) NOT NULL,
  as_of_date DATE NOT NULL,
  estimated_prediction_date DATE NOT NULL,
  last_close DOUBLE NOT NULL,
  predicted_close DOUBLE NOT NULL,
  predicted_return_pct DOUBLE NOT NULL,
  holdout_mae DOUBLE NULL,
  model_version VARCHAR(64) NOT NULL,
  created_at DATETIME NOT NULL,
  UNIQUE KEY uq_prediction_ticker_date_version (ticker, as_of_date, model_version),
  KEY ix_predictions_date_return (as_of_date, predicted_return_pct)
);
