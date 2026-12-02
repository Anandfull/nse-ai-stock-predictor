# NSE AI Stock Predictor — 1 Trading Day

Educational research application for the Nifty 50 universe. It downloads daily OHLCV data through `yfinance`, stores it in MySQL, trains a per-stock ensemble (Random Forest + Extra Trees + HistGradientBoosting + optional XGBoost), and serves next-session close estimates through FastAPI to a React dashboard.

> **Important:** This is an experimental forecasting project, not investment advice. A model estimate is not a reliable prediction of the next price. Backtest out-of-sample, include costs/slippage, and paper-trade before considering any use with real money. Yahoo Finance data via yfinance is unofficial and may be delayed, incomplete, or unavailable.

## Architecture

- `backend/`: FastAPI, SQLAlchemy, data ingestion, feature engineering, model training/inference.
- `frontend/`: React + Vite dashboard.
- `database/schema.sql`: MySQL database and tables.
- Daily target: next available trading session's adjusted close (`target_next_close`), not tomorrow's calendar date.
- Ranking: highest predicted percentage return, with the forecast, last close and data date shown.

## 1. Prerequisites

- Python 3.11 or 3.12 recommended
- Node.js 20+
- MySQL 8+
- Windows PowerShell, macOS or Linux

## 2. Database setup

Create the database and user in MySQL:

```sql
CREATE DATABASE nse_ai_predictor CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
CREATE USER 'nse_user'@'localhost' IDENTIFIED BY 'change_this_password';
GRANT ALL PRIVILEGES ON nse_ai_predictor.* TO 'nse_user'@'localhost';
FLUSH PRIVILEGES;
```

Or run `database/schema.sql` as a MySQL administrator. Update `backend/.env` from `.env.example`.

## 3. Backend setup (Windows PowerShell)

```powershell
cd backend
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
```

Edit `.env` and set `DATABASE_URL`, for example:

```env
DATABASE_URL=mysql+pymysql://nse_user:change_this_password@127.0.0.1:3306/nse_ai_predictor
```

If PowerShell blocks activation, run this once in that terminal:
`Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`

Start the API:

```powershell
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Check `http://127.0.0.1:8000/health` and API docs at `http://127.0.0.1:8000/docs`.

## 4. Train and create forecasts

In a second backend terminal with the virtual environment active:

```powershell
python -m app.pipeline --period 5y
```

This downloads daily history for the configured 50 tickers, upserts rows into MySQL, trains a separate model for each ticker and saves model files under `backend/models/`. It then writes predictions to MySQL. The first full run may take several minutes.

Useful commands:

```powershell
python -m app.pipeline --period 5y --ticker RELIANCE.NS
python -m app.pipeline --period 5y --skip-predict
```

Re-run the pipeline after market close on trading days. For a simple Windows scheduled task, schedule the command at e.g. 4:15 PM IST Monday-Friday; holiday checks are not built in, so failed/empty downloads are skipped safely.

## 5. Frontend setup

```powershell
cd ..\frontend
npm install
Copy-Item .env.example .env
npm run dev
```

Open the Vite URL (normally `http://localhost:5173`). The frontend calls `http://127.0.0.1:8000`.

## API endpoints

- `GET /health` — API and database status
- `GET /api/stocks` — configured universe
- `GET /api/predictions?limit=50` — latest forecasts sorted by predicted return
- `GET /api/stocks/{ticker}/history?limit=100` — stored daily bars
- `POST /api/run-pipeline` — starts ingestion/training in-process (use CLI for production)

## Model and evaluation notes

Features use only information available through the latest completed session: returns, moving averages, volatility, RSI, range and volume ratios. The target is next available session's adjusted close. The model ensemble is the arithmetic mean of the available regressors. A chronological holdout MAE is recorded per ticker; this is a simple diagnostic, not proof of predictive edge. No random train/test split is used.

The `prediction_date` is the next calendar date after the last bar as an estimate only. NSE holidays/weekends can shift the actual next trading session. The API labels it as an estimated next session.

## Troubleshooting

- `Backend reachable, database offline`: verify MySQL is running, database/user exist, and `DATABASE_URL` is correct. Test login using MySQL Workbench or `mysql -u nse_user -p`.
- `No market data returned`: check internet access, Yahoo Finance ticker suffix `.NS`, and whether the ticker is currently valid. The pipeline logs and skips failed tickers instead of crashing the whole batch.
- `XGBoost` installation issue: the project treats XGBoost as optional. The other three models still run.
- `ModuleNotFoundError`: activate the backend `.venv` and install `requirements.txt` in that same environment.
- CORS: set `FRONTEND_ORIGINS=http://localhost:5173` in backend `.env`.

## Refreshing the universe

The ticker list in `backend/app/stocks.py` is a configurable Nifty 50 snapshot. Index constituents can change; verify against the official [Nifty 50 constituent page](https://www.niftyindices.com/indices/equity/broad-based-indices/nifty--50) and update tickers before training. This project does not scrape NSE pages.

## Disclaimer

Forecasts are estimates from historical prices. Markets are affected by news, liquidity, corporate actions, macroeconomic events and regime changes. Do not use this project alone to buy/sell securities.
