
from datetime import date, timedelta
import yfinance as yf
import pandas as pd

from app.stocks import STOCKS


def download_latest_data(ticker, last_saved_date=None):
    # Re-download a few days to handle missing or corrected records
    if last_saved_date:
        start_date = (
            last_saved_date - timedelta(days=5)
        ).isoformat()
    else:
        start_date = (date.today() - timedelta(days=30)).isoformat()

    end_date = (date.today() + timedelta(days=1)).isoformat()

    df = yf.download(
        ticker,
        start=start_date,
        end=end_date,
        interval="1d",
        auto_adjust=True,
        progress=False,
        multi_level_index=False
    )

    if df.empty:
        print(f"No new data: {ticker}")
        return None

    df = df.reset_index()
    df.columns = [
        str(col).lower().replace(" ", "_")
        for col in df.columns
    ]

    df["ticker"] = ticker
    print(f"Downloaded {len(df)} rows: {ticker}")

    return df


if __name__ == "__main__":
    for ticker in STOCKS:
        try:
            data = download_latest_data(ticker)
            if data is not None:
                print(data.tail(3))
        except Exception as error:
            print(f"Failed {ticker}: {error}")
