import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

REQUIRED_COLUMNS = ["Adj Close", "High", "Low", "Volume"]

FEATURES = [
    # Momentum / returns
    "return_1d", "return_2d", "return_3d", "return_5d", "return_10d", "return_20d",
    "return_1d_lag1", "return_1d_lag2",
    # Trend
    "sma_5_ratio", "sma_10_ratio", "sma_20_ratio", "sma_50_ratio",
    "sma_5_20_cross", "macd_hist_pct",
    # Volatility
    "volatility_5", "volatility_10", "volatility_20", "vol_ratio_5_20",
    "atr_14_pct", "range_pct", "bb_zscore_20",
    # Oscillators / position in range
    "rsi_14", "close_to_high_20", "close_to_low_20",
    # Volume
    "volume_ratio_20", "volume_change_1d",
    # Overnight gap
    "gap_pct",
    # Calendar (cyclical, so Friday and Monday are not "far apart")
    "dow_sin", "dow_cos",
]


def _validate(raw: pd.DataFrame) -> None:
    missing = [c for c in REQUIRED_COLUMNS if c not in raw.columns]
    if missing:
        raise ValueError(f"Raw data is missing required columns: {missing}")


def make_features(raw: pd.DataFrame) -> pd.DataFrame:
    _validate(raw)
    df = raw.copy()
    df = df[~df.index.duplicated(keep="last")].sort_index()

    adj_close = df["Adj Close"].astype(float)
    adj_close = adj_close.where(adj_close > 0)  # zero/negative prices are bad data

    # --- Put High/Low/Open on the same adjusted basis as Adj Close ---------
    # Yahoo's High/Low/Open are NOT dividend/split adjusted, but Adj Close is.
    # Mixing them makes range_pct and close_to_high/low wrong after any
    # dividend, so scale them by the adjustment factor.
    if "Close" in df.columns:
        raw_close = df["Close"].astype(float).where(lambda s: s > 0)
        factor = (adj_close / raw_close).fillna(1.0)
    else:
        factor = pd.Series(1.0, index=df.index)

    close = adj_close
    high = df["High"].astype(float) * factor
    low = df["Low"].astype(float) * factor
    open_ = df["Open"].astype(float) * factor if "Open" in df.columns else close.shift(1)
    volume = df["Volume"].astype(float).where(lambda s: s >= 0)

    out = pd.DataFrame(index=df.index)

    # --- Returns -------------------------------------------------------------
    daily_ret = close.pct_change(1)
    out["return_1d"] = daily_ret
    for n in (2, 3, 5, 10, 20):
        out[f"return_{n}d"] = close.pct_change(n)
    out["return_1d_lag1"] = daily_ret.shift(1)
    out["return_1d_lag2"] = daily_ret.shift(2)

    # --- Trend ---------------------------------------------------------------
    smas = {n: close.rolling(n).mean() for n in (5, 10, 20, 50)}
    for n, sma in smas.items():
        out[f"sma_{n}_ratio"] = close / sma - 1
    out["sma_5_20_cross"] = smas[5] / smas[20] - 1

    ema12 = close.ewm(span=12, adjust=False, min_periods=12).mean()
    ema26 = close.ewm(span=26, adjust=False, min_periods=26).mean()
    macd = ema12 - ema26
    macd_signal = macd.ewm(span=9, adjust=False, min_periods=9).mean()
    out["macd_hist_pct"] = (macd - macd_signal) / close

    # --- Volatility ----------------------------------------------------------
    out["volatility_5"] = daily_ret.rolling(5).std()
    out["volatility_10"] = daily_ret.rolling(10).std()
    out["volatility_20"] = daily_ret.rolling(20).std()
    out["vol_ratio_5_20"] = out["volatility_5"] / out["volatility_20"]

    prev_close = close.shift(1)
    true_range = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    ).max(axis=1)
    out["atr_14_pct"] = true_range.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean() / close
    out["range_pct"] = (high - low) / close

    bb_mean = close.rolling(20).mean()
    bb_std = close.rolling(20).std()
    out["bb_zscore_20"] = (close - bb_mean) / bb_std.replace(0, np.nan)

    # --- RSI (Wilder smoothing) ----------------------------------------------
    # Equivalent to 100 - 100/(1+RS) but has no divide-by-zero when there are
    # no losses in the window (the old version returned NaN there, not 100).
    delta = close.diff()
    avg_gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    avg_loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    denom = (avg_gain + avg_loss).replace(0, np.nan)
    out["rsi_14"] = (100 * avg_gain / denom).where(denom.notna() | avg_gain.isna(), 50.0)

    # --- Position in recent range --------------------------------------------
    out["close_to_high_20"] = close / high.rolling(20).max() - 1
    out["close_to_low_20"] = close / low.rolling(20).min() - 1

    # --- Volume --------------------------------------------------------------
    vol_mean_20 = volume.rolling(20).mean().replace(0, np.nan)
    out["volume_ratio_20"] = volume / vol_mean_20
    out["volume_change_1d"] = volume.pct_change(1).clip(-5, 5)

    # --- Overnight gap -------------------------------------------------------
    out["gap_pct"] = open_ / prev_close - 1

    # --- Calendar ------------------------------------------------------------
    dow = pd.Series(pd.DatetimeIndex(df.index).dayofweek, index=df.index)
    out["dow_sin"] = np.sin(2 * np.pi * dow / 5)
    out["dow_cos"] = np.cos(2 * np.pi * dow / 5)

    # --- Targets (never used as features) ------------------------------------
    next_close = close.shift(-1)
    out["target_next_close"] = next_close
    out["target_next_log_return"] = np.log(next_close / close)

    out = out.replace([np.inf, -np.inf], np.nan)

    n_before = len(out)
    out = out.dropna(subset=FEATURES)  # keeps the newest row; its target is NaN
    logger.debug("make_features: kept %d of %d rows", len(out), n_before)
    return out