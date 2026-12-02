import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.metrics import mean_absolute_error

from .config import settings
from .features import FEATURES, make_features

logger = logging.getLogger(__name__)

MODEL_VERSION = "ensemble-v2"
PRICE_COL = "Adj Close"


def build_models() -> dict:
    models = {
        "random_forest": RandomForestRegressor(
            n_estimators=250, max_depth=10, min_samples_leaf=4,
            random_state=42, n_jobs=-1),
        "extra_trees": ExtraTreesRegressor(
            n_estimators=250, max_depth=10, min_samples_leaf=4,
            random_state=42, n_jobs=-1),
        "hist_gradient_boosting": HistGradientBoostingRegressor(
            max_iter=400, learning_rate=0.05, max_leaf_nodes=15,
            l2_regularization=1.0, early_stopping=True,
            validation_fraction=0.15, n_iter_no_change=20,
            random_state=42),
    }
    try:
        from xgboost import XGBRegressor
        models["xgboost"] = XGBRegressor(
            n_estimators=250, max_depth=4, learning_rate=0.035,
            subsample=0.85, colsample_bytree=0.85,
            objective="reg:squarederror", reg_lambda=2.0,
            random_state=42, n_jobs=-1)
    except ImportError:
        logger.info("xgboost not installed; continuing without it.")
    return models


def next_business_day(ts: pd.Timestamp) -> pd.Timestamp:
    # Swap in an exchange calendar (e.g. pandas_market_calendars) for holidays.
    return ts + pd.offsets.BDay(1)


def train_and_predict(ticker: str, raw: pd.DataFrame) -> dict:
    featured = make_features(raw)
    labelled = featured.dropna(subset=["target_next_close"])

    n = len(labelled)
    if n < settings.min_train_rows:
        raise ValueError(f"Only {n} labelled rows; need {settings.min_train_rows}.")

    split = int(n * 0.8)
    if split < 100 or n - split < 30:
        raise ValueError("Not enough rows for chronological holdout.")

    # --- Target: predict log-return, not price level -----------------------
    # Tree models can't extrapolate beyond the price range seen in training,
    # so predicting raw price degrades badly when the stock trends to new highs.
    base_close = raw[PRICE_COL].reindex(labelled.index)
    y_ret = np.log(labelled["target_next_close"] / base_close)
    valid = y_ret.replace([np.inf, -np.inf], np.nan).notna()
    labelled, base_close, y_ret = labelled[valid], base_close[valid], y_ret[valid]

    n = len(labelled)
    split = int(n * 0.8)
    X = labelled[FEATURES]
    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train, y_test = y_ret.iloc[:split], y_ret.iloc[split:]
    base_test = base_close.iloc[split:]
    actual_test = labelled["target_next_close"].iloc[split:]

    # --- Chronological holdout evaluation ----------------------------------
    holdout_preds, per_model_mae = {}, {}
    for name, model in build_models().items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        holdout_preds[name] = pred
        per_model_mae[name] = mean_absolute_error(y_test, pred)

    # Inverse-error weights: better models count more.
    inv = {k: 1.0 / max(v, 1e-9) for k, v in per_model_mae.items()}
    total = sum(inv.values())
    weights = {k: v / total for k, v in inv.items()}

    ens_ret = sum(weights[k] * holdout_preds[k] for k in weights)
    ens_price = base_test.to_numpy() * np.exp(ens_ret)
    mae = float(mean_absolute_error(actual_test, ens_price))

    # Baselines the model must beat to be worth anything.
    naive_mae = float(mean_absolute_error(actual_test, base_test))
    directional_acc = float(np.mean(np.sign(ens_ret) == np.sign(y_test)))
    residuals = y_test.to_numpy() - ens_ret
    lo_q, hi_q = np.quantile(residuals, [0.05, 0.95])

    # --- Refit on all labelled data for the live prediction ----------------
    latest_x = featured[FEATURES].iloc[[-1]]
    final_models = build_models()
    final_preds = {}
    for name, model in final_models.items():
        model.fit(X, y_ret)
        final_preds[name] = float(model.predict(latest_x)[0])

    pred_ret = sum(weights[k] * final_preds[k] for k in weights)
    model_spread = float(np.std(list(final_preds.values())))
    last_close = float(raw[PRICE_COL].dropna().iloc[-1])
    predicted_close = last_close * float(np.exp(pred_ret))

    # --- Persist (atomic write) --------------------------------------------
    model_dir = Path(settings.model_path)
    model_dir.mkdir(parents=True, exist_ok=True)
    safe = ticker.replace(".", "_").replace("-", "_")
    model_path = model_dir / f"{safe}.joblib"
    tmp_path = model_path.with_suffix(".tmp")
    joblib.dump({
        "models": final_models, "weights": weights, "features": FEATURES,
        "model_version": MODEL_VERSION, "mae": mae,
        "naive_mae": naive_mae, "residual_quantiles": (lo_q, hi_q),
    }, tmp_path)
    tmp_path.replace(model_path)

    as_of = pd.Timestamp(raw.index[-1])
    return {
        "predicted_close": predicted_close,
        "predicted_low": last_close * float(np.exp(pred_ret + lo_q)),
        "predicted_high": last_close * float(np.exp(pred_ret + hi_q)),
        "last_close": last_close,
        "mae": mae,
        "naive_mae": naive_mae,
        "beats_naive": mae < naive_mae,
        "directional_accuracy": directional_acc,
        "model_spread": model_spread,
        "model_weights": weights,
        "train_rows": int(split),
        "test_rows": int(n - split),
        "as_of_date": as_of.date(),
        "prediction_date": next_business_day(as_of).date(),
        "model_version": MODEL_VERSION,
    }