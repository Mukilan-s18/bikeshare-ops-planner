"""Forecasting models (Seasonal Naive, Nixtla MLForecast+LightGBM, Amazon Chronos-T5-Mini) and tuning suite."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import polars as pl
import truststore
from lightgbm import LGBMRegressor
from mlforecast import MLForecast
from mlforecast.lag_transforms import RollingMean, RollingStd

from src.config import VAL_DAYS
from src.data_pipeline import simulate_weather_forecast, to_mlforecast_df


@dataclass(frozen=True)
class ModelSpec:
    name: str
    history_days: Optional[int]
    lags: List[int]
    lag_transforms: Dict[int, List[Any]]
    lgbm_params: Dict[str, Any]
    use_recency_weights: bool = True


CHAMPION_SPEC = ModelSpec(
    name="lgbm_multi_balanced",
    history_days=None,  # Full pre-test history
    lags=[1, 24, 48, 168],
    lag_transforms={
        24: [RollingMean(window_size=24)],
        168: [RollingMean(window_size=24)],
    },
    lgbm_params={
        "n_estimators": 350,
        "learning_rate": 0.05,
        "num_leaves": 63,
        "max_depth": 7,
        "min_child_samples": 20,
        "subsample": 0.85,
        "colsample_bytree": 0.85,
        "random_state": 42,
        "n_jobs": 1,
        "verbose": -1,
    },
    use_recency_weights=False,
)


def fit_mlforecast_with_spec(
    fcst: MLForecast, train_df: pl.DataFrame, spec: ModelSpec
) -> MLForecast:
    """Fit MLForecast with optional linear recency sample weights (0.4 -> 1.0)."""
    ml_df = to_mlforecast_df(train_df, include_target=True)
    if spec.use_recency_weights and ml_df.height > 1:
        weighted = ml_df.with_columns(
            (0.4 + 0.6 * (pl.arange(0, ml_df.height, eager=True) / (ml_df.height - 1)))
            .cast(pl.Float64)
            .alias("sample_w")
        )
        return fcst.fit(weighted, static_features=[], weight_col="sample_w")
    return fcst.fit(ml_df, static_features=[])


def build_mlforecast(spec: ModelSpec = CHAMPION_SPEC) -> MLForecast:
    """Construct an MLForecast pipeline with LightGBM using Polars-compatible date features."""
    return MLForecast(
        models={"lgbm": LGBMRegressor(**spec.lgbm_params)},
        freq="1h",
        lags=list(spec.lags),
        lag_transforms=spec.lag_transforms,
        date_features=["hour", "weekday", "month"],
        num_threads=1,
    )


def rolling_mlforecast_predict(
    fcst: MLForecast,
    full_df: pl.DataFrame,
    future_weather_df: pl.DataFrame,
    target_dtedays: List[str],
    capture_features: bool = True,
) -> Tuple[pl.DataFrame, Optional[pl.DataFrame]]:
    """Run strict zero-leakage 24-hour rolling forecasts across target_dtedays.

    For each day D:
      - Only history strictly before D 00:00 (from full_df) is passed as `new_df`.
      - Only forecasted covariates for day D (from future_weather_df) are passed as `X_df`.
      - If `capture_features=True`, records the exact 24 feature rows passed to LightGBM.
    """
    pred_chunks: List[pl.DataFrame] = []
    feat_chunks: List[pl.DataFrame] = []

    for dteday in target_dtedays:
        day_start = datetime.strptime(dteday, "%Y-%m-%d")
        day_end = day_start + timedelta(hours=23)

        hist_df = to_mlforecast_df(
            full_df.filter(pl.col("ds") < day_start), include_target=True
        )
        day_future = future_weather_df.filter(
            (pl.col("ds") >= day_start) & (pl.col("ds") <= day_end)
        ).sort("ds")
        x_future = to_mlforecast_df(day_future, include_target=False)

        captured_rows: List[pl.DataFrame] = []

        def _capture(step_x: pl.DataFrame) -> pl.DataFrame:
            if capture_features:
                captured_rows.append(step_x)
            return step_x

        preds = fcst.predict(
            h=day_future.height,
            new_df=hist_df,
            X_df=x_future,
            before_predict_callback=_capture if capture_features else None,
        )

        preds = preds.with_columns(
            pl.col("lgbm").clip(lower_bound=0.0).alias("y_pred"),
            pl.lit(dteday).alias("dteday"),
        ).select(["unique_id", "ds", "dteday", "y_pred"])
        pred_chunks.append(preds)

        if capture_features and captured_rows:
            step_feats = pl.concat(captured_rows).with_columns(
                day_future["ds"].alias("ds"),
                pl.lit(dteday).alias("dteday"),
            )
            feat_chunks.append(step_feats)

    all_preds = pl.concat(pred_chunks).sort("ds")
    all_feats = pl.concat(feat_chunks).sort("ds") if feat_chunks else None
    return all_preds, all_feats


def run_seasonal_naive(
    full_df: pl.DataFrame, target_dtedays: List[str]
) -> pl.DataFrame:
    """Baseline model: same hour 7 days ago (lag 168h) with exact reference audit columns."""
    with_lag = full_df.sort("ds").with_columns(
        pl.col("y").shift(168).alias("y_pred"),
        pl.col("ds").shift(168).alias("ref_ds"),
    )
    return (
        with_lag.filter(pl.col("dteday").is_in(target_dtedays))
        .with_columns(
            pl.col("y_pred").fill_null(0.0).clip(lower_bound=0.0),
        )
        .select(["unique_id", "ds", "dteday", "y_pred", "ref_ds"])
        .sort("ds")
    )


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute MAE, RMSE, and R2."""
    err = y_true - y_pred
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else 0.0
    return {"mae": mae, "rmse": rmse, "r2": r2}


