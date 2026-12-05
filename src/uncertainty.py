"""MAPIE Conformal Prediction (CQR) and Operator Uncertainty Protocol."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, List, Tuple

import numpy as np
import polars as pl
from lightgbm import LGBMRegressor
from mapie.regression import ConformalizedQuantileRegressor

from src.config import CAL_DAYS, CONFORMAL_ALPHA, UNCERTAINTY_RATIO_THRESHOLD
from src.data_pipeline import simulate_weather_forecast, to_mlforecast_df
from src.forecasters import (
    CHAMPION_SPEC,
    ModelSpec,
    build_mlforecast,
    fit_mlforecast_with_spec,
    rolling_mlforecast_predict,
)


@dataclass
class ConformalIntervalBundle:
    cqr: ConformalizedQuantileRegressor
    feature_names: List[str]
    cal_median_width: float
    cal_mean_width: float
    cal_coverage: float


def fit_and_conformalize_cqr(
    pre_test_df: pl.DataFrame,
    spec: ModelSpec = CHAMPION_SPEC,
    cal_days: int = CAL_DAYS,
    confidence_level: float = 1.0 - CONFORMAL_ALPHA,
) -> ConformalIntervalBundle:
    """Fit quantile LightGBM models strictly before calibration, then conformalize with MAPIE CQR
    on out-of-sample rolling 24-hour-ahead predictions (including simulated weather forecast noise).
    """
    unique_pre_days = pre_test_df["dteday"].unique().sort().to_list()
    cal_dtedays = unique_pre_days[-cal_days:]
    cal_start_ds = datetime.strptime(cal_dtedays[0], "%Y-%m-%d")

    train_sub = pre_test_df.filter(pl.col("ds") < cal_start_ds)
    cal_actual = pre_test_df.filter(pl.col("ds") >= cal_start_ds)
    cal_sim = simulate_weather_forecast(cal_actual, horizon=24, seed=202)

    # Fit MLForecast on train_sub to generate rolling calibration features
    fcst_cal = build_mlforecast(spec)
    fit_mlforecast_with_spec(fcst_cal, train_sub, spec)

    prep_df = fcst_cal.preprocess(
        to_mlforecast_df(train_sub, include_target=True), static_features=[]
    )
    feat_cols = list(fcst_cal.ts.features_order_)
    X_train = prep_df.select(feat_cols).to_numpy()
    y_train = prep_df["y"].to_numpy()
    w_train = (
        np.linspace(0.4, 1.0, len(y_train))
        if spec.use_recency_weights and len(y_train) > 1
        else None
    )

    base_q_params = {
        "n_estimators": spec.lgbm_params.get("n_estimators", 350),
        "learning_rate": spec.lgbm_params.get("learning_rate", 0.05),
        "num_leaves": spec.lgbm_params.get("num_leaves", 63),
        "max_depth": spec.lgbm_params.get("max_depth", 7),
        "min_child_samples": spec.lgbm_params.get("min_child_samples", 20),
        "subsample": spec.lgbm_params.get("subsample", 0.85),
        "colsample_bytree": spec.lgbm_params.get("colsample_bytree", 0.85),
        "random_state": 42,
        "n_jobs": 1,
        "verbose": -1,
    }

    alpha_low = (1.0 - confidence_level) / 2.0
    alpha_high = 1.0 - alpha_low

    q_low = LGBMRegressor(objective="quantile", alpha=alpha_low, **base_q_params).fit(
        X_train, y_train, sample_weight=w_train
    )
    q_high = LGBMRegressor(objective="quantile", alpha=alpha_high, **base_q_params).fit(
        X_train, y_train, sample_weight=w_train
    )
    q_med = LGBMRegressor(objective="quantile", alpha=0.50, **base_q_params).fit(
        X_train, y_train, sample_weight=w_train
    )

    # Out-of-sample rolling 24h calibration features
    _, cal_feats_df = rolling_mlforecast_predict(
        fcst=fcst_cal,
        full_df=pre_test_df,
        future_weather_df=cal_sim,
        target_dtedays=cal_dtedays,
        capture_features=True,
    )
    assert cal_feats_df is not None

    cal_joined = cal_feats_df.join(
        cal_actual.select(["ds", "y", "is_observed"]), on="ds", how="inner"
    ).filter(pl.col("is_observed"))

    X_cal = cal_joined.select(feat_cols).to_numpy()
    y_cal = cal_joined["y"].to_numpy()

    cqr = ConformalizedQuantileRegressor(
        estimator=[q_low, q_high, q_med],
        confidence_level=confidence_level,
        prefit=True,
    )
    cqr.conformalize(X_cal, y_cal)

    _, cal_pis = cqr.predict_interval(X_cal)
    cal_low = np.clip(cal_pis[:, 0, 0], 0.0, None)
    cal_high = np.clip(cal_pis[:, 1, 0], 0.0, None)
    cal_widths = np.maximum(0.0, cal_high - cal_low)
    cal_cov = float(np.mean((y_cal >= cal_low) & (y_cal <= cal_high)))

    return ConformalIntervalBundle(
        cqr=cqr,
        feature_names=feat_cols,
        cal_median_width=float(np.median(cal_widths)),
        cal_mean_width=float(np.mean(cal_widths)),
        cal_coverage=cal_cov,
    )


def predict_conformal_intervals(
    bundle: ConformalIntervalBundle,
    X_features: np.ndarray,
    point_preds: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute clipped 90% conformal prediction bounds aligned with point predictions."""
    _, y_pis = bundle.cqr.predict_interval(X_features)
    raw_low = np.clip(y_pis[:, 0, 0], 0.0, None)
    raw_high = np.clip(y_pis[:, 1, 0], 0.0, None)

    lower = np.clip(np.minimum(raw_low, point_preds), 0.0, None)
    upper = np.maximum(raw_high, point_preds)
    return lower, upper

