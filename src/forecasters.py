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


def rolling_daily_refit_lgbm(
    full_df: pl.DataFrame,
    future_weather_df: pl.DataFrame,
    target_dtedays: List[str],
    spec: ModelSpec = CHAMPION_SPEC,
    capture_features: bool = True,
) -> Tuple[pl.DataFrame, Optional[pl.DataFrame], Dict[str, MLForecast]]:
    """Run zero-leakage daily expanding refit at (D-1) 23:00 before predicting day D.

    For each target day D, trains exclusively on observations strictly prior to D 00:00,
    predicts the next 24 hours using forecasted weather covariates, and retains the per-day
    fitted estimator so TreeSHAP and counterfactual What-If inference stay exact per day.
    """
    pred_chunks: List[pl.DataFrame] = []
    feat_chunks: List[pl.DataFrame] = []
    daily_fcsts: Dict[str, MLForecast] = {}

    for dteday in target_dtedays:
        day_start = datetime.strptime(dteday, "%Y-%m-%d")
        train_df = full_df.filter(pl.col("ds") < day_start)
        if spec.history_days is not None:
            train_df = train_df.filter(
                pl.col("ds") >= (day_start - timedelta(days=spec.history_days))
            )

        fcst_day = build_mlforecast(spec)
        fit_mlforecast_with_spec(fcst_day, train_df, spec)
        preds_d, feats_d = rolling_mlforecast_predict(
            fcst=fcst_day,
            full_df=full_df,
            future_weather_df=future_weather_df,
            target_dtedays=[dteday],
            capture_features=capture_features,
        )
        pred_chunks.append(preds_d)
        if feats_d is not None:
            feat_chunks.append(feats_d)
        daily_fcsts[dteday] = fcst_day

    all_preds = pl.concat(pred_chunks).sort("ds")
    all_feats = pl.concat(feat_chunks).sort("ds") if feat_chunks else None
    return all_preds, all_feats, daily_fcsts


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


def run_chronos_rolling(
    full_df: pl.DataFrame,
    target_dtedays: List[str],
    context_hours: int = 504,
    model_id: str = "amazon/chronos-t5-mini",
) -> Tuple[pl.DataFrame, float]:
    """Pretrained foundation model: Amazon Chronos-T5-Mini rolling 24h CPU inference."""
    truststore.inject_into_ssl()
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    import torch
    from chronos import ChronosPipeline

    torch.set_num_threads(1)
    t0 = time.perf_counter()
    try:
        pipeline = ChronosPipeline.from_pretrained(
            model_id,
            device_map="cpu",
            dtype=torch.float32,
            local_files_only=True,
        )
    except Exception:
        pipeline = ChronosPipeline.from_pretrained(
            model_id,
            device_map="cpu",
            dtype=torch.float32,
        )

    # Strictly slice each day's past context (< day_start) before batching independent forward passes
    ctx_tensors: List[torch.Tensor] = []
    day_meta: List[Tuple[pl.DataFrame, np.ndarray]] = []
    max_len = 0
    for dteday in target_dtedays:
        day_start = datetime.strptime(dteday, "%Y-%m-%d")
        day_end = day_start + timedelta(hours=23)

        hist_slice = (
            full_df.filter(pl.col("ds") < day_start)
            .sort("ds")
            .tail(context_hours)
        )
        day_rows = (
            full_df.filter((pl.col("ds") >= day_start) & (pl.col("ds") <= day_end))
            .sort("ds")
        )
        ctx_vals = hist_slice["y"].to_numpy().astype(np.float32)
        max_len = max(max_len, day_rows.height)
        ctx_tensors.append(torch.tensor(ctx_vals, dtype=torch.float32))
        day_meta.append((day_rows, ctx_vals))

    quantiles, _ = pipeline.predict_quantiles(
        ctx_tensors,
        prediction_length=max_len,
        quantile_levels=[0.1, 0.5, 0.9],
    )

    chunks: List[pl.DataFrame] = []
    for idx, (day_rows, ctx_vals) in enumerate(day_meta):
        h = day_rows.height
        q_np = quantiles[idx, :h, :].detach().cpu().numpy()
        p10 = np.clip(q_np[:, 0], 0.0, None)
        p50 = np.clip(q_np[:, 1], 0.0, None)
        p90 = np.clip(q_np[:, 2], 0.0, None)

        last_7d = ctx_vals[-168:] if len(ctx_vals) >= 168 else ctx_vals
        prior_14d = ctx_vals[:-168] if len(ctx_vals) > 168 else ctx_vals
        same_hr_last_week = (
            ctx_vals[-168 : -168 + h]
            if len(ctx_vals) >= 168
            else np.zeros(h)
        )
        trend_ratio = float(np.mean(last_7d) / max(1.0, np.mean(prior_14d)))

        chunks.append(
            pl.DataFrame(
                {
                    "unique_id": day_rows["unique_id"],
                    "ds": day_rows["ds"],
                    "dteday": day_rows["dteday"],
                    "y_pred": p50.astype(np.float64),
                    "chronos_p10": p10.astype(np.float64),
                    "chronos_p90": p90.astype(np.float64),
                    "ctx_same_hr_last_week": same_hr_last_week.astype(np.float64),
                    "ctx_7d_mean": np.full(h, float(np.mean(last_7d))),
                    "ctx_21d_mean": np.full(h, float(np.mean(ctx_vals))),
                    "ctx_trend_ratio": np.full(h, trend_ratio),
                }
            )
        )

    elapsed = time.perf_counter() - t0
    return pl.concat(chunks).sort("ds"), elapsed


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute MAE, RMSE, and R2."""
    err = y_true - y_pred
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else 0.0
    return {"mae": mae, "rmse": rmse, "r2": r2}


def run_tuning_experiments(
    pre_test_df: pl.DataFrame,
    val_days: int = VAL_DAYS,
) -> pl.DataFrame:
    """Run structured tuning across 3 dimensions on a pre-test validation split (zero test leakage).

    Dimensions varied (1 at a time around the baseline/champion settings):
      1. Training History Length: 180 days vs 365 days vs Full pre-test history
      2. Feature Engineering (Lags & Rolling Windows): Basic vs Multi-day vs Rich
      3. Model Complexity (LightGBM Depth / Leaves / LR): Shallow vs Balanced vs Deep
    """
    unique_pre_days = pre_test_df["dteday"].unique().sort().to_list()
    val_dtedays = unique_pre_days[-val_days:]
    val_start_ds = datetime.strptime(val_dtedays[0], "%Y-%m-%d")

    train_base = pre_test_df.filter(pl.col("ds") < val_start_ds)
    val_actual = pre_test_df.filter(pl.col("ds") >= val_start_ds)
    val_sim = simulate_weather_forecast(val_actual, horizon=24, seed=101)

    experiments: List[Tuple[str, str, ModelSpec]] = [
        # Dimension 1: History Window
        (
            "History Window",
            "180 days history",
            ModelSpec(
                name="hist_180d",
                history_days=180,
                lags=CHAMPION_SPEC.lags,
                lag_transforms=CHAMPION_SPEC.lag_transforms,
                lgbm_params=CHAMPION_SPEC.lgbm_params,
            ),
        ),
        (
            "History Window",
            "365 days history",
            ModelSpec(
                name="hist_365d",
                history_days=365,
                lags=CHAMPION_SPEC.lags,
                lag_transforms=CHAMPION_SPEC.lag_transforms,
                lgbm_params=CHAMPION_SPEC.lgbm_params,
            ),
        ),
        (
            "History Window",
            "Full pre-test history (~675d)",
            CHAMPION_SPEC,
        ),
        # Dimension 2: Lag & Rolling Features
        (
            "Lag & Window Features",
            "Recursive [1,2,3,24,48,168] + 24h/168h stats",
            ModelSpec(
                name="feat_recursive",
                history_days=None,
                lags=[1, 2, 3, 24, 48, 168],
                lag_transforms={
                    24: [RollingMean(window_size=24), RollingStd(window_size=24)],
                    168: [RollingMean(window_size=24)],
                },
                lgbm_params=CHAMPION_SPEC.lgbm_params,
            ),
        ),
        (
            "Lag & Window Features",
            "Basic lags [24, 168]",
            ModelSpec(
                name="feat_basic",
                history_days=None,
                lags=[24, 168],
                lag_transforms={},
                lgbm_params=CHAMPION_SPEC.lgbm_params,
            ),
        ),
        (
            "Lag & Window Features",
            "Multi-lag [1, 24, 48, 168] + 24h/168h RollingMean",
            CHAMPION_SPEC,
        ),
        (
            "Lag & Window Features",
            "Two-week [1,24,48,168,336] + 168h Mean/Std",
            ModelSpec(
                name="feat_2wk_std",
                history_days=None,
                lags=[1, 24, 48, 168, 336],
                lag_transforms={
                    24: [RollingMean(window_size=24), RollingMean(window_size=168), RollingStd(window_size=168)],
                    168: [RollingMean(window_size=24)],
                },
                lgbm_params=CHAMPION_SPEC.lgbm_params,
                use_recency_weights=False,
            ),
        ),
        # Dimension 3: LightGBM Complexity
        (
            "Model Complexity",
            "Shallow (depth=4, leaves=15)",
            ModelSpec(
                name="lgbm_shallow",
                history_days=None,
                lags=CHAMPION_SPEC.lags,
                lag_transforms=CHAMPION_SPEC.lag_transforms,
                lgbm_params={
                    **CHAMPION_SPEC.lgbm_params,
                    "max_depth": 4,
                    "num_leaves": 15,
                    "n_estimators": 250,
                },
            ),
        ),
        (
            "Model Complexity",
            "Balanced (depth=7, leaves=63)",
            CHAMPION_SPEC,
        ),
        (
            "Model Complexity",
            "Deep (depth=10, leaves=127, lr=0.03)",
            ModelSpec(
                name="lgbm_deep",
                history_days=None,
                lags=CHAMPION_SPEC.lags,
                lag_transforms=CHAMPION_SPEC.lag_transforms,
                lgbm_params={
                    **CHAMPION_SPEC.lgbm_params,
                    "max_depth": 10,
                    "num_leaves": 127,
                    "learning_rate": 0.03,
                    "n_estimators": 450,
                },
            ),
        ),
        # Dimension 4: Sample Recency Weighting
        (
            "Sample Weighting",
            "Uniform Weights (Selected)",
            CHAMPION_SPEC,
        ),
        (
            "Sample Weighting",
            "Linear Recency Weights (0.4 -> 1.0)",
            ModelSpec(
                name="weight_recency",
                history_days=None,
                lags=CHAMPION_SPEC.lags,
                lag_transforms=CHAMPION_SPEC.lag_transforms,
                lgbm_params=CHAMPION_SPEC.lgbm_params,
                use_recency_weights=True,
            ),
        ),
    ]

    records = []
    seen_specs: Dict[str, Dict[str, Any]] = {}

    for dimension, setting_label, spec in experiments:
        if spec.name in seen_specs:
            cached = seen_specs[spec.name]
            records.append(
                {
                    "dimension": dimension,
                    "setting": setting_label,
                    "spec_name": spec.name,
                    "val_mae": cached["val_mae"],
                    "val_rmse": cached["val_rmse"],
                    "runtime_sec": cached["runtime_sec"],
                    "is_selected": spec.name == CHAMPION_SPEC.name,
                }
            )
            continue

        t0 = time.perf_counter()
        train_slice = train_base
        if spec.history_days is not None:
            cutoff = val_start_ds - timedelta(days=spec.history_days)
            train_slice = train_base.filter(pl.col("ds") >= cutoff)

        fcst = build_mlforecast(spec)
        fit_mlforecast_with_spec(fcst, train_slice, spec)

        preds_df, _ = rolling_mlforecast_predict(
            fcst=fcst,
            full_df=pre_test_df,
            future_weather_df=val_sim,
            target_dtedays=val_dtedays,
            capture_features=False,
        )
        elapsed = time.perf_counter() - t0

        joined = preds_df.join(
            val_actual.select(["ds", "y", "is_observed"]), on="ds", how="inner"
        ).filter(pl.col("is_observed"))
        metrics = compute_metrics(
            joined["y"].to_numpy(), joined["y_pred"].to_numpy()
        )
        seen_specs[spec.name] = {
            "val_mae": round(metrics["mae"], 2),
            "val_rmse": round(metrics["rmse"], 2),
            "runtime_sec": round(elapsed, 2),
        }
        records.append(
            {
                "dimension": dimension,
                "setting": setting_label,
                "spec_name": spec.name,
                **seen_specs[spec.name],
                "is_selected": spec.name == CHAMPION_SPEC.name,
            }
        )

    return pl.DataFrame(records)


def run_optuna_study(
    pre_test_df: pl.DataFrame,
    val_days: int = VAL_DAYS,
    n_trials: int = 10,
) -> pl.DataFrame:
    """Run an Optuna hyperparameter study strictly on pre-test validation data.

    Tunes history_days, max_depth, learning_rate, and num_leaves without touching the 28-day test split.
    """
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    unique_pre_days = pre_test_df["dteday"].unique().sort().to_list()
    val_dtedays = unique_pre_days[-val_days:]
    val_start_ds = datetime.strptime(val_dtedays[0], "%Y-%m-%d")

    train_base = pre_test_df.filter(pl.col("ds") < val_start_ds)
    val_actual = pre_test_df.filter(pl.col("ds") >= val_start_ds)
    val_sim = simulate_weather_forecast(val_actual, horizon=24, seed=101)

    trial_records: List[Dict[str, Any]] = []

    def objective(trial: optuna.Trial) -> float:
        t0 = time.perf_counter()
        history_days = trial.suggest_categorical("history_days", [180, 365, 675])
        max_depth = trial.suggest_int("max_depth", 4, 10)
        learning_rate = trial.suggest_float("learning_rate", 0.03, 0.09, log=True)
        num_leaves = trial.suggest_int("num_leaves", 15, 95, step=16)

        train_slice = train_base
        if history_days < 675:
            cutoff = val_start_ds - timedelta(days=int(history_days))
            train_slice = train_base.filter(pl.col("ds") >= cutoff)

        spec = ModelSpec(
            name=f"optuna_trial_{trial.number}",
            history_days=history_days,
            lags=CHAMPION_SPEC.lags,
            lag_transforms=CHAMPION_SPEC.lag_transforms,
            lgbm_params={
                **CHAMPION_SPEC.lgbm_params,
                "max_depth": max_depth,
                "learning_rate": learning_rate,
                "num_leaves": num_leaves,
            },
            use_recency_weights=CHAMPION_SPEC.use_recency_weights,
        )
        fcst = build_mlforecast(spec)
        fit_mlforecast_with_spec(fcst, train_slice, spec)
        preds_df, _ = rolling_mlforecast_predict(
            fcst=fcst,
            full_df=pre_test_df,
            future_weather_df=val_sim,
            target_dtedays=val_dtedays,
            capture_features=False,
        )
        elapsed = time.perf_counter() - t0
        joined = preds_df.join(
            val_actual.select(["ds", "y", "is_observed"]), on="ds", how="inner"
        ).filter(pl.col("is_observed"))
        metrics = compute_metrics(joined["y"].to_numpy(), joined["y_pred"].to_numpy())
        trial_records.append(
            {
                "trial": int(trial.number) + 1,
                "history_days": int(history_days),
                "max_depth": int(max_depth),
                "learning_rate": round(float(learning_rate), 4),
                "num_leaves": int(num_leaves),
                "val_mae": round(metrics["mae"], 2),
                "val_rmse": round(metrics["rmse"], 2),
                "runtime_sec": round(elapsed, 2),
            }
        )
        return metrics["mae"]

    sampler = optuna.samplers.TPESampler(seed=42)
    study = optuna.create_study(direction="minimize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials)

    return pl.DataFrame(trial_records).sort("val_mae")


def build_optuna_champion_spec(optuna_df: pl.DataFrame) -> ModelSpec:
    """Construct the Champion ModelSpec directly from the top-performing Optuna trial."""
    best = optuna_df.sort(["val_mae", "val_rmse"]).row(0, named=True)
    hist_days = int(best["history_days"])
    return ModelSpec(
        name="lgbm_optuna_champion",
        history_days=None if hist_days >= 675 else hist_days,
        lags=CHAMPION_SPEC.lags,
        lag_transforms=CHAMPION_SPEC.lag_transforms,
        lgbm_params={
            **CHAMPION_SPEC.lgbm_params,
            "max_depth": int(best["max_depth"]),
            "learning_rate": float(best["learning_rate"]),
            "num_leaves": int(best["num_leaves"]),
        },
        use_recency_weights=CHAMPION_SPEC.use_recency_weights,
    )
