"""Polars-based zero-leakage data ingestion, hourly grid alignment, and weather forecast simulator."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Tuple

import numpy as np
import polars as pl

from src.config import (
    ATEMP_SCALE_C,
    HUM_NOISE_STD,
    ML_EXOG_FEATURES,
    RAW_HOUR_CSV,
    TEMP_NOISE_STD_C,
    TEMP_SCALE_C,
    TEST_DAYS,
    WEATHER_NOISE_SEED,
    WEATHERSIT_FLIP_PROB,
    WIND_NOISE_STD,
)

REQUIRED_UCI_COLUMNS = (
    "dteday",
    "hr",
    "season",
    "yr",
    "mnth",
    "holiday",
    "weekday",
    "workingday",
    "weathersit",
    "temp",
    "atemp",
    "hum",
    "windspeed",
    "cnt",
)


def load_and_align_hourly_data(csv_path: str | None = None) -> pl.DataFrame:
    """Load raw UCI hour.csv using Polars, drop target-leaking columns, and align onto a strict 1h grid.

    Omitted zero-rental hours in UCI hour.csv are filled on the 1h grid with y=0 and is_observed=False
    so that lag_24 and lag_168 always represent exact 24-hour and 168-hour temporal offsets, while
    evaluation metrics strictly score only is_observed=True rows.
    """
    path = csv_path or str(RAW_HOUR_CSV)
    raw = pl.read_csv(path)
    missing_cols = [c for c in REQUIRED_UCI_COLUMNS if c not in raw.columns]
    if missing_cols:
        raise ValueError(f"Missing required UCI columns: {', '.join(missing_cols)}")
    if raw.height == 0:
        raise ValueError("Input CSV dataset is empty; expected hourly observations.")

    # Parse exact hourly timestamp and drop target-leaking columns immediately
    leak_cols = [c for c in ("instant", "casual", "registered", "cnt") if c in raw.columns]
    parsed = (
        raw.with_columns(
            (
                pl.col("dteday").str.to_datetime("%Y-%m-%d")
                + pl.duration(hours=pl.col("hr"))
            ).alias("ds"),
            pl.lit("bike_share").alias("unique_id"),
            pl.col("cnt").cast(pl.Float64).alias("y"),
            pl.lit(True).alias("is_observed"),
        )
        .drop(leak_cols)
        .sort("ds")
    )

    min_ds = parsed["ds"].min()
    max_ds = parsed["ds"].max()

    grid = pl.DataFrame(
        {
            "ds": pl.datetime_range(min_ds, max_ds, interval="1h", eager=True),
        }
    ).with_columns(
        pl.lit("bike_share").alias("unique_id"),
        pl.col("ds").dt.strftime("%Y-%m-%d").alias("dteday_grid"),
        pl.col("ds").dt.hour().cast(pl.Int64).alias("hr_grid"),
        pl.col("ds").dt.month().cast(pl.Int64).alias("mnth_grid"),
        ((pl.col("ds").dt.year() - 2011).cast(pl.Int64)).alias("yr_grid"),
        # UCI weekday: 0=Sunday, 1=Monday, ..., 6=Saturday
        (pl.col("ds").dt.weekday() % 7).cast(pl.Int64).alias("weekday_grid"),
    )

    aligned = grid.join(parsed, on=["unique_id", "ds"], how="left")

    # Fill metadata for any omitted zero-rental hours cleanly without future leakage
    aligned = (
        aligned.with_columns(
            pl.col("dteday").fill_null(pl.col("dteday_grid")),
            pl.col("hr").fill_null(pl.col("hr_grid")),
            pl.col("mnth").fill_null(pl.col("mnth_grid")),
            pl.col("yr").fill_null(pl.col("yr_grid")),
            pl.col("weekday").fill_null(pl.col("weekday_grid")),
            pl.col("y").fill_null(0.0),
            pl.col("is_observed").fill_null(False),
        )
        .with_columns(
            # Forward-fill daily/hourly weather & holiday attributes within the grid
            # (only affects omitted 3am/4am hours; fallback to backward-fill only at start if needed)
            pl.col("season").forward_fill().backward_fill(),
            pl.col("holiday").fill_null(0),
            pl.col("workingday")
            .fill_null(
                pl.when((pl.col("weekday") >= 1) & (pl.col("weekday") <= 5))
                .then(1)
                .otherwise(0)
            ),
            pl.col("weathersit").forward_fill().backward_fill(),
            pl.col("temp").forward_fill().backward_fill(),
            pl.col("atemp").forward_fill().backward_fill(),
            pl.col("hum").forward_fill().backward_fill(),
            pl.col("windspeed").forward_fill().backward_fill(),
        )
        .drop(["dteday_grid", "hr_grid", "mnth_grid", "yr_grid", "weekday_grid"])
        .sort("ds")
    )

    return aligned


def simulate_weather_forecast(
    df: pl.DataFrame,
    horizon: int = 24,
    seed: int = WEATHER_NOISE_SEED,
    temp_noise_c: float = TEMP_NOISE_STD_C,
    hum_noise: float = HUM_NOISE_STD,
    wind_noise: float = WIND_NOISE_STD,
    weathersit_flip_prob: float = WEATHERSIT_FLIP_PROB,
) -> pl.DataFrame:
    """Simulate realistic meteorological forecast error over a future forecast horizon.

    At 11:59 PM prior to day D, an operator has a weather forecast rather than exact realized
    weather. This function injects realistic Gaussian error (e.g. +/- 2 C on temperature)
    into the 24-hour forecast covariates while keeping training history on actual weather.
    """
    if df.height == 0:
        return df

    rng = np.random.default_rng(seed)
    n = df.height

    # Smooth forecast bias per 24h block + hourly perturbation so forecasts behave realistically
    n_blocks = max(1, (n + horizon - 1) // horizon)
    block_temp_bias = rng.normal(0.0, (temp_noise_c * 0.7) / TEMP_SCALE_C, size=n_blocks)
    hourly_temp_jitter = rng.normal(0.0, (temp_noise_c * 0.7) / TEMP_SCALE_C, size=n)
    block_idx = np.arange(n) // horizon
    temp_delta = block_temp_bias[block_idx] + hourly_temp_jitter

    # Coherent shift in feels-like temperature
    atemp_delta = temp_delta * (TEMP_SCALE_C / ATEMP_SCALE_C)

    hum_delta = rng.normal(0.0, hum_noise, size=n)
    wind_delta = rng.normal(0.0, wind_noise, size=n)

    temp_fc = np.clip(df["temp"].to_numpy() + temp_delta, 0.0, 1.0)
    atemp_fc = np.clip(df["atemp"].to_numpy() + atemp_delta, 0.0, 1.0)
    hum_fc = np.clip(df["hum"].to_numpy() + hum_delta, 0.0, 1.0)
    wind_fc = np.clip(df["windspeed"].to_numpy() + wind_delta, 0.0, 1.0)

    ws_actual = df["weathersit"].to_numpy().copy()
    flip_mask = rng.random(n) < weathersit_flip_prob
    flip_dir = rng.choice([-1, 1], size=n)
    ws_fc = np.where(flip_mask, np.clip(ws_actual + flip_dir, 1, 4), ws_actual)

    return df.with_columns(
        pl.Series("temp", np.round(temp_fc, 4)),
        pl.Series("atemp", np.round(atemp_fc, 4)),
        pl.Series("hum", np.round(hum_fc, 4)),
        pl.Series("windspeed", np.round(wind_fc, 4)),
        pl.Series("weathersit", ws_fc.astype(np.int64)),
        # Preserve actuals solely for post-hoc evaluation & forecast-error audit (never fed to model)
        pl.col("temp").alias("actual_temp"),
        pl.col("weathersit").alias("actual_weathersit"),
    )


def get_train_test_split_dates(
    df: pl.DataFrame, test_days: int = TEST_DAYS
) -> Tuple[datetime, datetime, list[str]]:
    """Return (test_start_ds, test_end_ds, sorted_test_dteday_list) for the final N days."""
    if test_days < 1:
        raise ValueError(f"test_days must be >= 1, got {test_days}")
    unique_days = df["dteday"].unique().sort().to_list()
    if len(unique_days) < test_days:
        raise ValueError(
            f"Requested test_days={test_days}, but dataset only has {len(unique_days)} unique days."
        )
    test_dtedays = unique_days[-test_days:]
    test_start_ds = datetime.strptime(test_dtedays[0], "%Y-%m-%d")
    test_end_ds = datetime.strptime(test_dtedays[-1], "%Y-%m-%d") + timedelta(hours=23)
    return test_start_ds, test_end_ds, test_dtedays


def to_mlforecast_df(df: pl.DataFrame, include_target: bool = True) -> pl.DataFrame:
    """Select strictly legitimate MLForecast columns (Polars DataFrame)."""
    cols = ["unique_id", "ds"] + (["y"] if include_target else []) + list(ML_EXOG_FEATURES)
    return df.select(cols)
