"""Tests verifying strict zero-leakage guarantees and hourly grid alignment."""

from datetime import timedelta

import polars as pl

from src.config import LEAKAGE_COLUMNS, TEST_DAYS
from src.data_pipeline import (
    get_train_test_split_dates,
    load_and_align_hourly_data,
    simulate_weather_forecast,
    to_mlforecast_df,
)


def test_no_leaking_columns_in_aligned_or_ml_df() -> None:
    df = load_and_align_hourly_data()
    for col in ("instant", "casual", "registered", "cnt"):
        assert col not in df.columns

    ml_df = to_mlforecast_df(df, include_target=False)
    for col in LEAKAGE_COLUMNS:
        assert col not in ml_df.columns
    assert "y" not in ml_df.columns


def test_strict_hourly_grid_continuity() -> None:
    df = load_and_align_hourly_data()
    diffs = df["ds"].diff().drop_nulls().unique().to_list()
    assert diffs == [timedelta(hours=1)]
    assert df.filter(pl.col("is_observed")).height == 17379


def test_weather_simulator_only_perturbs_horizon() -> None:
    df = load_and_align_hourly_data()
    t_start, _, test_days = get_train_test_split_dates(df, test_days=TEST_DAYS)
    assert len(test_days) == 28

    test_actual = df.filter(pl.col("ds") >= t_start)
    test_sim = simulate_weather_forecast(test_actual, horizon=24, seed=42)

    temp_err_c = float((test_sim["temp"] - test_sim["actual_temp"]).abs().mean() * 41.0)
    assert 0.5 < temp_err_c < 3.5
    assert test_sim["temp"].min() >= 0.0
    assert test_sim["temp"].max() <= 1.0
    assert test_sim["weathersit"].min() >= 1
    assert test_sim["weathersit"].max() <= 4
