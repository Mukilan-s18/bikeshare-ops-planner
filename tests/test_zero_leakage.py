"""Tests verifying strict zero-leakage guarantees, validation guards, and hourly grid alignment."""

from datetime import timedelta
from pathlib import Path

import polars as pl
import pytest

from src.config import LEAKAGE_COLUMNS, RAW_HOUR_CSV, TEST_DAYS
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


def test_strict_hourly_grid_continuity_and_uci_gaps() -> None:
    df = load_and_align_hourly_data()
    diffs = df["ds"].diff().drop_nulls().unique().to_list()
    assert diffs == [timedelta(hours=1)]
    assert df.filter(pl.col("is_observed")).height == 17379

    # Held-out 28-day horizon = 672 continuous slots, with 670 real observations (Dec 24 & Dec 25 omitted hours)
    t_start, _, _ = get_train_test_split_dates(df, test_days=TEST_DAYS)
    holdout = df.filter(pl.col("ds") >= t_start)
    assert holdout.height == 28 * 24
    assert holdout.filter(pl.col("is_observed")).height == 670
    assert holdout.filter(~pl.col("is_observed"))["y"].to_list() == [0.0, 0.0]


def test_synthetic_missing_hour_imputation_without_leakage(tmp_path: Path) -> None:
    sample = pl.read_csv(RAW_HOUR_CSV).head(10).filter(pl.col("hr") != 3)
    csv_file = tmp_path / "gapped_hour.csv"
    sample.write_csv(csv_file)

    aligned = load_and_align_hourly_data(str(csv_file))
    assert aligned.height == 10
    gap_row = aligned.filter(pl.col("hr") == 3).to_dicts()[0]
    assert gap_row["is_observed"] is False
    assert gap_row["y"] == 0.0


def test_malformed_csv_and_split_validation_guards(tmp_path: Path) -> None:
    bad_csv = tmp_path / "malformed.csv"
    pl.DataFrame({"dteday": ["2012-01-01"], "hr": [0]}).write_csv(bad_csv)
    with pytest.raises(ValueError, match="Missing required UCI columns"):
        load_and_align_hourly_data(str(bad_csv))

    empty_csv = tmp_path / "empty.csv"
    pl.read_csv(RAW_HOUR_CSV).head(0).write_csv(empty_csv)
    with pytest.raises(ValueError, match="empty"):
        load_and_align_hourly_data(str(empty_csv))

    df = load_and_align_hourly_data()
    with pytest.raises(ValueError, match="test_days must be >= 1"):
        get_train_test_split_dates(df, test_days=0)
    with pytest.raises(ValueError, match="only has"):
        get_train_test_split_dates(df.head(48), test_days=10)


def test_weather_simulator_only_perturbs_horizon() -> None:
    df = load_and_align_hourly_data()
    t_start, _, test_days = get_train_test_split_dates(df, test_days=TEST_DAYS)
    assert len(test_days) == 28

    empty_sim = simulate_weather_forecast(df.head(0), horizon=24, seed=42)
    assert empty_sim.height == 0

    test_actual = df.filter(pl.col("ds") >= t_start)
    test_sim = simulate_weather_forecast(test_actual, horizon=24, seed=42)

    temp_err_c = float((test_sim["temp"] - test_sim["actual_temp"]).abs().mean() * 41.0)
    assert 0.5 < temp_err_c < 3.5
    assert test_sim["temp"].min() >= 0.0
    assert test_sim["temp"].max() <= 1.0
    assert test_sim["hum"].min() >= 0.0
    assert test_sim["hum"].max() <= 1.0
    assert test_sim["windspeed"].min() >= 0.0
    assert test_sim["windspeed"].max() <= 1.0
    assert test_sim["weathersit"].min() >= 1
    assert test_sim["weathersit"].max() <= 4
    # Calendar & target values must never be altered by weather noise simulator
    assert test_sim["y"].to_list() == test_actual["y"].to_list()
    assert test_sim["holiday"].to_list() == test_actual["holiday"].to_list()
    assert test_sim["workingday"].to_list() == test_actual["workingday"].to_list()


def test_target_and_future_weather_mutation_invariance_lgbm_and_baseline() -> None:
    import numpy as np

    from src.evaluation import load_parquet
    from src.forecasters import CHAMPION_SPEC, rolling_daily_refit_lgbm, run_seasonal_naive

    full_df = load_parquet("full_aligned_hourly.parquet")
    test_sim = load_parquet("test_lgbm.parquet").filter(pl.col("dteday") == "2012-12-12")
    cutoff = pl.datetime(2012, 12, 12, 0, 0, 0)

    # Mutate all future y and realized weather strictly ON/AFTER 2012-12-12 00:00
    mutated_full = full_df.with_columns(
        pl.when(pl.col("ds") >= cutoff).then(99999.0).otherwise(pl.col("y")).alias("y"),
        pl.when(pl.col("ds") >= cutoff).then(0.99).otherwise(pl.col("temp")).alias("temp"),
        pl.when(pl.col("ds") >= cutoff).then(4).otherwise(pl.col("weathersit")).alias("weathersit"),
    )

    orig_lgbm, _, _ = rolling_daily_refit_lgbm(
        full_df=full_df,
        future_weather_df=test_sim,
        target_dtedays=["2012-12-12"],
        spec=CHAMPION_SPEC,
        capture_features=False,
    )
    mut_lgbm, _, _ = rolling_daily_refit_lgbm(
        full_df=mutated_full,
        future_weather_df=test_sim,
        target_dtedays=["2012-12-12"],
        spec=CHAMPION_SPEC,
        capture_features=False,
    )
    assert np.allclose(orig_lgbm["y_pred"].to_numpy(), mut_lgbm["y_pred"].to_numpy(), atol=1e-9)

    orig_base = run_seasonal_naive(full_df, ["2012-12-12"])
    mut_base = run_seasonal_naive(mutated_full, ["2012-12-12"])
    assert np.allclose(orig_base["y_pred"].to_numpy(), mut_base["y_pred"].to_numpy(), atol=1e-9)


def test_chronos_future_target_mutation_invariance() -> None:
    import numpy as np
    import torch

    from src.evaluation import load_parquet
    from src.forecasters import run_chronos_rolling

    full_df = load_parquet("full_aligned_hourly.parquet")
    cutoff = pl.datetime(2012, 12, 12, 0, 0, 0)
    mutated_full = full_df.with_columns(
        pl.when(pl.col("ds") >= cutoff).then(99999.0).otherwise(pl.col("y")).alias("y"),
        pl.when(pl.col("ds") >= cutoff).then(4).otherwise(pl.col("weathersit")).alias("weathersit"),
    )

    torch.manual_seed(42)
    orig_chr, _ = run_chronos_rolling(full_df, ["2012-12-12"], context_hours=504)
    torch.manual_seed(42)
    mut_chr, _ = run_chronos_rolling(mutated_full, ["2012-12-12"], context_hours=504)
    assert np.allclose(orig_chr["y_pred"].to_numpy(), mut_chr["y_pred"].to_numpy(), atol=1e-6)
