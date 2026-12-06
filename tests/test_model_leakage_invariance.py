from __future__ import annotations

import numpy as np
import polars as pl
import torch

from src.evaluation import load_parquet
from src.forecasters import CHAMPION_SPEC, rolling_daily_refit_lgbm, run_chronos_rolling, run_seasonal_naive


def test_target_and_future_weather_mutation_invariance_lgbm_and_baseline() -> None:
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
