"""Tests verifying operational fleet dispatch ROI, arithmetic invariants, and stockout risk."""

import polars as pl
import pytest

from src.evaluation import load_parquet
from src.operations import (
    MISSED_RIDE_COST_USD,
    REBALANCE_BIKE_COST_USD,
    compute_operations_impact,
)


def test_operations_impact_beats_baseline() -> None:
    ops = load_parquet("operations_impact.parquet")
    assert ops.height == 3

    lgbm_row = ops.filter(pl.col("model_key") == "lgbm").to_dicts()[0]
    base_row = ops.filter(pl.col("model_key") == "baseline").to_dicts()[0]

    assert lgbm_row["unmet_peak_rides"] < base_row["unmet_peak_rides"]
    assert lgbm_row["peak_stockout_hours"] <= base_row["peak_stockout_hours"]
    assert lgbm_row["unmet_reduction_vs_baseline_pct"] > 0.0
    assert lgbm_row["net_savings_vs_baseline_usd"] > 0.0


def test_operations_unit_economics_and_recomputation() -> None:
    test_lgbm = load_parquet("test_lgbm.parquet")
    test_chronos = load_parquet("test_chronos.parquet")
    test_base = load_parquet("test_baseline.parquet")
    daily_summary = load_parquet("daily_summary.parquet")

    recomputed = compute_operations_impact(test_lgbm, test_chronos, test_base, daily_summary)
    assert recomputed.height == 3

    base_row = recomputed.filter(pl.col("model_key") == "baseline").to_dicts()[0]
    assert base_row["staged_buffer_bikes_28d"] == 0
    assert base_row["buffer_staging_cost_usd"] == 0.0
    assert base_row["net_savings_vs_baseline_usd"] == 0.0
    assert base_row["unmet_reduction_vs_baseline_pct"] == 0.0

    for row in recomputed.to_dicts():
        expected_total = row["missed_ride_cost_usd"] + row["buffer_staging_cost_usd"]
        assert row["total_ops_cost_usd"] == pytest.approx(expected_total, abs=0.05)
        assert row["buffer_staging_cost_usd"] == pytest.approx(
            row["staged_buffer_bikes_28d"] * REBALANCE_BIKE_COST_USD, abs=0.05
        )
        assert row["missed_ride_cost_usd"] >= 0.0
        assert MISSED_RIDE_COST_USD > REBALANCE_BIKE_COST_USD
