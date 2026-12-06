"""Tests verifying operational fleet dispatch ROI and stockout risk calculations."""

import polars as pl

from src.evaluation import load_parquet


def test_operations_impact_beats_baseline() -> None:
    ops = load_parquet("operations_impact.parquet")
    assert ops.height == 3

    lgbm_row = ops.filter(pl.col("model_key") == "lgbm").to_dicts()[0]
    base_row = ops.filter(pl.col("model_key") == "baseline").to_dicts()[0]

    assert lgbm_row["unmet_peak_rides"] < base_row["unmet_peak_rides"]
    assert lgbm_row["peak_stockout_hours"] <= base_row["peak_stockout_hours"]
    assert lgbm_row["unmet_reduction_vs_baseline_pct"] > 0.0
    assert lgbm_row["net_savings_vs_baseline_usd"] > 0.0
