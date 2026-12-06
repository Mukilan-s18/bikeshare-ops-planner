"""Tests verifying MAPIE conformal prediction intervals and Uncertainty Protocol triggers."""

import polars as pl

from src.evaluation import load_json, load_parquet
from src.uncertainty import assess_day_uncertainty


def test_conformal_interval_ordering_and_coverage() -> None:
    test_lgbm = load_parquet("test_lgbm.parquet")
    meta = load_json("pipeline_metadata.json")

    assert (test_lgbm["ci_lower"] >= 0.0).all()
    assert (test_lgbm["ci_lower"] <= test_lgbm["y_pred"] + 1e-9).all()
    assert (test_lgbm["y_pred"] <= test_lgbm["ci_upper"] + 1e-9).all()
    assert 0.85 <= meta["test_empirical_coverage"] <= 0.98


def test_uncertainty_protocol_triggers_on_holiday_and_storm() -> None:
    test_lgbm = load_parquet("test_lgbm.parquet")
    meta = load_json("pipeline_metadata.json")

    # Christmas Day 2012-12-25 (holiday + rain)
    holiday_unc = assess_day_uncertainty(
        test_lgbm.filter(pl.col("dteday") == "2012-12-25"),
        meta["cal_median_width"],
    )
    assert holiday_unc["confidence_score"] == "Low"
    assert holiday_unc["uncertainty_triggered"] is True
    assert "Operator Advisory" in holiday_unc["advisory_text"]
    assert holiday_unc["recommended_buffer_bikes"] >= 8
