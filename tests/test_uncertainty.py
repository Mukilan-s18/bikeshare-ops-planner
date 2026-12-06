"""Tests verifying MAPIE conformal prediction intervals and Uncertainty Protocol triggers."""

import polars as pl
import pytest

from src.evaluation import load_json, load_parquet
from src.uncertainty import assess_day_uncertainty


def test_conformal_interval_ordering_and_coverage() -> None:
    test_lgbm = load_parquet("test_lgbm.parquet")
    meta = load_json("pipeline_metadata.json")

    assert test_lgbm.height == 28 * 24
    assert (test_lgbm["ci_lower"] >= 0.0).all()
    assert (test_lgbm["ci_lower"] <= test_lgbm["y_pred"] + 1e-9).all()
    assert (test_lgbm["y_pred"] <= test_lgbm["ci_upper"] + 1e-9).all()
    assert 0.85 <= meta["test_empirical_coverage"] <= 0.98
    assert 0.80 <= meta["cal_empirical_coverage"] <= 0.98


def test_uncertainty_protocol_triggers_on_holiday_and_storm() -> None:
    test_lgbm = load_parquet("test_lgbm.parquet")
    meta = load_json("pipeline_metadata.json")

    # Christmas Day 2012-12-25 (holiday + rain) and Boxing Day storm 2012-12-26
    for unusual_day in ("2012-12-25", "2012-12-26"):
        unc = assess_day_uncertainty(
            test_lgbm.filter(pl.col("dteday") == unusual_day),
            meta["cal_median_width"],
        )
        assert unc["confidence_score"] == "Low"
        assert unc["uncertainty_triggered"] is True
        assert "Operator Advisory" in unc["advisory_text"]
        assert unc["recommended_buffer_bikes"] >= 8

    # Ensure every test day yields a valid confidence tier and strictly non-negative width
    for dteday in meta["test_days"]:
        day_unc = assess_day_uncertainty(
            test_lgbm.filter(pl.col("dteday") == dteday),
            meta["cal_median_width"],
        )
        assert day_unc["confidence_score"] in {"High", "Medium", "Low"}
        assert day_unc["mean_interval_width"] >= 0.0
        assert day_unc["recommended_buffer_bikes"] >= 8


def test_uncertainty_protocol_custom_threshold_and_empty_guard() -> None:
    test_lgbm = load_parquet("test_lgbm.parquet")
    with pytest.raises(ValueError, match="at least 1"):
        assess_day_uncertainty(test_lgbm.head(0), cal_median_width=150.0)

    normal_day = test_lgbm.filter(pl.col("dteday") == "2012-12-12")
    tight = assess_day_uncertainty(normal_day, cal_median_width=10.0, ratio_threshold=1.1)
    assert tight["confidence_score"] == "Low"
    assert tight["width_ratio"] > 1.1
