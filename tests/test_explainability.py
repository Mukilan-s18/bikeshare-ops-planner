"""Tests verifying TreeSHAP additivity, plain-language guards, and counterfactual faithfulness."""

import polars as pl

from src.evaluation import load_json, load_parquet, load_pickle
from src.explainability import (
    ExplainabilityEngine,
    build_dispatch_schedule,
    contains_raw_feature_names,
    diagnose_forecast_error,
    run_what_if_lgbm,
)


def test_shap_additivity_and_faithfulness_audit() -> None:
    faith = load_json("faithfulness_check.json")
    assert faith["shap_max_additivity_error"] < 1e-4
    assert faith["temp_directional_agreement_pct"] >= 90.0
    assert faith["weather_rain_drop_pass_rate_pct"] >= 90.0
    assert faith["days_tested"] == 28
    assert faith["mean_warmer_8c_delta_rentals"] > 0.0
    assert faith["mean_rain_shift_delta_rentals"] < 0.0


def test_row_by_row_treeshap_additivity_all_672_hours() -> None:
    import numpy as np

    from src.explainability import FEATURE_GROUP_LABELS

    test_lgbm = load_parquet("test_lgbm.parquet")
    assert test_lgbm.height == 28 * 24
    shap_cols = [f"shap_grp_{g}" for g in FEATURE_GROUP_LABELS]
    reconstructed = test_lgbm["shap_base_value"].to_numpy() + np.sum(
        test_lgbm.select(shap_cols).to_numpy(), axis=1
    )
    max_err = float(np.max(np.abs(reconstructed - test_lgbm["shap_raw_pred"].to_numpy())))
    assert max_err < 1e-5


def test_plain_language_no_raw_feature_names_across_models() -> None:
    test_lgbm = load_parquet("test_lgbm.parquet")
    test_base = load_parquet("test_baseline.parquet")
    test_chronos = load_parquet("test_chronos.parquet")
    meta = load_json("pipeline_metadata.json")

    for dteday in ("2012-12-12", "2012-12-25", "2012-12-26"):
        lgbm_exp = ExplainabilityEngine.explain_lgbm_day(
            test_lgbm.filter(pl.col("dteday") == dteday).sort("ds"),
            meta["comparable_workday_avg"],
            meta["comparable_nonwork_avg"],
            meta.get("comparable_hourly_avgs"),
        )
        base_exp = ExplainabilityEngine.explain_baseline_day(
            test_base.filter(pl.col("dteday") == dteday).sort("ds")
        )
        chr_exp = ExplainabilityEngine.explain_chronos_day(
            test_chronos.filter(pl.col("dteday") == dteday).sort("ds")
        )

        # Ensure model switching changes the explanation text
        assert lgbm_exp["day_explanation"] != base_exp["day_explanation"]
        assert lgbm_exp["day_explanation"] != chr_exp["day_explanation"]
        assert "typical" in lgbm_exp["peak_explanations"][0]["explanation"].lower()

        for exp in (lgbm_exp, base_exp, chr_exp):
            assert contains_raw_feature_names(exp["day_explanation"]) == []
            assert contains_raw_feature_names(exp["operator_recommendation"]) == []
            assert len(exp["peak_explanations"]) == 3
            peak_hours = [card["hr"] for card in exp["peak_explanations"]]
            assert len(set(peak_hours)) == 3
            for card in exp["peak_explanations"]:
                assert contains_raw_feature_names(card["explanation"]) == []


def test_all_28_test_days_plain_language_and_peak_ordering() -> None:
    test_lgbm = load_parquet("test_lgbm.parquet")
    meta = load_json("pipeline_metadata.json")

    for dteday in meta["test_days"]:
        exp = ExplainabilityEngine.explain_lgbm_day(
            test_lgbm.filter(pl.col("dteday") == dteday).sort("ds"),
            meta["comparable_workday_avg"],
            meta["comparable_nonwork_avg"],
            meta.get("comparable_hourly_avgs"),
        )
        assert contains_raw_feature_names(exp["day_explanation"]) == []
        peaks = [p["expected_rentals"] for p in exp["peak_explanations"]]
        assert peaks == sorted(peaks, reverse=True)


def test_dispatch_schedule_and_error_diagnosis_all_models() -> None:
    full_df = load_parquet("full_aligned_hourly.parquet")
    test_lgbm = load_parquet("test_lgbm.parquet")
    test_base = load_parquet("test_baseline.parquet")
    test_chronos = load_parquet("test_chronos.parquet")
    meta = load_json("pipeline_metadata.json")
    fcst = load_pickle("lgbm_mlforecast.pkl")

    holiday_df = test_lgbm.filter(pl.col("dteday") == "2012-12-25").sort("ds")
    exp = ExplainabilityEngine.explain_lgbm_day(
        holiday_df,
        meta["comparable_workday_avg"],
        meta["comparable_nonwork_avg"],
        meta.get("comparable_hourly_avgs"),
    )
    shifts = build_dispatch_schedule(exp["peak_explanations"], holiday_df, buffer_bikes=25)
    assert len(shifts) >= 2

    for key, df_src in [
        ("lgbm", holiday_df),
        ("baseline", test_base.filter(pl.col("dteday") == "2012-12-25").sort("ds")),
        ("chronos", test_chronos.filter(pl.col("dteday") == "2012-12-25").sort("ds")),
    ]:
        diag = diagnose_forecast_error(fcst, full_df, df_src, "2012-12-25", key)
        assert "diagnosis_text" in diag
        assert contains_raw_feature_names(diag["diagnosis_text"]) == []


def test_what_if_directional_sensitivity_and_humidity_clamping() -> None:
    full_df = load_parquet("full_aligned_hourly.parquet")
    test_lgbm = load_parquet("test_lgbm.parquet")
    fcst = load_pickle("lgbm_mlforecast.pkl")
    cqr = load_pickle("mapie_conformal.pkl")
    xai = ExplainabilityEngine(fcst.models_["lgbm"], cqr.feature_names)

    day_df = test_lgbm.filter(pl.col("dteday") == "2012-12-12").sort("ds")
    wi_rain = run_what_if_lgbm(
        fcst=fcst,
        cqr_bundle=cqr,
        xai_engine=xai,
        full_df=full_df,
        day_sim_df=day_df,
        dteday="2012-12-12",
        new_temp_c=2.0,
        new_weathersit=4,
        new_hum_pct=120.0,
    )
    assert wi_rain["delta_total"] < 0
    assert contains_raw_feature_names(wi_rain["what_if_text"]) == []
    assert wi_rain["df"]["hum"].max() <= 1.0

    wi_warm = run_what_if_lgbm(
        fcst=fcst,
        cqr_bundle=cqr,
        xai_engine=xai,
        full_df=full_df,
        day_sim_df=day_df,
        dteday="2012-12-12",
        new_temp_c=24.0,
        new_weathersit=1,
        new_hum_pct=10.0,
    )
    assert wi_warm["delta_total"] > wi_rain["delta_total"]
    assert wi_warm["df"]["hum"].min() >= 0.0
