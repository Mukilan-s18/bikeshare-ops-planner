"""Integration and Streamlit UI regression tests across all dashboard views."""

from pathlib import Path

import polars as pl
from streamlit.testing.v1 import AppTest

from src.evaluation import load_json, load_parquet

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


def test_model_comparison_weather_robustness_and_runtime_budget() -> None:
    comp = load_parquet("model_comparison.parquet")
    meta = load_json("pipeline_metadata.json")

    assert comp.height == 3
    assert set(comp["model_key"].to_list()) == {"lgbm", "chronos", "baseline"}

    lgbm_mae = float(comp.filter(pl.col("model_key") == "lgbm")["mae"][0])
    chronos_mae = float(comp.filter(pl.col("model_key") == "chronos")["mae"][0])
    base_mae = float(comp.filter(pl.col("model_key") == "baseline")["mae"][0])
    assert lgbm_mae < chronos_mae < base_mae
    assert meta["total_pipeline_runtime_sec"] < 600.0

    wr = meta["weather_robustness"]
    assert wr["oracle_mae"] <= wr["simulated_mae"]
    assert wr["mae_delta_under_noise"] < 3.0


def test_tuning_dimensions_and_optuna_champion_metadata() -> None:
    tuning = load_parquet("tuning_results.parquet")
    optuna_df = load_parquet("optuna_trials.parquet")
    meta = load_json("pipeline_metadata.json")

    assert len(tuning["dimension"].unique()) == 4
    assert optuna_df.height == 10
    best = optuna_df.sort(["val_mae", "val_rmse"]).row(0, named=True)
    assert meta["champion_params"]["max_depth"] == int(best["max_depth"])
    assert meta["champion_params"]["num_leaves"] == int(best["num_leaves"])


def test_streamlit_dashboard_end_to_end_flows() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=25)
    at.run()
    assert not at.exception
    assert at.session_state["date_picker_select"] == "2012-12-12"
    assert len(at.dataframe) >= 3
    assert len(at.download_button) >= 1

    # Switch to Holiday (2012-12-25) -> Low confidence advisory
    at.button[2].click().run()
    assert not at.exception
    assert at.session_state["date_picker_select"] == "2012-12-25"
    assert at.metric[2].value == "Low"

    # Switch to Rain Storm (2012-12-26) -> Low confidence advisory
    at.button[1].click().run()
    assert not at.exception
    assert at.session_state["date_picker_select"] == "2012-12-26"
    assert at.metric[2].value == "Low"

    # Switch back to Normal Day & test Model Selector switching
    at.button[0].click().run()
    at.radio[0].set_value("Seasonal Naive (Baseline — Same Hour Last Week)").run()
    assert not at.exception
    assert "62.88" in [m.value for m in at.metric]

    at.radio[0].set_value("Amazon Chronos-T5-Mini (Pretrained Foundation)").run()
    assert not at.exception

    # Switch back to LightGBM and trigger What-If Heavy Rain override
    at.radio[0].set_value("LightGBM (Champion — Nixtla MLForecast)").run()
    wi_select = [s for s in at.selectbox if s.key and s.key.startswith("wi_ws_")][0]
    wi_select.set_value(4).run()
    assert not at.exception


def test_streamlit_navigation_benchmark_and_audit_views() -> None:
    for view_param, expected_substrings in [
        ("benchmark", ("Optuna", "ROI")),
        ("audit", ("Faithfulness", "Zero-Leakage")),
    ]:
        at = AppTest.from_file(APP_PATH, default_timeout=25)
        at.query_params["view"] = view_param
        at.run()
        assert not at.exception
        rendered_html = " ".join(m.value for m in at.markdown)
        for token in expected_substrings:
            assert token in rendered_html
