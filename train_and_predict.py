"""Master training, tuning, rolling 28-day forecasting, MAPIE conformal calibration, and SHAP XAI pipeline.

Run this script once before launching Streamlit (`streamlit run app.py`).
All models run on CPU cleanly in ~45-60 seconds (well under the 10-minute constraint).
"""

from __future__ import annotations

import time
from datetime import timedelta
from typing import Any, Dict, List

import numpy as np
import polars as pl

from src.config import CAL_DAYS, TEST_DAYS, VAL_DAYS, WEATHER_NOISE_SEED
from src.data_pipeline import (
    get_train_test_split_dates,
    load_and_align_hourly_data,
    simulate_weather_forecast,
)
from src.evaluation import save_json, save_parquet, save_pickle
from src.explainability import ExplainabilityEngine, validate_explanation_faithfulness
from src.forecasters import (
    build_optuna_champion_spec,
    compute_metrics,
    rolling_daily_refit_lgbm,
    rolling_mlforecast_predict,
    run_chronos_rolling,
    run_optuna_study,
    run_seasonal_naive,
    run_tuning_experiments,
)
from src.operations import compute_operations_impact
from src.uncertainty import (
    assess_day_uncertainty,
    fit_and_conformalize_cqr,
    predict_conformal_intervals,
)


def main() -> None:
    pipeline_t0 = time.perf_counter()
    print("[1/7] Loading and hourly-aligning UCI Bike Sharing dataset via Polars...")
    full_df = load_and_align_hourly_data()
    test_start_ds, test_end_ds, test_dtedays = get_train_test_split_dates(
        full_df, test_days=TEST_DAYS
    )
    pre_test_df = full_df.filter(pl.col("ds") < test_start_ds)
    test_actual_df = full_df.filter(pl.col("ds") >= test_start_ds)

    print(
        f"    -> Train/Pre-test rows: {pre_test_df.height} | "
        f"Test 28 days: {test_dtedays[0]} to {test_dtedays[-1]} ({test_actual_df.height} grid hrs)"
    )

    print("[2/7] Simulating forecast-time weather uncertainty on 28-day test horizon...")
    test_sim_df = simulate_weather_forecast(
        test_actual_df, horizon=24, seed=WEATHER_NOISE_SEED
    )

    print("[3/7] Running pre-test ablation & Optuna hyperparameter tuning suite...")
    tuning_df = run_tuning_experiments(pre_test_df, val_days=VAL_DAYS)
    save_parquet(tuning_df, "tuning_results.parquet")
    print(tuning_df)

    optuna_df = run_optuna_study(pre_test_df, val_days=VAL_DAYS, n_trials=10)
    save_parquet(optuna_df, "optuna_trials.parquet")
    print("    -> Top Optuna trials:")
    print(optuna_df.head(3))

    champion_spec = build_optuna_champion_spec(optuna_df)
    print(
        f"    -> Selected Optuna Champion: depth={champion_spec.lgbm_params['max_depth']}, "
        f"lr={champion_spec.lgbm_params['learning_rate']}, "
        f"leaves={champion_spec.lgbm_params['num_leaves']}, "
        f"history_days={champion_spec.history_days or 'full'}"
    )

    print("[4/7] Training Champion LightGBM (Daily (D-1) 23:00 Refit) + MAPIE Conformal Calibration...")
    t_lgbm_0 = time.perf_counter()
    lgbm_preds_df, lgbm_feats_df, daily_fcsts = rolling_daily_refit_lgbm(
        full_df=full_df,
        future_weather_df=test_sim_df,
        target_dtedays=test_dtedays,
        spec=champion_spec,
        capture_features=True,
    )
    assert lgbm_feats_df is not None
    lgbm_elapsed = time.perf_counter() - t_lgbm_0
    fcst = daily_fcsts[test_dtedays[-1]]

    cqr_bundle = fit_and_conformalize_cqr(
        pre_test_df=pre_test_df, spec=champion_spec, cal_days=CAL_DAYS
    )
    X_test_mat = lgbm_feats_df.select(cqr_bundle.feature_names).to_numpy()
    ci_low, ci_high = predict_conformal_intervals(
        cqr_bundle, X_test_mat, lgbm_preds_df["y_pred"].to_numpy()
    )

    print("[5/7] Computing exact per-day TreeSHAP explanations & validating faithfulness...")
    shap_chunks: List[pl.DataFrame] = []
    for dteday in test_dtedays:
        day_fcst = daily_fcsts[dteday]
        day_feats = lgbm_feats_df.filter(pl.col("dteday") == dteday).sort("ds")
        day_xai = ExplainabilityEngine(
            lgbm_model=day_fcst.models_["lgbm"], feature_names=cqr_bundle.feature_names
        )
        shap_chunks.append(day_xai.compute_shap_table(day_feats))
    shap_df = pl.concat(shap_chunks).sort("ds")
    xai_engine = ExplainabilityEngine(
        lgbm_model=fcst.models_["lgbm"], feature_names=cqr_bundle.feature_names
    )

    lgbm_full_test = (
        test_sim_df.join(lgbm_preds_df.drop(["unique_id", "dteday"]), on="ds", how="inner")
        .with_columns(
            pl.Series("ci_lower", ci_low),
            pl.Series("ci_upper", ci_high),
        )
        .join(shap_df.drop(["dteday"]), on="ds", how="inner")
        .sort("ds")
    )

    faithfulness = validate_explanation_faithfulness(
        fcst=fcst,
        xai_engine=xai_engine,
        full_df=full_df,
        test_lgbm_df=lgbm_full_test,
        test_dtedays=test_dtedays,
        daily_fcsts=daily_fcsts,
    )
    print("    -> Faithfulness validation:", faithfulness)

    print("[6/7] Running Baseline (Seasonal Naive) and Pretrained Amazon Chronos-T5-Mini...")
    t_base_0 = time.perf_counter()
    baseline_preds_df = run_seasonal_naive(full_df, test_dtedays)
    baseline_elapsed = time.perf_counter() - t_base_0
    baseline_full_test = test_sim_df.join(
        baseline_preds_df.drop(["unique_id", "dteday"]), on="ds", how="inner"
    ).sort("ds")

    chronos_preds_df, chronos_elapsed = run_chronos_rolling(
        full_df=full_df, target_dtedays=test_dtedays, context_hours=504
    )
    chronos_full_test = test_sim_df.join(
        chronos_preds_df.drop(["unique_id", "dteday"]), on="ds", how="inner"
    ).sort("ds")

    print("[7/7] Evaluating models, building daily summaries, and saving Parquet/Model artifacts...")
    # Evaluate strictly on observed rows (is_observed=True)
    obs_lgbm = lgbm_full_test.filter(pl.col("is_observed"))
    obs_base = baseline_full_test.filter(pl.col("is_observed"))
    obs_chronos = chronos_full_test.filter(pl.col("is_observed"))

    m_lgbm = compute_metrics(obs_lgbm["y"].to_numpy(), obs_lgbm["y_pred"].to_numpy())
    m_base = compute_metrics(obs_base["y"].to_numpy(), obs_base["y_pred"].to_numpy())
    m_chronos = compute_metrics(
        obs_chronos["y"].to_numpy(), obs_chronos["y_pred"].to_numpy()
    )

    # Post-hoc Weather Robustness Audit: compare Oracle realized weather vs Simulated 11:59 PM forecast
    oracle_chunks = [
        rolling_mlforecast_predict(
            fcst=daily_fcsts[dteday],
            full_df=full_df,
            future_weather_df=test_actual_df,
            target_dtedays=[dteday],
            capture_features=False,
        )[0]
        for dteday in test_dtedays
    ]
    oracle_preds_df = pl.concat(oracle_chunks).sort("ds")
    obs_oracle = oracle_preds_df.join(
        test_actual_df.select(["ds", "y", "is_observed"]), on="ds", how="inner"
    ).filter(pl.col("is_observed"))
    m_oracle = compute_metrics(obs_oracle["y"].to_numpy(), obs_oracle["y_pred"].to_numpy())

    test_coverage = float(
        np.mean(
            (obs_lgbm["y"].to_numpy() >= obs_lgbm["ci_lower"].to_numpy())
            & (obs_lgbm["y"].to_numpy() <= obs_lgbm["ci_upper"].to_numpy())
        )
    )

    # Peak-hour MAE (7-9 AM and 4-7 PM)
    peak_mask = obs_lgbm["hr"].is_in([7, 8, 9, 16, 17, 18, 19])
    peak_mae_lgbm = float(
        np.mean(
            np.abs(
                obs_lgbm.filter(peak_mask)["y"].to_numpy()
                - obs_lgbm.filter(peak_mask)["y_pred"].to_numpy()
            )
        )
    )
    peak_mae_base = float(
        np.mean(
            np.abs(
                obs_base.filter(peak_mask)["y"].to_numpy()
                - obs_base.filter(peak_mask)["y_pred"].to_numpy()
            )
        )
    )
    peak_mae_chronos = float(
        np.mean(
            np.abs(
                obs_chronos.filter(peak_mask)["y"].to_numpy()
                - obs_chronos.filter(peak_mask)["y_pred"].to_numpy()
            )
        )
    )

    comparison_df = pl.DataFrame(
        [
            {
                "model_key": "lgbm",
                "model_name": "LightGBM (Nixtla MLForecast)",
                "category": "Feature-Based Champion",
                "mae": round(m_lgbm["mae"], 2),
                "rmse": round(m_lgbm["rmse"], 2),
                "peak_mae": round(peak_mae_lgbm, 2),
                "r2": round(m_lgbm["r2"], 4),
                "runtime_sec": round(lgbm_elapsed, 2),
                "uses_weather_exog": True,
                "selected": True,
            },
            {
                "model_key": "chronos",
                "model_name": "Amazon Chronos-T5-Mini",
                "category": "Pretrained Foundation Model",
                "mae": round(m_chronos["mae"], 2),
                "rmse": round(m_chronos["rmse"], 2),
                "peak_mae": round(peak_mae_chronos, 2),
                "r2": round(m_chronos["r2"], 4),
                "runtime_sec": round(chronos_elapsed, 2),
                "uses_weather_exog": False,
                "selected": False,
            },
            {
                "model_key": "baseline",
                "model_name": "Seasonal Naive (Same Hour Last Week)",
                "category": "Baseline",
                "mae": round(m_base["mae"], 2),
                "rmse": round(m_base["rmse"], 2),
                "peak_mae": round(peak_mae_base, 2),
                "r2": round(m_base["r2"], 4),
                "runtime_sec": round(baseline_elapsed, 4),
                "uses_weather_exog": False,
                "selected": False,
            },
        ]
    )
    print("\nModel Comparison (28-Day Test Split):")
    print(comparison_df)

    # Comparable workday/non-workday daily totals from recent 90 days of pre-test history
    recent_pre = pre_test_df.filter(
        pl.col("ds") >= (test_start_ds - timedelta(days=90))
    )
    recent_daily = recent_pre.group_by("dteday").agg(
        pl.col("y").sum().alias("day_total"),
        pl.col("workingday").max().alias("workingday"),
    )
    comparable_workday_avg = float(
        recent_daily.filter(pl.col("workingday") == 1)["day_total"].mean()
    )
    comparable_nonwork_avg = float(
        recent_daily.filter(pl.col("workingday") == 0)["day_total"].mean()
    )
    hourly_comp_df = (
        recent_pre.filter(pl.col("is_observed"))
        .group_by(["weekday", "hr"])
        .agg(pl.col("y").mean().alias("hr_avg"))
    )
    comparable_hourly_avgs = {
        f"{int(r['weekday'])}_{int(r['hr'])}": round(float(r["hr_avg"]), 1)
        for r in hourly_comp_df.iter_rows(named=True)
    }

    # Daily uncertainty summary across all 28 test days
    daily_rows: List[Dict[str, Any]] = []
    for dteday in test_dtedays:
        day_lgbm = lgbm_full_test.filter(pl.col("dteday") == dteday)
        unc = assess_day_uncertainty(day_lgbm, cqr_bundle.cal_median_width)
        daily_rows.append(
            {
                "dteday": dteday,
                "actual_total": float(day_lgbm.filter(pl.col("is_observed"))["y"].sum()),
                "lgbm_total": float(day_lgbm["y_pred"].sum()),
                "temp_c_mean": float(day_lgbm["temp"].mean() * 41.0),
                "max_weathersit": int(day_lgbm["weathersit"].max()),
                "is_workingday": int(day_lgbm["workingday"].max()) == 1,
                **unc,
            }
        )
    daily_summary_df = pl.DataFrame(daily_rows)
    operations_df = compute_operations_impact(
        test_lgbm=lgbm_full_test,
        test_chronos=chronos_full_test,
        test_base=baseline_full_test,
        daily_summary=daily_summary_df,
    )
    print("\nOperational Dispatch & Fleet Impact (28-Day Test):")
    print(operations_df)

    # Save artifacts
    save_parquet(full_df, "full_aligned_hourly.parquet")
    save_parquet(lgbm_full_test, "test_lgbm.parquet")
    save_parquet(baseline_full_test, "test_baseline.parquet")
    save_parquet(chronos_full_test, "test_chronos.parquet")
    save_parquet(daily_summary_df, "daily_summary.parquet")
    save_parquet(comparison_df, "model_comparison.parquet")
    save_parquet(operations_df, "operations_impact.parquet")

    save_pickle(fcst, "lgbm_mlforecast.pkl")
    save_pickle(daily_fcsts, "lgbm_daily_fcsts.pkl")
    save_pickle(cqr_bundle, "mapie_conformal.pkl")

    best_optuna = optuna_df.sort(["val_mae", "val_rmse"]).row(0, named=True)
    total_runtime = time.perf_counter() - pipeline_t0
    metadata = {
        "test_start": test_dtedays[0],
        "test_end": test_dtedays[-1],
        "test_days": test_dtedays,
        "cal_days": CAL_DAYS,
        "cal_median_width": round(cqr_bundle.cal_median_width, 2),
        "cal_empirical_coverage": round(cqr_bundle.cal_coverage, 4),
        "test_empirical_coverage": round(test_coverage, 4),
        "comparable_workday_avg": round(comparable_workday_avg, 1),
        "comparable_nonwork_avg": round(comparable_nonwork_avg, 1),
        "comparable_hourly_avgs": comparable_hourly_avgs,
        "champion_params": {
            "history_days": int(best_optuna["history_days"]),
            "max_depth": int(best_optuna["max_depth"]),
            "learning_rate": float(best_optuna["learning_rate"]),
            "num_leaves": int(best_optuna["num_leaves"]),
            "val_mae": float(best_optuna["val_mae"]),
            "val_rmse": float(best_optuna["val_rmse"]),
        },
        "weather_robustness": {
            "oracle_mae": round(m_oracle["mae"], 2),
            "oracle_rmse": round(m_oracle["rmse"], 2),
            "oracle_r2": round(m_oracle["r2"], 4),
            "simulated_mae": round(m_lgbm["mae"], 2),
            "simulated_rmse": round(m_lgbm["rmse"], 2),
            "simulated_r2": round(m_lgbm["r2"], 4),
            "mae_delta_under_noise": round(m_lgbm["mae"] - m_oracle["mae"], 2),
        },
        "total_pipeline_runtime_sec": round(total_runtime, 2),
        "weather_noise_temp_c_std": 2.0,
    }
    save_json(metadata, "pipeline_metadata.json")
    save_json(faithfulness, "faithfulness_check.json")

    print(
        f"\nPipeline complete in {total_runtime:.2f}s! "
        f"Test Conformal Coverage: {test_coverage*100:.1f}% (Target: 90.0%)."
    )


if __name__ == "__main__":
    main()
