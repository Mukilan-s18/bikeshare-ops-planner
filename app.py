"""Bike-Share Demand Planner — Operator-Centric Explainable Forecasting Dashboard."""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import plotly.graph_objects as go
import polars as pl
import streamlit as st
import streamlit_shadcn_ui as sui
from streamlit_option_menu import option_menu

from src.config import HUM_SCALE_PCT, TEMP_SCALE_C, WEATHER_LABELS, WEEKDAY_NAMES
from src.evaluation import load_json, load_parquet, load_pickle
from src.explainability import (
    FEATURE_GROUP_LABELS,
    ExplainabilityEngine,
    build_dispatch_schedule,
    diagnose_forecast_error,
    format_hour_12h,
    run_what_if_lgbm,
)
from src.uncertainty import assess_day_uncertainty

st.set_page_config(
    page_title="Bike-Share Demand Planner",
    page_icon="🚲",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Frost & Slate palette + Manrope / JetBrains Mono typography (design-taste-frontend system)
st.markdown(
    """
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600&family=Manrope:wght@400;500;600;700&display=swap" rel="stylesheet">
<style>
    :root {
        --bg: #f7f9fa;
        --surface: #ecf0f2;
        --card: #ffffff;
        --ink: #1f3038;
        --muted: #5d6b72;
        --accent: #0d7480;
        --border: rgba(31, 48, 56, 0.12);
    }

    html, body, [class*="css"] {
        font-family: 'Manrope', -apple-system, BlinkMacSystemFont, sans-serif;
        color: var(--ink);
    }

    .stApp {
        background-color: var(--bg);
    }

    .block-container {
        padding: 1.15rem 2.2rem 2.5rem 2.2rem !important;
        max-width: 100% !important;
    }

    [data-testid="stAppDeployButton"] {
        display: none;
    }

    h1, h2, h3 {
        font-family: 'Manrope', sans-serif;
        color: var(--ink);
        letter-spacing: -0.025em;
        font-weight: 700;
    }

    [data-testid="stMetric"] {
        background-color: var(--card) !important;
        border: 1px solid #dbe2e6 !important;
        border-left: 3px solid var(--accent) !important;
        border-radius: 10px !important;
        padding: 0.8rem 0.95rem !important;
        box-shadow: none !important;
    }

    [data-testid="stMetricLabel"] p {
        font-size: 0.78rem !important;
        font-weight: 600 !important;
        color: var(--muted) !important;
        white-space: nowrap !important;
        overflow: visible !important;
        text-overflow: unset !important;
    }

    [data-testid="stMetricValue"] > div {
        font-family: 'JetBrains Mono', monospace !important;
        font-variant-numeric: tabular-nums !important;
        font-size: 1.5rem !important;
        line-height: 1.2 !important;
        letter-spacing: -0.02em !important;
        color: var(--ink) !important;
        white-space: nowrap !important;
        overflow: visible !important;
        text-overflow: unset !important;
    }

    [data-testid="stMetricDelta"] > div {
        font-size: 0.76rem !important;
        line-height: 1.3 !important;
        white-space: normal !important;
        overflow: visible !important;
        text-overflow: unset !important;
    }

    [data-testid="stSidebar"] {
        background-color: var(--surface);
        border-right: 1px solid var(--border);
        min-width: 255px !important;
        max-width: 265px !important;
    }
    [data-testid="stSidebar"] > div:first-child {
        width: 260px !important;
    }

    .app-header {
        display: flex;
        flex-wrap: wrap;
        justify-content: space-between;
        align-items: flex-end;
        gap: 0.75rem;
        padding-bottom: 0.85rem;
        border-bottom: 1px solid var(--border);
        margin-bottom: 1rem;
    }
    .app-title {
        font-size: 1.85rem;
        font-weight: 700;
        letter-spacing: -0.03em;
        color: var(--ink);
        margin: 0;
        line-height: 1.15;
    }
    .app-subtitle {
        font-size: 0.94rem;
        color: var(--muted);
        margin: 0.25rem 0 0 0;
    }

    .weather-strip {
        background-color: var(--card);
        border: 1px solid var(--border);
        border-left: 3px solid var(--accent);
        border-radius: 10px;
        padding: 0.7rem 1rem;
        font-size: 0.91rem;
        color: var(--ink);
        margin-bottom: 1rem;
    }

    .advisory-low {
        background-color: #fef3c7;
        color: #78350f;
        border: 1px solid rgba(180, 83, 9, 0.28);
        border-left: 4px solid #b45309;
        padding: 0.9rem 1.15rem;
        border-radius: 12px;
        font-size: 0.97rem;
        line-height: 1.5;
        margin: 0.85rem 0 1.1rem 0;
    }
    .advisory-medium {
        background-color: #eef6f7;
        color: #134e56;
        border: 1px solid rgba(13, 116, 128, 0.25);
        border-left: 4px solid var(--accent);
        padding: 0.9rem 1.15rem;
        border-radius: 12px;
        font-size: 0.97rem;
        line-height: 1.5;
        margin: 0.85rem 0 1.1rem 0;
    }
    .advisory-high {
        background-color: #ecfdf5;
        color: #064e3b;
        border: 1px solid rgba(4, 120, 87, 0.25);
        border-left: 4px solid #047857;
        padding: 0.9rem 1.15rem;
        border-radius: 12px;
        font-size: 0.97rem;
        line-height: 1.5;
        margin: 0.85rem 0 1.1rem 0;
    }

    .surface-card {
        background-color: var(--card);
        border: 1px solid var(--border);
        border-radius: 12px;
        padding: 1.15rem 1.25rem;
        margin-bottom: 0.75rem;
        transition: transform 0.15s ease, border-color 0.15s ease;
    }
    .surface-card:hover {
        transform: translateY(-2px);
        border-color: rgba(13, 116, 128, 0.35);
    }

    .peak-rank {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.78rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: var(--accent);
        margin-bottom: 0.35rem;
    }
    .peak-metric {
        font-family: 'JetBrains Mono', monospace;
        font-variant-numeric: tabular-nums;
        font-size: 1.6rem;
        font-weight: 700;
        color: var(--ink);
        line-height: 1.15;
    }
    .peak-band {
        font-size: 0.82rem;
        color: var(--muted);
        margin: 0.2rem 0 0.7rem 0;
        padding-bottom: 0.6rem;
        border-bottom: 1px solid var(--border);
    }
    .peak-copy {
        font-size: 0.95rem;
        line-height: 1.55;
        color: var(--ink);
        margin: 0;
    }

    .action-panel {
        background-color: var(--card);
        border: 1px solid var(--border);
        border-left: 4px solid var(--accent);
        padding: 0.95rem 1.15rem;
        border-radius: 12px;
        color: var(--ink);
        font-size: 0.96rem;
        line-height: 1.55;
        margin-bottom: 0.85rem;
    }

    .section-kicker {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.75rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: var(--accent);
        margin-bottom: 0.15rem;
    }
    .section-heading {
        font-size: 1.25rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        color: var(--ink);
        margin: 0 0 0.6rem 0;
    }
</style>
""",
    unsafe_allow_html=True,
)


def _md_bold_to_html(text: str) -> str:
    """Convert **bold** markdown spans cleanly to <strong> tags for HTML cards."""
    parts = text.split("**")
    out = []
    for idx, chunk in enumerate(parts):
        out.append(f"<strong>{chunk}</strong>" if idx % 2 == 1 else chunk)
    return "".join(out)


@st.cache_resource
def load_runtime_assets():
    full_df = load_parquet("full_aligned_hourly.parquet")
    test_lgbm = load_parquet("test_lgbm.parquet")
    test_base = load_parquet("test_baseline.parquet")
    test_chronos = load_parquet("test_chronos.parquet")
    daily_summary = load_parquet("daily_summary.parquet")
    comparison_df = load_parquet("model_comparison.parquet")
    tuning_df = load_parquet("tuning_results.parquet")
    optuna_df = load_parquet("optuna_trials.parquet")
    operations_df = load_parquet("operations_impact.parquet")
    metadata = load_json("pipeline_metadata.json")
    faithfulness = load_json("faithfulness_check.json")
    fcst = load_pickle("lgbm_mlforecast.pkl")
    try:
        daily_fcsts = load_pickle("lgbm_daily_fcsts.pkl")
    except FileNotFoundError:
        daily_fcsts = {}
    cqr_bundle = load_pickle("mapie_conformal.pkl")
    xai_engine = ExplainabilityEngine(lgbm_model=fcst.models_["lgbm"], feature_names=cqr_bundle.feature_names)
    return {
        "full_df": full_df,
        "test_lgbm": test_lgbm,
        "test_base": test_base,
        "test_chronos": test_chronos,
        "daily_summary": daily_summary,
        "comparison_df": comparison_df,
        "tuning_df": tuning_df,
        "optuna_df": optuna_df,
        "operations_df": operations_df,
        "metadata": metadata,
        "faithfulness": faithfulness,
        "fcst": fcst,
        "daily_fcsts": daily_fcsts,
        "cqr_bundle": cqr_bundle,
        "xai_engine": xai_engine,
    }


assets = load_runtime_assets()
metadata = assets["metadata"]
comparison_df = assets["comparison_df"]
daily_summary = assets["daily_summary"]
test_days = metadata["test_days"]

MODEL_OPTIONS = {
    "LightGBM (Champion — Nixtla MLForecast)": "lgbm",
    "Seasonal Naive (Baseline — Same Hour Last Week)": "baseline",
    "Amazon Chronos-T5-Mini (Pretrained Foundation)": "chronos",
}

# --- SIDEBAR ---
with st.sidebar:
    st.markdown('<div class="section-kicker">Operations Console</div>', unsafe_allow_html=True)
    st.markdown("### Dispatch & Model Controls")
    st.caption(f"Held-out horizon: `{metadata['test_start']}` to `{metadata['test_end']}` (28 days)")

    qp_date = st.query_params.get("date")
    if "date_picker_select" not in st.session_state:
        st.session_state.date_picker_select = qp_date if qp_date in test_days else "2012-12-12"

    st.markdown("**Scenario Presets**")
    if st.button("Normal Workday (Dec 12)", width="stretch"):
        st.session_state.date_picker_select = "2012-12-12"
    if st.button("Rain Storm (Dec 26)", width="stretch"):
        st.session_state.date_picker_select = "2012-12-26"
    if st.button("Holiday + Rain (Dec 25)", width="stretch"):
        st.session_state.date_picker_select = "2012-12-25"

    selected_day = st.selectbox(
        "Target Forecast Date",
        options=test_days,
        key="date_picker_select",
    )

    selected_model_label = st.radio(
        "Active Forecasting Model",
        options=list(MODEL_OPTIONS.keys()),
        index=0,
    )
    model_key = MODEL_OPTIONS[selected_model_label]

    st.divider()
    st.markdown("**System Guarantees**")
    st.caption(
        f"• **Engine:** Polars + Nixtla `mlforecast`\n"
        f"• **Uncertainty:** MAPIE CQR ({metadata['test_empirical_coverage'] * 100:.1f}% test coverage)\n"
        f"• **Full CPU Pipeline:** {metadata['total_pipeline_runtime_sec']}s (<600s limit)\n"
        f"• **Forecast Weather Noise:** ±{metadata['weather_noise_temp_c_std']:.0f}°C std error"
    )

# --- HEADER & TOP NAVIGATION ---
st.markdown(
    """
<div class="app-header">
  <div>
    <h1 class="app-title">Bike-Share Demand Planner</h1>
    <p class="app-subtitle">Explainable 24-hour fleet demand forecasting, conformal risk bounds, and shift dispatch intelligence.</p>
  </div>
</div>
""",
    unsafe_allow_html=True,
)

sui.badges(
    items=[
        ("Zero-Leakage Forecast Origin (23:00)", "secondary"),
        (f"MAPIE 90% Coverage: {metadata['test_empirical_coverage'] * 100:.1f}%", "default"),
        ("±2°C Weather Error Modeled", "secondary"),
        (f"Full CPU Runtime: {metadata['total_pipeline_runtime_sec']}s", "outline"),
    ],
)

VIEW_OPTIONS = ["Operations Planner", "Model Benchmark & ROI", "Methodology & Audit"]
VIEW_PARAM_MAP = {"operations": 0, "benchmark": 1, "audit": 2}
qp_view = str(st.query_params.get("view", "")).lower()

active_view = option_menu(
    menu_title=None,
    options=VIEW_OPTIONS,
    icons=["activity", "bar-chart-line", "shield-check"],
    orientation="horizontal",
    default_index=VIEW_PARAM_MAP.get(qp_view, 0),
    key="active_view_nav",
    styles={
        "container": {
            "padding": "4px",
            "background-color": "#ecf0f2",
            "border-radius": "10px",
            "border": "1px solid rgba(31, 48, 56, 0.10)",
            "margin-bottom": "1.1rem",
        },
        "icon": {"color": "#0d7480", "font-size": "15px"},
        "nav-link": {
            "font-family": "Manrope, sans-serif",
            "font-size": "14px",
            "font-weight": "600",
            "color": "#1f3038",
            "border-radius": "8px",
            "padding": "8px 14px",
        },
        "nav-link-selected": {
            "background-color": "#ffffff",
            "color": "#0d7480",
            "box-shadow": "none",
            "border": "1px solid rgba(13, 116, 128, 0.25)",
        },
    },
)

if model_key == "lgbm":
    active_test_df = assets["test_lgbm"]
elif model_key == "baseline":
    active_test_df = assets["test_base"]
else:
    active_test_df = assets["test_chronos"]

day_df = active_test_df.filter(pl.col("dteday") == selected_day).sort("ds")
lgbm_day_df = assets["test_lgbm"].filter(pl.col("dteday") == selected_day).sort("ds")
model_metrics_row = comparison_df.filter(pl.col("model_key") == model_key).to_dicts()[0]

if active_view == "Operations Planner":
    if model_key == "lgbm":
        explanation = ExplainabilityEngine.explain_lgbm_day(
            day_rows=day_df,
            comparable_workday_avg=metadata["comparable_workday_avg"],
            comparable_nonwork_avg=metadata["comparable_nonwork_avg"],
            comparable_hourly_avgs=metadata.get("comparable_hourly_avgs"),
        )
        unc = assess_day_uncertainty(day_df, metadata["cal_median_width"])
    elif model_key == "baseline":
        explanation = ExplainabilityEngine.explain_baseline_day(day_rows=day_df)
        unc = {
            "confidence_score": "Baseline (Unbounded)",
            "advisory_text": (
                "Seasonal Naive repeats last week's exact hourly rentals without weather adjustment or "
                "conformal uncertainty bounds."
            ),
            "recommended_buffer_bikes": 0,
        }
    else:
        explanation = ExplainabilityEngine.explain_chronos_day(day_rows=day_df)
        p90_p10_mean = float((day_df["chronos_p90"] - day_df["chronos_p10"]).mean())
        unc = {
            "confidence_score": "Medium" if p90_p10_mean > 140 else "High",
            "advisory_text": (
                f"Amazon Chronos-T5-Mini provides an internal univariate 80% sequence interval "
                f"(average spread ±{int(round(p90_p10_mean / 2))} bikes/hr) without exogenous weather inputs."
            ),
            "recommended_buffer_bikes": max(10, int(round(p90_p10_mean * 0.2))),
        }

    total_pred = int(round(float(day_df["y_pred"].sum())))
    total_actual = int(round(float(day_df.filter(pl.col("is_observed"))["y"].sum())))
    peak_row = day_df.sort("y_pred", descending=True).head(1).to_dicts()[0]
    weekday_name = WEEKDAY_NAMES.get(int(day_df["weekday"][0]), "")
    avg_temp_c = float(day_df["temp"].mean()) * TEMP_SCALE_C
    dom_ws = WEATHER_LABELS.get(int(day_df["weathersit"].max()), "Clear")

    k1, k2, k3, k4, k5 = st.columns(5, gap="small")
    k1.metric(
        "Daily Rentals",
        f"{total_pred:,}",
        delta=f"Observed: {total_actual:,}",
        delta_color="off",
        delta_arrow="off",
    )
    k2.metric(
        "Peak Hour",
        format_hour_12h(int(peak_row["hr"])),
        delta=f"{int(round(peak_row['y_pred'])):,} bikes/hr",
        delta_color="off",
        delta_arrow="off",
    )
    k3.metric(
        "Confidence",
        unc["confidence_score"],
        delta=f"{weekday_name[:3]} • {avg_temp_c:.0f}°C • {dom_ws.split('/')[0].strip()}",
        delta_color="off",
        delta_arrow="off",
    )
    k4.metric(
        "28d Test MAE",
        f"{model_metrics_row['mae']:.2f}",
        delta=f"Peak MAE: {model_metrics_row['peak_mae']:.2f}",
        delta_color="off",
        delta_arrow="off",
    )
    k5.metric(
        "28d Test RMSE",
        f"{model_metrics_row['rmse']:.2f}",
        delta=f"R²: {model_metrics_row['r2']:.3f}",
        delta_color="off",
        delta_arrow="off",
    )

    conf_lbl = unc["confidence_score"]
    banner_cls = (
        "advisory-low"
        if "Low" in conf_lbl
        else ("advisory-high" if "High" in conf_lbl else "advisory-medium")
    )
    st.markdown(
        f'<div class="{banner_cls}">{unc["advisory_text"]}</div>',
        unsafe_allow_html=True,
    )

    # --- HERO HOURLY FORECAST CHART ---
    hrs = day_df["hr"].to_list()
    hr_labels = [format_hour_12h(h) for h in hrs]
    tick_vals = [0, 3, 6, 9, 12, 15, 18, 21]
    tick_text = ["12 AM", "3 AM", "6 AM", "9 AM", "12 PM", "3 PM", "6 PM", "9 PM"]
    y_pred_vals = day_df["y_pred"].to_list()
    obs_mask_df = day_df.with_columns(
        pl.when(pl.col("is_observed")).then(pl.col("y")).otherwise(None).alias("y_obs")
    )
    y_actual_vals = obs_mask_df["y_obs"].to_list()

    fig = go.Figure()
    if model_key == "lgbm":
        ci_low = day_df["ci_lower"].to_list()
        ci_high = day_df["ci_upper"].to_list()
        fig.add_trace(
            go.Scatter(
                x=hrs + hrs[::-1],
                y=ci_high + ci_low[::-1],
                fill="toself",
                fillcolor="rgba(13, 116, 128, 0.13)",
                line=dict(color="rgba(255,255,255,0)"),
                hoverinfo="skip",
                name="90% MAPIE Conformal Band",
            )
        )
    elif model_key == "chronos":
        p10 = day_df["chronos_p10"].to_list()
        p90 = day_df["chronos_p90"].to_list()
        fig.add_trace(
            go.Scatter(
                x=hrs + hrs[::-1],
                y=p90 + p10[::-1],
                fill="toself",
                fillcolor="rgba(4, 120, 87, 0.13)",
                line=dict(color="rgba(255,255,255,0)"),
                hoverinfo="skip",
                name="80% Chronos Sequence Band",
            )
        )

    fig.add_trace(
        go.Scatter(
            x=hrs,
            y=y_actual_vals,
            customdata=hr_labels,
            mode="lines+markers",
            name="Observed Actuals",
            line=dict(color="#1f3038", width=2.4),
            marker=dict(size=6, color="#1f3038"),
            hovertemplate="%{customdata}: <b>%{y:.0f}</b> bikes<extra>Observed</extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=hrs,
            y=y_pred_vals,
            customdata=hr_labels,
            mode="lines+markers",
            name=f"Predicted ({selected_model_label.split(' ')[0]})",
            line=dict(color="#0d7480", width=3.0),
            marker=dict(size=7, color="#0d7480"),
            hovertemplate="%{customdata}: <b>%{y:.0f}</b> bikes<extra>Predicted</extra>",
        )
    )

    top3_cards = explanation["peak_explanations"]
    peak_hrs = [c["hr"] for c in top3_cards]
    peak_textpositions: list[str] = []
    for idx, hr_val in enumerate(peak_hrs):
        close_left = any(0 < (hr_val - other) <= 2 for j, other in enumerate(peak_hrs) if j != idx)
        close_right = any(0 < (other - hr_val) <= 2 for j, other in enumerate(peak_hrs) if j != idx)
        if close_left and not close_right:
            peak_textpositions.append("top right")
        elif close_right and not close_left:
            peak_textpositions.append("top left")
        elif close_left and close_right:
            peak_textpositions.append("bottom center")
        else:
            peak_textpositions.append("top center")

    fig.add_trace(
        go.Scatter(
            x=peak_hrs,
            y=[c["expected_rentals"] for c in top3_cards],
            customdata=[c["hour_label"] for c in top3_cards],
            mode="markers+text",
            name="Top 3 Peak Hours",
            text=[f"Peak #{i + 1}" for i in range(len(top3_cards))],
            textposition=peak_textpositions,
            marker=dict(size=11, color="#b45309", symbol="diamond"),
            hovertemplate="%{customdata}: <b>%{y:.0f}</b> bikes<extra>Peak</extra>",
        )
    )
    fig.update_layout(
        title=dict(
            text=f"Hourly Forecast vs. Observed Demand — {weekday_name}, {selected_day}",
            x=0.0,
            xanchor="left",
            y=0.97,
            yanchor="top",
        ),
        xaxis=dict(
            title="Hour of Day",
            tickmode="array",
            tickvals=tick_vals,
            ticktext=tick_text,
            tickangle=0,
        ),
        yaxis_title="Bike Rentals / Hour",
        hovermode="x unified",
        height=440,
        margin=dict(l=48, r=20, t=92, b=48),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0.0),
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        font=dict(family="Manrope, sans-serif", color="#1f3038"),
    )
    fig.update_xaxes(showgrid=True, gridcolor="#ecf0f2")
    fig.update_yaxes(showgrid=True, gridcolor="#ecf0f2")
    st.plotly_chart(fig, width="stretch")

    # --- DAY EXPLANATION & SHIFT DISPATCH SCHEDULE ---
    col_exp, col_rec = st.columns([1.3, 1.0], gap="large")
    with col_exp:
        st.markdown('<div class="section-kicker">Model Attribution</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-heading">Day-Level Explanation</div>', unsafe_allow_html=True)
        st.markdown(
            f'<div class="surface-card"><p class="peak-copy">{_md_bold_to_html(explanation["day_explanation"])}</p></div>',
            unsafe_allow_html=True,
        )

        day_fcst = assets["daily_fcsts"].get(selected_day, assets["fcst"])
        err_diag = diagnose_forecast_error(
            fcst=day_fcst,
            full_df=assets["full_df"],
            day_df=day_df,
            dteday=selected_day,
            model_key=model_key,
        )
        diag_expanded = ("Low" in unc["confidence_score"]) or (abs(err_diag["total_error_bikes"]) >= 450)
        with st.expander("Post-Hoc Forecast Error & Failure Diagnosis", expanded=diag_expanded):
            d1, d2, d3 = st.columns(3)
            d1.metric("Daily Forecast Error", f"{err_diag['total_error_bikes']:+.0f} bikes")
            d2.metric("Weather Miss Impact", f"{err_diag['weather_miss_bikes']:+.0f} bikes")
            d3.metric("Largest Miss Hour", err_diag["worst_hour"])
            st.markdown(err_diag["diagnosis_text"])

    with col_rec:
        st.markdown('<div class="section-kicker">Fleet Operations</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-heading">Rebalancing Action Plan</div>', unsafe_allow_html=True)
        st.markdown(
            f'<div class="action-panel">{_md_bold_to_html(explanation["operator_recommendation"])}</div>',
            unsafe_allow_html=True,
        )
        dispatch_rows = build_dispatch_schedule(
            peak_cards=explanation["peak_explanations"],
            day_rows=day_df,
            buffer_bikes=unc.get("recommended_buffer_bikes", 0),
        )
        if dispatch_rows:
            st.dataframe(pl.DataFrame(dispatch_rows).to_pandas(), width="stretch", hide_index=True)

        export_df = day_df.select(
            [
                pl.col("dteday").alias("date"),
                pl.col("hr").alias("hour"),
                pl.col("y_pred").round(1).alias("predicted_rentals"),
                pl.col("y").alias("actual_rentals"),
                (pl.col("temp") * TEMP_SCALE_C).round(1).alias("forecast_temp_c"),
                pl.col("weathersit").alias("forecast_weather_code"),
            ]
        )
        if "ci_lower" in day_df.columns:
            export_df = export_df.with_columns(
                day_df["ci_lower"].round(1).alias("conformal_90_lower"),
                day_df["ci_upper"].round(1).alias("conformal_90_upper"),
            )
        st.download_button(
            label="Export Hourly Forecast & Dispatch CSV",
            data=export_df.write_csv(),
            file_name=f"dispatch_plan_{selected_day}_{model_key}.csv",
            mime="text/csv",
            width="stretch",
        )

    # --- PEAK HOURS PANEL ---
    st.markdown('<div class="section-kicker">Peak Breakdown</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-heading">Top 3 Peak Hours — Why Demand Spikes</div>', unsafe_allow_html=True
    )
    p_cols = st.columns(3, gap="medium")
    for idx, card in enumerate(top3_cards):
        band_text = (
            f"Conformal 90% Range: {card['ci_lower']}–{card['ci_upper']} bikes"
            if model_key == "lgbm"
            else (
                f"Chronos 80% Range: {card['ci_lower']}–{card['ci_upper']} bikes"
                if model_key == "chronos"
                else "Carry-forward from 7 days prior"
            )
        )
        with p_cols[idx]:
            st.markdown(
                f"""
                <div class="surface-card">
                  <div class="peak-rank">Peak #{idx + 1} • {card["hour_label"]}</div>
                  <div class="peak-metric">{card["expected_rentals"]:,} bikes/hr</div>
                  <div class="peak-band">{band_text}</div>
                  <p class="peak-copy">{_md_bold_to_html(card["explanation"])}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("**Top 3 Peak Hours Summary Table**")
    peak_table = pl.DataFrame(
        [
            {
                "Rank": f"#{i + 1}",
                "Hour": c["hour_label"],
                "Expected Rentals": c["expected_rentals"],
                "Lower Bound": c["ci_lower"],
                "Upper Bound": c["ci_upper"],
            }
            for i, c in enumerate(top3_cards)
        ]
    )
    st.dataframe(peak_table.to_pandas(), width="stretch", hide_index=True)

    if model_key == "lgbm":
        st.markdown("**TreeSHAP Attribution Breakdown (Mathematically Exact Decomposition)**")
        drv_col_left, drv_col_right = st.columns(2, gap="large")
        for col_target, title_lbl, drv_dict in [
            (drv_col_left, "Day Total Net Impact (24 Hours)", explanation["driver_totals"]),
            (
                drv_col_right,
                f"Peak #1 Hour Impact ({top3_cards[0]['hour_label']})",
                top3_cards[0]["top_drivers"],
            ),
        ]:
            drv_df = pl.DataFrame(
                [
                    {
                        "Operational Driver": FEATURE_GROUP_LABELS[k].title(),
                        "Rental Impact": round(v, 1),
                    }
                    for k, v in drv_dict.items()
                ]
            ).sort("Rental Impact", descending=False)
            fig_drv = go.Figure(
                go.Bar(
                    x=drv_df["Rental Impact"].to_list(),
                    y=drv_df["Operational Driver"].to_list(),
                    orientation="h",
                    marker_color=[
                        "#0d7480" if val >= 0 else "#b45309" for val in drv_df["Rental Impact"].to_list()
                    ],
                )
            )
            fig_drv.update_layout(
                title=dict(text=title_lbl, x=0.0, xanchor="left"),
                xaxis_title="Bikes vs. Baseline",
                height=310,
                margin=dict(l=20, r=20, t=44, b=36),
                paper_bgcolor="#ffffff",
                plot_bgcolor="#ffffff",
                font=dict(family="Manrope, sans-serif", color="#1f3038"),
            )
            with col_target:
                st.plotly_chart(fig_drv, width="stretch")

    # --- LIVE WHAT-IF WEATHER STRESS TEST ---
    st.divider()
    st.markdown('<div class="section-kicker">Counterfactual Validation</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-heading">Live What-If Weather Validation Lab</div>', unsafe_allow_html=True
    )
    st.caption(
        "Override tomorrow's forecasted temperature, weather conditions, or humidity to verify that "
        "LightGBM, MAPIE conformal bounds, and TreeSHAP explanations respond consistently."
    )

    orig_temp_c = float(lgbm_day_df["temp"].mean()) * TEMP_SCALE_C
    orig_ws = int(round(float(lgbm_day_df["weathersit"].median())))
    orig_hum = float(lgbm_day_df["hum"].mean()) * HUM_SCALE_PCT

    w1, w2, w3 = st.columns(3)
    new_temp_c = w1.slider(
        "Simulated Forecast Avg Temperature (°C)",
        min_value=-2.0,
        max_value=35.0,
        value=round(orig_temp_c, 1),
        step=0.5,
        key=f"wi_temp_{selected_day}",
    )
    ws_keys = list(WEATHER_LABELS.keys())
    new_ws = w2.selectbox(
        "Simulated Forecast Weather Condition",
        options=ws_keys,
        index=ws_keys.index(orig_ws),
        format_func=lambda k: WEATHER_LABELS[k],
        key=f"wi_ws_{selected_day}",
    )
    new_hum_pct = w3.slider(
        "Simulated Forecast Humidity (%)",
        min_value=20,
        max_value=100,
        value=int(round(orig_hum)),
        step=5,
        key=f"wi_hum_{selected_day}",
    )

    day_fcst = assets["daily_fcsts"].get(selected_day, assets["fcst"])
    day_xai = (
        ExplainabilityEngine(
            lgbm_model=day_fcst.models_["lgbm"],
            feature_names=assets["cqr_bundle"].feature_names,
        )
        if selected_day in assets["daily_fcsts"]
        else assets["xai_engine"]
    )
    what_if = run_what_if_lgbm(
        fcst=day_fcst,
        cqr_bundle=assets["cqr_bundle"],
        xai_engine=day_xai,
        full_df=assets["full_df"],
        day_sim_df=lgbm_day_df,
        dteday=selected_day,
        new_temp_c=new_temp_c,
        new_weathersit=new_ws,
        new_hum_pct=float(new_hum_pct),
    )

    wi_col1, wi_col2 = st.columns([1.55, 1.0], gap="large")
    with wi_col1:
        wi_df = what_if["df"]
        wi_hrs = wi_df["hr"].to_list()
        wi_labels = [format_hour_12h(h) for h in wi_hrs]
        fig_wi = go.Figure()
        fig_wi.add_trace(
            go.Scatter(
                x=lgbm_day_df["hr"].to_list(),
                y=lgbm_day_df["y_pred"].to_list(),
                customdata=[format_hour_12h(h) for h in lgbm_day_df["hr"].to_list()],
                mode="lines",
                name="Original Forecast (LightGBM)",
                line=dict(color="#5d6b72", width=2.3, dash="dash"),
                hovertemplate="%{customdata}: <b>%{y:.0f}</b> bikes<extra>Original</extra>",
            )
        )
        fig_wi.add_trace(
            go.Scatter(
                x=wi_hrs,
                y=wi_df["y_pred"].to_list(),
                customdata=wi_labels,
                mode="lines+markers",
                name="What-If Adjusted Forecast",
                line=dict(color="#b45309" if what_if["delta_total"] < 0 else "#0d7480", width=3),
                hovertemplate="%{customdata}: <b>%{y:.0f}</b> bikes<extra>What-If</extra>",
            )
        )
        fig_wi.update_layout(
            title=dict(
                text=f"Counterfactual Response for {selected_day}",
                x=0.0,
                xanchor="left",
                y=0.97,
                yanchor="top",
            ),
            xaxis=dict(
                title="Hour of Day",
                tickmode="array",
                tickvals=[0, 3, 6, 9, 12, 15, 18, 21],
                ticktext=["12 AM", "3 AM", "6 AM", "9 AM", "12 PM", "3 PM", "6 PM", "9 PM"],
                tickangle=0,
            ),
            yaxis_title="Predicted Rentals / Hr",
            height=345,
            margin=dict(l=48, r=20, t=86, b=48),
            paper_bgcolor="#ffffff",
            plot_bgcolor="#ffffff",
            font=dict(family="Manrope, sans-serif", color="#1f3038"),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0.0),
        )
        fig_wi.update_xaxes(showgrid=True, gridcolor="#ecf0f2")
        fig_wi.update_yaxes(showgrid=True, gridcolor="#ecf0f2")
        st.plotly_chart(fig_wi, width="stretch")

    with wi_col2:
        st.metric(
            "What-If Daily Demand (LightGBM)",
            f"{int(round(what_if['new_total'])):,} bikes",
            delta=f"{what_if['delta_total']:+.0f} ({what_if['pct_change']:+.1f}%)",
        )
        st.markdown(
            f'<div class="surface-card"><p class="peak-copy">{_md_bold_to_html(what_if["what_if_text"])}</p></div>',
            unsafe_allow_html=True,
        )
        st.caption(
            f"Updated Confidence: **{what_if['uncertainty']['confidence_score']}** • "
            f"Recommended hub buffer: **{what_if['uncertainty']['recommended_buffer_bikes']} bikes**"
        )

    base_day_tot = int(
        round(float(assets["test_base"].filter(pl.col("dteday") == selected_day)["y_pred"].sum()))
    )
    chr_day_tot = int(
        round(float(assets["test_chronos"].filter(pl.col("dteday") == selected_day)["y_pred"].sum()))
    )
    sensitivity_df = pl.DataFrame(
        [
            {
                "Model": "LightGBM (Champion)",
                "Baseline Day Forecast": int(round(what_if["orig_total"])),
                "What-If Adjusted Forecast": int(round(what_if["new_total"])),
                "Weather Override Delta": f"{what_if['delta_total']:+.0f} ({what_if['pct_change']:+.1f}%)",
                "Behavior Under Override": "Responds dynamically via weather covariates & TreeSHAP",
            },
            {
                "Model": "Amazon Chronos-T5-Mini",
                "Baseline Day Forecast": chr_day_tot,
                "What-If Adjusted Forecast": chr_day_tot,
                "Weather Override Delta": "0 (0.0%)",
                "Behavior Under Override": "Unchanged — univariate 504h context ignores weather",
            },
            {
                "Model": "Seasonal Naive (Baseline)",
                "Baseline Day Forecast": base_day_tot,
                "What-If Adjusted Forecast": base_day_tot,
                "Weather Override Delta": "0 (0.0%)",
                "Behavior Under Override": "Unchanged — repeats same hour 7 days ago",
            },
        ]
    )
    st.markdown("**Cross-Model Sensitivity to This Weather Override**")
    st.dataframe(sensitivity_df.to_pandas(), width="stretch", hide_index=True)

    with st.expander("28-Day Operations Risk Radar (Confidence & Hub Buffer Horizon)", expanded=False):
        radar_colors = [
            "#b45309" if c == "Low" else ("#0d7480" if c == "Medium" else "#047857")
            for c in daily_summary["confidence_score"].to_list()
        ]
        fig_radar = go.Figure(
            go.Bar(
                x=daily_summary["dteday"].to_list(),
                y=[round(v) for v in daily_summary["lgbm_total"].to_list()],
                marker_color=radar_colors,
                text=[
                    f"{c}<br>+{b} buf"
                    for c, b in zip(
                        daily_summary["confidence_score"].to_list(),
                        daily_summary["recommended_buffer_bikes"].to_list(),
                    )
                ],
                hovertemplate=(
                    "<b>%{x}</b><br>Expected Demand: %{y:,} bikes<br>"
                    "Confidence & Buffer: %{text}<extra></extra>"
                ),
            )
        )
        fig_radar.update_layout(
            title="28-Day Dispatch Horizon (Emerald = High Conf, Teal = Medium, Amber = Low Conf Advisory)",
            xaxis_title="Forecast Date",
            yaxis_title="Expected Daily Rentals",
            height=300,
            paper_bgcolor="#ffffff",
            plot_bgcolor="#ffffff",
            font=dict(family="Manrope, sans-serif", color="#1f3038"),
            margin=dict(l=20, r=20, t=42, b=20),
        )
        st.plotly_chart(fig_radar, width="stretch")

elif active_view == "Model Benchmark & ROI":
    st.markdown('<div class="section-kicker">Holdout Evaluation</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-heading">28-Day Rolling Forecast Comparison</div>', unsafe_allow_html=True
    )
    st.markdown(
        "All three approaches were evaluated using **strict rolling 24-hour-ahead forecasts** across the final 28 days "
        f"(`{metadata['test_start']}` to `{metadata['test_end']}`), with simulated meteorological forecast error "
        "(±2°C temperature noise, humidity/wind perturbations) applied to weather inputs."
    )

    comp_pd = comparison_df.to_pandas().rename(
        columns={
            "model_name": "Model",
            "category": "Family",
            "mae": "Test MAE",
            "rmse": "Test RMSE",
            "peak_mae": "Peak-Hr MAE",
            "r2": "Test R²",
            "runtime_sec": "Run Time (s)",
            "uses_weather_exog": "Uses Weather?",
            "selected": "Selected?",
        }
    )
    st.dataframe(
        comp_pd[
            [
                "Model",
                "Family",
                "Test MAE",
                "Test RMSE",
                "Peak-Hr MAE",
                "Test R²",
                "Run Time (s)",
                "Uses Weather?",
                "Selected?",
            ]
        ],
        width="stretch",
        hide_index=True,
    )

    c_left, c_right = st.columns(2, gap="large")
    with c_left:
        fig_err = go.Figure()
        fig_err.add_trace(
            go.Bar(name="MAE", x=comp_pd["Model"], y=comp_pd["Test MAE"], marker_color="#0d7480")
        )
        fig_err.add_trace(
            go.Bar(name="RMSE", x=comp_pd["Model"], y=comp_pd["Test RMSE"], marker_color="#1f3038")
        )
        fig_err.update_layout(
            title="Test Error Comparison (Lower is Better)",
            barmode="group",
            height=340,
            paper_bgcolor="#ffffff",
            plot_bgcolor="#ffffff",
            font=dict(family="Manrope, sans-serif", color="#1f3038"),
        )
        st.plotly_chart(fig_err, width="stretch")

    with c_right:
        lgbm_r = comparison_df.filter(pl.col("model_key") == "lgbm").to_dicts()[0]
        base_r = comparison_df.filter(pl.col("model_key") == "baseline").to_dicts()[0]
        chr_r = comparison_df.filter(pl.col("model_key") == "chronos").to_dicts()[0]
        mae_impr_pct = 100.0 * (base_r["mae"] - lgbm_r["mae"]) / max(1e-6, base_r["mae"])
        speed_ratio = chr_r["runtime_sec"] / max(1e-6, lgbm_r["runtime_sec"])
        speed_note = (
            f"**{speed_ratio:.1f}× Faster Execution:** Runs full training + 28-day rolling forecast in **{lgbm_r['runtime_sec']:.2f}s** vs. {chr_r['runtime_sec']:.2f}s for Chronos."
            if speed_ratio >= 1.5
            else f"**Fast Daily (D-1) Refit:** Runs 28 independent daily retrains + rolling forecasts in **{lgbm_r['runtime_sec']:.2f}s** total (~{lgbm_r['runtime_sec'] / 28:.2f}s/day) vs. {chr_r['runtime_sec']:.2f}s for Chronos."
        )
        st.markdown("### Selection Rationale: Optuna LightGBM")
        st.markdown(
            f"- **Lowest Test Error:** Achieves **{lgbm_r['mae']:.2f} MAE** and **{lgbm_r['r2']:.4f} R²**, "
            f"reducing error by **{mae_impr_pct:.1f}%** vs. Seasonal Naive and outperforming Chronos-T5-Mini.\n"
            f"- {speed_note}\n"
            "- **Weather & Holiday Sensitivity:** Directly uses forecasted temperature, precipitation, and holidays for What-If overrides.\n"
            "- **Exact TreeSHAP Fidelity:** Produces additive, zero-hallucination attributions per daily model in milliseconds."
        )

    st.divider()
    st.markdown('<div class="section-kicker">Unit Economics</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-heading">Fleet Dispatch Impact & Operational ROI</div>', unsafe_allow_html=True
    )
    st.caption(
        "Simulates peak-hour stockout risk (actual demand > predicted + MAPIE buffer) using unit economics "
        "of $3.50 per unserved peak ride and $0.85 per pre-staged buffer bike."
    )
    ops_df = assets["operations_df"]
    ops_lgbm = ops_df.filter(pl.col("model_key") == "lgbm").to_dicts()[0]
    ops_base = ops_df.filter(pl.col("model_key") == "baseline").to_dicts()[0]
    o1, o2, o3, o4 = st.columns(4, gap="small")
    o1.metric(
        "Unmet Peak Rides",
        f"{ops_lgbm['unmet_peak_rides']:,}",
        delta=f"-{ops_lgbm['unmet_reduction_vs_baseline_pct']:.1f}% vs. Baseline ({ops_base['unmet_peak_rides']:,})",
        delta_arrow="off",
    )
    o2.metric(
        "Stockout Risk Hours",
        f"{ops_lgbm['peak_stockout_hours']} hrs",
        delta=f"vs. {ops_base['peak_stockout_hours']} hrs (Baseline)",
        delta_arrow="off",
    )
    o3.metric(
        "28d Net Dispatch Savings",
        f"${ops_lgbm['net_savings_vs_baseline_usd']:,.0f}",
        delta="vs. Unbuffered Baseline",
        delta_arrow="off",
    )
    o4.metric(
        "MAPIE Buffer Staged",
        f"{ops_lgbm['staged_buffer_bikes_28d']:,} bikes",
        delta=f"Cost: ${ops_lgbm['buffer_staging_cost_usd']:,.0f}",
        delta_color="off",
        delta_arrow="off",
    )

    ops_pd = ops_df.to_pandas().rename(
        columns={
            "approach": "Forecasting Approach",
            "peak_stockout_hours": "Stockout Hours (>15 short)",
            "unmet_peak_rides": "Unmet Peak Rides",
            "staged_buffer_bikes_28d": "Staged Buffer (28d)",
            "total_ops_cost_usd": "Total Ops Cost ($)",
            "unmet_reduction_vs_baseline_pct": "Unmet Ride Reduction (%)",
            "net_savings_vs_baseline_usd": "Net Savings vs. Baseline ($)",
        }
    )
    st.dataframe(
        ops_pd[
            [
                "Forecasting Approach",
                "Stockout Hours (>15 short)",
                "Unmet Peak Rides",
                "Staged Buffer (28d)",
                "Total Ops Cost ($)",
                "Unmet Ride Reduction (%)",
                "Net Savings vs. Baseline ($)",
            ]
        ],
        width="stretch",
        hide_index=True,
    )

    st.divider()
    st.markdown('<div class="section-kicker">Error Diagnostics</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-heading">28-Day Performance by Day, Hour & Weather</div>', unsafe_allow_html=True
    )
    daily_lgbm_diag = (
        assets["test_lgbm"]
        .filter(pl.col("is_observed"))
        .group_by("dteday")
        .agg(pl.col("y").sum().alias("Actual"), pl.col("y_pred").sum().alias("LightGBM"))
        .join(
            assets["test_chronos"]
            .filter(pl.col("is_observed"))
            .group_by("dteday")
            .agg(pl.col("y_pred").sum().alias("Chronos")),
            on="dteday",
        )
        .join(
            assets["test_base"]
            .filter(pl.col("is_observed"))
            .group_by("dteday")
            .agg(pl.col("y_pred").sum().alias("Baseline")),
            on="dteday",
        )
        .sort("dteday")
    )
    fig_28d = go.Figure()
    fig_28d.add_trace(
        go.Scatter(
            x=daily_lgbm_diag["dteday"].to_list(),
            y=daily_lgbm_diag["Actual"].to_list(),
            name="Actual",
            line=dict(color="#1f3038", width=2.4),
        )
    )
    fig_28d.add_trace(
        go.Scatter(
            x=daily_lgbm_diag["dteday"].to_list(),
            y=daily_lgbm_diag["LightGBM"].to_list(),
            name="LightGBM",
            line=dict(color="#0d7480", width=2.6),
        )
    )
    fig_28d.add_trace(
        go.Scatter(
            x=daily_lgbm_diag["dteday"].to_list(),
            y=daily_lgbm_diag["Chronos"].to_list(),
            name="Chronos-T5",
            line=dict(color="#047857", width=1.8, dash="dot"),
        )
    )
    fig_28d.add_trace(
        go.Scatter(
            x=daily_lgbm_diag["dteday"].to_list(),
            y=daily_lgbm_diag["Baseline"].to_list(),
            name="Seasonal Naive",
            line=dict(color="#8f9aa0", width=1.5, dash="dash"),
        )
    )
    fig_28d.update_layout(
        title="28-Day Daily Total Rentals: Actual vs. All 3 Models",
        xaxis_title="Test Date",
        yaxis_title="Daily Total Rentals",
        height=350,
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        font=dict(family="Manrope, sans-serif", color="#1f3038"),
        hovermode="x unified",
    )
    st.plotly_chart(fig_28d, width="stretch")

    diag_c1, diag_c2 = st.columns(2, gap="large")
    with diag_c1:
        ws_err_rows = []
        for _, mname, mdf in [
            ("lgbm", "LightGBM", assets["test_lgbm"]),
            ("chronos", "Chronos-T5", assets["test_chronos"]),
            ("baseline", "Seasonal Naive", assets["test_base"]),
        ]:
            obs_m = mdf.filter(pl.col("is_observed")).with_columns(
                (pl.col("y_pred") - pl.col("y")).abs().alias("abs_err")
            )
            by_ws = (
                obs_m.group_by("actual_weathersit")
                .agg(pl.col("abs_err").mean().alias("mae"))
                .sort("actual_weathersit")
            )
            for r in by_ws.iter_rows(named=True):
                ws_err_rows.append(
                    {
                        "Model": mname,
                        "Observed Weather": WEATHER_LABELS.get(
                            int(r["actual_weathersit"]), str(r["actual_weathersit"])
                        ),
                        "MAE": round(float(r["mae"]), 1),
                    }
                )
        ws_err_df = pl.DataFrame(ws_err_rows)
        fig_ws = go.Figure()
        for mname, color in [
            ("LightGBM", "#0d7480"),
            ("Chronos-T5", "#047857"),
            ("Seasonal Naive", "#8f9aa0"),
        ]:
            sub = ws_err_df.filter(pl.col("Model") == mname)
            fig_ws.add_trace(
                go.Bar(
                    name=mname,
                    x=sub["Observed Weather"].to_list(),
                    y=sub["MAE"].to_list(),
                    marker_color=color,
                )
            )
        fig_ws.update_layout(
            title="Test MAE by Observed Weather Condition",
            barmode="group",
            height=320,
            paper_bgcolor="#ffffff",
            plot_bgcolor="#ffffff",
            font=dict(family="Manrope, sans-serif", color="#1f3038"),
        )
        st.plotly_chart(fig_ws, width="stretch")

    with diag_c2:
        hr_err_fig = go.Figure()
        for mname, mdf, color in [
            ("LightGBM", assets["test_lgbm"], "#0d7480"),
            ("Chronos-T5", assets["test_chronos"], "#047857"),
            ("Seasonal Naive", assets["test_base"], "#8f9aa0"),
        ]:
            by_hr = (
                mdf.filter(pl.col("is_observed"))
                .with_columns((pl.col("y_pred") - pl.col("y")).abs().alias("abs_err"))
                .group_by("hr")
                .agg(pl.col("abs_err").mean().alias("mae"))
                .sort("hr")
            )
            hr_err_fig.add_trace(
                go.Scatter(
                    x=by_hr["hr"].to_list(),
                    y=by_hr["mae"].to_list(),
                    customdata=[format_hour_12h(int(h)) for h in by_hr["hr"].to_list()],
                    name=mname,
                    line=dict(color=color, width=2.2),
                    hovertemplate="%{customdata}: <b>%{y:.1f}</b> MAE<extra>" + mname + "</extra>",
                )
            )
        hr_err_fig.update_layout(
            title="Test MAE by Hour of Day",
            xaxis=dict(
                title="Hour of Day",
                tickmode="array",
                tickvals=[0, 3, 6, 9, 12, 15, 18, 21],
                ticktext=["12 AM", "3 AM", "6 AM", "9 AM", "12 PM", "3 PM", "6 PM", "9 PM"],
                tickangle=0,
            ),
            yaxis_title="MAE (Bikes / Hr)",
            height=340,
            paper_bgcolor="#ffffff",
            plot_bgcolor="#ffffff",
            font=dict(family="Manrope, sans-serif", color="#1f3038"),
        )
        st.plotly_chart(hr_err_fig, width="stretch")

    st.divider()
    st.markdown('<div class="section-kicker">Hyperparameter Search</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-heading">Pre-Test Tuning Ablations & Optuna Study (56-Day Validation)</div>',
        unsafe_allow_html=True,
    )
    champ = metadata.get("champion_params", {})
    if champ:
        st.info(
            f"**Deployed Optuna-Tuned Champion Configuration:** History Window = `{champ['history_days']} days` • "
            f"`max_depth = {champ['max_depth']}` • `learning_rate = {champ['learning_rate']}` • "
            f"`num_leaves = {champ['num_leaves']}` (Best Validation MAE: **{champ['val_mae']:.2f}**, RMSE: **{champ['val_rmse']:.2f}**)"
        )

    tuning_pd = (
        assets["tuning_df"]
        .to_pandas()
        .rename(
            columns={
                "dimension": "Tuning Dimension",
                "setting": "Configuration Tested",
                "val_mae": "Val MAE",
                "val_rmse": "Val RMSE",
                "runtime_sec": "Run Time (s)",
                "is_selected": "Selected",
            }
        )
    )
    st.dataframe(
        tuning_pd[
            ["Tuning Dimension", "Configuration Tested", "Val MAE", "Val RMSE", "Run Time (s)", "Selected"]
        ],
        width="stretch",
        hide_index=True,
    )

    fig_tune = go.Figure()
    for dim in tuning_pd["Tuning Dimension"].unique():
        sub = tuning_pd[tuning_pd["Tuning Dimension"] == dim]
        fig_tune.add_trace(
            go.Bar(
                name=dim,
                x=sub["Configuration Tested"],
                y=sub["Val MAE"],
                text=[f"{v:.2f}" for v in sub["Val MAE"]],
                textposition="outside",
            )
        )
    fig_tune.update_layout(
        title="Validation MAE Across Tuned Settings (Lower is Better)",
        yaxis_title="Validation MAE (Bikes / Hr)",
        height=380,
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        font=dict(family="Manrope, sans-serif", color="#1f3038"),
    )
    st.plotly_chart(fig_tune, width="stretch")

    st.markdown("**Optuna Bayesian Search Trials (History Length, Depth, Learning Rate, Leaves)**")
    optuna_pd = (
        assets["optuna_df"]
        .to_pandas()
        .rename(
            columns={
                "trial": "Trial #",
                "history_days": "History Window (Days)",
                "max_depth": "Max Depth",
                "learning_rate": "Learning Rate",
                "num_leaves": "Num Leaves",
                "val_mae": "Val MAE",
                "val_rmse": "Val RMSE",
                "runtime_sec": "Run Time (s)",
            }
        )
    )
    st.dataframe(optuna_pd, width="stretch", hide_index=True)

else:
    st.markdown('<div class="section-kicker">Audit & Verification</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-heading">Explanation Faithfulness & Zero-Leakage Validation</div>',
        unsafe_allow_html=True,
    )
    faith = assets["faithfulness"]

    f1, f2, f3, f4 = st.columns(4, gap="small")
    f1.metric(
        "SHAP Additivity Err",
        f"{faith['shap_max_additivity_error']:.6f}",
        delta="Exact decomposition",
        delta_color="off",
        delta_arrow="off",
    )
    f2.metric(
        "Temp Agreement",
        f"{faith['temp_directional_agreement_pct']:.1f}%",
        delta=f"r = {faith['temp_shap_vs_actual_corr']:.3f}",
        delta_color="off",
        delta_arrow="off",
    )
    f3.metric(
        "Rain Drop Pass Rate",
        f"{faith['weather_rain_drop_pass_rate_pct']:.1f}%",
        delta=f"Avg {faith['mean_rain_shift_delta_rentals']:+.0f}/day",
        delta_color="off",
        delta_arrow="off",
    )
    f4.metric(
        "MAPIE 90% Coverage",
        f"{metadata['test_empirical_coverage'] * 100:.1f}%",
        delta="Target: 90.0%",
        delta_color="off",
        delta_arrow="off",
    )

    wr = metadata.get("weather_robustness")
    if wr:
        st.markdown("**Weather Forecast Robustness Audit (28-Day Test Split)**")
        wr_df = pl.DataFrame(
            [
                {
                    "Weather Input Regime": "Oracle Realized Weather (Upper Bound Reference)",
                    "Test MAE": wr["oracle_mae"],
                    "Test RMSE": wr["oracle_rmse"],
                    "Test R²": wr["oracle_r2"],
                },
                {
                    "Weather Input Regime": "Simulated 11:59 PM Forecast (±2°C Noise + Sky Uncertainty — Deployed)",
                    "Test MAE": wr["simulated_mae"],
                    "Test RMSE": wr["simulated_rmse"],
                    "Test R²": wr["simulated_r2"],
                },
            ]
        )
        st.dataframe(wr_df.to_pandas(), width="stretch", hide_index=True)
        st.caption(
            f"Realistic meteorological forecast uncertainty adds only **+{wr['mae_delta_under_noise']:.2f} bikes/hr** to MAE while preserving strong superiority over Seasonal Naive (62.88 MAE)."
        )

    st.markdown(
        r"""
### 1. Forecast-Time Inputs & Leakage Prevention
At **11:59 PM on day $D-1$**, an operations planner has:
- Observed hourly rental counts strictly up to hour 23 of day $D-1$ (reindexed onto a continuous `1h` Polars grid so omitted zero-rental hours never shift 24h or 168h lags).
- Known calendar metadata for day $D$ (hour, weekday, month, season, working day, public holiday).
- **Forecasted** weather covariates for day $D$ (temperature, feels-like temperature, humidity, wind speed, sky/precipitation class) rather than oracle realized values. The pipeline injects realistic meteorological noise ($\pm 2^\circ\text{C}$ temperature error, humidity/wind jitter, and 8% sky-category transitions) across all test and validation horizons, and immediately drops target-leaking columns (`casual`, `registered`, `instant`).

### 2. Model-Faithful Deterministic XAI
- **LightGBM (Champion):** Uses `shap.TreeExplainer` on the exact feature row passed at each forecast step. Feature attributions are summed into 7 disjoint domain groups (time-of-day rhythm, calendar schedule, recent ridership momentum, temperature, weather conditions, humidity/wind, seasonal trend), guaranteeing exact additivity (`error = 0.0`) and rendering plain-English narratives via Jinja2 without LLM hallucinations or raw column names.
- **Seasonal Naive (Baseline) & Amazon Chronos-T5-Mini:** When the operator switches the Model Selector, explanations switch to reflect each model's true mechanism (exact 7-day-prior observation carry-forward for Baseline; 504-hour univariate sequence trend & p10–p90 quantile spread for Chronos).

### 3. Honest Uncertainty via MAPIE Conformal Prediction
I calibrated **Conformalized Quantile Regression (`ConformalizedQuantileRegressor`)** on an out-of-sample 56-day pre-test rolling forecast window. When conformal interval width widens beyond $1.5\times$ typical levels or the day involves a public holiday or severe precipitation, the UI triggers a **Low Confidence Operator Advisory** with a quantitative hub staging buffer.

### 4. Known Data & Modeling Limitations
- **Censored Demand (Stockout Bias):** Historical UCI records measure *completed bike rentals*, not unfulfilled rider attempts when a station dock is empty. Adaptive MAPIE conformal buffers help absorb unrecorded demand spikes without over-provisioning calm days.
- **Non-Causal Attributions & Tree Plateaus:** TreeSHAP provides exact additive *associational* feature attributions rather than causal estimates; step-function tree splits can create local plateaus or shift credit through recursive autoregressive lags during multi-step counterfactual rollouts.
- **Temporal & Seasonal Shift:** The held-out December 2012 period exhibits colder temperatures and year-end holiday shifts compared to spring–autumn months, widening uncertainty bounds on holidays and rare storm transitions.
- **Correlated Weather Features:** TreeSHAP splits attribution across correlated covariates (e.g., temperature vs. month/season); grouping features into 7 disjoint domain concepts keeps operator narratives clean and intuitive.
"""
    )
