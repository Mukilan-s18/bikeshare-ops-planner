"""Deterministic XAI Translation Engine (SHAP TreeExplainer + Faithful Baseline & Chronos Explainers + What-If & Faithfulness Validation)."""

from __future__ import annotations

import re
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

import numpy as np
import polars as pl
import shap
from jinja2 import Template

from src.config import (
    HUM_SCALE_PCT,
    TEMP_SCALE_C,
    WEATHER_LABELS,
    WEEKDAY_NAMES,
    WIND_SCALE_KMH,
)
from src.data_pipeline import to_mlforecast_df
from src.uncertainty import ConformalIntervalBundle, assess_day_uncertainty, predict_conformal_intervals

# Disjoint mapping from every MLForecast feature name to an operator-friendly domain group
FEATURE_GROUP_LABELS = {
    "time_of_day": "time-of-day commuter & activity rhythm",
    "schedule": "calendar schedule (workday vs. weekend/holiday)",
    "momentum": "recent ridership momentum & weekly demand level",
    "temperature": "forecasted temperature",
    "weather": "forecasted weather conditions",
    "humidity_wind": "forecasted humidity & wind",
    "season_year": "seasonal & year-over-year ridership trend",
}

RAW_FORBIDDEN_TOKENS = {
    "hum",
    "atemp",
    "weathersit",
    "workingday",
    "windspeed",
    "lag1",
    "lag2",
    "lag3",
    "lag24",
    "lag48",
    "lag168",
    "cnt",
    "dteday",
    "mnth",
    "yr",
}

DAY_TEMPLATE = Template(
    "{{ day_name }} ({{ dteday }}) is expected to see **{{ total_pred | int }} total bike rentals**, "
    "which is **{{ abs_diff }} rentals ({{ pct_diff }}%) {{ direction }}** than the model's typical "
    "daily baseline ({{ baseline_total | int }} rentals){% if comparable_avg %} and {{ comp_abs_diff }} "
    "{{ comp_dir }} than a typical recent {{ day_type_label }} ({{ comparable_avg | int }} rentals){% endif %}. "
    "The main positive drivers are {{ pos_text }}. "
    "{% if neg_text %}Conversely, {{ neg_text }} {{ neg_verb }} pulling demand down.{% endif %}"
)

PEAK_TEMPLATE = Template(
    "At **{{ hour_label }}**, the model expects **{{ pred | int }} rentals** "
    "{% if comp_hr_avg is not none %}"
    "(about **{{ comp_hr_abs }} {{ comp_hr_dir }}** than a typical {{ day_name }} at {{ hour_label }} [{{ comp_hr_avg | int }}], "
    "and {{ abs_diff }} {{ direction }} than the overall hourly model baseline of {{ base_val | int }}). "
    "{% else %}"
    "({{ abs_diff }} {{ direction }} than a typical hour baseline of {{ base_val | int }}). "
    "{% endif %}"
    "{% if pos_text %}Demand is pushed higher by {{ pos_text }}. {% endif %}"
    "{% if neg_text %}However, {{ neg_text }} {{ neg_verb }} tempering demand.{% endif %}"
)


def map_feature_to_group(feature_name: str) -> str:
    """Map every exact MLForecast feature name to one of 7 disjoint operator-facing domain groups."""
    if feature_name == "hour" or feature_name == "hr":
        return "time_of_day"
    if feature_name in ("workingday", "weekday", "holiday"):
        return "schedule"
    if feature_name.startswith("lag") or feature_name.startswith("rolling_"):
        return "momentum"
    if feature_name in ("temp", "atemp"):
        return "temperature"
    if feature_name == "weathersit":
        return "weather"
    if feature_name in ("hum", "windspeed"):
        return "humidity_wind"
    if feature_name in ("season", "yr", "mnth"):
        return "season_year"
    return "season_year"


def format_hour_12h(hr: int) -> str:
    if hr == 0:
        return "12:00 AM"
    if hr < 12:
        return f"{hr}:00 AM"
    if hr == 12:
        return "12:00 PM"
    return f"{hr - 12}:00 PM"


def _format_driver_phrase(group_key: str, val: float, row_ctx: Dict[str, Any]) -> str:
    """Create a rich, plain-language quantified phrase for a domain driver group."""
    sign = "+" if val >= 0 else "-"
    qty = f"{sign}{abs(int(round(val)))} rentals"
    hr = int(row_ctx.get("hr", 12))
    is_work = int(row_ctx.get("workingday", 1)) == 1
    is_hol = int(row_ctx.get("holiday", 0)) == 1
    temp_c = float(row_ctx.get("temp", 0.3)) * TEMP_SCALE_C
    ws = int(row_ctx.get("weathersit", 1))
    ws_label = WEATHER_LABELS.get(ws, "current weather").lower()
    hum_pct = int(round(float(row_ctx.get("hum", 0.6)) * HUM_SCALE_PCT))
    wind_kmh = int(round(float(row_ctx.get("windspeed", 0.15)) * WIND_SCALE_KMH))

    if group_key == "time_of_day":
        if 7 <= hr <= 9 and is_work:
            desc = "morning commute hour"
        elif 16 <= hr <= 19 and is_work:
            desc = "evening rush hour"
        elif 11 <= hr <= 16 and not is_work:
            desc = "midday leisure riding hours"
        elif hr <= 5 or hr >= 22:
            desc = "late-night / early-morning quiet hours"
        else:
            desc = "active daytime travel hours"
        return f"**{desc}** ({qty})"
    if group_key == "schedule":
        if is_hol:
            desc = "public holiday schedule"
        elif is_work:
            desc = "workday commuter schedule"
        else:
            desc = "weekend schedule"
        return f"**{desc}** ({qty})"
    if group_key == "momentum":
        return f"**recent ridership momentum & weekly demand level** ({qty})"
    if group_key == "temperature":
        return f"**forecasted temperature ({temp_c:.0f}°C)** ({qty})"
    if group_key == "weather":
        return f"**forecasted {ws_label}** ({qty})"
    if group_key == "humidity_wind":
        return f"**forecasted humidity ({hum_pct}%) & wind ({wind_kmh} km/h)** ({qty})"
    return f"**seasonal & yearly ridership trend** ({qty})"


def _join_phrases(phrases: List[str]) -> str:
    if not phrases:
        return ""
    if len(phrases) == 1:
        return phrases[0]
    if len(phrases) == 2:
        return f"{phrases[0]} and {phrases[1]}"
    return ", ".join(phrases[:-1]) + f", and {phrases[-1]}"


def contains_raw_feature_names(text: str) -> List[str]:
    """Audit helper ensuring no raw dataset/feature column names leak into operator prose."""
    tokens = set(re.findall(r"\b[a-zA-Z_][a-zA-Z0-9_]*\b", text))
    found = sorted(t for t in tokens if t in RAW_FORBIDDEN_TOKENS or t.startswith("rolling_"))
    return found


class ExplainabilityEngine:
    """Deterministic, model-faithful translation engine converting model internals into plain English."""

    def __init__(self, lgbm_model: Any, feature_names: List[str]):
        self.lgbm_model = lgbm_model
        self.feature_names = list(feature_names)
        self.feature_groups = [map_feature_to_group(f) for f in self.feature_names]
        self.explainer = shap.TreeExplainer(self.lgbm_model)
        expected = self.explainer.expected_value
        self.base_value = float(np.asarray(expected).ravel()[0])

    def compute_shap_table(self, X_df: pl.DataFrame) -> pl.DataFrame:
        """Compute exact TreeSHAP values and aggregated domain-group attributions for X_df."""
        X_pd = X_df.select(self.feature_names).to_pandas()
        X_mat = X_pd.to_numpy()
        shap_vals = np.asarray(self.explainer.shap_values(X_mat))
        raw_preds = self.lgbm_model.predict(X_pd)

        # Aggregate exact SHAP values into the 7 disjoint domain groups
        group_sums: Dict[str, np.ndarray] = {
            g: np.zeros(X_mat.shape[0], dtype=np.float64)
            for g in FEATURE_GROUP_LABELS
        }
        for j, grp in enumerate(self.feature_groups):
            group_sums[grp] += shap_vals[:, j]

        out_cols: Dict[str, Any] = {
            "ds": X_df["ds"],
            "dteday": X_df["dteday"],
            "shap_base_value": np.full(X_mat.shape[0], self.base_value, dtype=np.float64),
            "shap_raw_pred": raw_preds.astype(np.float64),
        }
        for grp, arr in group_sums.items():
            out_cols[f"shap_grp_{grp}"] = arr

        return pl.DataFrame(out_cols)

    @staticmethod
    def explain_lgbm_day(
        day_rows: pl.DataFrame,
        comparable_workday_avg: float,
        comparable_nonwork_avg: float,
        comparable_hourly_avgs: Optional[Dict[str, float]] = None,
    ) -> Dict[str, Any]:
        """Generate faithful day-level, top-3 peak-hour, and operator action text for LightGBM."""
        dteday = str(day_rows["dteday"][0])
        weekday_idx = int(day_rows["weekday"][0])
        day_name = WEEKDAY_NAMES.get(weekday_idx, "Day")
        is_workday = int(day_rows["workingday"][0]) == 1
        is_holiday = int(day_rows["holiday"][0]) == 1

        total_pred = float(day_rows["y_pred"].sum())
        base_hourly = float(day_rows["shap_base_value"][0])
        baseline_total = base_hourly * day_rows.height

        comparable_avg = comparable_workday_avg if is_workday else comparable_nonwork_avg
        day_type_label = "holiday" if is_holiday else ("workday" if is_workday else "weekend day")

        grp_totals: Dict[str, float] = {}
        for grp in FEATURE_GROUP_LABELS:
            grp_totals[grp] = float(day_rows[f"shap_grp_{grp}"].sum())

        # Mean daily context for phrasing
        mean_ctx = {
            "hr": 12,
            "workingday": int(day_rows["workingday"][0]),
            "holiday": int(day_rows["holiday"][0]),
            "temp": float(day_rows["temp"].mean()),
            "weathersit": int(round(float(day_rows["weathersit"].mean()))),
            "hum": float(day_rows["hum"].mean()),
            "windspeed": float(day_rows["windspeed"].mean()),
        }

        pos_groups = sorted(
            [(k, v) for k, v in grp_totals.items() if v >= 15.0],
            key=lambda x: x[1],
            reverse=True,
        )[:3]
        neg_groups = sorted(
            [(k, v) for k, v in grp_totals.items() if v <= -15.0],
            key=lambda x: x[1],
        )[:3]

        pos_phrases = [_format_driver_phrase(k, v, mean_ctx) for k, v in pos_groups]
        neg_phrases = [_format_driver_phrase(k, v, mean_ctx) for k, v in neg_groups]

        diff = total_pred - baseline_total
        pct_diff = abs(int(round(100.0 * diff / max(1.0, baseline_total))))
        comp_diff = total_pred - comparable_avg

        day_text = DAY_TEMPLATE.render(
            day_name=day_name,
            dteday=dteday,
            total_pred=round(total_pred),
            abs_diff=abs(int(round(diff))),
            pct_diff=pct_diff,
            direction="higher" if diff >= 0 else "lower",
            baseline_total=round(baseline_total),
            comparable_avg=round(comparable_avg),
            comp_abs_diff=f"{abs(int(round(comp_diff)))} rentals",
            comp_dir="higher" if comp_diff >= 0 else "lower",
            day_type_label=day_type_label,
            pos_text=_join_phrases(pos_phrases) or "typical hourly ridership patterns",
            neg_text=_join_phrases(neg_phrases),
            neg_verb="is" if len(neg_phrases) == 1 else "are",
        )

        # Top 3 Peak Hours
        top3 = day_rows.sort("y_pred", descending=True).head(3)
        peak_cards: List[Dict[str, Any]] = []
        for row in top3.iter_rows(named=True):
            hr = int(row["hr"])
            pred = float(row["y_pred"])
            base_val = float(row["shap_base_value"])
            hr_diff = pred - base_val
            hr_grp = {g: float(row[f"shap_grp_{g}"]) for g in FEATURE_GROUP_LABELS}

            h_pos = sorted(
                [(k, v) for k, v in hr_grp.items() if v >= 3.0],
                key=lambda x: x[1],
                reverse=True,
            )[:3]
            h_neg = sorted(
                [(k, v) for k, v in hr_grp.items() if v <= -3.0],
                key=lambda x: x[1],
            )[:2]

            h_pos_str = _join_phrases([_format_driver_phrase(k, v, row) for k, v in h_pos])
            h_neg_str = _join_phrases([_format_driver_phrase(k, v, row) for k, v in h_neg])

            comp_hr_avg = None
            comp_hr_abs = 0
            comp_hr_dir = "more"
            if comparable_hourly_avgs:
                key = f"{weekday_idx}_{hr}"
                if key in comparable_hourly_avgs:
                    comp_hr_avg = float(comparable_hourly_avgs[key])
                    c_diff = pred - comp_hr_avg
                    comp_hr_abs = abs(int(round(c_diff)))
                    comp_hr_dir = "more" if c_diff >= 0 else "fewer"

            peak_text = PEAK_TEMPLATE.render(
                hour_label=format_hour_12h(hr),
                day_name=day_name,
                pred=round(pred),
                abs_diff=abs(int(round(hr_diff))),
                direction="more" if hr_diff >= 0 else "fewer",
                base_val=round(base_val),
                comp_hr_avg=round(comp_hr_avg) if comp_hr_avg is not None else None,
                comp_hr_abs=comp_hr_abs,
                comp_hr_dir=comp_hr_dir,
                pos_text=h_pos_str,
                neg_text=h_neg_str,
                neg_verb="is" if len(h_neg) == 1 else "are",
            )
            peak_cards.append(
                {
                    "hr": hr,
                    "hour_label": format_hour_12h(hr),
                    "expected_rentals": int(round(pred)),
                    "ci_lower": int(round(row.get("ci_lower", pred))),
                    "ci_upper": int(round(row.get("ci_upper", pred))),
                    "explanation": peak_text.strip(),
                    "top_drivers": hr_grp,
                }
            )

        rebalance_rec = _build_operator_recommendation(peak_cards, day_rows)
        return {
            "day_explanation": day_text.strip(),
            "peak_explanations": peak_cards,
            "operator_recommendation": rebalance_rec,
            "driver_totals": grp_totals,
        }

    @staticmethod
    def explain_baseline_day(day_rows: pl.DataFrame) -> Dict[str, Any]:
        """Faithful explanation derived directly from Seasonal Naive (same hour 7 days ago)."""
        dteday = str(day_rows["dteday"][0])
        weekday_idx = int(day_rows["weekday"][0])
        day_name = WEEKDAY_NAMES.get(weekday_idx, "Day")
        total_pred = float(day_rows["y_pred"].sum())
        ref_dt = (datetime.strptime(dteday, "%Y-%m-%d") - timedelta(days=7)).strftime("%Y-%m-%d")

        day_text = (
            f"The **Seasonal Naive baseline** expects **{int(round(total_pred))} total rentals** for "
            f"{day_name} ({dteday}) solely because there were {int(round(total_pred))} rentals on last "
            f"{day_name} ({ref_dt}) exactly one week ago. It completely ignores today's weather forecast, "
            f"temperature, and holiday status."
        )

        top3 = day_rows.sort("y_pred", descending=True).head(3)
        peak_cards: List[Dict[str, Any]] = []
        for row in top3.iter_rows(named=True):
            hr = int(row["hr"])
            pred = float(row["y_pred"])
            peak_text = (
                f"This model expects **{int(round(pred))} rentals** at **{format_hour_12h(hr)}** solely because "
                f"there were {int(round(pred))} rentals at {format_hour_12h(hr)} exactly one week ago ({ref_dt}). "
                f"It completely ignores today's weather or holiday status."
            )
            peak_cards.append(
                {
                    "hr": hr,
                    "hour_label": format_hour_12h(hr),
                    "expected_rentals": int(round(pred)),
                    "ci_lower": int(round(pred)),
                    "ci_upper": int(round(pred)),
                    "explanation": peak_text,
                    "top_drivers": {"same_hour_last_week": pred},
                }
            )

        rebalance_rec = _build_operator_recommendation(peak_cards, day_rows)
        return {
            "day_explanation": day_text,
            "peak_explanations": peak_cards,
            "operator_recommendation": rebalance_rec,
            "driver_totals": {"same_hour_last_week": total_pred},
        }

    @staticmethod
    def explain_chronos_day(day_rows: pl.DataFrame) -> Dict[str, Any]:
        """Faithful explanation derived directly from Amazon Chronos-T5-Mini's 504h univariate context."""
        dteday = str(day_rows["dteday"][0])
        weekday_idx = int(day_rows["weekday"][0])
        day_name = WEEKDAY_NAMES.get(weekday_idx, "Day")
        total_pred = float(day_rows["y_pred"].sum())
        p10_total = int(round(float(day_rows["chronos_p10"].sum())))
        p90_total = int(round(float(day_rows["chronos_p90"].sum())))
        mean_7d = float(day_rows["ctx_7d_mean"][0])
        mean_21d = float(day_rows["ctx_21d_mean"][0])
        trend_pct = int(round((float(day_rows["ctx_trend_ratio"][0]) - 1.0) * 100))
        trend_dir = "upward" if trend_pct >= 0 else "downward"

        day_text = (
            f"**Amazon Chronos-T5-Mini** forecasts **{int(round(total_pred))} total rentals** for {day_name} ({dteday}) "
            f"(zero-shot probabilistic 80% range: {p10_total}–{p90_total} rentals) purely from the preceding 21 days "
            f"of hourly demand tokens. In that context window, the most recent 7-day pace ({mean_7d:.0f} bikes/hr) shows a "
            f"**{abs(trend_pct)}% {trend_dir} shift** relative to the prior two weeks ({mean_21d:.0f} bikes/hr average). "
            f"Note that Chronos is univariate and does not read tomorrow's weather forecast or holiday flags."
        )

        top3 = day_rows.sort("y_pred", descending=True).head(3)
        peak_cards: List[Dict[str, Any]] = []
        for row in top3.iter_rows(named=True):
            hr = int(row["hr"])
            pred = float(row["y_pred"])
            p10 = int(round(float(row["chronos_p10"])))
            p90 = int(round(float(row["chronos_p90"])))
            last_wk = int(round(float(row["ctx_same_hr_last_week"])))
            diff_wk = int(round(pred - last_wk))
            diff_str = f"+{diff_wk}" if diff_wk >= 0 else f"{diff_wk}"
            peak_text = (
                f"At **{format_hour_12h(hr)}**, Chronos projects **{int(round(pred))} rentals** "
                f"(80% sequence band: {p10}–{p90}), driven by the repeating diurnal curve in its 21-day history "
                f"and shifted **{diff_str} rentals** vs. last week's same-hour level ({last_wk}) due to recent 7-day momentum."
            )
            peak_cards.append(
                {
                    "hr": hr,
                    "hour_label": format_hour_12h(hr),
                    "expected_rentals": int(round(pred)),
                    "ci_lower": p10,
                    "ci_upper": p90,
                    "explanation": peak_text,
                    "top_drivers": {"sequence_context": pred},
                }
            )

        rebalance_rec = _build_operator_recommendation(peak_cards, day_rows)
        return {
            "day_explanation": day_text,
            "peak_explanations": peak_cards,
            "operator_recommendation": rebalance_rec,
            "driver_totals": {"sequence_context": total_pred},
        }


def _build_operator_recommendation(
    peak_cards: List[Dict[str, Any]], day_rows: pl.DataFrame
) -> str:
    """Create actionable, time-specific rebalancing instructions for operations crews."""
    if not peak_cards:
        return "Maintain standard baseline distribution across stations."
    sorted_peaks = sorted(peak_cards, key=lambda c: c["hr"])
    first_peak = sorted_peaks[0]
    prep_hr = max(0, first_peak["hr"] - 1)
    max_peak = max(peak_cards, key=lambda c: c["expected_rentals"])

    is_work = int(day_rows["workingday"][0]) == 1
    max_ws = int(day_rows["weathersit"].max())
    if is_work:
        strategy = (
            f"Complete residential-to-transit rebalancing by **{format_hour_12h(prep_hr)}** ahead of the "
            f"**{first_peak['hour_label']}** wave (~{first_peak['expected_rentals']} bikes/hr), then rotate "
            f"crews to downtown/office docks before the **{max_peak['hour_label']}** peak (~{max_peak['expected_rentals']} bikes/hr)."
        )
    else:
        strategy = (
            f"Stage bikes at parks, waterfronts, and recreational hubs by **{format_hour_12h(prep_hr)}** "
            f"to cover peak midday demand around **{max_peak['hour_label']}** (~{max_peak['expected_rentals']} bikes/hr)."
        )
    if max_ws >= 3:
        strategy += " Prioritize covered docks and monitor real-time trip drops during forecasted precipitation."
    return strategy


def build_dispatch_schedule(
    peak_cards: List[Dict[str, Any]],
    day_rows: pl.DataFrame,
    buffer_bikes: int = 0,
) -> List[Dict[str, Any]]:
    """Build a structured 3-shift operational dispatch schedule for fleet crews."""
    if not peak_cards:
        return []
    is_work = int(day_rows["workingday"][0]) == 1
    is_holiday = int(day_rows["holiday"][0]) == 1
    max_ws = int(day_rows["weathersit"].max())
    sorted_peaks = sorted(peak_cards, key=lambda c: c["hr"])

    if is_work and not is_holiday:
        morning_peaks = [c for c in sorted_peaks if c["hr"] <= 11]
        evening_peaks = [c for c in sorted_peaks if c["hr"] >= 15]
        am_target = morning_peaks[0] if morning_peaks else sorted_peaks[0]
        pm_target = evening_peaks[-1] if evening_peaks else sorted_peaks[-1]
        shifts = [
            {
                "Shift Window": f"{format_hour_12h(max(0, am_target['hr'] - 2))} – {format_hour_12h(max(0, am_target['hr'] - 1))}",
                "Operation": "Pre-Morning Commute Staging",
                "Target Zone": "Residential Hubs → Transit Corridors",
                "Target Volume": f"~{am_target['expected_rentals']} bikes/hr at {am_target['hour_label']}",
            },
            {
                "Shift Window": "12:00 PM – 2:00 PM",
                "Operation": "Midday Dock Balancing",
                "Target Zone": "Clear saturated office docks & restock core",
                "Target Volume": "Maintain 40–60% dock fill",
            },
            {
                "Shift Window": f"{format_hour_12h(max(0, pm_target['hr'] - 2))} – {format_hour_12h(max(0, pm_target['hr'] - 1))}",
                "Operation": "Pre-Evening Rush Rotation",
                "Target Zone": "Downtown / Office Docks → Rail & Residential",
                "Target Volume": f"~{pm_target['expected_rentals']} bikes/hr at {pm_target['hour_label']}",
            },
        ]
    else:
        top_p = max(peak_cards, key=lambda c: c["expected_rentals"])
        shifts = [
            {
                "Shift Window": f"{format_hour_12h(max(0, top_p['hr'] - 2))} – {format_hour_12h(max(0, top_p['hr'] - 1))}",
                "Operation": "Pre-Peak Leisure Staging",
                "Target Zone": "Parks, Waterfronts & Cultural Corridors",
                "Target Volume": f"~{top_p['expected_rentals']} bikes/hr at {top_p['hour_label']}",
            },
            {
                "Shift Window": f"{format_hour_12h(min(23, top_p['hr'] + 1))} – {format_hour_12h(min(23, top_p['hr'] + 3))}",
                "Operation": "Return-Wave Clearance",
                "Target Zone": "High-density trailheads & tourist docks",
                "Target Volume": "Prevent dock overflow after midday peak",
            },
        ]

    if buffer_bikes > 0:
        note = "Covered hubs prioritized (rain/snow)" if max_ws >= 3 else "Central transit hubs"
        shifts.append(
            {
                "Shift Window": "All-Day Contingency",
                "Operation": "Conformal Uncertainty Reserve",
                "Target Zone": note,
                "Target Volume": f"+{buffer_bikes} unallocated buffer bikes",
            }
        )
    return shifts


def diagnose_forecast_error(
    fcst: Any,
    full_df: pl.DataFrame,
    day_df: pl.DataFrame,
    dteday: str,
    model_key: str,
) -> Dict[str, Any]:
    """Post-hoc error decomposition explaining why predicted vs. actual diverged on a test day."""
    obs_day = day_df.filter(pl.col("is_observed")).sort("ds")
    actual_total = float(obs_day["y"].sum())
    pred_total = float(obs_day["y_pred"].sum())
    total_err = pred_total - actual_total
    day_mae = float(np.mean(np.abs(obs_day["y_pred"].to_numpy() - obs_day["y"].to_numpy())))

    # Single largest hourly miss
    err_df = obs_day.with_columns((pl.col("y_pred") - pl.col("y")).alias("err")).with_columns(
        pl.col("err").abs().alias("abs_err")
    )
    worst_row = err_df.sort("abs_err", descending=True).head(1).to_dicts()[0]
    worst_hr_label = format_hour_12h(int(worst_row["hr"]))
    worst_pred = int(round(float(worst_row["y_pred"])))
    worst_act = int(round(float(worst_row["y"])))

    fc_temp_c = float(day_df["temp"].mean()) * TEMP_SCALE_C
    act_temp_c = float(day_df["actual_temp"].mean()) * TEMP_SCALE_C
    temp_miss_c = fc_temp_c - act_temp_c
    fc_ws_max = int(day_df["weathersit"].max())
    act_ws_max = int(day_df["actual_weathersit"].max())
    is_holiday = int(day_df["holiday"].max()) == 1

    if model_key == "lgbm":
        day_start = datetime.strptime(dteday, "%Y-%m-%d")
        hist_df = to_mlforecast_df(full_df.filter(pl.col("ds") < day_start), include_target=True)
        oracle_day = day_df.sort("ds").with_columns(
            pl.col("actual_temp").alias("temp"),
            pl.col("actual_weathersit").alias("weathersit"),
        )
        oracle_preds = fcst.predict(
            h=oracle_day.height,
            new_df=hist_df,
            X_df=to_mlforecast_df(oracle_day, include_target=False),
        )
        oracle_obs = (
            oracle_day.with_columns(pl.Series("oracle_pred", np.clip(oracle_preds["lgbm"].to_numpy(), 0.0, None)))
            .filter(pl.col("is_observed"))
        )
        oracle_total = float(oracle_obs["oracle_pred"].sum())
        weather_miss_effect = pred_total - oracle_total
        residual_effect = oracle_total - actual_total

        parts = []
        if abs(weather_miss_effect) >= 40:
            parts.append(
                f"**Meteorological forecast miss** accounted for **{weather_miss_effect:+.0f} bikes** "
                f"(forecasted avg {fc_temp_c:.1f}°C / {WEATHER_LABELS.get(fc_ws_max, '')} vs. "
                f"realized {act_temp_c:.1f}°C / {WEATHER_LABELS.get(act_ws_max, '')})."
            )
        else:
            parts.append(
                f"Meteorological forecast noise was minor (**{weather_miss_effect:+.0f} bikes**, "
                f"temp error {temp_miss_c:+.1f}°C)."
            )

        if is_holiday and abs(residual_effect) >= 150:
            parts.append(
                f"The remaining **{residual_effect:+.0f} bikes** residual reflects **rare public-holiday behavior** "
                f"(only a handful of matching winter holidays exist in 2011–2012 training history)."
            )
        elif act_ws_max >= 3 and abs(residual_effect) >= 150:
            parts.append(
                f"The remaining **{residual_effect:+.0f} bikes** residual reflects **steep commuter drop-off during observed precipitation**."
            )
        else:
            parts.append(
                f"Remaining model/behavioral residual across 24 hours: **{residual_effect:+.0f} bikes** (Day MAE: {day_mae:.1f} bikes/hr)."
            )

        parts.append(
            f"Largest single-hour miss occurred at **{worst_hr_label}** (predicted {worst_pred:,} vs. actual {worst_act:,})."
        )
        return {
            "total_error_bikes": round(total_err, 1),
            "day_mae": round(day_mae, 2),
            "weather_miss_bikes": round(weather_miss_effect, 1),
            "residual_bikes": round(residual_effect, 1),
            "worst_hour": worst_hr_label,
            "diagnosis_text": " ".join(parts),
        }

    # Baseline or Chronos post-hoc diagnosis
    missing_reason = (
        "last week's exact ridership carried forward despite today's weather/holiday shift"
        if model_key == "baseline"
        else "univariate 21-day context without weather or holiday covariates"
    )
    diag = (
        f"Total daily error: **{total_err:+.0f} bikes** (Day MAE: {day_mae:.1f} bikes/hr). "
        f"This miss stems primarily from {missing_reason}. "
        f"Largest single-hour miss occurred at **{worst_hr_label}** (predicted {worst_pred:,} vs. actual {worst_act:,})."
    )
    return {
        "total_error_bikes": round(total_err, 1),
        "day_mae": round(day_mae, 2),
        "weather_miss_bikes": 0.0,
        "residual_bikes": round(total_err, 1),
        "worst_hour": worst_hr_label,
        "diagnosis_text": diag,
    }

