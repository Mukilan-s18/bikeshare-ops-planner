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

