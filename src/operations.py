"""Operational fleet dispatch impact, stockout risk, and ROI simulation."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import polars as pl

# Operational unit economics assumptions (clearly documented in UI & methodology)
MISSED_RIDE_COST_USD = 3.50     # Lost revenue / rider churn penalty per unserved peak-hour bike request
REBALANCE_BIKE_COST_USD = 0.85  # Truck staging / handling cost per pre-positioned buffer bike


def compute_operations_impact(
    test_lgbm: pl.DataFrame,
    test_chronos: pl.DataFrame,
    test_base: pl.DataFrame,
    daily_summary: pl.DataFrame,
) -> pl.DataFrame:
    """Quantify business & fleet-dispatch KPIs across all 3 models over the 28-day test split.

    Evaluates peak-hour stockout risk (actual > provisioned bikes), unmet peak rides,
    and net operational cost relative to an unbuffered Seasonal Naive baseline.
    """
    buffer_map = {
        r["dteday"]: float(r["recommended_buffer_bikes"])
        for r in daily_summary.select(["dteday", "recommended_buffer_bikes"]).iter_rows(named=True)
    }

    rows: List[Dict[str, Any]] = []
    for key, name, df, uses_conformal_buffer in [
        ("lgbm", "LightGBM + MAPIE Conformal Buffer", test_lgbm, True),
        ("chronos", "Amazon Chronos-T5-Mini (Unbuffered)", test_chronos, False),
        ("baseline", "Seasonal Naive Baseline (Unbuffered)", test_base, False),
    ]:
        obs = df.filter(pl.col("is_observed")).sort("ds")
        peak_obs = obs.filter(pl.col("hr").is_in([7, 8, 9, 16, 17, 18, 19]))

        y_true = peak_obs["y"].to_numpy()
        y_pred = peak_obs["y_pred"].to_numpy()
        dtedays = peak_obs["dteday"].to_list()

        # Provisioned capacity = point forecast + adaptive MAPIE buffer (when enabled)
        buffers = np.array(
            [buffer_map.get(d, 0.0) if uses_conformal_buffer else 0.0 for d in dtedays],
            dtype=np.float64,
        )
        provisioned = y_pred + buffers

        unmet_rides = np.maximum(0.0, y_true - provisioned)
        stockout_hours = int(np.sum(unmet_rides > 15.0))  # >15 unserved bikes in a peak hour
        total_unmet_rides = float(np.sum(unmet_rides))

        # Daily buffer staging cost (1 buffer staging per day)
        total_staged_buffer = float(sum(buffer_map.values())) if uses_conformal_buffer else 0.0
        unmet_penalty = total_unmet_rides * MISSED_RIDE_COST_USD
        staging_cost = total_staged_buffer * REBALANCE_BIKE_COST_USD
        total_ops_cost = unmet_penalty + staging_cost

        rows.append(
            {
                "model_key": key,
                "approach": name,
                "peak_stockout_hours": stockout_hours,
                "unmet_peak_rides": int(round(total_unmet_rides)),
                "staged_buffer_bikes_28d": int(round(total_staged_buffer)),
                "missed_ride_cost_usd": round(unmet_penalty, 2),
                "buffer_staging_cost_usd": round(staging_cost, 2),
                "total_ops_cost_usd": round(total_ops_cost, 2),
            }
        )

    out_df = pl.DataFrame(rows)
    base_unmet = float(
        out_df.filter(pl.col("model_key") == "baseline")["unmet_peak_rides"][0]
    )
    base_cost = float(
        out_df.filter(pl.col("model_key") == "baseline")["total_ops_cost_usd"][0]
    )

    return out_df.with_columns(
        (
            100.0
            * (base_unmet - pl.col("unmet_peak_rides"))
            / max(1.0, base_unmet)
        )
        .round(1)
        .alias("unmet_reduction_vs_baseline_pct"),
        (base_cost - pl.col("total_ops_cost_usd"))
        .round(2)
        .alias("net_savings_vs_baseline_usd"),
    )
