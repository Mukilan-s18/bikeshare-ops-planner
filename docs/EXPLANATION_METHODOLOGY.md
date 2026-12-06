# Explanation Method, Uncertainty Calibration, and Validation

**Project:** Bike-Share Demand Planner with Explainable Forecasts  
**Scope:** Standalone one-page write-up of the deterministic XAI layer, conformal uncertainty protocol, limitations, and empirical validation.

---

## 1. Explanation Method (Deterministic & Model-Faithful)

Rather than prompting an LLM—which adds latency and risks ungrounded hallucinations—I implemented a deterministic `ExplainabilityEngine` (`src/explainability.py`) backed directly by each model's internal computations:

1. **Champion Model (Daily-Refit Optuna LightGBM via Nixtla `mlforecast`):**
   - At every recursive 24-hour forecast step, I capture the exact feature row $x_t$ passed to that day's refitted `LGBMRegressor` and compute exact **TreeSHAP** values via `shap.TreeExplainer`.
   - Because SHAP is additive ($\hat{y}_t = \phi_0 + \sum_j \phi_{j,t}$), I partition all model features into **7 disjoint operational driver groups**: *time-of-day rhythm*, *calendar schedule (workday/weekend/holiday)*, *recent ridership momentum & weekly level*, *forecasted temperature*, *forecasted weather conditions*, *forecasted humidity & wind*, and *seasonal/yearly trend*.
   - Summing daily contributions across all 24 hours explains day-level variance relative to both the model's baseline and recent comparable workdays/weekends. For the **Top 3 Peak Hours**, Jinja2 templates translate positive and negative group attributions into plain English (zero raw column identifiers like `hum` or `lag_168` ever appear).
2. **Seasonal Naive Baseline & Amazon Chronos-T5-Mini:**
   - Switching the Model Selector dynamically switches the explanation generator so the text always matches the active model's true mechanism: **Seasonal Naive** cites the exact observed count from 168 hours prior, while **Chronos-T5-Mini** explains its 504-hour univariate sequence trend (recent 7-day vs. 21-day pace) and native 80% quantile spread (`p10`–`p90`).

## 2. Honest Uncertainty & Forecast-Time Leakage Prevention

- **Zero-Leakage Forecast Inputs:** At 11:59 PM on day $D-1$, only historical rentals up to hour 23 of $D-1$, known calendar flags for day $D$, and **simulated weather forecasts** ($\pm 2^\circ\text{C}$ Gaussian temperature error, humidity/wind noise, and 8% sky-category transitions) are supplied. Target-leaking columns (`casual`, `registered`, `instant`) are dropped at ingestion, and omitted zero-rental hours in `hour.csv` are aligned on a strict `1h` Polars grid so 24h and 168h lags never drift.
- **MAPIE Conformal Prediction:** Three LightGBM quantile estimators ($\alpha \in \{0.05, 0.50, 0.95\}$) are wrapped in MAPIE's `ConformalizedQuantileRegressor` and calibrated on an out-of-sample 56-day pre-test rolling window. Paired with daily `(D-1) 23:00` refit forecasts, the 90% conformal bands achieve **94.0% empirical coverage** across the 28-day holdout. When conformal width widens beyond $1.5\times$ typical levels or the day involves a public holiday or severe precipitation, the UI triggers a **Low Confidence Operator Advisory** with a quantitative hub staging buffer.

## 3. Empirical Validation of Explanations

I validated explanation faithfulness mathematically and empirically across all 28 test days (`validate_explanation_faithfulness` + interactive What-If Lab):
1. **Mathematical Additivity:** Across all 672 test-period hours, max reconstruction error $|\phi_0 + \sum_g \phi_{g,t} - \hat{y}_t| = \mathbf{0.000000}$ against each day's exact refitted estimator.
2. **28-Day Counterfactual Perturbation Audit:** Perturbing forecasted temperature by $+8^\circ\text{C}$ yielded **100.0% directional agreement** between SHAP temperature attribution changes and actual model output shifts ($r = 0.664$). Shifting clear/mist days to Light Rain/Snow (`weathersit=3`) reduced predicted demand on **100.0% (27/27)** tested days (mean drop of **-1,417.8 rentals/day**). Operators can reproduce these checks live in the app's **What-If Validation Lab**.

## 4. Known Limitations

- **Non-Causal Attributions & Tree Plateaus:** TreeSHAP computes exact *associational* feature attributions rather than causal estimates; decision-tree step thresholds can create local flat plateaus or shift attribution through recursive autoregressive lags (`lag_1`) during multi-step counterfactual rollouts.
- **Censored Demand & City-Wide Scope:** UCI `hour.csv` records *completed* city-wide aggregate rentals rather than station-level dock counts or unfulfilled demand. Staging adaptive MAPIE hub buffers mitigates stockout risk during peak waves, though per-station routing requires dock-level telemetry.
- **Temporal Distribution Shift & Missing Hours:** The held-out December 2012 period (`28` days = `672` hourly slots, with `670` observed rows due to `2` genuine missing UCI hours on `2012-12-24` and `2012-12-25`) is colder and includes year-end holidays underrepresented in training (`weathersit=4` is `< 0.1%` of rows). Continuous `1h` Polars grid alignment preserves exact `24h`/`168h` lags while scoring strictly on observed hours.
- **Correlated Exogenous Covariates & Forecast Coupling:** Grouping correlated weather/calendar features mitigates SHAP credit-splitting; operational deployment should replace simulated forecast noise with live NWP hourly forecast ensembles (e.g., NOAA/ECMWF) at 11:59 PM.
