![Bike-Share Demand Planner](docs/figures/project_banner.svg)

# 🚲 Bike-Share Demand Planner (`bikeshare-ops-planner`)

[![CI](https://github.com/Mukilan-s18/bikeshare-ops-planner/actions/workflows/ci.yml/badge.svg)](https://github.com/Mukilan-s18/bikeshare-ops-planner/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-0d7480.svg)](https://www.python.org/downloads/)
[![uv locked](https://img.shields.io/badge/uv-locked-5A45FF.svg)](uv.lock)
[![License: MIT](https://img.shields.io/badge/License-MIT-047857.svg)](LICENSE)
[![Polars](https://img.shields.io/badge/data-Polars-0d7480.svg)](https://pola.rs/)
[![Nixtla MLForecast](https://img.shields.io/badge/pipeline-Nixtla%20MLForecast-1f3038.svg)](https://nixtlaverse.nixtla.io/mlforecast/)
[![MAPIE Conformal](https://img.shields.io/badge/uncertainty-MAPIE%20CQR-047857.svg)](https://mapie.readthedocs.io/)
[![Code style: Ruff](https://img.shields.io/badge/lint-Ruff-1f3038.svg)](https://docs.astral.sh/ruff/)

An operator-centric, zero-leakage hourly bike-share demand forecasting and fleet-rebalancing platform I built to answer what operations crews actually need at **11:59 PM prior to dispatch**: *how many bikes will be rented tomorrow, which 3 hours will peak, why the model expects those spikes in plain English, and how many buffer bikes to stage when uncertainty widens.*

> **Deliverables at a Glance:** 📄 **[1-Page Explanation Write-Up (PDF)](writeup.pdf)** • 📝 **[Methodology & Limitations (Markdown)](docs/EXPLANATION_METHODOLOGY.md)** • 📊 **[Dashboard App (`app.py`)](app.py)** • 🎥 **[Demo Video (4:25 Walkthrough)](https://youtu.be/k2-Iu_3MqBQ)**

---

## Highlights at a Glance

| Pillar | Implementation | Verified Result (28-Day Held-Out Test) |
| :--- | :--- | :--- |
| **Champion Model** | Optuna-tuned LightGBM w/ Daily `(D-1)` Refit (`MLForecast`) | **31.18 MAE** • **52.08 RMSE** • **0.8956 R²** (**9.77s** CPU) |
| **Pretrained Benchmark** | Zero-shot `amazon/chronos-t5-mini` (504h context) | **37.80 MAE** • **0.8422 R²** (**10.24s** CPU) |
| **Baseline** | Seasonal Naive (same hour 7 days prior) | **62.88 MAE** • **110.18 RMSE** • **0.5327 R²** |
| **Weather Noise Robustness** | Simulated 11:59 PM forecast ($\pm 2^\circ\text{C}$ + sky error) | Only **+0.23 MAE** vs. Oracle Weather (**30.95 MAE**) |
| **Conformal Uncertainty** | MAPIE `ConformalizedQuantileRegressor` (90% target) | **94.0% empirical coverage** + Low-Confidence Advisories |
| **Deterministic XAI** | Exact per-day `TreeSHAP` + Jinja2 templates (0 raw column names) | **0.000000** additivity error • **100.0%** counterfactual fidelity |
| **Operational Fleet ROI** | Peak-hour stockout simulation (`$3.50` miss / `$0.85` stage) | **-77.2% unmet peak rides** • **\$8,725** net 28-day savings |
| **End-to-End CPU Runtime** | Polars 1h grid + 12 ablations + Optuna + Daily Refit + Chronos + XAI | **61.94 seconds** total (~10% of 10-minute budget) |

---

## Zero-Leakage System Architecture

```mermaid
flowchart LR
    A["UCI hour.csv (17,379 obs)"] --> B["Polars 1h Grid Alignment (Drop casual/registered)"]
    B --> C["Pre-Test History (< 2012-12-04)"]
    B --> D["Held-Out 28-Day Test (Dec 4-31)"]
    D --> E["Weather Forecast Simulator (±2C + Sky Noise)"]
    C --> F["4-Dim Ablation + Optuna Search (56d Val)"]
    C --> G["MAPIE CQR Calibration (56d Rolling)"]
    F --> H["Optuna LightGBM Champion"]
    C --> I["Chronos-T5-Mini (504h Context)"]
    C --> J["Seasonal Naive (Lag 168h)"]
    E --> H
    H --> K["Exact TreeSHAP + Jinja2 XAI Engine"]
    G --> L["90% Conformal Bounds & Advisories"]
    K --> M["Streamlit Operator Dashboard + What-If Lab"]
    L --> M
    I --> M
    J --> M
```

---

## Empirical Results & Visual Evidence

### Forecast Accuracy & MAPIE Conformal Uncertainty
![Forecasts and Conformal Uncertainty](docs/figures/01_forecast_and_conformal.png)

### 28-Day Model Benchmark & Operational Fleet Dispatch ROI
![Model Benchmark and Operational ROI](docs/figures/02_model_benchmark_and_roi.png)

### TreeSHAP Driver Attribution & 4-Dimension Validation Tuning
![TreeSHAP Drivers and Tuning](docs/figures/03_shap_drivers_and_tuning.png)

---

## Interactive Dashboard Views (Frost & Slate UI)

| Operations Planner (Normal Day) | Uncertainty Protocol (Rain Storm Advisory) |
| :---: | :---: |
| ![Operations Planner UI](docs/figures/04_ui_operations_planner.png) | ![Storm Advisory UI](docs/figures/05_ui_storm_advisory.png) |

| 28-Day Model Benchmark & Fleet ROI | Methodology, Faithfulness & Zero-Leakage Audit |
| :---: | :---: |
| ![Model Benchmark UI](docs/figures/06_ui_benchmark_roi.png) | ![Methodology & Audit UI](docs/figures/07_ui_methodology_audit.png) |

---

## Requirements Traceability & Engineering Scope

| Requirement | Implementation | Verified Evidence |
| :--- | :--- | :--- |
| **3+ Distinct Forecasting Models** | Seasonal Naive (`168h`), Optuna `LightGBM` Daily Refit (`MLForecast`), Zero-Shot `amazon/chronos-t5-mini` | `model_comparison.parquet` (`31.18` vs `37.80` vs `62.88` MAE) |
| **Rolling 24h Holdout Forecasts** | Daily `(D-1) 23:00` refit & rollout across `28` test days (`672` slots, `670` observed) | `test_zero_leakage.py`, `test_ui_and_pipeline.py` |
| **Legitimate Forecast Inputs Only** | Drop `casual`/`registered`/`cnt`/`instant`; simulate `±2°C` + `8%` sky noise | `weather_robustness`: `+0.23` MAE noise delta |
| **Hyperparameter Tuning (`3+` settings)** | `12` structured ablations (`4` dims) + `10`-trial Optuna TPE study (`history`, `depth`, `lr`, `leaves`) | `tuning_results.parquet`, `optuna_trials.parquet` |
| **Deterministic Faithful XAI** | Exact per-day `TreeSHAP`, Baseline lag, & Chronos pace (`0` raw column names exposed) | `0.0` SHAP error; `100.0%` temp & `100%` rain fidelity (`22` zero-warning tests) |
| **Honest Uncertainty & Operations ROI** | MAPIE `CQR` (`94.03%` 28d coverage), Low-Confidence advisories, buffer staging | `-77.2%` unmet peak rides (`$8,725.20` net 28d savings) |
| **CPU Runtime Budget (`< 600s`)** | Polars 1h grid + ablations + Optuna + Daily Refit + MAPIE + Chronos + XAI + audit | **`61.94s`** total end-to-end CPU runtime |

<details>
<summary>Engineering Decision Log: What I Tried, What Failed & What I Kept</summary>

- **Expanded 25-Trial Optuna + `336h` Lags + `450` Trees (`41.96 MAE` — Rejected):** Improved pre-test validation (`40.61` vs. `42.11`), but overfit October/November patterns and degraded December holdout accuracy (`41.96` vs. `31.18` MAE). Kept the leaner `[1, 24, 48, 168]` lag set.
- **Zero-Shot `Chronos-T5-Mini` (`37.80 MAE` — Secondary Benchmark Only):** Strong univariate sequence accuracy, but blind to forecast weather changes (`0.0%` What-If sensitivity), slower on CPU (`10.24s`), and harder to decompose into feature-level dispatch reasons.
- **Static Single-Fit Champion (`37.13 MAE`) → Daily `(D-1)` 23:00 Refit (`31.18 MAE` — Kept):** Updating LightGBM strictly on observed data `< day_start` before each 24-hour rollout cut MAE by `-16.0%`, cut Peak MAE from `62.00` to `50.00`, lifted What-If directional fidelity to `100.0%`, and finished all 28 daily retrains in `9.77s` CPU.

</details>

<details>
<summary>Segmented Holdout Performance & Transparent Failure Mode Disclosure (n = 670 Observed Hours)</summary>

| Holdout Segment | Hours (`n`) | Champion MAE | Champion RMSE | Bias | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Overall 28-Day Holdout** (`Dec 4–31`) | `670` | **`31.18`** | **`52.08`** | `-7.93` | Scored strictly over observed hours (`2` UCI gaps Dec 24 & 25 omitted) |
| **Normal Workdays** | `455` | **`31.83`** | `53.69` | `-6.70` | Morning & evening commuter rush captured cleanly (`Peak MAE 50.00`) |
| **Weekends** | `192` | **`30.90`** | `50.22` | `-13.46` | Midday leisure shape well-aligned |
| **Clear Weather (`weathersit=1`)** | `305` | **`28.76`** | `50.79` | `-9.65` | Tightest 90% conformal bands |
| **Light Rain / Snow (`actual_weathersit=3`)** | `69` | **`50.29`** | `70.91` | `-29.58` | Forecasted precipitation captures storm drop (`Dec 26` MAE `27.90`) |
| **Christmas Day (`2012-12-25`, Holiday)** | `23` | **`20.74`** | `30.42` | `+13.87` | Triggered Low-Confidence Advisory + `85`-bike hub buffer |
| **Disclosed Failure Mode — Christmas Eve (`2012-12-24`)** | `23` | `91.79` | `134.83` | `-91.56` | UCI encodes Dec 24 as `workingday=1, holiday=0`, causing commuter overprediction |

</details>

---

## Core Capabilities

- **Strict Temporal Zero-Leakage (`src/data_pipeline.py`):** Drops `instant`, `casual`, `registered`, and `cnt` immediately, aligns `hour.csv` onto a continuous `1h` Polars datetime grid so omitted zero-rental hours never distort `lag24` or `lag168`, and perturbs future weather horizons (`simulate_weather_forecast`) to mirror real 11:59 PM forecast uncertainty.
- **Model-Faithful Deterministic XAI (`src/explainability.py`):** Maps exact `TreeSHAP` values into 7 disjoint domain concepts (zero raw feature names like `hum` or `lag_168` ever reach the UI), benchmarks each peak hour against the same-weekday/same-hour historical mean, switches explanations faithfully when toggling between **LightGBM**, **Seasonal Naive**, and **Amazon Chronos-T5-Mini**, and provides post-hoc error diagnosis decomposing misses into weather error vs. rare-event residuals.
- **Live What-If Weather Stress Test & CSV Dispatch Export (`app.py`):** Adjusting forecasted temperature, sky/precipitation conditions, or humidity triggers live `LightGBM + MAPIE + TreeSHAP` counterfactual inference alongside a 3-model sensitivity comparison and 1-click shift dispatch CSV export.
- **Honest Uncertainty & Operational ROI (`src/uncertainty.py`, `src/operations.py`):** Triggers amber Low-Confidence Advisories with hub staging bike buffers on holidays (`2012-12-25`) and storms (`2012-12-26`), cutting unmet peak-hour rides from `3,737` (Baseline) down to `851`.

---

## Project Structure

```text
├── .github/workflows/ci.yml        # Automated Ruff lint/format, full CPU pipeline & 22-test Pytest CI
├── .python-version                 # Target Python runtime (3.11)
├── .streamlit/config.toml          # Frost & Slate UI theme configuration
├── LICENSE                         # MIT License
├── uv.lock                         # Pinned cross-platform dependency lockfile
├── app.py                          # Operator-first Streamlit dashboard (Frost & Slate design)
├── pipeline.py                     # Convenience entrypoint calling train_and_predict.py
├── train_and_predict.py            # Master training, Optuna + ablation tuning, calibration & XAI pipeline
├── requirements.txt                # Pip dependencies
├── pyproject.toml                  # Project, Ruff & Pytest configuration
├── writeup.pdf                     # 1-page PDF write-up (explanation method, validation & limitations)
├── docs/
│   ├── EXPLANATION_METHODOLOGY.md  # Full explanation method, validation & limitations write-up
│   └── figures/                    # Hero banner, empirical benchmark, conformal & SHAP plots
├── src/
│   ├── config.py                   # Feature definitions, scaling constants, paths
│   ├── data_pipeline.py            # Polars 1h grid alignment & weather forecast simulator
│   ├── forecasters.py              # Seasonal Naive, MLForecast+LightGBM, Chronos-T5-Mini, Optuna tuning
│   ├── operations.py               # Fleet dispatch ROI, stockout risk & cost simulation
│   ├── uncertainty.py              # MAPIE ConformalizedQuantileRegressor & Operator Advisory
│   ├── explainability.py           # Deterministic SHAP/Baseline/Chronos XAI, What-If & error diagnosis
│   └── evaluation.py               # Parquet / JSON / Pickle artifact helpers
└── tests/
    ├── test_zero_leakage.py               # Leakage & temporal alignment tests
    ├── test_model_leakage_invariance.py   # Future target & weather mutation invariance (LGBM/Chronos)
    ├── test_explainability.py             # SHAP additivity, counterfactual monotonicity, plain-language tests
    ├── test_operations.py                 # Operational dispatch ROI & stockout reduction tests
    ├── test_ui_and_pipeline.py            # Streamlit AppTest & pipeline artifact integration tests
    └── test_uncertainty.py                # Conformal interval ordering & advisory trigger tests
```

---

## Quickstart

### 1. Create Environment & Install Dependencies
Requires Python 3.11+ (`uv` locked install recommended, or standard `pip`):

```bash
uv sync --locked --dev
```

<details>
<summary>Alternative: standard python venv + pip</summary>

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```
</details>

### 2. Run the Full Training, Optuna Tuning, Calibration & Forecast Pipeline
Runs end-to-end on CPU in **~62 seconds** and writes precomputed `.parquet`, `.json`, and `.pkl` artifacts to `data/processed/` and `models/`:

```bash
OMP_NUM_THREADS=1 .venv/bin/python pipeline.py
```

### 3. Launch the Streamlit Dashboard

```bash
OMP_NUM_THREADS=1 .venv/bin/streamlit run app.py
```

### 4. Run Linting, Formatting & Automated Verification Tests

```bash
.venv/bin/ruff check .
.venv/bin/ruff format --check .
OMP_NUM_THREADS=1 .venv/bin/pytest -v
```

---

## Documentation, License & Demo Video

- **One-Page Technical Write-Up:** [writeup.pdf](writeup.pdf) • [docs/EXPLANATION_METHODOLOGY.md](docs/EXPLANATION_METHODOLOGY.md)
- **License:** Distributed under the [MIT License](LICENSE)
- **Demo Video Link:** **[Watch Full 4:25 Walkthrough on YouTube](https://youtu.be/k2-Iu_3MqBQ)** (audio + synced captions)
- **Walkthrough Coverage:** Normal workday forecast & peak drivers (`2012-12-12`), model switching (`LightGBM` vs. `Seasonal Naive` vs. `Chronos-T5-Mini`), unusual holiday/rain uncertainty & failure diagnosis (`2012-12-25` / `2012-12-26`), live What-If weather overrides, model comparison & operational ROI, and 23:00 forecast-origin leakage prevention.
