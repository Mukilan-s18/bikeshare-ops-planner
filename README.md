# 🚲 Bike-Share Demand Planner (`bikeshare-ops-planner`)

[![CI](https://github.com/Mukilan-s18/bikeshare-ops-planner/actions/workflows/ci.yml/badge.svg)](https://github.com/Mukilan-s18/bikeshare-ops-planner/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-0d7480.svg)](https://www.python.org/downloads/)
[![Polars](https://img.shields.io/badge/data-Polars-0d7480.svg)](https://pola.rs/)
[![Nixtla MLForecast](https://img.shields.io/badge/pipeline-Nixtla%20MLForecast-1f3038.svg)](https://nixtlaverse.nixtla.io/mlforecast/)
[![MAPIE Conformal](https://img.shields.io/badge/uncertainty-MAPIE%20CQR-047857.svg)](https://mapie.readthedocs.io/)
[![Code style: Ruff](https://img.shields.io/badge/lint-Ruff-1f3038.svg)](https://docs.astral.sh/ruff/)

An operator-centric, zero-leakage hourly bike-share demand forecasting and fleet-rebalancing platform. Built to answer what operations crews actually need at **11:59 PM prior to dispatch**: *how many bikes will be rented tomorrow, which 3 hours will peak, why the model expects those spikes in plain English, and how many buffer bikes to stage when uncertainty widens.*

---

## Highlights at a Glance

| Pillar | Implementation | Verified Result (28-Day Held-Out Test) |
| :--- | :--- | :--- |
| **Champion Model** | Optuna-tuned LightGBM inside Nixtla `MLForecast` | **37.13 MAE** • **61.30 RMSE** • **0.8554 R²** (**0.74s** CPU) |
| **Pretrained Benchmark** | Zero-shot `amazon/chronos-t5-mini` (504h context) | **39.14 MAE** • **0.8215 R²** (**9.09s** CPU) |
| **Baseline** | Seasonal Naive (same hour 7 days prior) | **62.88 MAE** • **110.18 RMSE** • **0.5327 R²** |
| **Weather Noise Robustness** | Simulated 11:59 PM forecast ($\pm 2^\circ\text{C}$ + sky error) | Only **+0.84 MAE** vs. Oracle Weather (**36.29 MAE**) |
| **Conformal Uncertainty** | MAPIE `ConformalizedQuantileRegressor` (90% target) | **91.2% empirical coverage** + Low-Confidence Advisories |
| **Deterministic XAI** | Exact `TreeSHAP` + Jinja2 templates (0 raw column names) | **0.000000** additivity error • **96.4%–100%** counterfactual fidelity |
| **Operational Fleet ROI** | Peak-hour stockout simulation (`$3.50` miss / `$0.85` stage) | **-84.0% unmet peak rides** • **\$9,568** net 28-day savings |
| **End-to-End CPU Runtime** | Polars 1h grid + 12 ablations + 10 Optuna trials + Chronos + XAI | **36.91 seconds** total (well under 10-minute budget) |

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
| **3+ Distinct Forecasting Models** | Seasonal Naive (`168h`), Optuna `LightGBM` (`MLForecast`), Zero-Shot `amazon/chronos-t5-mini` | `model_comparison.parquet` (`37.13` vs `39.14` vs `62.88` MAE) |
| **Rolling 24h Holdout Forecasts** | Daily `(D-1) 23:00` origin across all `28` test days (`672` slots, `670` observed) | `test_zero_leakage.py`, `test_ui_and_pipeline.py` |
| **Legitimate Forecast Inputs Only** | Drop `casual`/`registered`/`cnt`/`instant`; simulate `±2°C` + `8%` sky noise | `weather_robustness`: `+0.84` MAE noise delta |
| **Hyperparameter Tuning (`3+` settings)** | `12` structured ablations (`4` dims) + `10`-trial Optuna TPE study (`history`, `depth`, `lr`, `leaves`) | `tuning_results.parquet`, `optuna_trials.parquet` |
| **Deterministic Faithful XAI** | Exact `TreeSHAP`, Baseline lag, & Chronos pace (`0` raw column names exposed) | `0.0` SHAP error; `96.4%` temp & `100%` rain fidelity (`19` pytest tests) |
| **Honest Uncertainty & Operations ROI** | MAPIE `CQR` (`91.19%` 28d coverage), Low-Confidence advisories, buffer staging | `-84.0%` unmet peak rides (`$9,567.98` net 28d savings) |
| **CPU Runtime Budget (`< 600s`)** | Polars 1h grid + ablations + Optuna + MAPIE + Chronos + XAI + audit | **`36.91s`** total end-to-end CPU runtime |

---

## Core Capabilities

- **Strict Temporal Zero-Leakage (`src/data_pipeline.py`):** Drops `instant`, `casual`, `registered`, and `cnt` immediately, aligns `hour.csv` onto a continuous `1h` Polars datetime grid so omitted zero-rental hours never distort `lag24` or `lag168`, and perturbs future weather horizons (`simulate_weather_forecast`) to mirror real 11:59 PM forecast uncertainty.
- **Model-Faithful Deterministic XAI (`src/explainability.py`):** Maps exact `TreeSHAP` values into 7 disjoint domain concepts (zero raw feature names like `hum` or `lag_168` ever reach the UI), benchmarks each peak hour against the same-weekday/same-hour historical mean, switches explanations faithfully when toggling between **LightGBM**, **Seasonal Naive**, and **Amazon Chronos-T5-Mini**, and provides post-hoc error diagnosis decomposing misses into weather error vs. rare-event residuals.
- **Live What-If Weather Stress Test & CSV Dispatch Export (`app.py`):** Adjusting forecasted temperature, sky/precipitation conditions, or humidity triggers live `LightGBM + MAPIE + TreeSHAP` counterfactual inference alongside a 3-model sensitivity comparison and 1-click shift dispatch CSV export.
- **Honest Uncertainty & Operational ROI (`src/uncertainty.py`, `src/operations.py`):** Triggers amber Low-Confidence Advisories with hub staging bike buffers on holidays (`2012-12-25`) and storms (`2012-12-26`), cutting unmet peak-hour rides from `3,737` (Baseline) down to `597`.

---

## Project Structure

```text
├── .github/workflows/ci.yml        # Automated Ruff lint, full CPU pipeline & Pytest CI
├── .streamlit/config.toml          # Frost & Slate UI theme configuration
├── app.py                          # Operator-first Streamlit dashboard (Frost & Slate design)
├── pipeline.py                     # Convenience entrypoint calling train_and_predict.py
├── train_and_predict.py            # Master training, Optuna + ablation tuning, calibration & XAI pipeline
├── requirements.txt                # Pip dependencies
├── pyproject.toml                  # Project, Ruff & Pytest configuration
├── writeup.pdf                     # 1-page PDF write-up (explanation method, validation & limitations)
├── docs/
│   ├── EXPLANATION_METHODOLOGY.md  # Full explanation method, validation & limitations write-up
│   └── figures/                    # Empirical benchmark, conformal, and SHAP plots
├── src/
│   ├── config.py                   # Feature definitions, scaling constants, paths
│   ├── data_pipeline.py            # Polars 1h grid alignment & weather forecast simulator
│   ├── forecasters.py              # Seasonal Naive, MLForecast+LightGBM, Chronos-T5-Mini, Optuna tuning
│   ├── operations.py               # Fleet dispatch ROI, stockout risk & cost simulation
│   ├── uncertainty.py              # MAPIE ConformalizedQuantileRegressor & Operator Advisory
│   ├── explainability.py           # Deterministic SHAP/Baseline/Chronos XAI, What-If & error diagnosis
│   └── evaluation.py               # Parquet / JSON / Pickle artifact helpers
└── tests/
    ├── test_zero_leakage.py        # Leakage & temporal alignment tests
    ├── test_explainability.py      # SHAP additivity, counterfactual monotonicity, plain-language tests
    ├── test_operations.py          # Operational dispatch ROI & stockout reduction tests
    ├── test_ui_and_pipeline.py     # Streamlit AppTest & pipeline artifact integration tests
    └── test_uncertainty.py         # Conformal interval ordering & advisory trigger tests
```

---

## Quickstart

### 1. Create Environment & Install Dependencies
Requires Python 3.11+ (`uv` or standard `pip`):

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

<details>
<summary>Alternative: standard python venv + pip</summary>

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```
</details>

### 2. Run the Full Training, Optuna Tuning, Calibration & Forecast Pipeline
Runs end-to-end on CPU in **~37 seconds** and writes precomputed `.parquet`, `.json`, and `.pkl` artifacts to `data/processed/` and `models/`:

```bash
OMP_NUM_THREADS=1 .venv/bin/python pipeline.py
```

### 3. Launch the Streamlit Dashboard

```bash
OMP_NUM_THREADS=1 .venv/bin/streamlit run app.py
```

### 4. Run Linting & Automated Verification Tests

```bash
.venv/bin/ruff check .
OMP_NUM_THREADS=1 .venv/bin/pytest -v
```

---

## Documentation & Demo Video

- **One-Page Technical Write-Up:** [writeup.pdf](writeup.pdf) • [docs/EXPLANATION_METHODOLOGY.md](docs/EXPLANATION_METHODOLOGY.md)
- **Demo Video Link:** _Add unlisted Loom / YouTube / MP4 link here after recording_
- **Walkthrough Coverage:** Normal workday forecast & peak drivers (`2012-12-12`), model switching (`LightGBM` vs. `Seasonal Naive` vs. `Chronos-T5-Mini`), unusual holiday/rain uncertainty & failure diagnosis (`2012-12-25` / `2012-12-26`), live What-If weather overrides, model comparison & operational ROI, and 23:00 forecast-origin leakage prevention.
