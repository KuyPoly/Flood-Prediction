# Cambodia Flood Prediction

This project uses flood reports, river discharge, weather, and terrain data to estimate where and when flooding is likely to be reported in Cambodia. The first version will produce a **one-month-ahead forecast for each province** and show which inputs most affected each forecast.

| Question | Planned answer |
| --- | --- |
| When? | The forecast month and its estimated likelihood of a flood report. |
| Where? | The province code and name, with forecasts that can be joined to a province map. |
| Why did the model assign that score? | The highest-impact inputs for the forecast, such as recent rainfall or river discharge. These describe the model's reasoning and cannot establish what caused a flood. |

The input files and a local input check are ready. Preprocessing, the new EDA, training, and forecast generation are planned.

## Project structure (planned sprint target)

```text
Flood-Prediction/
├── data/                  # Local input files, listed below
│   ├── reference/         # Published CamDi summaries for cross-checking
│   ├── processed/         # Generated labels, features, and model-ready tables
│   └── source/            # Created by the download scripts as needed
├── notebooks/
│   ├── 01_flood_eda.ipynb
│   ├── 02_environment_eda.ipynb
│   └── 03_model_experiments.ipynb
├── scripts/               # Input check and optional data download commands
├── src/flood_prediction/
│   ├── __init__.py
│   ├── data/              # CamDi, boundaries, ERA5, GloFAS, terrain
│   ├── features/          # Temporal features and dataset assembly
│   ├── models/            # Baseline, training, inference, explanations
│   ├── evaluation/        # Metrics and backtesting
│   └── visualization/     # Shared Plotly figures and maps
├── configs/               # paths.yaml, provinces.csv (province mapping), split.yaml
├── app/
│   └── gradio_app.py      # Interactive demo
├── tests/                 # Automated checks
├── pyproject.toml         # Installable src-layout package
├── outputs/
│   ├── eda/               # Figures and data-quality summaries
│   ├── evaluation/        # Backtest metrics and plots
│   ├── models/            # Saved models and training metadata
│   └── predictions/       # Forecast tables, map data, and feature contributions
├── requirements.txt
└── README.md
```

Store reusable processing logic in `src/flood_prediction/`. Keep the original inputs in `data/` and write generated tables to `data/processed/`. Git tracks the folder layout and code while input datasets and generated artifacts stay local. A fresh clone needs its own copies of the input files.

## Technology and workflow

- Python scripts: reproducible preprocessing, feature engineering, training, evaluation and inference.
- Jupyter notebooks: inspect datasets, conduct EDA, experiment on training/validation data and present results. Import reusable functions from the Python package instead of duplicating pipeline code.
- Pandas, NumPy, Xarray, NetCDF4, PyArrow, GeoPandas, Shapely, Rasterio and rioxarray: tabular, gridded and spatial data. PyYAML for the files in `configs/`.
- Scikit-learn and Joblib: baseline, logistic regression, optional tree models, persistence.
- Plotly and Gradio Blocks: local interactive application; Matplotlib for EDA; pytest for tests.
- `requirements.txt` currently covers only the input check and download scripts. The other libraries listed here are added in sprint task S-01. Proposed dependencies must be added to requirements.txt and tested in the existing environment. Install the package in editable mode once pyproject.toml exists.

## Inputs

Put these files directly in [`data/`](data/). Keep the ZIP archives in their original form for the input check.

| Dataset | Files | How it will be used |
| --- | --- | --- |
| GloFAS | `glofas_combined_1996-2025.nc` | Daily river discharge (`avg_dis`) and runoff water equivalent (`rowe`) on a 98 × 108 grid for 1996–2025. Build features from completed daily periods. |
| ERA5-Land | `era5_land_1996-2025.zip` | The `data_stream-moda.nc` member contains 360 months of data for 1996–2025. Use rainfall, temperature, soil moisture, and runoff. The archive also includes static fields. |
| CamDi flood reports | `DI_report73310.xls` | Tab-separated event records with dates in 1996–2020. Use the reported province and month to build the target. |
| Cambodia boundaries | `CambodiaProvinceBoundaries.geojson`, `CambodiaDistrictBoundaries.geojson`, `CambodiaCommuneBoundaries.geojson` | Province aggregation and forecast maps. District and commune boundaries can help resolve historical location codes. |
| HydroSHEDS | `hyd_as_dem_15s.zip`, `hyd_as_acc_15s.zip`, `hyd_as_dir_15s.zip` | Static elevation, flow accumulation, and flow direction layers. |
| Mekong basins | `hydrobasin_l3_mekong.csv` | Basin boundaries stored as WKT geometry for hydrological context. |

The CamDi summary spreadsheets and database under [`data/reference/`](data/reference/) are cross-checks. The event-level CamDi file supplies the target. CamDi reports end in 2020, so 2021–2025 can be used for input coverage checks and forecast examples without scored outcomes.

In GloFAS, `date` is the start of the 24-hour UTC period and `valid_time` is its end. December 31, 2024 is missing for both variables. Runoff is also missing January 1–30 in 2024 and 2025. Keep these values missing during aggregation and record how many usable days each monthly feature includes.

## How to run

Run commands from the project root. The examples use Windows PowerShell paths (`.\.venv\Scripts\python.exe`). On macOS or Linux, activate the environment with `source .venv/bin/activate` and use `python` instead. The workspace where the input check was verified used Python 3.13.

```powershell
.\.venv\Scripts\python.exe scripts/check_inputs.py
```

On a fresh checkout, install the input-check and download dependencies first.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts/check_inputs.py
```

```bash
# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/check_inputs.py
```

The check lists missing files, confirms the expected members of the ZIP archives, and prints the GloFAS date coverage and recorded gaps. The current workflow stops at the input check. Training and forecast commands will be documented when those stages are implemented.

The existing GloFAS file is ready to use. To request additional GloFAS batches, configure your EWDS account outside the repo and review the date range in [`scripts/download_glofas_batches.py`](scripts/download_glofas_batches.py) before running it.

```powershell
.\.venv\Scripts\python.exe scripts/download_glofas_batches.py download
```

Downloads go to `data/source/glofas_batches/`. The downloader's `combine` command merges those downloads into `data/source/glofas_combined.nc`. Use the supplied 1996–2025 file as the main project input. The optional [GPM IMERG script](scripts/download_files_GPM_3IMERGDF_07.py) is available for later use. No GPM files are required for this workflow.

## Preprocessing, EDA, and training plan

1. **Prepare flood labels.** Parse the CamDi TSV, validate dates and province codes, and group records by province and calendar month. Keep valid year-month values when the day is unknown. Align historical districts to a consistent province geography, using the initial convention of grouping Tboung Khmum with Kampong Cham.
2. **Prepare the features.** Align spatial layers to the province boundaries. Check units, geometry, and grid coverage. Aggregate ERA5-Land precipitation and GloFAS discharge and runoff by province and month, and add terrain and basin features. Record valid coverage before deriving lagged or rolling features.
3. **Run EDA with GloFAS included.** Examine missingness, seasonal patterns, flood reporting by province and year, and the relationship between reported floods and prior rainfall, discharge, and runoff. Save plots and summaries under `outputs/eda/`.
4. **Build a baseline and backtest.** Predict whether CamDi will record any flood in the target province-month. A zero means zero reports in the dataset. Flood occurrence on those rows remains unknown. Compare a seasonal baseline with a model using hydrology and weather. Train on earlier months, tune on later months, and hold out the most recent labeled period for testing. Fit preprocessing on the training period and use features available by each forecast issue date. Historical reanalysis is for backtesting, and a live forecast will need inputs available by its issue date.
5. **Evaluate and explain.** Report precision, recall, precision–recall AUC, and calibration on held-out months. Examine errors by province and season. Save feature contributions so readers can see what influenced individual predictions.

## Planned outputs

| Path | Contents |
| --- | --- |
| `data/processed/labels_province_month.parquet` | CamDi report counts and the `reported_flood` label for each province-month (null after 2020). |
| `data/processed/env_province_month.parquet` | Monthly ERA5-Land and GloFAS province aggregates with valid-cell and valid-day counts, without lags. |
| `data/processed/static_province.parquet` | Terrain, flow accumulation, basin and area features for each province. |
| `data/processed/province_month.parquet` | One row per province-month with features, input coverage, and the CamDi target where label coverage exists. |
| `outputs/eda/` | Coverage tables, maps, and plots that include GloFAS. |
| `outputs/evaluation/` | Held-out predictions, metrics, calibration, and comparisons to the baseline. |
| `outputs/models/` | Saved model, feature definitions, and training date ranges. |
| `outputs/predictions/province_month_forecasts.csv` | One row per province and target month with forecast scores and key factors. |

The forecast table will include `forecast_issued_at`, `target_month`, `province_code`, `province_name`, `reported_flood_score`, and `top_factors`. It also includes `observed_reported_flood` (null for unscored months) and `input_coverage` so the app can show data coverage. A calibrated probability of a CamDi flood report can be added if the held-out evaluation supports it. Join forecasts to the province geometry using `province_code` to create a risk map.

## Experiment protocol

Chronological split: train 1996–2015, test 2016–2020, and unscored predictions for 2021–2025. Validation is rolling and stays inside the training years: validate on 2008–2009, 2010–2011, 2012–2013 and 2014–2015 in turn, each time fitting on all earlier months. CamDi has only one report in each of 2015 and 2020, so zeros in those years are likely missing reports. Use 2016 as a scored holdout example; 2021 and 2025 are unscored retrospective examples. Keep labels null after 2020. Drop or flag early rows without sufficient lag history. Select models and thresholds using the validation folds only, then fit once on all of 1996–2015 before testing. Never use target-month weather, discharge or reports as features. Reanalysis publication delays must be documented; these are retrospective simulations, not verified operational forecasts.

## Preprocessing, training and forecasts (verified)

```powershell
python -m pip install -r requirements.txt
python -m pip install -e .
python scripts/preprocess.py
python scripts/train.py
python scripts/evaluate.py
python scripts/predict.py --target-month 2016-01 --through 2025-12
```

`preprocess.py` reuses existing label, environment and static tables; add `--force` to rebuild them. The model is a logistic regression on lags 1-3 and 3-month summaries of rainfall, runoff, soil moisture, temperature and GloFAS discharge, plus static province features and the month. Its scores are Platt-scaled on the validation folds.

Test results, 2016-2020:

| Model | PR-AUC | Precision | Recall | F1 | PR-AUC without 2020 |
| --- | --- | --- | --- | --- | --- |
| Seasonal baseline | 0.155 | 0.177 | 0.397 | 0.245 | 0.196 |
| Logistic regression | 0.272 | 0.231 | 0.705 | 0.348 | 0.320 |

On the validation folds the model is close to the baseline in three of the four windows, and most of its average gain comes from 2014-2015, where reports are very sparse. A gradient boosting model scored higher on validation (see `outputs/models/metadata.json`) but is not used, because the forecast explanations rely on linear coefficients. Dry-season reports are too few for the model to predict.

## Gradio application (planned)

Use `gr.Blocks` with three tabs: Forecast (year/month selection, Plotly choropleth, province score, signed top factors and data coverage), EDA (saved charts), and Evaluation (baseline comparison, PR-AUC, precision, recall, confusion matrix and calibration). Load saved artifacts and call reusable inference functions; do not retrain on UI events. Missing inputs should produce a clear error or unavailable score. No public sharing or deployment is required.

## Planned commands after implementation

```powershell
python -m pip install -r requirements.txt
python -m pip install -e .
python scripts/check_inputs.py
python scripts/preprocess.py
python scripts/train.py
python scripts/evaluate.py
python scripts/predict.py --target-month 2019-09
python app/gradio_app.py
pytest -q
```

These commands beyond the existing input check are planned, not verified working commands. Select the project virtual environment as the VS Code Jupyter kernel.

## Five-day sprint

See [BACKLOG.md](BACKLOG.md) and [TASKS.md](TASKS.md). Person A owns labels, dataset assembly and ML; Person B owns spatial/environmental features, EDA and Gradio. Day 5 is reserved for testing, documentation and demonstration. This is an academic research prototype, not a public flood warning system.
