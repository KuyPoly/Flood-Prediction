# Cambodia Flood Prediction

One-month-ahead flood forecasts for each of Cambodia's 24 modelling provinces, using environmental conditions from the three months before. Flood records from the CamDi disaster database are the ground truth for training and evaluation. Each score comes with the inputs that pushed it up or down most, and with the input coverage it was built from.

![Forecast tab of the Gradio app](docs/figures/app_forecast.png)

This is an academic research prototype, not a flood warning system. The goal is to forecast floods, but the ground truth is imperfect: CamDi misses some floods, so **a month with no record is not proof that nothing happened**. In practice the model learns to predict recorded floods, and its scores are best used to rank provinces and months by risk. Forecasts for past months are retrospective simulations on reanalysis data, not verified operational forecasts.

## Results

Logistic regression against a seasonal baseline (each province's historical report rate for the calendar month) on the test years. The model and both thresholds were chosen on the validation folds only, then the model was fitted once on 1996–2015.

| Test, 2016–2019 (1,152 province-months, 77 with a report) | Seasonal baseline | Logistic regression |
| --- | ---: | ---: |
| PR-AUC | 0.194 | **0.322** |
| Precision at the chosen threshold | 0.221 | **0.296** |
| Recall at the chosen threshold | 0.403 | **0.779** |
| F1 | 0.286 | **0.429** |
| Brier score (lower is better) | 0.063 | **0.058** |
| Threshold | 0.214 | 0.259 |

A random score would reach a PR-AUC of about 0.067, the share of positive months. 2020 is in the test window but is not scored (see [Label reliability](#label-reliability)).

| Precision-recall | Confusion matrix (model, threshold 0.26) | Calibration |
| --- | --- | --- |
| ![Precision-recall curves](docs/figures/pr_curve.png) | ![Confusion matrix](docs/figures/confusion_matrix.png) | ![Calibration curves](docs/figures/calibration.png) |

How to read these:

- **Confusion matrix.** At the 0.26 threshold the model finds 60 of the 77 reported months and misses 17, but raises 143 false alarms, about 2.4 per hit. The threshold maximises F1 on the validation folds, so it favours recall.
- **Calibration.** Up to a score of about 0.2, the scores track the observed report rate. Above that they are too high: months scored around 0.5 had a report about 27% of the time. Read scores as a ranking, not as probabilities. Platt scaling was fitted on out-of-fold validation scores, but the deployed model was refitted on all training years, so the mapping is approximate.
- **Season.** Nearly all of the skill is in the wet season (May–October: PR-AUC 0.34, recall 0.81). The test period holds only 3 dry-season reports, and the model finds none of them.

All metrics are written to `outputs/evaluation/metrics.json`, with errors by province and season in `errors_by_province.csv` and `errors_by_season.csv`.

## Model comparison and selection

Every candidate was scored on four rolling validation folds inside the training years. Each fold fits on all earlier months and predicts the next two years. The test years were not used for any choice.

| Validation PR-AUC | 2008–09 | 2010–11 | 2012–13 | 2014 (2015 unscored) | Mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| Seasonal baseline | 0.444 | 0.502 | 0.543 | 0.165 | 0.413 |
| Logistic regression, C = 0.01 (shipped) | 0.442 | 0.495 | 0.531 | 0.433 | 0.475 |
| Gradient boosting (HistGradientBoosting, depth 3) | **0.516** | **0.588** | **0.621** | 0.221 | **0.487** |

The regularisation strength C was searched over 0.01, 0.1, 1 and 10 (mean PR-AUC 0.475, 0.450, 0.430 and 0.422). Strong regularisation won, which fits a small, noisy positive class. `notebooks/03_model_experiments.ipynb` also compares feature sets. Lags plus season without the static province features scored slightly higher (0.487) than the full set (0.475), so the static features add little.

**Why logistic regression and not gradient boosting.**

- Gradient boosting has the higher mean and wins three of the four folds. Its lead is about 0.012 in mean PR-AUC, and it collapses in the sparse 2014 fold.
- Logistic regression is roughly level with the baseline in three folds. Its advantage comes from 2014, a year with few reports. So neither model clearly beats the seasonal pattern by a wide margin.
- The app's purpose is to show *why* a score is high. Logistic regression gives exact additive contributions: coefficient × standardised value, on the log-odds scale. Gradient boosting would need SHAP or a similar approximation.

Given the small gap and the explanation requirement, logistic regression was kept. Gradient boosting stays in `outputs/models/metadata.json` for comparison and is the natural next step if a better ranking matters more than simple explanations.

**Why not semi-supervised learning.** Months without a record are really "unknown", so simple semi-supervised variants of the same logistic regression (C = 0.01) were tried on the same four folds, in a one-off experiment that is not part of the pipeline:

| Variant | Mean validation PR-AUC |
| --- | ---: |
| Supervised (shipped) | 0.475 |
| Highest-scored 10% of zeros dropped from training as unknown | 0.476 |
| Self-training: highest-scored 5% or 10% of zeros relabelled as floods | 0.461 |
| Positive-unlabelled bagging | 0.442 |

None gave a meaningful improvement. There are no confirmed "no flood" months to learn from, and self-training can reinforce the model's own mistakes. The comparison is limited because it is scored against CamDi, so a method that finds unrecorded floods is still penalised.

## Label reliability

Labels come from the event-level CamDi export (`DI_report73310.xls`). `reported_flood` is 1 when CamDi holds at least one flood record for the province and month, and 0 otherwise.

- **Cross-check against CamDi's own summaries.** `scripts/crosscheck_labels.py` compares the parsed events with the three summary spreadsheets in `data/reference/`, per province and per year, and writes `outputs/eda/label_crosscheck.md`. One summary matches exactly. The two 1996–2021 summaries hold 4 extra records (2014, 2018, 2019 and 2021), probably later additions. Only the 2021 record differs by more than 10%, and it falls after the labelled period. The summaries come from the same database, so this check confirms the parser, not the ground truth.
- **Years with almost no reports.** CamDi has a single flood record in each of 2015 and 2020, against dozens in neighbouring years. The summaries confirm this is in CamDi itself, so the zeros in those years are most likely missing reports. Their labels are set to null (`unreliable_label_years` in `configs/split.yaml`). They are not used for training, validation or testing, and the app shows them as "not scored". `n_reports` is kept for EDA.
- **After 2020** there are no CamDi records, so 2021–2025 forecasts are unscored examples.

### False-alarm check

The 143 test false alarms were compared with online news, UN and government sources:

| Evidence of a flood | False alarms | Which |
| --- | ---: | --- |
| Confirmed in that month | 4 | 2019-08 Mondul Kiri and Ratanak Kiri ([FloodList](https://floodlist.com/asia/cambodia-floods-august-2019)); 2019-09 Kampong Chhnang and Kampong Speu ([FloodList](https://floodlist.com/asia/cambodia-mekong-september-2019)) |
| Probably still flooded from the month before | 11 | 2018-09 Kampong Cham, Kampong Chhnang, Kandal, Phnom Penh, Stung Treng and Takeo ([SBS Khmer](https://www.sbs.com.au/language/khmer/en/podcast-episode/floods-in-the-mekong-tonle-bassac-and-tonle-sap-provinces-affected-9-provinces-and-capital/gcb4l01xf)); 2019-10 Kampong Cham, Kratie, Prey Veng, Siemreap and Stung Treng ([WHO](https://www.who.int/cambodia/news/detail/16-10-2019-preparedness-crucial-to-protect-health-and-well-being-of-cambodians-affected-by-floods)) |
| Not confirmed | 128 | Includes all of 2016 and 2017 |

- CamDi does miss real floods, so some false alarms are label errors. "Not confirmed" does not mean that no flood happened: little month-level reporting was found for 2016–2017, and several sources could not be opened.
- For 103 of the 128, [government data](https://data.opendevelopmentmekong.net/dataset/families-affected-by-climate-hazards-2014-2019) shows flood-affected families in that province and year. It is annual, so this is weak support only.
- 49 of the 143 follow a month in which CamDi has a record for the same province, so some may be the same flood continuing.
- Counting the 4 confirmed floods as hits would raise precision from 0.296 to 0.315, or to 0.369 with all 15. These are not reported as results: only false alarms were checked, which can only raise precision. The labels, model and metrics are unchanged.

A random sample of the other zero months has not been checked, so the share of floods missing from CamDi is still unknown. Satellite flood maps are the most promising next source, because they can show both flood and no flood.

## Input coverage

Each forecast uses months M−1 to M−3: three monthly lags and three-month rolling features. `scripts/predict.py` checks the coverage of all three months before scoring:

| Status | Rule | Result |
| --- | --- | --- |
| `complete` | Every day has GloFAS values and every province has ERA5-Land cells | Scored |
| `partial` | Some GloFAS days are missing, but at least 80% are present in each month | Scored and flagged in the app |
| `unavailable` | A month below 80% GloFAS days, no ERA5-Land cell, a missing feature, or too little lag history | No score; the reason is recorded |

The rule only triggers in the GloFAS gaps. Runoff has a single day in January 2024 and January 2025, so 2024-02 to 2024-04 and 2025-02 to 2025-04 are unavailable (144 forecasts). December 31, 2024 is missing, so 2025-01 is `partial`. Missing features are never filled by the imputer at forecast time. Small provinces rest on few ERA5-Land cells (Kep 3, Phnom Penh 14, Pailin 18), and the coverage field reports the count.

## Example forecasts

From `outputs/predictions/province_month_forecasts.csv`. Factors are contributions to the log-odds: positive values raise the score. "Time of year" combines the two month features.

| Target month | Province | Score | Observed | Top factors | Coverage |
| --- | --- | ---: | :---: | --- | --- |
| 2019-09 | Kandal | 0.71 | 1 | time of year +2.08; discharge max (t-1) +1.00; discharge mean (t-1) +0.71 | complete |
| 2019-09 | Phnom Penh | 0.67 | 0 | time of year +2.08; discharge max (t-1) +1.01; discharge mean (t-1) +0.71 | complete |
| 2019-09 | Prey Veng | 0.49 | 1 | time of year +2.08; discharge max (t-1) +0.98; discharge mean (t-1) +0.70 | complete |
| 2019-09 | Banteay Meanchey | 0.34 | 1 | time of year +2.08; mean flow accumulation +0.28; temperature (t-3) −0.25 | complete |
| 2021-10 | Kandal | 0.60 | not scored | time of year +1.86; discharge mean (t-1) +1.10; discharge max (t-1) +1.01 | complete |
| 2025-01 | Kandal | 0.00 | not scored | time of year −0.95; discharge max (t-3) −0.63; mean flow accumulation +0.54 | partial |
| 2024-02 | Kandal | — | not scored | — | unavailable: GloFAS runoff 3% of days |

The season dominates almost every forecast, and main-river discharge separates the Mekong provinces within it. In September 2019, 22 of 24 provinces score above the alert threshold. This is the high-recall, many-false-alarms trade-off from the confusion matrix.

## Getting started

Requires Python 3.11 or newer. The pinned versions in `requirements.txt` were verified with Python 3.13. Run every command from the project root. On Windows, activate the environment with `.venv\Scripts\activate`.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e .
pytest -q                       # needs no data files
```

### Inputs

Input data is not in Git. Put these files directly in `data/`, and leave the ZIP archives as they are:

| Dataset | Files | Use |
| --- | --- | --- |
| GloFAS | `glofas_combined_1996-2025.nc` | Daily river discharge (`avg_dis`) and runoff water equivalent (`rowe`), 1996–2025 |
| ERA5-Land | `era5_land_1996-2025.zip` | Monthly rainfall, temperature, topsoil moisture and runoff (`data_stream-moda.nc`) |
| CamDi flood reports | `DI_report73310.xls` | Event records, 1996–2020; the target |
| Cambodia boundaries | `CambodiaProvinceBoundaries.geojson` (district and commune files optional) | Province aggregation |
| HydroSHEDS | `hyd_as_dem_15s.zip`, `hyd_as_acc_15s.zip`, `hyd_as_dir_15s.zip` | Elevation and flow accumulation |
| Mekong basins | `hydrobasin_l3_mekong.csv` | Mekong basin share per province |

The CamDi summary spreadsheets for the label cross-check go in `data/reference/`. `python scripts/check_inputs.py` lists missing files and prints the GloFAS date coverage and gaps. To download more GloFAS data, configure an EWDS account outside the repo and run `scripts/download_glofas_batches.py`.

### Pipeline

```bash
python scripts/check_inputs.py
python scripts/preprocess.py        # labels, environment, static and model tables; --force rebuilds all
python scripts/crosscheck_labels.py # optional: outputs/eda/label_crosscheck.md
python scripts/train.py             # validation, model selection, calibration -> outputs/models/
python scripts/evaluate.py          # test metrics and plots -> outputs/evaluation/
python scripts/predict.py --target-month 2016-01 --through 2025-12
python app/gradio_app.py            # http://127.0.0.1:7860
```

`predict.py` replaces any months already in the forecast file. The app only reads saved outputs and never trains or scores. Preview it without any data with `python app/gradio_app.py --forecasts tests/fixtures/sample_forecasts.csv`.

## Method

- **Unit.** One row per province and calendar month, 1996-01 to 2025-12 (24 provinces; Tboung Khmum is merged into Kampong Cham).
- **Features** (34). Lags 1–3 of ERA5-Land rainfall, runoff, topsoil moisture and temperature, and of GloFAS main-river discharge (mean and max) and runoff. Three-month rolling rainfall and runoff sums and discharge and runoff means. Static elevation, low-lying share, flow accumulation, Mekong basin share and area. Month of year as sine and cosine. Target-month inputs are never used.
- **Split.** Train 1996–2015, test 2016–2020 (2020 unscored), unscored 2021–2025. Validation folds 2008–09, 2010–11, 2012–13 and 2014–15, each fitted on all earlier months.
- **Model.** Median imputation (training only), standardisation, class-balanced L2 logistic regression, then Platt scaling on the pooled out-of-fold validation scores.
- **Explanations.** Each factor is coefficient × standardised value: its push on the log-odds relative to an average month. Factors describe the model, not the causes of a flood.

## Forecast file

`outputs/predictions/province_month_forecasts.csv`, one row per province and target month:

| Column | Content |
| --- | --- |
| `forecast_issued_at` | Last day of the month before the target month |
| `target_month` | `YYYY-MM` |
| `province_code`, `province_name` | Join to the province map with `province_code` |
| `reported_flood_score` | Calibrated score, empty when unavailable |
| `top_factors` | JSON list of `{"feature", "contribution"}`, strongest first |
| `observed_reported_flood` | 1 or 0 where a reliable CamDi label exists, otherwise empty |
| `input_coverage` | JSON object: `status`, plus `reason` when unavailable, the fewest ERA5-Land cells and the worst GloFAS day coverage over M−1 to M−3 |

## Gradio app

The **Forecast** tab has a month picker, a province choropleth, and for each province the score, the observed outcome, input coverage and a factor chart. **EDA** shows the saved charts from notebooks 01 and 02. **Evaluation** shows the test metrics, the precision-recall curve, the confusion matrix and calibration.

![Evaluation tab of the Gradio app](docs/figures/app_evaluation.png)

The maps use a simplified copy of the province boundaries (`configs/province_shapes.geojson`, written by `preprocess.py`), so the app works in a fresh clone.

## Project structure

```text
app/gradio_app.py            Local demo; reads saved outputs only
configs/                     paths.yaml, split.yaml, provinces.csv, province_shapes.geojson
data/                        Inputs (not in Git); processed/ holds generated tables
docs/figures/                Screenshots and evaluation plots used in this README
notebooks/                   01 flood EDA, 02 environment EDA, 03 model experiments
outputs/                     eda/, evaluation/, models/, predictions/ (generated, not in Git)
scripts/                     check, download, preprocess, train, evaluate, predict
src/flood_prediction/        data/, features/, models/, evaluation/, visualization/
tests/                       pytest suite with synthetic inputs and fixtures
```

The tests run on every push and pull request through GitHub Actions (`.github/workflows/tests.yml`).

## Limitations

- The ground truth is flood records, so the scores also learn where and when CamDi recorded floods, and unrecorded floods count as false alarms.
- The test set holds 77 positive months, so the metrics carry wide uncertainty, and dry-season skill cannot be measured.
- Scores above about 0.2 are overconfident (see calibration).
- Reanalysis inputs arrive with a delay. A live forecast would need inputs available by the issue date, which these retrospective runs do not check.
