"""Local Gradio demo for the Cambodia flood-report forecasts.

Run from the project root:

    python app/gradio_app.py
    python app/gradio_app.py --forecasts tests/fixtures/sample_forecasts.csv

The app only reads saved outputs and never trains or scores a model:

- Forecast tab: ``outputs/predictions/province_month_forecasts.csv`` (A-10) and
  the alert threshold in ``outputs/models/metadata.json`` (A-07).
- EDA tab: the PNG charts in ``outputs/eda/`` (notebooks 01 and 02).
- Evaluation tab: ``outputs/evaluation/`` from ``scripts/evaluate.py`` (A-09).

A missing file or month shows a message that names the command to run.
"""

import argparse
import json
import re
from pathlib import Path

import gradio as gr
import pandas as pd

from flood_prediction.config import OUTPUTS, ROOT
from flood_prediction.visualization.figures import factor_bar, pr_curve, province_choropleth

FORECASTS = OUTPUTS / "predictions" / "province_month_forecasts.csv"
EVALUATION = OUTPUTS / "evaluation"
EDA = OUTPUTS / "eda"
METADATA = OUTPUTS / "models" / "metadata.json"
CONTRACT = [
    "forecast_issued_at",
    "target_month",
    "province_code",
    "province_name",
    "reported_flood_score",
    "top_factors",
    "observed_reported_flood",
    "input_coverage",
]
MONTH_NAMES = ["January", "February", "March", "April", "May", "June", "July", "August",
               "September", "October", "November", "December"]
DEFAULT_MONTH = (2019, 9)
COVERAGE_LABELS = {
    "status": "Status",
    "reason": "Reason",
    "era5_valid_cells": "ERA5 valid cells (fewest in M-1 to M-3)",
    "glofas_discharge_days": "GloFAS discharge days with data (worst of M-1 to M-3)",
    "glofas_runoff_days": "GloFAS runoff days with data (worst of M-1 to M-3)",
    "glofas_dis_valid_days": "GloFAS discharge valid days",
    "glofas_rowe_valid_days": "GloFAS runoff valid days",
}
UNSCORED = "not scored (no reliable CamDi label: after 2020, or 2015/2020 with one report all year)"


# ---------------------------------------------------------------- loading

def _shown(path: Path) -> str:
    """Path relative to the project root when possible, for shorter messages."""
    path = Path(path).resolve()
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def load_forecasts(path: Path = FORECASTS) -> tuple[pd.DataFrame | None, str]:
    """Return the forecast table (latest issue per province and month) and a status line."""
    path = Path(path)
    if not path.exists():
        return None, (
            f"No forecasts found at `{_shown(path)}`. Generate them with "
            "`python scripts/predict.py --target-month 2019-09` (A-10), "
            "or preview the app with `--forecasts tests/fixtures/sample_forecasts.csv`."
        )
    table = pd.read_csv(path)
    missing = [column for column in CONTRACT if column not in table.columns]
    if missing:
        return None, f"`{_shown(path)}` does not follow the forecast contract. Missing columns: {', '.join(missing)}."

    table["target_month"] = pd.to_datetime(table["target_month"]).dt.to_period("M").dt.to_timestamp()
    table["forecast_issued_at"] = pd.to_datetime(table["forecast_issued_at"])
    table = (
        table.sort_values("forecast_issued_at")
        .drop_duplicates(["target_month", "province_code"], keep="last")
        .sort_values(["target_month", "province_code"], ignore_index=True)
    )
    status = f"Forecasts from `{_shown(path)}`"
    if "sample" in path.name.lower():
        status = f"**Sample data, not model output.** {status}"
    return table, status


def load_threshold(metadata: Path = METADATA) -> float | None:
    """Alert threshold chosen in training (A-07), or None if the model is not saved."""
    try:
        return float(json.loads(Path(metadata).read_text(encoding="utf-8"))["threshold"])
    except (OSError, KeyError, ValueError):
        return None


# ---------------------------------------------------------------- forecast tab

def _month(year, month) -> pd.Timestamp:
    return pd.Timestamp(year=int(year), month=int(month), day=1)


def _rows_for(forecasts: pd.DataFrame, year, month) -> pd.DataFrame:
    return forecasts[forecasts["target_month"] == _month(year, month)]


def month_view(forecasts: pd.DataFrame | None, year, month, threshold: float | None):
    """Return the map, a summary and the province names for one target month."""
    if forecasts is None:
        return None, "", []
    rows = _rows_for(forecasts, year, month)
    label = f"{int(year)}-{int(month):02d}"
    if rows.empty:
        available = ", ".join(forecasts["target_month"].dt.strftime("%Y-%m").unique())
        return None, f"No forecast for {label}. Available months: {available}.", []

    try:
        fig = province_choropleth(
            rows, "reported_flood_score", title=f"Flood-report score, {label}",
            colorscale="YlOrRd", range_color=(0, 1), value_format=".2f", label="Score",
        )
    except FileNotFoundError as error:
        fig = None
        warning = f"Map unavailable: {error}"
    else:
        warning = None
    scores = rows["reported_flood_score"]
    scored = rows["observed_reported_flood"].notna().any()
    lines = [
        f"**{label}** · {len(rows)} provinces · "
        + ("scored month (CamDi labels available)" if scored else UNSCORED),
    ]
    if warning:
        lines.append(warning)
    if threshold is not None:
        above = rows.loc[scores >= threshold, "province_name"].tolist()
        lines.append(f"Above the alert threshold ({threshold:.2f}): {', '.join(above) if above else 'none'}.")
    unavailable = rows.loc[scores.isna(), "province_name"].tolist()
    if unavailable:
        lines.append(f"Score unavailable (grey on the map): {', '.join(unavailable)}.")
    partial = rows.loc[rows["input_coverage"].map(coverage_status) == "partial", "province_name"].tolist()
    if partial:
        lines.append(f"Scored with some input days missing: {', '.join(partial)}.")
    if scored:
        reported = rows.loc[rows["observed_reported_flood"] == 1, "province_name"].tolist()
        lines.append(f"Observed CamDi reports: {', '.join(reported) if reported else 'none'}.")
    return fig, "\n\n".join(lines), sorted(rows["province_name"])


def coverage_status(value) -> str | None:
    """The ``status`` field of a JSON ``input_coverage`` value, if there is one."""
    try:
        parsed = json.loads(value)
    except (TypeError, json.JSONDecodeError):
        return None
    return parsed.get("status") if isinstance(parsed, dict) else None


def pick_province(names: list[str], current: str | None) -> str | None:
    """Keep the selected province when the month changes, if it is still listed."""
    if current in names:
        return current
    return names[0] if names else None


def format_coverage(value) -> str:
    """Readable text for ``input_coverage`` (a JSON object or free text)."""
    if value is None or (isinstance(value, float) and pd.isna(value)) or str(value).strip() == "":
        return "Input coverage not reported."
    try:
        parsed = json.loads(value)
    except (TypeError, json.JSONDecodeError):
        return str(value)
    if not isinstance(parsed, dict):
        return str(parsed)
    return "\n".join(
        f"- {COVERAGE_LABELS.get(k, k.replace('_', ' ').capitalize())}: {'n/a' if v is None else v}"
        for k, v in parsed.items()
    )


def province_view(forecasts: pd.DataFrame | None, year, month, province: str | None, threshold: float | None):
    """Return the province details (Markdown) and its factor chart."""
    if forecasts is None or not province:
        return "", None
    rows = _rows_for(forecasts, year, month)
    rows = rows[rows["province_name"] == province]
    if rows.empty:
        return f"No forecast for {province} in {int(year)}-{int(month):02d}.", None
    row = rows.iloc[0]

    score = row["reported_flood_score"]
    if pd.isna(score):
        headline = "**Score unavailable** for this month. See the input coverage below for the reason."
    else:
        headline = f"**Score: {score:.2f}**"
        if threshold is not None:
            headline += f" ({'above' if score >= threshold else 'below'} the alert threshold of {threshold:.2f})"
    observed = row["observed_reported_flood"]
    if pd.isna(observed):
        outcome = f"Observed: {UNSCORED}."
    else:
        outcome = f"Observed: {'flood reported in CamDi' if int(observed) == 1 else 'no CamDi flood report'}."

    text = "\n\n".join([
        f"### {province} · {int(year)}-{int(month):02d}",
        headline,
        outcome,
        "**Input coverage**\n\n" + format_coverage(row["input_coverage"]),
        "_The score is the model's estimate that CamDi records a flood report in this province and month, "
        "using data up to the previous month. Factors show what pushed the score up or down; they are "
        "not causes._",
    ])
    return text, factor_bar(row)


# ---------------------------------------------------------------- EDA and evaluation tabs

def eda_gallery(folder: Path = EDA) -> tuple[list[tuple[str, str]], str]:
    """Return ``(path, caption)`` pairs for the saved EDA charts and a status line."""
    paths = sorted(Path(folder).glob("*.png"))
    if not paths:
        return [], f"No EDA charts in `{_shown(folder)}`. Run `notebooks/01_flood_eda.ipynb` and `02_environment_eda.ipynb`."
    items = [(str(p), re.sub(r"^\d+_", "", p.stem).replace("_", " ").capitalize()) for p in paths]
    return items, f"{len(items)} charts from `{_shown(folder)}`."


def evaluation_view(folder: Path = EVALUATION):
    """Return the metrics table, the PR curve and a status line for the test years."""
    folder = Path(folder)
    metrics_path, predictions_path = folder / "metrics.json", folder / "test_predictions.csv"
    if not metrics_path.exists() or not predictions_path.exists():
        return None, None, f"No evaluation results in `{_shown(folder)}`. Run `python scripts/evaluate.py` (A-09)."

    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    columns = {"baseline": "Seasonal baseline", "model": "Logistic regression"}
    rows = [
        ("PR-AUC", lambda m: m["pr_auc"]),
        ("Precision", lambda m: m["precision"]),
        ("Recall", lambda m: m["recall"]),
        ("F1", lambda m: m["f1"]),
        ("Brier score (lower is better)", lambda m: m["brier"]),
    ]
    table = pd.DataFrame({
        "Metric": [name for name, _ in rows],
        **{label: [f"{get(metrics[key]):.3f}" for _, get in rows] for key, label in columns.items()},
    })
    table.loc[len(table)] = ["Threshold", *(f"{metrics['thresholds'][key]:.3f}" for key in columns)]

    predictions = pd.read_csv(predictions_path)
    fig = pr_curve(
        predictions["y_true"],
        {"Logistic regression": predictions["model_score"], "Seasonal baseline": predictions["baseline_score"]},
        thresholds={"Logistic regression": metrics["thresholds"]["model"],
                    "Seasonal baseline": metrics["thresholds"]["baseline"]},
        title=f"Test precision-recall ({' to '.join(metrics.get('scored_range', metrics.get('test_range', [])))})",
    )
    note = ""
    if metrics.get("unreliable_label_years"):
        years = ", ".join(str(y) for y in metrics["unreliable_label_years"])
        note = f" Months in {years} are excluded: CamDi holds a single report in each of those years."
    return table, fig, f"Test-period results from `{_shown(folder)}`.{note}"


def _image(path: Path) -> str | None:
    return str(path) if path.exists() else None


# ---------------------------------------------------------------- layout

def build_app(forecasts_path: Path = FORECASTS) -> gr.Blocks:
    forecasts, status = load_forecasts(forecasts_path)
    threshold = load_threshold()
    if forecasts is not None:
        months = forecasts["target_month"]
        default = _month(*DEFAULT_MONTH)
        start = default if (months == default).any() else months.max()
        years = sorted(months.dt.year.unique().tolist())
    else:
        start, years = _month(*DEFAULT_MONTH), [DEFAULT_MONTH[0]]

    with gr.Blocks(title="Cambodia flood-report forecasts") as demo:
        gr.Markdown(
            "# Cambodia flood-report forecasts\n"
            "One-month-ahead score for each province that CamDi will record a flood report, "
            "with the inputs that moved the score most."
        )
        with gr.Tab("Forecast"):
            gr.Markdown(status)
            with gr.Row():
                year = gr.Dropdown(years, value=start.year, label="Year")
                month = gr.Dropdown(
                    [(name, i + 1) for i, name in enumerate(MONTH_NAMES)], value=start.month, label="Month"
                )
            with gr.Row():
                with gr.Column(scale=3):
                    month_map = gr.Plot(label="Score by province")
                    summary = gr.Markdown()
                with gr.Column(scale=2):
                    province = gr.Dropdown([], label="Province", interactive=True)
                    details = gr.Markdown()
                    factors = gr.Plot(label="Top factors")

            def show_month(y, m, current):
                fig, text, names = month_view(forecasts, y, m, threshold)
                return fig, text, gr.Dropdown(choices=names, value=pick_province(names, current))

            def show_province(y, m, name):
                return province_view(forecasts, y, m, name, threshold)

            # The province details depend on the month too, so refresh them after
            # every month change. Province ``change`` would not fire when the
            # selected name stays the same, leaving the previous month's details.
            for event in (year.change, month.change, demo.load):
                event(show_month, [year, month, province], [month_map, summary, province]).then(
                    show_province, [year, month, province], [details, factors]
                )
            province.input(show_province, [year, month, province], [details, factors])

        with gr.Tab("EDA"):
            items, eda_status = eda_gallery()
            gr.Markdown(eda_status + " Full analysis and findings: `notebooks/01_flood_eda.ipynb` and "
                        "`notebooks/02_environment_eda.ipynb`.")
            gr.Gallery(items, columns=2, height="auto", object_fit="contain", label="Saved EDA charts")

        with gr.Tab("Evaluation"):
            table, pr_fig, eval_status = evaluation_view()
            gr.Markdown(eval_status)
            if table is not None:
                gr.Dataframe(table, label="Test metrics: seasonal baseline vs logistic regression", interactive=False)
                gr.Plot(pr_fig, label="Precision-recall")
                with gr.Row():
                    gr.Image(_image(EVALUATION / "confusion_matrix.png"), label="Confusion matrix (model)")
                    gr.Image(_image(EVALUATION / "calibration.png"), label="Calibration")
    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the local flood-forecast demo.")
    parser.add_argument("--forecasts", type=Path, default=FORECASTS, help="forecast CSV following the contract")
    parser.add_argument("--port", type=int, default=None, help="local port (default: Gradio's choice)")
    args = parser.parse_args()
    build_app(args.forecasts).launch(share=False, server_port=args.port, allowed_paths=[str(OUTPUTS)])


if __name__ == "__main__":
    main()
