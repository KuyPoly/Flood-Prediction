"""Plotly figures shared by the notebooks and the Gradio app.

Every function returns a ``plotly.graph_objects.Figure`` and never reads model
files, so callers decide which data to show.
"""

import json
import re
from collections.abc import Mapping
from functools import lru_cache

import geopandas as gpd
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.metrics import average_precision_score, precision_recall_curve

from flood_prediction.config import CONFIGS

RAISES = "#c0392b"  # factor pushes the score up
LOWERS = "#2e86c1"  # factor pushes the score down
MISSING = "#d9d9d9"
MONTH_LABELS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
SIMPLIFY_DEG = 0.01  # about 1 km; keeps the map light without visible change at country scale
PROVINCE_SHAPES = CONFIGS / "province_shapes.geojson"


@lru_cache(maxsize=1)
def _default_provinces() -> gpd.GeoDataFrame:
    """The 24 modelling provinces for maps, from the simplified copy in configs/.

    The full boundary file in data/ is not in Git, so maps use
    ``configs/province_shapes.geojson`` (written by ``write_province_shapes``)
    and work in a fresh clone.
    """
    from flood_prediction.config import load_provinces_table

    if not PROVINCE_SHAPES.exists():
        raise FileNotFoundError(
            f"{PROVINCE_SHAPES} is missing. Rebuild it with `python scripts/preprocess.py`."
        )
    provinces = gpd.read_file(PROVINCE_SHAPES)
    names = load_provinces_table().set_index("province_code")["province_name"]
    provinces["province_name"] = provinces["province_code"].map(names)
    return provinces


def write_province_shapes(path=None) -> None:
    """Simplify the full boundaries from data/ and save them for the maps."""
    from flood_prediction.data.boundaries import load_provinces

    shapes = load_provinces()[["province_code", "geometry"]]
    shapes["geometry"] = shapes.geometry.simplify(SIMPLIFY_DEG, preserve_topology=True).set_precision(1e-4)
    shapes.to_file(path or PROVINCE_SHAPES, driver="GeoJSON")
    _default_provinces.cache_clear()


def _geojson(provinces: gpd.GeoDataFrame) -> dict:
    shapes = provinces[["province_code", "geometry"]].copy()
    shapes["geometry"] = shapes.geometry.simplify(SIMPLIFY_DEG, preserve_topology=True)
    return json.loads(shapes.set_index("province_code").to_json())


def province_choropleth(
    df: pd.DataFrame,
    value_col: str,
    *,
    title: str | None = None,
    colorscale: str = "Blues",
    range_color: tuple[float, float] | None = None,
    value_format: str = ".2f",
    label: str | None = None,
    provinces: gpd.GeoDataFrame | None = None,
) -> go.Figure:
    """Map ``value_col`` by ``province_code``. Provinces without a value are grey.

    ``label`` names the value in the colour bar and hover text (default: the
    column name). ``provinces`` defaults to the 24 modelling provinces from
    ``load_provinces()``.
    """
    label = label or value_col
    if value_col not in df.columns:
        raise KeyError(f"Column {value_col!r} is not in the table.")
    provinces = _default_provinces() if provinces is None else provinces
    geojson = _geojson(provinces)
    names = dict(zip(provinces["province_code"], provinces.get("province_name", provinces["province_code"])))

    values = df[["province_code", value_col]].dropna()
    hover = [
        f"<b>{names.get(code, code)}</b><br>{label}: {value:{value_format}}"
        for code, value in zip(values["province_code"], values[value_col])
    ]
    fig = go.Figure(
        [
            go.Choropleth(
                geojson=geojson,
                locations=provinces["province_code"],
                z=np.zeros(len(provinces)),
                colorscale=[[0, MISSING], [1, MISSING]],
                showscale=False,
                text=[f"<b>{names[c]}</b><br>no value" for c in provinces["province_code"]],
                hoverinfo="text",
                marker_line_color="white",
                name="no value",
            ),
            go.Choropleth(
                geojson=geojson,
                locations=values["province_code"],
                z=values[value_col],
                zmin=None if range_color is None else range_color[0],
                zmax=None if range_color is None else range_color[1],
                colorscale=colorscale,
                text=hover,
                hoverinfo="text",
                marker_line_color="white",
                colorbar={"title": {"text": label}},
                name=value_col,
            ),
        ]
    )
    fig.update_geos(fitbounds="locations", visible=False)
    fig.update_layout(title=title, margin={"l": 0, "r": 0, "t": 40 if title else 10, "b": 0}, height=480)
    return fig


_NUMBER = r"[+\-−]?\d*\.?\d+(?:e[+\-]?\d+)?"
# "Rain (+0.80)" or "rainfall (t-1) +0.80": the value is the last token.
_PAIRS = (
    re.compile(rf"\s*(?P<name>.+?)\s*\(\s*(?P<value>{_NUMBER})\s*\)\s*$"),
    re.compile(r"\s*(?P<name>.+?)\s+(?P<value>[+\-−]\d*\.?\d+(?:e[+\-]?\d+)?)\s*$"),
)


def parse_top_factors(value) -> list[tuple[str, float]]:
    """Return ``[(feature, contribution), ...]`` from the forecast ``top_factors`` column.

    Accepts a JSON list of ``{"feature", "contribution"}`` objects or of
    ``[feature, contribution]`` pairs, a JSON object ``{feature: contribution}``,
    the same structures already parsed, or text like ``"Rain (+0.80); Month (-0.30)"``
    or ``"rainfall (t-1) +0.80; time of year -0.30"`` separated by ``;`` or ``|``.
    Empty values give an empty list; unreadable text raises ``ValueError``.
    """
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return []
        try:
            value = json.loads(text)
        except json.JSONDecodeError:
            pairs = []
            for part in re.split(r"[;|]", text):
                match = next((m for m in (p.match(part) for p in _PAIRS) if m), None)
                if not match:
                    raise ValueError(f"Cannot read top factor {part!r}.") from None
                pairs.append((match["name"], float(match["value"].replace("−", "-"))))
            return pairs
    if isinstance(value, Mapping):
        return [(str(k), float(v)) for k, v in value.items()]
    factors = []
    for item in value:
        if isinstance(item, Mapping):
            factors.append((str(item["feature"]), float(item["contribution"])))
        else:
            name, contribution = item
            factors.append((str(name), float(contribution)))
    return factors


def _message(text: str, title: str | None = None) -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(text=text, showarrow=False, font={"size": 14}, x=0.5, y=0.5, xref="paper", yref="paper")
    fig.update_layout(title=title, xaxis_visible=False, yaxis_visible=False, height=260)
    return fig


def factor_bar(row) -> go.Figure:
    """Horizontal bars of a forecast row's signed ``top_factors``.

    Red bars raise the score and blue bars lower it, with the largest effect on
    top. ``row`` is a Series or dict; ``province_name`` and ``target_month`` are
    used in the title when present.
    """
    row = dict(row)
    parts = []
    for key in ("province_name", "target_month"):
        value = row.get(key)
        if value is not None and pd.notna(value):
            parts.append(pd.Timestamp(value).strftime("%Y-%m") if key == "target_month" else str(value))
    label = " · ".join(parts)
    title = f"Top factors{': ' + label if label else ''}"
    try:
        factors = parse_top_factors(row.get("top_factors"))
    except (ValueError, TypeError, KeyError):
        return _message("Could not read the factors for this forecast.", title)
    if not factors:
        return _message("No factors available for this forecast.", title)

    factors = sorted(factors, key=lambda f: abs(f[1]))  # Plotly draws the last bar at the top
    names, values = zip(*factors)
    fig = go.Figure(
        go.Bar(
            x=list(values),
            y=list(names),
            orientation="h",
            marker_color=[RAISES if v > 0 else LOWERS for v in values],
            text=[f"{v:+.2f}" for v in values],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{y}: %{x:+.3f}<extra></extra>",
        )
    )
    # Leave room beyond the longest bar on each side so the value labels never
    # run into the factor names.
    low, high = min(0.0, *values), max(0.0, *values)
    pad = 0.3 * max(high - low, 1e-6)
    fig.update_xaxes(range=[low - (pad if low < 0 else 0), high + (pad if high > 0 else 0)])
    fig.add_vline(x=0, line_color="black", line_width=1)
    fig.update_layout(
        title=title,
        xaxis_title="Effect on log-odds (red raises, blue lowers)",
        height=120 + 45 * len(factors),
        margin={"l": 10, "r": 10, "t": 50, "b": 40},
    )
    return fig


def seasonal_line(
    df: pd.DataFrame,
    value_col: str,
    *,
    group_col: str | None = None,
    band: bool = True,
    title: str | None = None,
) -> go.Figure:
    """Median of ``value_col`` per calendar month, one line per ``group_col`` value.

    ``df`` needs a datetime ``month`` column. Without ``group_col`` a single line
    is drawn, with a 25th-75th percentile band when ``band`` is true.
    """
    data = df.assign(month_of_year=df["month"].dt.month)
    groups = [(None, data)] if group_col is None else list(data.groupby(group_col, sort=True))
    fig = go.Figure()
    for name, group in groups:
        stats = group.groupby("month_of_year")[value_col].quantile([0.25, 0.5, 0.75]).unstack()
        if band and group_col is None:
            # Zero-width lines: Plotly does not fill between traces drawn with mode="none".
            fig.add_trace(go.Scatter(
                x=stats.index, y=stats[0.75], mode="lines", line_width=0, showlegend=False, hoverinfo="skip",
            ))
            fig.add_trace(go.Scatter(
                x=stats.index, y=stats[0.25], mode="lines", line_width=0, fill="tonexty",
                fillcolor="rgba(31,119,180,0.2)", name="25th–75th percentile", hoverinfo="skip",
            ))
        fig.add_trace(go.Scatter(
            x=stats.index, y=stats[0.5], mode="lines+markers",
            name=str(name) if name is not None else f"median {value_col}",
        ))
    fig.update_layout(
        title=title or f"Seasonal cycle of {value_col}",
        xaxis={"tickmode": "array", "tickvals": list(range(1, 13)), "ticktext": MONTH_LABELS},
        yaxis_title=value_col,
        hovermode="x unified",
        height=420,
    )
    return fig


def pr_curve(
    y_true,
    scores: Mapping[str, np.ndarray],
    *,
    thresholds: Mapping[str, float] | None = None,
    title: str = "Precision-recall",
) -> go.Figure:
    """Precision-recall curves, one per entry of ``scores`` (name -> score array).

    The legend shows each curve's PR-AUC (average precision). A dashed line marks
    the positive rate (a model with no skill), and ``thresholds`` adds a marker at
    each model's operating point.
    """
    y_true = np.asarray(y_true, dtype=int)
    thresholds = thresholds or {}
    fig = go.Figure()
    for name, score in scores.items():
        score = np.asarray(score, dtype=float)
        precision, recall, _ = precision_recall_curve(y_true, score)
        # Drop scikit-learn's closing (recall 0, precision 1) point, which is not a real cutoff.
        precision, recall = precision[:-1], recall[:-1]
        auc = average_precision_score(y_true, score)
        fig.add_trace(go.Scatter(
            x=recall, y=precision, mode="lines", line_shape="hv", name=f"{name} (PR-AUC {auc:.3f})",
            hovertemplate="recall %{x:.2f}<br>precision %{y:.2f}<extra></extra>",
        ))
        if name in thresholds:
            predicted = score >= thresholds[name]
            tp = (predicted & (y_true == 1)).sum()
            point_precision = tp / predicted.sum() if predicted.any() else 0.0
            point_recall = tp / y_true.sum() if y_true.any() else 0.0
            fig.add_trace(go.Scatter(
                x=[point_recall], y=[point_precision], mode="markers", marker={"size": 11, "symbol": "x"},
                name=f"{name} threshold {thresholds[name]:.2f}",
            ))
    rate = y_true.mean() if len(y_true) else 0.0
    fig.add_trace(go.Scatter(
        x=[0, 1], y=[rate, rate], mode="lines", line={"dash": "dash", "color": "grey"},
        name=f"No skill ({rate:.1%} positive)",
    ))
    fig.update_layout(
        title=title, xaxis_title="Recall", yaxis_title="Precision",
        xaxis_range=[0, 1], yaxis_range=[0, 1.02], height=460,
    )
    return fig
