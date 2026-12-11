"""Project paths and loaders for the files in configs/.

Requires an editable install (pip install -e .) so the root resolves to the repo.
"""

from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = ROOT / "configs"


def _load_yaml(name: str) -> dict:
    with open(CONFIGS / name, encoding="utf-8") as file:
        return yaml.safe_load(file)


_paths = _load_yaml("paths.yaml")
DATA = ROOT / _paths["data"]
PROCESSED = ROOT / _paths["processed"]
SOURCE = ROOT / _paths["source"]
OUTPUTS = ROOT / _paths["outputs"]


def load_split() -> dict:
    """Return the chronological split from configs/split.yaml."""
    return _load_yaml("split.yaml")


def load_provinces_table() -> pd.DataFrame:
    """Return configs/provinces.csv with codes kept as text."""
    return pd.read_csv(CONFIGS / "provinces.csv", dtype=str)
