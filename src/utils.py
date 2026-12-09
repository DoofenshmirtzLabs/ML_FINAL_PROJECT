"""Shared constants, paths and helpers used across the project."""
from __future__ import annotations

import json
import random
import re
from pathlib import Path

import numpy as np

SEED = 42
VALIDATION_SIZE = 0.20
CV_FOLDS = 5

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "reports" / "figures"

# Schema facts taken from the sample you shared. The code still verifies them at runtime.
TARGET_COL = "Attrition"
POSITIVE_LABEL = "Left"     # class of interest, encoded as 1
NEGATIVE_LABEL = "Stayed"   # encoded as 0
ID_CANDIDATES = ["Employee ID", "EmployeeID", "employee_id"]


def ensure_dirs() -> None:
    for d in (DATA_DIR, MODELS_DIR, RESULTS_DIR, FIGURES_DIR):
        d.mkdir(parents=True, exist_ok=True)


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def _to_builtin(obj):
    """Convert numpy types into plain Python types so they can be written as JSON."""
    if isinstance(obj, dict):
        return {str(k): _to_builtin(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_builtin(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def save_json(obj, path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(_to_builtin(obj), f, indent=2, ensure_ascii=False)