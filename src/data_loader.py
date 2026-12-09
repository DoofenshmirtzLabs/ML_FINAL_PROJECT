"""Loading, inspecting, cleaning and splitting the attrition data."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.preprocessing import engineer_features
from src.utils import (
    DATA_DIR, ID_CANDIDATES, NEGATIVE_LABEL, POSITIVE_LABEL, SEED, TARGET_COL, VALIDATION_SIZE,
)


def load_csv(path) -> pd.DataFrame:
    """Read a CSV and strip stray whitespace from column names and text cells."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Place train.csv and test.csv in data/.")
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].str.strip()
    return df


def detect_id_column(df: pd.DataFrame):
    for col in ID_CANDIDATES:
        if col in df.columns:
            return col
    return None


def inspect_dataframe(df: pd.DataFrame, name: str, id_col=None) -> dict:
    """Print and return a structural summary of a DataFrame."""
    print(f"\n===== {name} =====")
    print("Shape (rows, columns):", df.shape)
    print("Columns:", list(df.columns))
    print("\nData types:\n" + df.dtypes.to_string())
    print("\nSample records:\n" + df.head().to_string())

    missing = df.isna().sum()
    missing_nonzero = missing[missing > 0]
    print("\nMissing values:", "none" if missing_nonzero.empty else "\n" + missing_nonzero.to_string())

    n_dup = int(df.duplicated().sum())
    print("Exact duplicate rows:", n_dup)
    if id_col is not None and id_col in df.columns:
        print(f"Duplicated {id_col} values:", int(df[id_col].duplicated().sum()))
        print(f"{id_col} is unique:", bool(df[id_col].is_unique))

    print("\nUnique values per text column:")
    for col in df.select_dtypes(include="object").columns:
        values = sorted(df[col].dropna().unique().tolist())
        print(f"  {col}: {len(values)} unique -> {values[:12]}")

    return {
        "shape": list(df.shape),
        "columns": list(df.columns),
        "dtypes": {c: str(t) for c, t in df.dtypes.items()},
        "missing_values": {c: int(v) for c, v in missing_nonzero.items()},
        "duplicate_rows": n_dup,
    }


def schema_diff(train: pd.DataFrame, test: pd.DataFrame) -> dict:
    diff = {
        "only_in_train": sorted(set(train.columns) - set(test.columns)),
        "only_in_test": sorted(set(test.columns) - set(train.columns)),
    }
    print("\nSchema comparison:", diff)
    return diff


def encode_target(y: pd.Series) -> pd.Series:
    """Map Stayed -> 0 and Left -> 1. Fails loudly on unexpected labels or missing values."""
    if y.isna().any():
        raise ValueError("Target contains missing values.")
    mapping = {NEGATIVE_LABEL: 0, POSITIVE_LABEL: 1}
    unknown = set(y.unique()) - set(mapping)
    if unknown:
        raise ValueError(f"Unexpected target labels {unknown}; expected {set(mapping)}.")
    return y.map(mapping).astype(int)


def split_features_target(df: pd.DataFrame, id_col):
    """Separate features, target (if present) and identifier (if present)."""
    y = df[TARGET_COL] if TARGET_COL in df.columns else None
    ids = df[id_col] if (id_col and id_col in df.columns) else None
    drop = [c for c in (id_col, TARGET_COL) if c and c in df.columns]
    return df.drop(columns=drop), y, ids


def prepare_data(data_dir: Path = DATA_DIR) -> dict:
    """Load, check and split the data. Returns everything the downstream steps need."""
    train_raw = load_csv(Path(data_dir) / "train.csv")
    test_raw = load_csv(Path(data_dir) / "test.csv")

    id_col = detect_id_column(train_raw)
    train_info = inspect_dataframe(train_raw, "train.csv", id_col=id_col)
    test_info = inspect_dataframe(test_raw, "test.csv", id_col=id_col)
    diff = schema_diff(train_raw, test_raw)

    if TARGET_COL not in train_raw.columns:
        raise ValueError(f"Target column '{TARGET_COL}' not found in train.csv.")
    test_has_labels = TARGET_COL in test_raw.columns
    print(f"\nTarget present in test.csv: {test_has_labels}")

    # Remove exact duplicates (all columns, including the label) from the training file only.
    n_raw = len(train_raw)
    train_raw = train_raw.drop_duplicates().reset_index(drop=True)
    n_dropped = n_raw - len(train_raw)
    print(f"Exact duplicate training rows removed: {n_dropped}")

    # Training features and labels, then a stratified train/validation split.
    X_all, y_text, _ = split_features_target(train_raw, id_col)
    X_all = engineer_features(X_all)
    y_all = encode_target(y_text)
    num_cols = X_all.select_dtypes(include="number").columns.tolist()
    cat_cols = [c for c in X_all.columns if c not in num_cols]

    X_train, X_val, y_train, y_val = train_test_split(
        X_all, y_all, test_size=VALIDATION_SIZE, stratify=y_all, random_state=SEED
    )

    # Test features must match the training schema exactly.
    X_test, y_test_text, test_ids = split_features_target(test_raw, id_col)
    X_test = engineer_features(X_test)
    if set(X_test.columns) != set(X_all.columns):
        raise ValueError(
            "Feature columns differ between train and test: "
            f"{set(X_test.columns) ^ set(X_all.columns)}"
        )
    X_test = X_test[X_all.columns]
    y_test = encode_target(y_test_text) if test_has_labels else None

    summary = {
        "train_rows_raw": n_raw,
        "train_rows_after_dedup": len(train_raw),
        "duplicate_training_rows_removed": n_dropped,
        "train_split_rows": int(len(X_train)),
        "validation_split_rows": int(len(X_val)),
        "test_rows": int(len(X_test)),
        "test_has_labels": test_has_labels,
        "id_column": id_col,
        "numerical_features": num_cols,
        "categorical_features": cat_cols,
        "target_counts_train": train_raw[TARGET_COL].value_counts().to_dict(),
        "schema_difference": diff,
        "train_inspection": train_info,
        "test_inspection": test_info,
    }

    print(f"\nSplit sizes -> train: {len(X_train)}, validation: {len(X_val)}, test: {len(X_test)}")
    print(f"Numerical features ({len(num_cols)}): {num_cols}")
    print(f"Categorical features ({len(cat_cols)}): {cat_cols}")

    return {
        "X_train": X_train, "y_train": y_train,
        "X_val": X_val, "y_val": y_val,
        "X_test": X_test, "y_test": y_test, "test_ids": test_ids,
        "id_col": id_col,
        "num_cols": num_cols, "cat_cols": cat_cols,
        "eda_df": train_raw,
        "test_has_labels": test_has_labels,
        "summary": summary,
    }