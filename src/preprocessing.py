"""Preprocessing shared by all models. Each model's Pipeline fits these steps on training data only."""
from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def engineer_features(X: pd.DataFrame) -> pd.DataFrame:
    """Hook for row-wise feature engineering. Currently returns the features unchanged.

    Add a feature here only if EDA justifies it. Apply the same function to train, validation and test.
    """
    return X.copy()


def build_preprocessor(num_cols, cat_cols, scale: bool = True) -> ColumnTransformer:
    """Numerical: median imputation, optional standard scaling.
    Categorical: most-frequent imputation, one-hot encoding (unknown categories are ignored at prediction time).

    scale=False is used for tree-based models, which do not need scaled inputs.
    One-hot encoding is used for all categoricals, so no order is assumed. Ordinal encoding of
    fields such as Job Level or Education Level could be tested later as a comparison.
    """
    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scaler", StandardScaler()))

    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(num_steps), num_cols),
            ("cat", cat_pipe, cat_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )