"""Exploratory data analysis. Runs on the training file only; the test file is not inspected here."""
from __future__ import annotations

import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # headless-safe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.utils import FIGURES_DIR, POSITIVE_LABEL, RESULTS_DIR, TARGET_COL

EDA_DIR = FIGURES_DIR / "eda"
sns.set_theme(style="whitegrid")


def _save(fig, name: str) -> None:
    EDA_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(EDA_DIR / f"{name}.png", dpi=150)
    plt.close(fig)


def _grid(n: int, ncols: int = 3):
    nrows = math.ceil(n / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 3.8 * nrows))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes[n:]:
        ax.set_visible(False)
    return fig, axes


def target_analysis(df: pd.DataFrame) -> pd.DataFrame:
    counts = df[TARGET_COL].value_counts()
    table = pd.DataFrame({
        "count": counts,
        "percent": (counts / counts.sum() * 100).round(2),
    })
    table.to_csv(RESULTS_DIR / "target_distribution.csv")
    imbalance = counts.max() / counts.min()
    print(f"\nTarget distribution:\n{table}\nImbalance ratio (majority/minority): {imbalance:.2f}")

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.bar(table.index.astype(str), table["count"])
    for i, (c, p) in enumerate(zip(table["count"], table["percent"])):
        ax.text(i, c, f"{p:.1f}%", ha="center", va="bottom")
    ax.set_title("Target distribution (training file)")
    ax.set_xlabel(TARGET_COL)
    ax.set_ylabel("Number of employees")
    _save(fig, "target_distribution")
    return table


def numeric_univariate(df: pd.DataFrame, num_cols) -> None:
    if not num_cols:
        return
    fig, axes = _grid(len(num_cols))
    for ax, col in zip(axes, num_cols):
        sns.histplot(df[col], bins=30, kde=True, ax=ax)
        ax.set_title(f"Distribution of {col}")
    _save(fig, "numeric_histograms")

    fig, axes = _grid(len(num_cols))
    for ax, col in zip(axes, num_cols):
        sns.boxplot(x=df[col], ax=ax)
        ax.set_title(f"Box plot of {col}")
    _save(fig, "numeric_boxplots")

    df[num_cols].describe().T.to_csv(RESULTS_DIR / "numeric_summary_statistics.csv")


def categorical_univariate(df: pd.DataFrame, cat_cols) -> None:
    if not cat_cols:
        return
    fig, axes = _grid(len(cat_cols))
    for ax, col in zip(axes, cat_cols):
        order = df[col].value_counts().index
        sns.countplot(data=df, x=col, order=order, ax=ax)
        ax.set_title(f"Counts of {col}")
        ax.set_xlabel("")
        ax.tick_params(axis="x", rotation=30)
    _save(fig, "categorical_countplots")

    rows = []
    for col in cat_cols:
        vc = df[col].value_counts().rename_axis("category").reset_index(name="count")
        vc.insert(0, "feature", col)
        rows.append(vc)
    pd.concat(rows, ignore_index=True).to_csv(RESULTS_DIR / "categorical_frequencies.csv", index=False)


def bivariate_categorical(df: pd.DataFrame, cat_cols) -> None:
    """Share of employees who left, per category. This shows the association, not causation."""
    if not cat_cols:
        return
    overall = (df[TARGET_COL] == POSITIVE_LABEL).mean() * 100
    rows = []
    for col in cat_cols:
        g = (
            df.groupby(col)[TARGET_COL]
            .agg(count="size", left_pct=lambda s: (s == POSITIVE_LABEL).mean() * 100)
            .reset_index()
            .rename(columns={col: "category"})
        )
        g.insert(0, "feature", col)
        rows.append(g)
    rates = pd.concat(rows, ignore_index=True)
    rates["left_pct"] = rates["left_pct"].round(2)
    rates.to_csv(RESULTS_DIR / "attrition_rate_by_category.csv", index=False)
    print(f"\nOverall share of employees who left: {overall:.2f}%")

    fig, axes = _grid(len(cat_cols))
    for ax, col in zip(axes, cat_cols):
        sub = rates[rates["feature"] == col]
        ax.bar(sub["category"].astype(str), sub["left_pct"])
        ax.axhline(overall, color="red", linestyle="--", label=f"Overall {overall:.1f}%")
        ax.set_title(f"Attrition rate by {col}")
        ax.set_ylabel("% who left")
        ax.set_xlabel("")
        ax.tick_params(axis="x", rotation=30)
        ax.legend(fontsize=8)
    _save(fig, "bivariate_attrition_by_category")


def bivariate_numeric(df: pd.DataFrame, num_cols) -> None:
    if not num_cols:
        return
    df.groupby(TARGET_COL)[num_cols].mean().T.to_csv(RESULTS_DIR / "numeric_mean_by_attrition.csv")
    fig, axes = _grid(len(num_cols))
    for ax, col in zip(axes, num_cols):
        sns.boxplot(data=df, x=TARGET_COL, y=col, ax=ax)
        ax.set_title(f"{col} by Attrition")
        ax.set_xlabel("")
    _save(fig, "bivariate_numeric_by_attrition")


def correlation_analysis(df: pd.DataFrame, num_cols):
    if len(num_cols) < 2:
        return None
    data = df[num_cols].copy()
    data["Attrition (Left=1)"] = (df[TARGET_COL] == POSITIVE_LABEL).astype(int)
    corr = data.corr()
    corr.to_csv(RESULTS_DIR / "correlation_matrix.csv")

    size = max(7, 0.6 * len(corr))
    fig, ax = plt.subplots(figsize=(size, size * 0.85))
    sns.heatmap(corr, annot=len(corr) <= 12, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Correlation heatmap (numerical features and attrition)")
    _save(fig, "correlation_heatmap")
    return corr


def outlier_report(df: pd.DataFrame, num_cols) -> pd.DataFrame:
    """IQR-based outlier counts. Outliers are reported, not removed."""
    rows = []
    for col in num_cols:
        q1, q3 = df[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        n = int(((df[col] < lo) | (df[col] > hi)).sum())
        rows.append({
            "feature": col, "q1": q1, "q3": q3, "lower_fence": lo, "upper_fence": hi,
            "n_outliers": n, "percent": round(n / len(df) * 100, 2),
        })
    report = pd.DataFrame(rows)
    report.to_csv(RESULTS_DIR / "outlier_report.csv", index=False)
    return report


def run_eda(df: pd.DataFrame, num_cols, cat_cols) -> dict:
    print("\n========== EXPLORATORY DATA ANALYSIS ==========")
    results = {"target": target_analysis(df)}
    numeric_univariate(df, num_cols)
    categorical_univariate(df, cat_cols)
    bivariate_categorical(df, cat_cols)
    bivariate_numeric(df, num_cols)
    results["correlation"] = correlation_analysis(df, num_cols)
    results["outliers"] = outlier_report(df, num_cols)
    print(f"EDA figures saved to {EDA_DIR}")
    return results