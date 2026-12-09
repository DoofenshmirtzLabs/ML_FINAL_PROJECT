"""Metrics, plots and interpretability helpers."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # headless-safe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from src.utils import NEGATIVE_LABEL, POSITIVE_LABEL, SEED

CLASS_NAMES = [NEGATIVE_LABEL, POSITIVE_LABEL]  # index 0 = Stayed, 1 = Left


def positive_scores(pipeline, X):
    """Score for the Left class: probability if the model supports it, otherwise the decision function."""
    if hasattr(pipeline, "predict_proba"):
        return pipeline.predict_proba(X)[:, 1]
    return pipeline.decision_function(X)


def compute_metrics(y_true, y_pred, y_score) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_score)),
        "pr_auc": float(average_precision_score(y_true, y_score)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }


def classification_report_dict(y_true, y_pred) -> dict:
    return classification_report(
        y_true, y_pred, target_names=CLASS_NAMES, output_dict=True, zero_division=0
    )


def _save(fig, path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_confusion(y_true, y_pred, title: str, path) -> None:
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ConfusionMatrixDisplay(cm, display_labels=CLASS_NAMES).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(title)
    _save(fig, path)


def plot_curves(curves: dict, kind: str, title: str, path) -> None:
    """kind='roc' or 'pr'. curves maps model name -> (y_true, score)."""
    fig, ax = plt.subplots(figsize=(7, 6))
    for name, (y_true, score) in curves.items():
        if kind == "roc":
            fpr, tpr, _ = roc_curve(y_true, score)
            ax.plot(fpr, tpr, label=f"{name} (AUC={roc_auc_score(y_true, score):.3f})")
        else:
            prec, rec, _ = precision_recall_curve(y_true, score)
            ax.plot(rec, prec, label=f"{name} (AP={average_precision_score(y_true, score):.3f})")
    if kind == "roc":
        ax.plot([0, 1], [0, 1], "k--", label="Chance")
        ax.set_xlabel("False positive rate")
        ax.set_ylabel("True positive rate (recall, Left)")
    else:
        ax.set_xlabel("Recall (Left)")
        ax.set_ylabel("Precision (Left)")
    ax.set_title(title)
    ax.legend(fontsize=8)
    _save(fig, path)


def plot_model_comparison(results: pd.DataFrame, path) -> None:
    ok = results[results["Status"] == "ok"].set_index("Model")
    cols = ["Validation ROC-AUC", "Validation Precision", "Validation Recall", "Validation F1-score"]
    ax = ok[cols].plot.bar(figsize=(10, 5), rot=30)
    ax.set_title("Model comparison on validation data")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=8)
    _save(ax.figure, path)


def permutation_table(pipeline, X, y, path) -> pd.DataFrame:
    """Permutation importance on original input columns (ROC-AUC drop when a column is shuffled)."""
    result = permutation_importance(
        pipeline, X, y, scoring="roc_auc", n_repeats=5, random_state=SEED, n_jobs=-1
    )
    table = (
        pd.DataFrame({
            "feature": X.columns,
            "importance_mean": result.importances_mean,
            "importance_std": result.importances_std,
        })
        .sort_values("importance_mean", ascending=False)
        .reset_index(drop=True)
    )
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)
    return table


def native_importance(pipeline):
    """Model-internal importance on the transformed features, if the model provides one.

    Tree ensembles: impurity-based importance. Linear models: absolute coefficients (inputs are
    scaled, so magnitudes are comparable only within the model). Returns None otherwise.
    """
    pre = pipeline.named_steps["preprocessor"]
    clf = pipeline.named_steps["clf"]
    if hasattr(clf, "feature_importances_"):
        values, method = clf.feature_importances_, "impurity-based importance"
    elif hasattr(clf, "coef_"):
        values, method = np.abs(np.ravel(clf.coef_)), "absolute coefficient"
    else:
        return None
    names = pre.get_feature_names_out()
    if len(names) != len(values):
        raise ValueError(f"Feature name count ({len(names)}) does not match importance count ({len(values)}).")
    return (
        pd.DataFrame({"feature": names, "importance": values, "method": method})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )


def plot_top_features(table: pd.DataFrame, value_col: str, title: str, path, top: int = 15) -> None:
    data = table.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 0.4 * len(data) + 1.5))
    ax.barh(data["feature"], data[value_col])
    ax.set_title(title)
    ax.set_xlabel(value_col)
    _save(fig, path)