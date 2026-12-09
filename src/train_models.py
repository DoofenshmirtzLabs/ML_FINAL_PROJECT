"""Model definitions, hyperparameter search, and validation evaluation."""
from __future__ import annotations

import traceback

import pandas as pd
from sklearn.base import clone
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    GridSearchCV, RandomizedSearchCV, StratifiedKFold, train_test_split,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from src.evaluate import classification_report_dict, compute_metrics, positive_scores
from src.preprocessing import build_preprocessor
from src.utils import CV_FOLDS, SEED

SCORING = ["accuracy", "precision", "recall", "f1", "roc_auc"]
REFIT_METRIC = "roc_auc"
# SVC training cost grows quickly with row count. Its search uses a stratified subsample of
# the training split; validation is still scored on the full validation split. Documented as a limitation.
SVC_MAX_TRAIN_ROWS = 15000


def model_specs() -> dict:
    """Candidate models, preprocessing choice and search space.

    Grids are kept small enough to run on a laptop. Increase them only if runtime allows.
    """
    return {
        "Logistic Regression": dict(
            estimator=LogisticRegression(max_iter=2000, random_state=SEED),
            scale=True, search="grid",
            params={"clf__C": [0.01, 0.1, 1, 10], "clf__class_weight": [None, "balanced"]},
        ),
        "Naive Bayes": dict(
            estimator=GaussianNB(), scale=True, search="grid",
            params={"clf__var_smoothing": [1e-9, 1e-7, 1e-5]},
        ),
        "Linear Discriminant Analysis": dict(
            estimator=LinearDiscriminantAnalysis(), scale=True, search="grid",
            params=[
                {"clf__solver": ["svd"]},
                {"clf__solver": ["lsqr"], "clf__shrinkage": [None, "auto"]},
            ],
        ),
        "Decision Tree": dict(
            estimator=DecisionTreeClassifier(random_state=SEED), scale=False, search="grid",
            params={
                "clf__max_depth": [3, 5, 8, None],
                "clf__min_samples_leaf": [1, 20, 50],
                "clf__class_weight": [None, "balanced"],
            },
        ),
        "Random Forest": dict(
            estimator=RandomForestClassifier(random_state=SEED, n_jobs=1),
            scale=False, search="random", n_iter=12,
            params={
                "clf__n_estimators": [200, 400],
                "clf__max_depth": [None, 10, 20],
                "clf__min_samples_leaf": [1, 5, 10],
                "clf__max_features": ["sqrt", 0.5],
                "clf__class_weight": [None, "balanced"],
            },
        ),
        "Gradient Boosting": dict(
            estimator=GradientBoostingClassifier(random_state=SEED),
            scale=False, search="random", n_iter=12,
            params={
                "clf__learning_rate": [0.05, 0.1],
                "clf__n_estimators": [100, 200],
                "clf__max_depth": [2, 3, 4],
                "clf__subsample": [0.8, 1.0],
            },
        ),
        "Support Vector Classifier": dict(
            estimator=SVC(kernel="rbf", random_state=SEED),
            scale=True, search="random", n_iter=6,
            params={"clf__C": [0.1, 1, 10], "clf__gamma": ["scale"], "clf__class_weight": [None, "balanced"]},
            max_train_rows=SVC_MAX_TRAIN_ROWS,
        ),
    }


def _fit_subset(X, y, max_rows):
    if max_rows is None or len(X) <= max_rows:
        return X, y
    X_sub, _, y_sub, _ = train_test_split(X, y, train_size=max_rows, stratify=y, random_state=SEED)
    return X_sub, y_sub


def tune_model(spec, num_cols, cat_cols, X_fit, y_fit):
    """Cross-validated search over one model's grid. Uses only the data passed in (training split)."""
    pipe = Pipeline([
        ("preprocessor", build_preprocessor(num_cols, cat_cols, scale=spec["scale"])),
        ("clf", clone(spec["estimator"])),
    ])
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)
    common = dict(scoring=SCORING, refit=REFIT_METRIC, cv=cv, n_jobs=-1, error_score="raise")
    if spec["search"] == "grid":
        search = GridSearchCV(pipe, spec["params"], **common)
    else:
        search = RandomizedSearchCV(pipe, spec["params"], n_iter=spec["n_iter"], random_state=SEED, **common)
    search.fit(X_fit, y_fit)
    return search


def train_all(num_cols, cat_cols, X_train, y_train, X_val, y_val):
    """Tune every candidate, then score each best estimator on the validation split.

    Failed models are recorded with their error message rather than silently dropped.
    """
    rows, fitted, detail, errors = [], {}, {}, {}
    for name, spec in model_specs().items():
        print(f"\n--- Tuning {name} ---")
        try:
            X_fit, y_fit = _fit_subset(X_train, y_train, spec.get("max_train_rows"))
            search = tune_model(spec, num_cols, cat_cols, X_fit, y_fit)
            best = search.best_estimator_
            idx = search.best_index_

            cv_scores = {m: float(search.cv_results_[f"mean_test_{m}"][idx]) for m in SCORING}
            y_pred = best.predict(X_val)
            y_score = positive_scores(best, X_val)
            val = compute_metrics(y_val, y_pred, y_score)
            report = classification_report_dict(y_val, y_pred)

            fitted[name] = best
            detail[name] = {
                "best_params": search.best_params_,
                "cv": cv_scores,
                "validation": val,
                "classification_report": report,
                "val_pred": y_pred,
                "val_score": y_score,
                "training_rows": int(len(X_fit)),
            }
            rows.append({
                "Model": name,
                "Best Parameters": str(search.best_params_),
                "Status": "ok",
                "CV ROC-AUC": cv_scores["roc_auc"],
                "CV Recall": cv_scores["recall"],
                "Validation Accuracy": val["accuracy"],
                "Validation Precision": val["precision"],
                "Validation Recall": val["recall"],
                "Validation F1-score": val["f1"],
                "Validation ROC-AUC": val["roc_auc"],
                "Validation PR-AUC": val["pr_auc"],
                "Training Rows": int(len(X_fit)),
            })
            print(f"Best parameters: {search.best_params_}")
            print(f"CV ROC-AUC {cv_scores['roc_auc']:.4f} | Validation ROC-AUC {val['roc_auc']:.4f} "
                  f"| Validation Recall (Left) {val['recall']:.4f}")
        except Exception as exc:
            message = f"{type(exc).__name__}: {exc}"
            errors[name] = message
            rows.append({"Model": name, "Status": f"failed: {message}"})
            print(f"FAILED: {message}")
            traceback.print_exc()

    results = pd.DataFrame(rows).sort_values("Validation ROC-AUC", ascending=False, na_position="last")
    return results.reset_index(drop=True), fitted, detail, errors


def select_best_model(results: pd.DataFrame) -> str:
    """Highest validation ROC-AUC wins. Ties go to higher validation recall for the Left class.

    Selection uses the validation split, so the validation scores for the selected model are
    optimistic. The untouched test set gives the unbiased estimate when labels are available.
    """
    ok = results[results["Status"] == "ok"]
    if ok.empty:
        raise RuntimeError("No model trained successfully.")
    ranked = ok.sort_values(["Validation ROC-AUC", "Validation Recall"], ascending=False)
    return ranked.iloc[0]["Model"]