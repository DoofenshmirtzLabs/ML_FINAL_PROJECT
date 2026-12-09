"""Employee Attrition Prediction: Streamlit application.

Reads only artifacts written by run_pipeline.py:
  models/best_model.pkl, results/*, reports/figures/*
  data/train.csv is optional and is used only to set input ranges on the Predict page.

Run from the project root:
    streamlit run app/app.py
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "reports" / "figures"
DATA_DIR = ROOT / "data"

POSITIVE_LABEL = "Left"    # class of interest
NEGATIVE_LABEL = "Stayed"

# Used only if data/train.csv is missing. Matches the numerical features in the run.
FALLBACK_RANGES = {
    "Age": (18, 70),
    "Years at Company": (0, 50),
    "Monthly Income": (0, 25000),
    "Number of Promotions": (0, 10),
    "Distance from Home": (0, 100),
    "Number of Dependents": (0, 10),
    "Company Tenure": (0, 200),
}

st.set_page_config(page_title="Employee Attrition Prediction", layout="wide")

# ---------- Startup check ----------
REQUIRED = [
    MODELS_DIR / "best_model.pkl",
    RESULTS_DIR / "best_model_metadata.json",
    RESULTS_DIR / "dataset_summary.json",
    RESULTS_DIR / "model_comparison.csv",
]
missing = [p for p in REQUIRED if not p.exists()]
if missing:
    st.error("Required artifacts are missing. Run `python run_pipeline.py` from the project root first.")
    st.markdown("\n".join(f"- `{p.relative_to(ROOT)}`" for p in missing))
    st.stop()


# ---------- Loaders (cached) ----------
@st.cache_resource
def load_model():
    return joblib.load(MODELS_DIR / "best_model.pkl")


@st.cache_data
def load_json(name: str):
    path = RESULTS_DIR / name
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_csv(name: str, index_col=None):
    path = RESULTS_DIR / name
    if not path.exists():
        return None
    return pd.read_csv(path, index_col=index_col)


@st.cache_data
def numeric_ranges(num_cols: tuple) -> dict:
    """Min, max and median per numerical feature from the training file. Empty if the file is absent."""
    path = DATA_DIR / "train.csv"
    if not path.exists():
        return {}
    df = pd.read_csv(path, usecols=list(num_cols))
    return {c: (int(df[c].min()), int(df[c].max()), int(df[c].median())) for c in num_cols}


def show_figure(relative: str, caption: str = "") -> None:
    path = FIGURES_DIR / relative
    if path.exists():
        st.image(str(path), caption=caption)
    else:
        st.info(f"Figure not found: reports/figures/{relative}")


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


# ---------- Artifacts used across pages ----------
model = load_model()
metadata = load_json("best_model_metadata.json")
dataset_summary = load_json("dataset_summary.json")

BEST = metadata["best_model"]
FEATURE_ORDER = metadata["input_feature_order"]   # exact column order used in training
NUM_COLS = metadata["numerical_features"]
CAT_COLS = metadata["categorical_features"]


def category_options(pipeline) -> dict:
    """Category values exactly as the fitted encoder saw them in training."""
    onehot = pipeline.named_steps["preprocessor"].named_transformers_["cat"].named_steps["onehot"]
    return {col: [str(v) for v in cats] for col, cats in zip(CAT_COLS, onehot.categories_)}


def numeric_bounds(col: str, ranges: dict):
    if col in ranges:
        return ranges[col]
    lo, hi = FALLBACK_RANGES[col]
    return lo, hi, (lo + hi) // 2


# ---------- Pages ----------
def page_home():
    st.title("Employee Attrition Prediction")
    st.write(
        f"This application estimates whether an employee is likely to **stay** or **leave**. "
        f"The final model is **{BEST}**, selected by validation ROC-AUC. "
        "It is a course project, not a tool for employment decisions."
    )

    shape = dataset_summary["train_inspection"]["shape"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Training file rows", f"{shape[0]:,}")
    c2.metric("Columns in training file", shape[1])
    c3.metric("Test file rows", f"{dataset_summary['test_rows']:,}")
    c4.metric("Test file has labels", "Yes" if dataset_summary["test_has_labels"] else "No")

    tm = metadata.get("test_metrics")
    if tm:
        c5, c6 = st.columns(2)
        c5.metric("Test ROC-AUC (selected model)", f"{tm['roc_auc']:.4f}")
        c6.metric("Test recall for Left", f"{tm['recall']:.4f}")

    st.subheader("How the project works")
    st.markdown(
        "1. Load both files and check their schemas.\n"
        "2. Explore the training file (EDA).\n"
        "3. Tune seven classifiers with stratified cross-validation on the training split.\n"
        "4. Select the best model on the validation split.\n"
        "5. Evaluate that model once on the test file, if it has labels."
    )


def page_dataset():
    st.title("Dataset overview")
    st.write(
        f"Duplicate training rows removed: **{dataset_summary['duplicate_training_rows_removed']}**. "
        f"Train split: **{dataset_summary['train_split_rows']:,}** rows. "
        f"Validation split: **{dataset_summary['validation_split_rows']:,}** rows."
    )

    target = load_csv("target_distribution.csv", index_col=0)
    if target is not None:
        st.subheader("Target distribution (training file)")
        st.dataframe(target)
        show_figure("eda/target_distribution.png", "Target distribution")
        st.caption("Classes are roughly balanced, so accuracy alone does not hide a majority-class effect.")

    st.subheader("Feature types")
    st.write(f"**Numerical ({len(NUM_COLS)}):** " + ", ".join(NUM_COLS))
    st.write(f"**Categorical ({len(CAT_COLS)}):** " + ", ".join(CAT_COLS))

    rates = load_csv("attrition_rate_by_category.csv")
    if rates is not None:
        st.subheader("Share of employees who left, by category")
        feature = st.selectbox("Feature", rates["feature"].unique())
        sub = rates[rates["feature"] == feature].set_index("category")["left_pct"]
        st.bar_chart(sub)
        st.caption("This shows association in the training data, not causation.")

    numeric_stats = load_csv("numeric_summary_statistics.csv", index_col=0)
    if numeric_stats is not None:
        with st.expander("Numerical summary statistics"):
            st.dataframe(numeric_stats.round(2))

    outliers = load_csv("outlier_report.csv")
    if outliers is not None:
        with st.expander("Outlier report (IQR rule, reported not removed)"):
            st.dataframe(outliers.round(2))

    with st.expander("EDA figures"):
        for name, cap in [
            ("eda/numeric_histograms.png", "Numerical distributions"),
            ("eda/numeric_boxplots.png", "Numerical box plots"),
            ("eda/categorical_countplots.png", "Categorical counts"),
            ("eda/bivariate_attrition_by_category.png", "Attrition rate by category"),
            ("eda/bivariate_numeric_by_attrition.png", "Numerical features by attrition"),
            ("eda/correlation_heatmap.png", "Correlation heatmap"),
        ]:
            show_figure(name, cap)


def page_models():
    st.title("Model comparison")
    st.write(f"Selected model: **{BEST}**. Selection rule: {metadata['selection_rule']}.")

    comp = load_csv("model_comparison.csv")
    metric_cols = [c for c in comp.columns if c.startswith(("CV", "Validation"))]
    st.subheader("Scores for every candidate")
    st.dataframe(comp[["Model", "Status"] + metric_cols].round(4))

    with st.expander("Best hyperparameters for each model"):
        st.dataframe(comp[["Model", "Best Parameters"]].dropna())

    show_figure("evaluation/model_comparison.png", "Validation comparison")
    col_a, col_b = st.columns(2)
    with col_a:
        show_figure("evaluation/roc_curves_validation.png", "ROC curves (validation)")
    with col_b:
        show_figure("evaluation/pr_curves_validation.png", "Precision-Recall curves (validation)")

    st.subheader("Classification report and confusion matrix")
    reports = load_json("classification_reports.json")
    if reports:
        chosen = st.selectbox("Model", list(reports.keys()), index=list(reports.keys()).index(BEST)
                              if BEST in reports else 0)
        rep = reports[chosen]
        st.write(f"Accuracy: **{rep['accuracy']:.4f}**")
        st.dataframe(pd.DataFrame({k: v for k, v in rep.items() if isinstance(v, dict)}).T.round(4))
        show_figure(f"evaluation/confusion/{slug(chosen)}.png", f"{chosen}: validation confusion matrix")

    if metadata.get("test_metrics"):
        st.subheader("Selected model on the test file")
        tm = metadata["test_metrics"]
        st.dataframe(pd.DataFrame([{k: tm[k] for k in ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]}]).round(4))
        show_figure("evaluation/confusion/test_best_model.png", "Test confusion matrix")


def page_predict():
    st.title("Predict attrition")
    st.caption(
        "Enter the employee's details. The saved preprocessing pipeline is applied exactly as in training. "
        "Employee ID is not used."
    )

    cats = category_options(model)
    ranges = numeric_ranges(tuple(NUM_COLS))
    if not ranges:
        st.info("data/train.csv not found, so default numerical ranges are used.")
    else:
        st.caption("Numerical inputs are limited to the range seen in the training file.")

    threshold = st.slider("Decision threshold for 'Left'", 0.05, 0.95, 0.50, 0.05,
                          help="Probability at or above which the employee is classed as Left. "
                               "0.50 is the default. Lower values flag more employees.")

    with st.form("predict_form"):
        col_a, col_b = st.columns(2)
        numeric, categorical = {}, {}

        for i, col in enumerate(NUM_COLS):
            lo, hi, default = numeric_bounds(col, ranges)
            container = col_a if i % 2 == 0 else col_b
            numeric[col] = int(container.number_input(col, min_value=int(lo), max_value=int(hi),
                                                      value=int(default), step=1))

        for i, col in enumerate(CAT_COLS):
            container = col_a if (len(NUM_COLS) + i) % 2 == 0 else col_b
            categorical[col] = container.selectbox(col, cats[col])

        submitted = st.form_submit_button("Predict")

    if submitted:
        values = {**numeric, **categorical}
        X = pd.DataFrame([[values[c] for c in FEATURE_ORDER]], columns=FEATURE_ORDER)
        proba_left = float(model.predict_proba(X)[0, 1])
        label = POSITIVE_LABEL if proba_left >= threshold else NEGATIVE_LABEL

        c1, c2 = st.columns(2)
        c1.metric("Predicted outcome", label)
        c2.metric("Estimated probability of leaving", f"{proba_left:.1%}")
        st.progress(proba_left)

        with st.expander("Input passed to the pipeline"):
            st.dataframe(X.T.rename(columns={0: "value"}))

        st.warning(
            "This estimate reflects patterns in one dataset. It does not explain why an employee might leave, "
            "and it must not be used to make decisions about hiring, promotion, pay, or dismissal."
        )


def page_insights():
    st.title("Insights and interpretability")
    st.write(
        "These measures describe what the selected model relies on. They do not establish causes of attrition."
    )

    perm = load_csv("permutation_importance.csv")
    if perm is not None:
        st.subheader("Permutation importance (validation data)")
        st.caption("Drop in ROC-AUC when a column is shuffled. A larger drop means the model depends on that column more.")
        st.bar_chart(perm.set_index("feature")["importance_mean"])
        st.dataframe(perm.round(4))
        show_figure("evaluation/permutation_importance.png", "Permutation importance")

    native = load_csv("feature_importance.csv")
    if native is not None:
        st.subheader("Built-in importance (one-hot encoded features)")
        st.caption(f"Method: {native['method'].iloc[0]}. Encoded category columns are listed separately.")
        st.bar_chart(native.head(20).set_index("feature")["importance"])
        show_figure("evaluation/feature_importance.png", "Model feature importance")

    st.subheader("Fairness check")
    st.write(
        "Gender and Marital Status are personal attributes. If either ranks highly above, "
        "discuss it in the report: the model may be using these attributes as proxies, and this "
        "should never be treated as grounds for an employment decision."
    )


def page_about():
    st.title("About this project")
    summary = dataset_summary
    st.markdown(
        "**Dataset:** Employee Attrition Classification Dataset by Stealth Technologies (Kaggle). "
        "https://www.kaggle.com/datasets/stealthtechnologies/employee-attrition-dataset\n\n"
        "**Task:** binary classification of `Attrition` (Stayed vs Left).\n\n"
        f"**Final model:** {BEST}, selected on validation ROC-AUC.\n\n"
        "**Libraries:** pandas, NumPy, scikit-learn, joblib, Matplotlib, Seaborn, Streamlit."
    )
    st.subheader("Limitations")
    st.markdown(
        "- The final model was chosen using the validation split, so its validation scores are optimistic. "
        "The test score is the less biased estimate.\n"
        "- The Support Vector Classifier was tuned on a stratified subsample of up to 15,000 training rows.\n"
        "- The dataset's origin and whether it is synthetic have not been confirmed in this project yet. "
        "Some age and tenure combinations in the sample look implausible and should be checked.\n"
        "- Feature importance describes model behaviour, not causation.\n"
        "- Predictions are estimates for a dataset, not for individual people's futures."
    )
    st.subheader("Ethical considerations")
    st.markdown(
        "The model must not be used to hire, fire, promote, or penalise employees. Personal attributes such as "
        "gender and marital status should not drive decisions, and any fairness concerns should be reviewed "
        "before the model is used for any workforce purpose."
    )
    st.caption(f"Training rows used: {summary['train_split_rows']:,} (train split). "
               f"Random seed: {metadata['random_seed']}.")


PAGES = {
    "Home": page_home,
    "Dataset": page_dataset,
    "Model comparison": page_models,
    "Predict attrition": page_predict,
    "Insights": page_insights,
    "About": page_about,
}

st.sidebar.title("Navigation")
choice = st.sidebar.radio("Go to", list(PAGES.keys()))
st.sidebar.caption(f"Selected model: **{BEST}**")
PAGES[choice]()