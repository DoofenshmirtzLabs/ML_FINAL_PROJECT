# Employee Attrition Prediction (AIT511 ML Project-II)

Binary classification of employee attrition (Stayed vs Left) using the Kaggle
"Employee Attrition Classification Dataset" by Stealth Technologies.

Dataset: https://www.kaggle.com/datasets/stealthtechnologies/employee-attrition-dataset

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Place the two Kaggle files in `data/`:

```text
data/train.csv
data/test.csv
```

## Run

From the project root:

```bash
python run_pipeline.py
```

Expect the hyperparameter searches to take a while, particularly Random Forest, Gradient Boosting,
and the SVC. Progress and results print to the console.

## What the run does

1. Loads both files, strips stray whitespace, prints dimensions, types, samples, missing values, duplicates,
   and categorical values. Checks that the feature schemas match.
2. Removes exact duplicate rows from the training file only.
3. Creates a stratified 80/20 train/validation split from the training file.
4. Runs EDA on the training file and saves figures to `reports/figures/eda/`.
5. Tunes seven classifiers with 5-fold stratified cross-validation on the training split, then scores each
   best estimator on the validation split.
6. Selects the model with the highest validation ROC-AUC, breaking ties by validation recall for the Left class.
7. If `test.csv` has labels, evaluates the selected model once. Otherwise writes predictions without metrics.
8. Saves the model, preprocessing pipeline, metrics, and figures.

## Outputs

| Path | Contents |
|---|---|
| `models/best_model.pkl` | Full fitted pipeline (preprocessing + classifier) for the selected model |
| `models/preprocessing_pipeline.pkl` | The fitted preprocessing step on its own |
| `results/dataset_summary.json` | Shapes, columns, types, missing values, duplicates, schema comparison |
| `results/model_comparison.csv` / `.json` | Tuned results for every model (validation and CV scores) |
| `results/model_errors.json` | Any model that failed, with the error message |
| `results/classification_reports.json` | Per-model validation classification reports |
| `results/best_model_metadata.json` | Selected model, parameters, feature order, selection rule |
| `results/permutation_importance.csv` | Feature importance on original columns (validation) |
| `results/feature_importance.csv` | Built-in importance for the selected model, if it has one |
| `results/test_results.json` | Test metrics (only if test.csv has labels) |
| `results/test_predictions.csv` | Predictions (only if test.csv has no labels) |
| `reports/figures/` | EDA, confusion matrices, ROC/PR curves, comparison and importance charts |

## Methodology notes

- **Leakage control:** all imputation, scaling and encoding happen inside each model's pipeline and are fitted
  on training data only. The test file is not used for any decision before the final evaluation.
- **Identifier:** the Employee ID column is excluded from features.
- **Outliers:** reported with IQR counts (`results/outlier_report.csv`) but not removed.
- **Scaling:** used for linear, probabilistic, and SVC models. Not used for tree-based models.
- **SVC:** tuned on a stratified subsample of up to 15,000 training rows for runtime reasons. Its validation
  score is computed on the full validation split.
- **Selection bias:** because the final model is chosen on the validation split, its validation scores are
  optimistic. The test set (when labelled) gives the unbiased estimate.
- **Causation:** feature importance describes what the model uses, not what causes attrition.