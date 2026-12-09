"""End-to-end run: inspect data -> EDA -> tune models -> evaluate -> save artifacts.

Run from the project root:  python run_pipeline.py
"""
from __future__ import annotations

import joblib
import numpy as np
import pandas as pd

from src.data_loader import prepare_data
from src.eda import run_eda
from src.evaluate import (
    classification_report_dict, compute_metrics, native_importance, permutation_table,
    plot_confusion, plot_curves, plot_model_comparison, plot_top_features, positive_scores,
)
from src.train_models import select_best_model, train_all
from src.utils import (
    FIGURES_DIR, MODELS_DIR, NEGATIVE_LABEL, POSITIVE_LABEL, RESULTS_DIR, SEED,
    ensure_dirs, save_json, set_seed, slug,
)


def main() -> None:
    ensure_dirs()
    set_seed(SEED)
    eval_dir = FIGURES_DIR / "evaluation"

    # 1. Data: inspect, check schema, split
    data = prepare_data()
    save_json(data["summary"], RESULTS_DIR / "dataset_summary.json")

    # 2. EDA (training file only)
    run_eda(data["eda_df"], data["num_cols"], data["cat_cols"])

    # 3. Tune all candidate models and score on validation
    results, fitted, detail, errors = train_all(
        data["num_cols"], data["cat_cols"],
        data["X_train"], data["y_train"], data["X_val"], data["y_val"],
    )
    results.to_csv(RESULTS_DIR / "model_comparison.csv", index=False)
    records = results.astype(object).where(results.notna(), None).to_dict(orient="records")
    save_json(records, RESULTS_DIR / "model_comparison.json")
    save_json(errors, RESULTS_DIR / "model_errors.json")
    if not fitted:
        raise RuntimeError("No model trained successfully. See results/model_errors.json.")

    # 4. Select the final model (validation only)
    best_name = select_best_model(results)
    best = fitted[best_name]
    print(f"\nSelected model: {best_name} (highest validation ROC-AUC; ties broken by recall)")

    # 5. Validation figures and reports for all models
    y_val = data["y_val"]
    plot_curves({n: (y_val, detail[n]["val_score"]) for n in fitted}, "roc",
                "ROC curves (validation)", eval_dir / "roc_curves_validation.png")
    plot_curves({n: (y_val, detail[n]["val_score"]) for n in fitted}, "pr",
                "Precision-Recall curves (validation)", eval_dir / "pr_curves_validation.png")
    for name in fitted:
        plot_confusion(y_val, detail[name]["val_pred"], f"{name} (validation)",
                       eval_dir / "confusion" / f"{slug(name)}.png")
    plot_model_comparison(results, eval_dir / "model_comparison.png")
    save_json({n: detail[n]["classification_report"] for n in fitted},
              RESULTS_DIR / "classification_reports.json")

    # 6. Interpretability on the validation split
    perm = permutation_table(best, data["X_val"], y_val, RESULTS_DIR / "permutation_importance.csv")
    plot_top_features(perm, "importance_mean", f"Permutation importance: {best_name} (validation)",
                      eval_dir / "permutation_importance.png")
    native = native_importance(best)
    if native is not None:
        native.to_csv(RESULTS_DIR / "feature_importance.csv", index=False)
        plot_top_features(native, "importance", f"Model feature importance: {best_name}",
                          eval_dir / "feature_importance.png")
    else:
        print(f"No built-in importance for {best_name}; permutation importance is the reported measure.")

    # 7. Final test evaluation (only if labels exist; run once, after selection)
    test_metrics = None
    if data["test_has_labels"]:
        print("\nFinal evaluation on the untouched test set (run once, after model selection).")
        X_test, y_test = data["X_test"], data["y_test"]
        y_pred_t = best.predict(X_test)
        score_t = positive_scores(best, X_test)
        test_metrics = compute_metrics(y_test, y_pred_t, score_t)
        save_json({
            "model": best_name,
            "metrics": test_metrics,
            "classification_report": classification_report_dict(y_test, y_pred_t),
        }, RESULTS_DIR / "test_results.json")
        plot_confusion(y_test, y_pred_t, f"{best_name} (test)",
                       eval_dir / "confusion" / "test_best_model.png")
        print(f"Test ROC-AUC {test_metrics['roc_auc']:.4f} | Test Recall (Left) {test_metrics['recall']:.4f}")
    else:
        # No labels: write predictions only, with no metrics.
        preds = best.predict(data["X_test"])
        scores = positive_scores(best, data["X_test"])
        out = pd.DataFrame({
            "prediction": np.where(preds == 1, POSITIVE_LABEL, NEGATIVE_LABEL),
            "score_left": scores,
        })
        if data["test_ids"] is not None:
            out.insert(0, data["id_col"], data["test_ids"].values)
        out.to_csv(RESULTS_DIR / "test_predictions.csv", index=False)
        print("test.csv has no labels; predictions saved to results/test_predictions.csv (no test metrics).")

    # 8. Save artifacts. The preprocessing pipeline is also saved on its own.
    joblib.dump(best, MODELS_DIR / "best_model.pkl")
    joblib.dump(best.named_steps["preprocessor"], MODELS_DIR / "preprocessing_pipeline.pkl")

    metadata = {
        "best_model": best_name,
        "best_parameters": detail[best_name]["best_params"],
        "selection_rule": "highest validation ROC-AUC; ties broken by validation recall (Left class)",
        "validation_metrics": detail[best_name]["validation"],
        "training_rows_used": detail[best_name]["training_rows"],
        "test_has_labels": data["test_has_labels"],
        "test_metrics": test_metrics,
        "input_feature_order": list(data["X_train"].columns),
        "numerical_features": data["num_cols"],
        "categorical_features": data["cat_cols"],
        "id_column_excluded_from_features": data["id_col"],
        "target_encoding": {NEGATIVE_LABEL: 0, POSITIVE_LABEL: 1},
        "random_seed": SEED,
    }
    save_json(metadata, RESULTS_DIR / "best_model_metadata.json")

    print("\nDone. Saved:")
    print(" - models/best_model.pkl, models/preprocessing_pipeline.pkl")
    print(" - results/ (tables, JSON, metadata)")
    print(" - reports/figures/ (EDA and evaluation figures)")


if __name__ == "__main__":
    main()