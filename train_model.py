"""Train, tune, compare and save the loan approval models.

Usage:  python train_model.py
"""
import json

import joblib
import pandas as pd

import config
from src.data_preprocessing import count_outliers_iqr, data_quality_report, load_dataset, split_data
from src.model_evaluation import compute_feature_importance, evaluate_on_test
from src.model_training import get_model_grid, select_best_model, tune_and_validate


def main():
    df = load_dataset()
    quality = data_quality_report(df)
    print("Dataset:", quality["rows"], "rows | leakage check on 'points':",
          quality.get("points_is_perfect_separator"))

    X_train, X_test, y_train, y_test = split_data(df)
    print(f"Train: {len(X_train)} rows | Test: {len(X_test)} rows | Features: {config.FEATURES}\n")

    rows, details, fitted = [], {}, {}
    for name, (estimator, grid) in get_model_grid().items():
        print(f"Training {name} ...")
        pipeline, best_params, cv = tune_and_validate(name, estimator, grid, X_train, y_train)
        test = evaluate_on_test(pipeline, X_test, y_test)
        importance = compute_feature_importance(pipeline, X_test, y_test)

        fitted[name] = pipeline
        rows.append({"model": name, **cv, **{k: test[k] for k in
                     ("accuracy", "precision", "recall", "f1", "roc_auc")}})
        details[name] = {
            "best_params": best_params,
            "confusion_matrix": test["confusion_matrix"],
            "classification_report": test["classification_report"],
            "roc_curve": test["roc_curve"],
            "feature_importance": importance,
        }
        print(f"   CV ROC-AUC {cv['cv_roc_auc_mean']:.3f} | test accuracy {test['accuracy']:.3f} "
              f"| test F1 {test['f1']:.3f}")

    results = pd.DataFrame(rows)
    best_name = select_best_model(results)
    results = results.sort_values("cv_roc_auc_mean", ascending=False).reset_index(drop=True)

    config.COMPARISON_CSV.parent.mkdir(exist_ok=True)
    results.round(4).to_csv(config.COMPARISON_CSV, index=False)
    joblib.dump(fitted[best_name], config.MODEL_PATH)

    summary = {
        "best_model": best_name,
        "features_used": config.FEATURES,
        "excluded_columns": config.EXCLUDED_COLUMNS,
        "train_rows": len(X_train), "test_rows": len(X_test),
        "cv_folds": config.CV_FOLDS, "random_state": config.RANDOM_STATE,
        "data_quality": quality,
        "outliers_iqr": count_outliers_iqr(df),
        "models": details,
    }
    with open(config.METRICS_JSON, "w") as f:
        json.dump(summary, f, indent=2)

    print("\n" + results.round(3).to_string(index=False))
    print(f"\nBest model (by cross-validated ROC-AUC): {best_name}")
    print(f"Saved model   -> {config.MODEL_PATH.relative_to(config.BASE_DIR)}")
    print(f"Saved reports -> reports/")


if __name__ == "__main__":
    main()
