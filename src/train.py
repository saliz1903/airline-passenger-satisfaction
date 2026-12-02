"""Model experimentation, 5-fold GridSearchCV tuning, evaluation, and visualization pipeline."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.config import (
    BEST_MODEL_PATH,
    CV_FOLDS,
    FIGURES_DIR,
    METRICS_JSON_PATH,
    MODELS_DIR,
    PREPROCESSOR_META_PATH,
    RANDOM_STATE,
    TEST_CSV_PATH,
    TEST_SPLIT_SIZE,
    TRAIN_CSV_PATH,
)
from src.preprocessing import load_raw_dataset, preprocess_dataframe


def build_model_candidates(quick: bool = False) -> dict[str, tuple[Any, dict[str, list[Any]]]]:
    """Return candidate estimators and their GridSearchCV parameter grids."""
    if quick:
        return {
            "Logistic Regression": (
                Pipeline([
                    ("scaler", StandardScaler()),
                    ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
                ]),
                {"clf__C": [0.1, 1.0]},
            ),
            "Decision Tree": (
                DecisionTreeClassifier(random_state=RANDOM_STATE),
                {"criterion": ["entropy"], "max_depth": [15, None], "min_samples_split": [5, 10]},
            ),
            "Random Forest": (
                RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1),
                {"n_estimators": [100], "max_depth": [20], "criterion": ["entropy"]},
            ),
            "XGBoost": (
                XGBClassifier(eval_metric="logloss", random_state=RANDOM_STATE, n_jobs=-1),
                {
                    "n_estimators": [200],
                    "max_depth": [7],
                    "learning_rate": [0.2],
                    "subsample": [0.8, 1.0],
                    "colsample_bytree": [0.8],
                },
            ),
            "MLP": (
                Pipeline([
                    ("scaler", StandardScaler()),
                    (
                        "clf",
                        MLPClassifier(
                            max_iter=40,
                            early_stopping=True,
                            random_state=RANDOM_STATE,
                        ),
                    ),
                ]),
                {"clf__hidden_layer_sizes": [(128, 64)], "clf__alpha": [0.001]},
            ),
        }

    return {
        "Logistic Regression": (
            Pipeline([
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
            ]),
            {
                "clf__C": [0.01, 0.1, 1.0, 10.0],
                "clf__class_weight": [None, "balanced"],
            },
        ),
        "Decision Tree": (
            DecisionTreeClassifier(random_state=RANDOM_STATE),
            {
                "criterion": ["gini", "entropy"],
                "max_depth": [10, 15, 20, None],
                "min_samples_split": [2, 10],
                "min_samples_leaf": [1, 4],
            },
        ),
        "Random Forest": (
            RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1),
            {
                "n_estimators": [100, 200],
                "max_depth": [15, 20],
                "min_samples_split": [2, 5],
                "criterion": ["entropy"],
            },
        ),
        "XGBoost": (
            XGBClassifier(eval_metric="logloss", random_state=RANDOM_STATE, n_jobs=-1),
            {
                "n_estimators": [100, 200],
                "max_depth": [5, 7],
                "learning_rate": [0.1, 0.2],
                "subsample": [0.8, 1.0],
                "colsample_bytree": [0.8, 1.0],
            },
        ),
        "MLP": (
            Pipeline([
                ("scaler", StandardScaler()),
                (
                    "clf",
                    MLPClassifier(
                        max_iter=60,
                        early_stopping=True,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]),
            {
                "clf__hidden_layer_sizes": [(128, 64), (64, 32)],
                "clf__alpha": [0.0001, 0.001],
            },
        ),
    }


def compute_metrics(estimator: Any, X: pd.DataFrame, y: pd.Series) -> dict[str, Any]:
    """Compute Accuracy, Precision, Recall, F1 (positive & weighted), and ROC AUC."""
    y_pred = estimator.predict(X)
    y_proba = estimator.predict_proba(X)[:, 1]
    return {
        "accuracy": round(float(accuracy_score(y, y_pred)), 4),
        "precision_weighted": round(float(precision_score(y, y_pred, average="weighted")), 4),
        "recall_weighted": round(float(recall_score(y, y_pred, average="weighted")), 4),
        "f1_weighted": round(float(f1_score(y, y_pred, average="weighted")), 4),
        "f1_positive": round(float(f1_score(y, y_pred, pos_label=1)), 4),
        "roc_auc": round(float(roc_auc_score(y, y_proba)), 4),
        "confusion_matrix": confusion_matrix(y, y_pred).tolist(),
    }


def save_evaluation_plots(
    results: list[dict[str, Any]],
    best_xgb: Any,
    X_eval: pd.DataFrame,
    y_eval: pd.Series,
    figures_dir: Path,
) -> None:
    """Save model comparison chart, XGBoost confusion matrix, ROC curve, and feature importance."""
    sns.set_theme(style="whitegrid", context="notebook")
    figures_dir.mkdir(parents=True, exist_ok=True)

    # 1. Model comparison bar chart
    df_res = pd.DataFrame(
        [
            {
                "Model": r["model"],
                "Accuracy": r["test_metrics"]["accuracy"],
                "F1-Score": r["test_metrics"]["f1_weighted"],
                "ROC AUC": r["test_metrics"]["roc_auc"],
            }
            for r in results
        ]
    ).sort_values("Accuracy", ascending=True)

    melted = df_res.melt(id_vars="Model", var_name="Metric", value_name="Score")
    fig, ax = plt.subplots(figsize=(10, 5.8))
    sns.barplot(data=melted, y="Model", x="Score", hue="Metric", palette="viridis", ax=ax)
    ax.set_xlim(0.80, 1.03)
    ax.set_title(
        "5-Fold CV Tuned Classifiers on Official Test Set (n = 25,976)",
        fontweight="bold",
        pad=28,
    )
    ax.set_xlabel("Score")
    ax.set_ylabel("")
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", fontsize=8, padding=3)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.08), ncol=3, frameon=True)
    fig.tight_layout()
    fig.savefig(figures_dir / "model_comparison.png", dpi=180)
    plt.close(fig)

    # 2. XGBoost confusion matrix
    y_pred = best_xgb.predict(X_eval)
    y_proba = best_xgb.predict_proba(X_eval)[:, 1]
    fig, ax = plt.subplots(figsize=(6.8, 5.2))
    ConfusionMatrixDisplay.from_predictions(
        y_eval,
        y_pred,
        display_labels=["Neutral / Dissatisfied", "Satisfied"],
        cmap="Blues",
        ax=ax,
        colorbar=True,
    )
    ax.grid(False)
    ax.set_title("Confusion Matrix — XGBoost", fontweight="bold", pad=12)
    fig.tight_layout()
    fig.savefig(figures_dir / "xgboost_confusion_matrix.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # 3. XGBoost ROC curve
    auc_val = roc_auc_score(y_eval, y_proba)
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    RocCurveDisplay.from_predictions(
        y_eval,
        y_proba,
        name=f"XGBoost (AUC = {auc_val:.4f})",
        ax=ax,
        color="#1f77b4",
    )
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random Baseline")
    ax.set_title("ROC Curve — XGBoost (Official Test Set)", fontweight="bold", pad=10)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(figures_dir / "xgboost_roc_curve.png", dpi=180)
    plt.close(fig)

    # 4. Top-15 Feature Importances from XGBoost
    importances = pd.Series(best_xgb.feature_importances_, index=X_eval.columns).sort_values(ascending=True)
    top_imp = importances.tail(15)
    fig, ax = plt.subplots(figsize=(9, 6))
    top_imp.plot(kind="barh", color="#2b7bba", ax=ax)
    ax.set_title("Top 15 Most Important Features — XGBoost", fontweight="bold", pad=10)
    ax.set_xlabel("Feature Importance (Gain)")
    fig.tight_layout()
    fig.savefig(figures_dir / "feature_importance.png", dpi=180)
    plt.close(fig)


def run_training_pipeline(
    train_path: Path | str = TRAIN_CSV_PATH,
    test_path: Path | str = TEST_CSV_PATH,
    quick: bool = False,
    save_model: bool = True,
) -> dict[str, Any]:
    """Run full preprocessing, 5-fold GridSearchCV comparison, evaluation, and artifact saving."""
    raw_train = load_raw_dataset(train_path)
    X_full, y_full, train_stats = preprocess_dataframe(raw_train)
    assert y_full is not None

    X_train, X_val, y_train, y_val = train_test_split(
        X_full,
        y_full,
        test_size=TEST_SPLIT_SIZE,
        stratify=y_full,
        random_state=RANDOM_STATE,
    )

    has_official_test = Path(test_path).exists()
    if has_official_test:
        raw_test = load_raw_dataset(test_path)
        X_test, y_test, test_stats = preprocess_dataframe(
            raw_test, arrival_delay_mean=train_stats.arrival_delay_mean
        )
        assert y_test is not None
    else:
        X_test, y_test = X_val, y_val
        test_stats = train_stats

    candidates = build_model_candidates(quick=quick)
    results: list[dict[str, Any]] = []
    trained_estimators: dict[str, Any] = {}

    for name, (estimator, param_grid) in candidates.items():
        print(f"\n[Training] {name} with {CV_FOLDS}-fold GridSearchCV...")
        start = time.perf_counter()
        # Use estimator-level parallelism for RF/XGBoost to prevent Windows loky memory spikes
        grid_jobs = 1 if name in {"Random Forest", "XGBoost"} else 2
        grid = GridSearchCV(
            estimator=estimator,
            param_grid=param_grid,
            cv=CV_FOLDS,
            scoring="accuracy",
            n_jobs=grid_jobs,
            refit=True,
        )
        grid.fit(X_train, y_train)
        elapsed = time.perf_counter() - start

        best_est = grid.best_estimator_
        trained_estimators[name] = best_est
        val_metrics = compute_metrics(best_est, X_val, y_val)
        test_metrics = compute_metrics(best_est, X_test, y_test)

        print(
            f"  Best CV Acc: {grid.best_score_:.4f} | "
            f"Val Acc: {val_metrics['accuracy']:.4f} | "
            f"Test Acc: {test_metrics['accuracy']:.4f} | "
            f"Test AUC: {test_metrics['roc_auc']:.4f} | "
            f"Time: {elapsed:.1f}s"
        )

        results.append(
            {
                "model": name,
                "best_params": grid.best_params_,
                "cv_accuracy": round(float(grid.best_score_), 4),
                "validation_metrics": val_metrics,
                "test_metrics": test_metrics,
                "training_seconds": round(elapsed, 2),
            }
        )

    best_xgb = trained_estimators["XGBoost"]
    if save_model:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(best_xgb, BEST_MODEL_PATH)

    summary = {
        "dataset": {
            "train_rows_total": train_stats.final_rows,
            "train_split_rows": len(X_train),
            "validation_split_rows": len(X_val),
            "official_test_rows": len(X_test),
            "num_features": X_full.shape[1],
            "arrival_delay_mean_imputed": round(train_stats.arrival_delay_mean, 4),
        },
        "models": results,
    }

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_JSON_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    PREPROCESSOR_META_PATH.write_text(
        json.dumps(
            {
                "arrival_delay_mean": train_stats.arrival_delay_mean,
                "feature_columns": list(X_full.columns),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    save_evaluation_plots(results, best_xgb, X_test, y_test, FIGURES_DIR)

    print("\n=== Final XGBoost Classification Report (Official Test Set) ===")
    print(classification_report(y_test, best_xgb.predict(X_test), digits=4))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and benchmark passenger satisfaction classifiers.")
    parser.add_argument("--train-path", type=str, default=str(TRAIN_CSV_PATH))
    parser.add_argument("--test-path", type=str, default=str(TEST_CSV_PATH))
    parser.add_argument("--quick", action="store_true", help="Run reduced parameter grids for faster execution.")
    parser.add_argument("--no-save-model", action="store_true", help="Keep existing model pkl untouched.")
    args = parser.parse_args()

    run_training_pipeline(
        train_path=args.train_path,
        test_path=args.test_path,
        quick=args.quick,
        save_model=not args.no_save_model,
    )


if __name__ == "__main__":
    main()
