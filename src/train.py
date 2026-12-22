"""Stage 4: Regression model training, cross-validation, evaluation, and saving.

Trains and compares multiple Scikit-learn regression models on the actual
StudentPerformanceFactors.csv dataset. Every model is wrapped in a full
Pipeline([("preprocessor", ...), ("model", ...)]) so imputation, scaling,
and encoding are fit strictly inside each CV fold and on X_train only.

Best model selection uses 5-fold cross-validation RMSE (lowest CV_RMSE_Mean)
to avoid peeking at the held-out test set. All reported metrics are genuinely
computed on the real dataset.
"""

import json
import time
from datetime import datetime

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

from src.config import (
    ALL_FEATURES,
    BEST_MODEL_PATH,
    FIGURES_DIR,
    MAX_EXAM_SCORE,
    MODEL_METADATA_PATH,
    MODEL_RESULTS_PATH,
    RANDOM_STATE,
    TARGET_COL,
    TEST_SIZE,
    ensure_directories,
)
from src.preprocess import build_preprocessor, get_clean_dataset, split_data

sns.set_theme(style="whitegrid")


def get_candidate_models() -> dict:
    """Return dictionary of (estimator, scale_numeric) for fair model comparison."""
    return {
        "Linear Regression": (LinearRegression(), True),
        "Ridge Regression": (Ridge(alpha=1.0, random_state=RANDOM_STATE), True),
        "Lasso Regression": (Lasso(alpha=0.05, random_state=RANDOM_STATE), True),
        "SVR (RBF Kernel)": (SVR(C=5.0, epsilon=0.2), True),
        "Decision Tree": (
            DecisionTreeRegressor(max_depth=8, min_samples_leaf=10, random_state=RANDOM_STATE),
            False,
        ),
        "Random Forest": (
            RandomForestRegressor(
                n_estimators=200,
                min_samples_leaf=2,
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
            False,
        ),
        "Gradient Boosting": (
            GradientBoostingRegressor(
                n_estimators=200,
                learning_rate=0.05,
                max_depth=4,
                random_state=RANDOM_STATE,
            ),
            False,
        ),
    }


def rmse(y_true, y_pred) -> float:
    """Compute Root Mean Squared Error."""
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def plot_model_comparison(results_df: pd.DataFrame) -> str:
    """Save side-by-side horizontal bar charts comparing CV RMSE, Test RMSE, and Test R2."""
    ordered = results_df.sort_values("Test_RMSE", ascending=False)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2))

    colors_rmse = ["#1D4ED8" if m == results_df.iloc[0]["Model"] else "#93C5FD" for m in ordered["Model"]]
    bars1 = ax1.barh(ordered["Model"], ordered["Test_RMSE"], color=colors_rmse, edgecolor="white")
    for bar, val in zip(bars1, ordered["Test_RMSE"]):
        ax1.text(val + 0.03, bar.get_y() + bar.get_height() / 2, f"{val:.3f}", va="center", fontsize=9)
    ax1.set_title("Held-Out Test RMSE (Lower is Better)", fontsize=12, fontweight="bold")
    ax1.set_xlabel("RMSE (Exam Score points)")
    ax1.set_xlim(0, ordered["Test_RMSE"].max() * 1.18)

    colors_r2 = ["#047857" if m == results_df.iloc[0]["Model"] else "#6EE7B7" for m in ordered["Model"]]
    bars2 = ax2.barh(ordered["Model"], ordered["Test_R2"], color=colors_r2, edgecolor="white")
    for bar, val in zip(bars2, ordered["Test_R2"]):
        ax2.text(val + 0.01, bar.get_y() + bar.get_height() / 2, f"{val:.4f}", va="center", fontsize=9)
    ax2.set_title("Held-Out Test R² Score (Higher is Better)", fontsize=12, fontweight="bold")
    ax2.set_xlabel("R² Score")
    ax2.set_xlim(0, max(1.0, ordered["Test_R2"].max() * 1.15))

    fig.suptitle("Regression Model Comparison (Best CV Model Highlighted)", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    out_path = FIGURES_DIR / "08_model_comparison.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_path.name


def plot_actual_vs_predicted(y_test: pd.Series, y_pred: np.ndarray, model_name: str, test_r2: float) -> str:
    """Save Actual vs Predicted Exam_Score scatter plot for the best model."""
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    ax.scatter(y_test, y_pred, alpha=0.35, s=22, color="#2563EB", edgecolors="none", label="Test Predictions")

    min_val = min(y_test.min(), y_pred.min()) - 1
    max_val = max(y_test.max(), y_pred.max()) + 1
    ax.plot([min_val, max_val], [min_val, max_val], color="#DC2626", linestyle="--", linewidth=2, label="Perfect Prediction")

    ax.set_xlim(min_val, max_val)
    ax.set_ylim(min_val, max_val)
    ax.set_xlabel("Actual Exam Score")
    ax.set_ylabel("Predicted Exam Score")
    ax.set_title(f"Actual vs Predicted — {model_name} (Test R² = {test_r2:.4f})", fontsize=12, fontweight="bold")
    ax.legend()

    fig.tight_layout()
    out_path = FIGURES_DIR / "09_actual_vs_predicted.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_path.name


def plot_residuals(y_test: pd.Series, y_pred: np.ndarray, model_name: str) -> str:
    """Save residuals vs predicted plot and residual error distribution histogram."""
    residuals = y_test - y_pred
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    ax1.scatter(y_pred, residuals, alpha=0.35, s=20, color="#0D9488", edgecolors="none")
    ax1.axhline(0, color="#DC2626", linestyle="--", linewidth=1.8)
    ax1.set_xlabel("Predicted Exam Score")
    ax1.set_ylabel("Residual (Actual − Predicted)")
    ax1.set_title(f"Residuals vs Predicted — {model_name}", fontsize=11.5, fontweight="bold")

    sns.histplot(residuals, bins=35, kde=True, color="#2563EB", edgecolor="white", ax=ax2)
    ax2.axvline(0, color="#DC2626", linestyle="--", linewidth=1.8)
    ax2.set_xlabel("Residual (Actual − Predicted)")
    ax2.set_ylabel("Count")
    ax2.set_title(f"Residual Distribution (Mean = {residuals.mean():.3f}, Std = {residuals.std():.3f})", fontsize=11.5, fontweight="bold")

    fig.tight_layout()
    out_path = FIGURES_DIR / "10_residual_analysis.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_path.name


def plot_feature_importance(importance_df: pd.DataFrame, model_name: str) -> str:
    """Save horizontal bar chart of permutation feature importances (test set)."""
    top = importance_df.head(15).sort_values("importance_mean", ascending=True)
    fig, ax = plt.subplots(figsize=(9, 6.2))
    ax.barh(top["feature"], top["importance_mean"], xerr=top["importance_std"], color="#2563EB", alpha=0.88, capsize=3)
    ax.set_xlabel("Mean Decrease in R² When Feature Is Permuted")
    ax.set_title(f"Top 15 Feature Importances (Permutation) — {model_name}", fontsize=12, fontweight="bold")
    fig.tight_layout()
    out_path = FIGURES_DIR / "11_feature_importance.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_path.name


def train_and_evaluate() -> dict:
    """Run full Stage 4 training, cross-validation, evaluation, and persistence."""
    ensure_directories()
    df, capped_count = get_clean_dataset()
    X_train, X_test, y_train, y_test = split_data(df)

    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    candidates = get_candidate_models()

    print("=== STAGE 4: MODEL TRAINING & EVALUATION ===")
    print(f"Train samples: {len(X_train):,} | Test samples: {len(X_test):,} | 5-Fold CV on Train Set\n")

    records = []
    fitted_pipelines = {}

    for name, (estimator, scale_numeric) in candidates.items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(scale_numeric=scale_numeric)),
                ("model", estimator),
            ]
        )

        start = time.perf_counter()
        cv_scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=["neg_root_mean_squared_error", "r2"],
            n_jobs=1,
        )
        pipeline.fit(X_train, y_train)
        fit_time = time.perf_counter() - start

        train_pred = pipeline.predict(X_train)
        test_pred = pipeline.predict(X_test)

        cv_rmse = -cv_scores["test_neg_root_mean_squared_error"]
        cv_r2 = cv_scores["test_r2"]

        row = {
            "Model": name,
            "CV_RMSE_Mean": round(float(cv_rmse.mean()), 4),
            "CV_RMSE_Std": round(float(cv_rmse.std()), 4),
            "CV_R2_Mean": round(float(cv_r2.mean()), 4),
            "Train_R2": round(float(r2_score(y_train, train_pred)), 4),
            "Test_MAE": round(float(mean_absolute_error(y_test, test_pred)), 4),
            "Test_RMSE": round(rmse(y_test, test_pred), 4),
            "Test_R2": round(float(r2_score(y_test, test_pred)), 4),
            "Fit_Time_Sec": round(float(fit_time), 2),
        }
        records.append(row)
        fitted_pipelines[name] = pipeline

        print(
            f"  {name:20s} | CV RMSE: {row['CV_RMSE_Mean']:.4f} ± {row['CV_RMSE_Std']:.4f} "
            f"| Test MAE: {row['Test_MAE']:.4f} | Test RMSE: {row['Test_RMSE']:.4f} "
            f"| Test R²: {row['Test_R2']:.4f} | Train R²: {row['Train_R2']:.4f}"
        )

    results_df = pd.DataFrame(records).sort_values("CV_RMSE_Mean", ascending=True).reset_index(drop=True)
    results_df.to_csv(MODEL_RESULTS_PATH, index=False)

    # Best model chosen strictly by lowest 5-fold CV RMSE (no test-set peeking)
    best_row = results_df.iloc[0].to_dict()
    best_name = best_row["Model"]
    best_pipeline = fitted_pipelines[best_name]
    best_test_pred = best_pipeline.predict(X_test)
    residuals = y_test - best_test_pred

    # Save best model pipeline
    joblib.dump(best_pipeline, BEST_MODEL_PATH)

    # Compute permutation feature importance on held-out test set (original 19 features)
    perm = permutation_importance(
        best_pipeline,
        X_test,
        y_test,
        n_repeats=10,
        random_state=RANDOM_STATE,
        scoring="r2",
    )
    importance_df = (
        pd.DataFrame(
            {
                "feature": ALL_FEATURES,
                "importance_mean": perm.importances_mean,
                "importance_std": perm.importances_std,
            }
        )
        .sort_values("importance_mean", ascending=False)
        .reset_index(drop=True)
    )

    # If the best model exposes linear coefficients, also record them for interpretability
    linear_coefficients = None
    best_estimator = best_pipeline.named_steps["model"]
    if hasattr(best_estimator, "coef_"):
        feat_names = list(best_pipeline.named_steps["preprocessor"].get_feature_names_out())
        linear_coefficients = [
            {"feature": f, "coefficient": round(float(c), 4)}
            for f, c in sorted(zip(feat_names, best_estimator.coef_), key=lambda x: abs(x[1]), reverse=True)
        ]

    # Save evaluation charts
    fig_names = [
        plot_model_comparison(results_df),
        plot_actual_vs_predicted(y_test, best_test_pred, best_name, best_row["Test_R2"]),
        plot_residuals(y_test, best_test_pred, best_name),
        plot_feature_importance(importance_df, best_name),
    ]

    metadata = {
        "best_model": best_name,
        "selection_criterion": "Lowest 5-fold cross-validation RMSE (CV_RMSE_Mean) on training split",
        "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "total_rows": int(len(df)),
        "capped_rows": capped_count,
        "max_exam_score": MAX_EXAM_SCORE,
        "target_column": TARGET_COL,
        "best_metrics": best_row,
        "residual_stats": {
            "mean": round(float(residuals.mean()), 4),
            "std": round(float(residuals.std()), 4),
            "max_abs_error": round(float(residuals.abs().max()), 4),
            "within_2_points_pct": round(float((residuals.abs() <= 2).mean() * 100), 2),
            "within_5_points_pct": round(float((residuals.abs() <= 5).mean() * 100), 2),
        },
        "feature_importance": [
            {
                "feature": r["feature"],
                "importance_mean": round(float(r["importance_mean"]), 4),
                "importance_std": round(float(r["importance_std"]), 4),
            }
            for _, r in importance_df.iterrows()
        ],
        "linear_coefficients": linear_coefficients,
        "evaluation_figures": fig_names,
    }

    with open(MODEL_METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"\nBest model (by 5-fold CV RMSE): {best_name}")
    print(f"  Test MAE : {best_row['Test_MAE']:.4f}")
    print(f"  Test RMSE: {best_row['Test_RMSE']:.4f}")
    print(f"  Test R²  : {best_row['Test_R2']:.4f}")
    print(f"  Within ±2 pts: {metadata['residual_stats']['within_2_points_pct']}%")
    print(f"  Within ±5 pts: {metadata['residual_stats']['within_5_points_pct']}%")
    print(f"\nSaved model pipeline : {BEST_MODEL_PATH}")
    print(f"Saved comparison CSV : {MODEL_RESULTS_PATH}")
    print(f"Saved metadata JSON  : {MODEL_METADATA_PATH}")
    print("Stage 4 training and evaluation completed successfully.")
    return metadata


if __name__ == "__main__":
    train_and_evaluate()
