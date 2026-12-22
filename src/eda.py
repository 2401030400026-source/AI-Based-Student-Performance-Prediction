"""Stage 3: Exploratory Data Analysis (EDA) and visualization generator.

Loads the actual Kaggle dataset (with Exam_Score capped at 100, without global
imputation so missing values are accurately reported), computes summary
statistics, and saves publication-quality Matplotlib/Seaborn charts to
outputs/figures/ plus structured metrics to outputs/metrics/eda_summary.json.
"""

import json

import matplotlib

matplotlib.use("Agg")  # Non-interactive backend for script execution
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import (
    BINARY_FEATURES,
    EDA_SUMMARY_PATH,
    FIGURES_DIR,
    MAX_EXAM_SCORE,
    NUMERIC_FEATURES,
    ORDINAL_CATEGORIES,
    ORDINAL_FEATURES,
    TARGET_COL,
    ensure_directories,
)
from src.preprocess import get_clean_dataset, load_raw_data

# Consistent visual theme
sns.set_theme(style="whitegrid", palette="deep")
PRIMARY_COLOR = "#2563EB"
ACCENT_COLOR = "#0D9488"
WARN_COLOR = "#D97706"


def save_fig(fig: plt.Figure, filename: str) -> str:
    """Save figure cleanly to outputs/figures/ and close it to free memory."""
    out_path = FIGURES_DIR / filename
    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  Saved: {out_path.relative_to(FIGURES_DIR.parent.parent)}")
    return str(out_path.name)


def plot_exam_score_distribution(df: pd.DataFrame) -> str:
    """Plot histogram + KDE and boxplot of the target variable Exam_Score."""
    scores = df[TARGET_COL]
    fig, (ax_hist, ax_box) = plt.subplots(
        2, 1, figsize=(9, 6), gridspec_kw={"height_ratios": [3.5, 1]}, sharex=True
    )

    sns.histplot(scores, bins=30, kde=True, color=PRIMARY_COLOR, edgecolor="white", ax=ax_hist)
    mean_val = scores.mean()
    median_val = scores.median()
    ax_hist.axvline(mean_val, color="#DC2626", linestyle="--", linewidth=1.8, label=f"Mean: {mean_val:.2f}")
    ax_hist.axvline(median_val, color="#059669", linestyle="-.", linewidth=1.8, label=f"Median: {median_val:.2f}")
    ax_hist.set_title("Distribution of Exam_Score (Capped at 100)", fontsize=13, fontweight="bold")
    ax_hist.set_ylabel("Number of Students")
    ax_hist.legend()

    sns.boxplot(x=scores, color="#93C5FD", ax=ax_box)
    ax_box.set_xlabel("Exam Score")
    ax_box.set_yticks([])

    fig.tight_layout()
    return save_fig(fig, "01_exam_score_distribution.png")


def plot_missing_values(df: pd.DataFrame) -> str:
    """Plot missing value counts for columns that have missing entries."""
    missing = df.isna().sum()
    missing = missing[missing > 0].sort_values(ascending=True)

    fig, ax = plt.subplots(figsize=(8, 3.8))
    if missing.empty:
        ax.text(0.5, 0.5, "No missing values found.", ha="center", va="center", fontsize=12)
        ax.axis("off")
    else:
        bars = ax.barh(missing.index, missing.values, color=WARN_COLOR, edgecolor="white")
        for bar, val in zip(bars, missing.values):
            pct = (val / len(df)) * 100
            ax.text(val + 1.5, bar.get_y() + bar.get_height() / 2, f"{val} ({pct:.2f}%)", va="center", fontsize=10)
        ax.set_xlim(0, missing.max() * 1.25)
        ax.set_xlabel("Missing Row Count")
        ax.set_title("Missing Values by Column (Before Pipeline Mode Imputation)", fontsize=12, fontweight="bold")

    fig.tight_layout()
    return save_fig(fig, "02_missing_values.png")


def plot_correlation_heatmap(df: pd.DataFrame) -> str:
    """Plot annotated lower-triangle Pearson correlation heatmap for numeric columns."""
    cols = NUMERIC_FEATURES + [TARGET_COL]
    corr = df[cols].corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))

    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(
        corr,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=0.6,
        cbar_kws={"shrink": 0.8},
        ax=ax,
    )
    ax.set_title("Correlation Heatmap (Numeric Features & Exam_Score)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    return save_fig(fig, "03_correlation_heatmap.png")


def plot_numeric_vs_score(df: pd.DataFrame) -> str:
    """Plot all 6 numeric features against Exam_Score with trend lines."""
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    axes = axes.flatten()

    for ax, col in zip(axes, NUMERIC_FEATURES):
        corr_val = df[col].corr(df[TARGET_COL])
        sns.regplot(
            data=df,
            x=col,
            y=TARGET_COL,
            ax=ax,
            scatter_kws={"alpha": 0.18, "s": 14, "color": PRIMARY_COLOR},
            line_kws={"color": "#DC2626", "linewidth": 2},
        )
        ax.set_title(f"{col} vs Exam_Score (r = {corr_val:.3f})", fontsize=11, fontweight="bold")
        ax.set_xlabel(col.replace("_", " "))
        ax.set_ylabel("Exam Score")

    fig.suptitle("Numeric Features vs Exam_Score", fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    return save_fig(fig, "04_numeric_vs_score.png")


def plot_ordinal_features_vs_score(df: pd.DataFrame) -> str:
    """Plot mean Exam_Score across all 8 ordinal features in their natural order."""
    fig, axes = plt.subplots(2, 4, figsize=(17, 8.5))
    axes = axes.flatten()

    for ax, col, order in zip(axes, ORDINAL_FEATURES, ORDINAL_CATEGORIES):
        means = df.groupby(col, observed=True)[TARGET_COL].mean().reindex(order)
        colors = ["#93C5FD", "#3B82F6", "#1D4ED8"][: len(order)]
        bars = ax.bar(means.index, means.values, color=colors, edgecolor="white")
        for bar, val in zip(bars, means.values):
            ax.text(bar.get_x() + bar.get_width() / 2, val + 0.12, f"{val:.2f}", ha="center", va="bottom", fontsize=9)
        ax.set_ylim(max(55, means.min() - 2.0), means.max() + 1.5)
        ax.set_title(col.replace("_", " "), fontsize=11, fontweight="bold")
        ax.set_ylabel("Mean Exam Score")
        ax.tick_params(axis="x", rotation=10)

    fig.suptitle("Mean Exam_Score by Ordinal Features", fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    return save_fig(fig, "05_ordinal_features_vs_score.png")


def plot_binary_features_vs_score(df: pd.DataFrame) -> str:
    """Plot Exam_Score distributions across all 5 binary features."""
    fig, axes = plt.subplots(1, 5, figsize=(18, 4.5), sharey=True)

    for ax, col in zip(axes, BINARY_FEATURES):
        sns.boxplot(data=df, x=col, y=TARGET_COL, hue=col, palette="Set2", legend=False, ax=ax)
        ax.set_title(col.replace("_", " "), fontsize=11, fontweight="bold")
        ax.set_xlabel("")
        ax.set_ylabel("Exam Score" if ax == axes[0] else "")

    fig.suptitle("Exam_Score Distribution by Binary Features", fontsize=13, fontweight="bold", y=1.03)
    fig.tight_layout()
    return save_fig(fig, "06_binary_features_vs_score.png")


def plot_numeric_distributions(df: pd.DataFrame) -> str:
    """Plot histograms for all 6 numeric input features."""
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    axes = axes.flatten()

    for ax, col in zip(axes, NUMERIC_FEATURES):
        unique_cnt = df[col].nunique()
        bins = min(unique_cnt, 25)
        sns.histplot(df[col], bins=bins, color=ACCENT_COLOR, edgecolor="white", ax=ax)
        ax.set_title(f"{col.replace('_', ' ')}", fontsize=11, fontweight="bold")
        ax.set_xlabel(col.replace("_", " "))
        ax.set_ylabel("Count")

    fig.suptitle("Distributions of Numeric Input Features", fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    return save_fig(fig, "07_numeric_distributions.png")


def build_eda_summary(raw_df: pd.DataFrame, df: pd.DataFrame, capped_count: int, figures: list[str]) -> dict:
    """Compute structured EDA statistics from the actual dataset."""
    missing_counts = df.isna().sum()
    missing_dict = {
        col: {"count": int(cnt), "percent": round(float(cnt / len(df) * 100), 2)}
        for col, cnt in missing_counts.items()
        if cnt > 0
    }

    numeric_cols = NUMERIC_FEATURES + [TARGET_COL]
    correlations = {
        col: round(float(df[col].corr(df[TARGET_COL])), 4)
        for col in NUMERIC_FEATURES
    }
    correlations_sorted = dict(sorted(correlations.items(), key=lambda item: abs(item[1]), reverse=True))

    numeric_stats = {}
    for col in numeric_cols:
        s = df[col]
        numeric_stats[col] = {
            "min": float(s.min()),
            "q1": round(float(s.quantile(0.25)), 2),
            "median": round(float(s.median()), 2),
            "mean": round(float(s.mean()), 2),
            "q3": round(float(s.quantile(0.75)), 2),
            "max": float(s.max()),
            "std": round(float(s.std()), 2),
        }

    categorical_means = {}
    for col, order in zip(ORDINAL_FEATURES, ORDINAL_CATEGORIES):
        grp = df.groupby(col, observed=True)[TARGET_COL].agg(["count", "mean"]).reindex(order)
        categorical_means[col] = {
            idx: {"count": int(row["count"]), "mean_exam_score": round(float(row["mean"]), 2)}
            for idx, row in grp.iterrows()
        }
    for col in BINARY_FEATURES:
        grp = df.groupby(col, observed=True)[TARGET_COL].agg(["count", "mean"])
        categorical_means[col] = {
            idx: {"count": int(row["count"]), "mean_exam_score": round(float(row["mean"]), 2)}
            for idx, row in grp.iterrows()
        }

    # Build data-grounded key insights
    top_corr_feature, top_corr_val = next(iter(correlations_sorted.items()))
    second_corr_feature, second_corr_val = list(correlations_sorted.items())[1]
    third_corr_feature, third_corr_val = list(correlations_sorted.items())[2]

    insights = [
        f"The dataset contains {len(df):,} student records and {len(df.columns)} columns (19 features + Exam_Score) with {int(raw_df.duplicated().sum())} duplicate rows.",
        f"Raw Exam_Score ranged from {int(raw_df[TARGET_COL].min())} to {int(raw_df[TARGET_COL].max())}; {capped_count} row(s) above {MAX_EXAM_SCORE} were capped at {MAX_EXAM_SCORE}.",
        f"Exam_Score is tightly concentrated around {numeric_stats[TARGET_COL]['mean']:.2f} (median {numeric_stats[TARGET_COL]['median']:.2f}, IQR {numeric_stats[TARGET_COL]['q1']:.0f}–{numeric_stats[TARGET_COL]['q3']:.0f}).",
        f"Strongest numeric correlations with Exam_Score: {top_corr_feature} (r = {top_corr_val:.3f}), {second_corr_feature} (r = {second_corr_val:.3f}), and {third_corr_feature} (r = {third_corr_val:.3f}).",
        f"Only {len(missing_dict)} columns have missing values ({int(df.isna().any(axis=1).sum())} rows total): "
        + ", ".join(f"{k} ({v['count']})" for k, v in missing_dict.items()) + ".",
    ]

    return {
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "duplicate_rows": int(raw_df.duplicated().sum()),
        "raw_exam_score_min": float(raw_df[TARGET_COL].min()),
        "raw_exam_score_max": float(raw_df[TARGET_COL].max()),
        "capped_rows": capped_count,
        "missing_rows_total": int(df.isna().any(axis=1).sum()),
        "missing_by_column": missing_dict,
        "numeric_correlations_with_target": correlations_sorted,
        "numeric_stats": numeric_stats,
        "categorical_means": categorical_means,
        "figures": figures,
        "key_insights": insights,
    }


def run_eda() -> dict:
    """Execute complete Stage 3 EDA and persist charts + JSON summary."""
    ensure_directories()
    raw_df = load_raw_data()
    df, capped_count = get_clean_dataset()

    print("=== STAGE 3: EXPLORATORY DATA ANALYSIS ===")
    figures = [
        plot_exam_score_distribution(df),
        plot_missing_values(df),
        plot_correlation_heatmap(df),
        plot_numeric_vs_score(df),
        plot_ordinal_features_vs_score(df),
        plot_binary_features_vs_score(df),
        plot_numeric_distributions(df),
    ]

    summary = build_eda_summary(raw_df, df, capped_count, figures)
    with open(EDA_SUMMARY_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"  Saved: {EDA_SUMMARY_PATH.relative_to(FIGURES_DIR.parent.parent)}")

    print("\nTop numeric correlations with Exam_Score:")
    for feat, r in summary["numeric_correlations_with_target"].items():
        print(f"  - {feat:20s}: r = {r:+.4f}")

    print("\nStage 3 EDA completed successfully.")
    return summary


if __name__ == "__main__":
    run_eda()
