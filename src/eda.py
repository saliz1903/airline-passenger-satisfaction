"""Exploratory Data Analysis (EDA) script generating clean publication-quality figures."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from src.config import CATEGORICAL_COLUMNS, DROP_COLUMNS, FIGURES_DIR, TRAIN_CSV_PATH
from src.preprocessing import load_raw_dataset, preprocess_dataframe


def generate_eda_figures(
    train_path: Path | str = TRAIN_CSV_PATH,
    output_dir: Path | str = FIGURES_DIR,
) -> list[Path]:
    """Generate and save EDA visualizations to assets/figures/."""
    sns.set_theme(style="whitegrid", context="notebook")
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_df = load_raw_dataset(train_path)
    saved_paths: list[Path] = []

    # 1. Target satisfaction distribution
    fig, ax = plt.subplots(figsize=(7, 4.5))
    order = ["neutral or dissatisfied", "satisfied"]
    counts = raw_df["satisfaction"].value_counts().reindex(order)
    bars = sns.barplot(
        x=counts.index,
        y=counts.values,
        hue=counts.index,
        palette=["#4C72B0", "#55A868"],
        legend=False,
        ax=ax,
    )
    total = len(raw_df)
    for bar, count in zip(bars.patches, counts.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + total * 0.01,
            f"{count:,} ({count / total:.1%})",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )
    ax.set_title("Passenger Satisfaction Class Distribution (n = 103,904)", pad=12, fontweight="bold")
    ax.set_xlabel("Satisfaction Label")
    ax.set_ylabel("Passenger Count")
    ax.set_ylim(0, max(counts.values) * 1.15)
    fig.tight_layout()
    p1 = out_dir / "satisfaction_distribution.png"
    fig.savefig(p1, dpi=180)
    plt.close(fig)
    saved_paths.append(p1)

    # 2. Categorical feature breakdown
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, col in zip(axes.flat, CATEGORICAL_COLUMNS):
        sns.countplot(data=raw_df, x=col, hue="satisfaction", palette=["#4C72B0", "#55A868"], ax=ax)
        ax.set_title(f"{col} vs. Satisfaction", fontweight="bold")
        ax.set_xlabel(col)
        ax.set_ylabel("Count")
        ax.legend(title="Satisfaction", loc="upper right", fontsize=8)
    fig.suptitle("Categorical Feature Distributions by Satisfaction", fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    p2 = out_dir / "categorical_counts.png"
    fig.savefig(p2, dpi=180, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p2)

    # 3. Boxplot for Departure & Arrival Delay outlier inspection
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    sns.boxplot(x=raw_df["Departure Delay in Minutes"], color="#4C72B0", ax=axes[0])
    axes[0].set_title("Departure Delay Outliers (Minutes)", fontweight="bold")
    axes[0].set_xlabel("Departure Delay (min)")

    sns.boxplot(x=raw_df["Arrival Delay in Minutes"].dropna(), color="#DD8452", ax=axes[1])
    axes[1].set_title("Arrival Delay Outliers (Minutes)", fontweight="bold")
    axes[1].set_xlabel("Arrival Delay (min)")
    fig.tight_layout()
    p3 = out_dir / "departure_delay_boxplot.png"
    fig.savefig(p3, dpi=180)
    plt.close(fig)
    saved_paths.append(p3)

    # 4. Correlation heatmap on cleaned numeric features
    X_clean, y_clean, _ = preprocess_dataframe(raw_df)
    corr_df = X_clean.copy()
    if y_clean is not None:
        corr_df["satisfaction"] = y_clean
    drop_extra = [c for c in DROP_COLUMNS if c in corr_df.columns]
    if drop_extra:
        corr_df = corr_df.drop(columns=drop_extra)

    fig, ax = plt.subplots(figsize=(13, 10))
    corr = corr_df.corr()
    sns.heatmap(corr, cmap="coolwarm", center=0, linewidths=0.3, annot=False, ax=ax)
    ax.set_title("Feature Correlation Heatmap (Cleaned & Encoded Features)", pad=12, fontweight="bold")
    fig.tight_layout()
    p4 = out_dir / "correlation_heatmap.png"
    fig.savefig(p4, dpi=180)
    plt.close(fig)
    saved_paths.append(p4)

    return saved_paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate EDA plots for Airline Satisfaction dataset.")
    parser.add_argument("--train-path", type=str, default=str(TRAIN_CSV_PATH))
    parser.add_argument("--output-dir", type=str, default=str(FIGURES_DIR))
    args = parser.parse_args()

    paths = generate_eda_figures(args.train_path, args.output_dir)
    print("Generated EDA figures:")
    for p in paths:
        print(f" - {p}")


if __name__ == "__main__":
    main()
