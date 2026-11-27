"""Exploratory Data Analysis (EDA) module.

Computes univariate, bivariate, and multivariate statistics and exports
publication-ready Matplotlib/Seaborn figures to reports/figures/ and summary
tables to reports/tables/.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns

from src.data_preprocessing import (
    EDUCATION_ORDER,
    PROCESSED_DATA_PATH,
    PROJECT_ROOT,
    clean_salary_data,
    load_raw_data,
)

FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
TABLES_DIR = PROJECT_ROOT / "reports" / "tables"

sns.set_theme(style="whitegrid", context="notebook", palette="deep")
EDU_PALETTE = {
    "Bachelor's": "#1f6feb",
    "Master's": "#2ea043",
    "PhD": "#8957e5",
}


def _currency_formatter(x: float, _pos: int) -> str:
    return f"${x:,.0f}"


def load_cleaned_data(path: Path | str = PROCESSED_DATA_PATH) -> pd.DataFrame:
    """Load cleaned dataset and enforce categorical ordering on Education Level."""
    df = pd.read_csv(path)
    df["Education Level"] = pd.Categorical(
        df["Education Level"], categories=EDUCATION_ORDER, ordered=True
    )
    return df


def compute_eda_tables(df: pd.DataFrame, tables_dir: Path = TABLES_DIR) -> dict[str, pd.DataFrame]:
    """Compute and export summary EDA tables including deduplication sensitivity."""
    tables_dir.mkdir(parents=True, exist_ok=True)

    # 1. Overall numeric summary
    num_cols = ["Age", "Years of Experience", "Salary"]
    summary = df[num_cols].describe().T
    summary["median"] = df[num_cols].median()
    summary["skewness"] = df[num_cols].skew()
    summary["iqr"] = summary["75%"] - summary["25%"]
    summary.to_csv(tables_dir / "eda_summary_stats.csv")

    # 2. Education-level summary
    edu_summary = (
        df.groupby("Education Level", observed=False)["Salary"]
        .agg(["count", "mean", "median", "std", "min", "max"])
        .reset_index()
    )
    edu_summary.to_csv(tables_dir / "eda_by_education.csv", index=False)

    # 3. Gender summary
    gender_summary = (
        df.groupby("Gender")["Salary"]
        .agg(["count", "mean", "median", "std", "min", "max"])
        .reset_index()
    )
    gender_summary.to_csv(tables_dir / "eda_by_gender.csv", index=False)

    # 4. Top 15 standardized job titles
    title_col = (
        "Job_Title_Standardized"
        if "Job_Title_Standardized" in df.columns
        else "Job Title"
    )
    top_titles = (
        df.groupby(title_col)["Salary"]
        .agg(count="count", mean_salary="mean", median_salary="median")
        .sort_values(by=["count", "mean_salary"], ascending=[False, False])
        .head(15)
        .reset_index()
    )
    top_titles.to_csv(tables_dir / "eda_top_job_titles.csv", index=False)

    # 5. Correlation matrix (including ordinal education rank)
    corr_df = df[["Age", "Years of Experience", "Salary"]].copy()
    corr_df["Education_Rank"] = df["Education Level"].cat.codes + 1
    corr_matrix = corr_df.corr(method="pearson")
    corr_matrix.to_csv(tables_dir / "eda_correlation_matrix.csv")

    # 6. Sensitivity comparison: deduplicated (n=324) vs non-deduplicated (n=372)
    raw_df = load_raw_data()
    full_valid_df, _ = clean_salary_data(
        raw_df, fix_low_salary=True, drop_duplicates=False
    )
    full_valid_df["Education Level"] = pd.Categorical(
        full_valid_df["Education Level"], categories=EDUCATION_ORDER, ordered=True
    )
    sens_rows = []
    for label, sub_df in [("Deduplicated (Primary)", df), ("With Duplicates (Sensitivity)", full_valid_df)]:
        for edu, grp in sub_df.groupby("Education Level", observed=False):
            sens_rows.append(
                {
                    "Dataset_Variant": label,
                    "Total_N": len(sub_df),
                    "Education_Level": edu,
                    "Group_Count": len(grp),
                    "Mean_Salary": round(float(grp["Salary"].mean()), 2),
                    "Median_Salary": round(float(grp["Salary"].median()), 2),
                    "Std_Salary": round(float(grp["Salary"].std(ddof=1)), 2),
                }
            )
    sensitivity_df = pd.DataFrame(sens_rows)
    sensitivity_df.to_csv(tables_dir / "eda_sensitivity_dedup_vs_full.csv", index=False)

    return {
        "summary": summary,
        "by_education": edu_summary,
        "by_gender": gender_summary,
        "top_titles": top_titles,
        "correlation": corr_matrix,
        "sensitivity": sensitivity_df,
    }


def generate_eda_figures(df: pd.DataFrame, figures_dir: Path = FIGURES_DIR) -> list[Path]:
    """Generate and save all required univariate, bivariate, and multivariate EDA plots."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: list[Path] = []

    # 1. Univariate distributions (Histograms + Count plots)
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    sns.histplot(df["Age"], bins=15, kde=True, color="#1f6feb", ax=axes[0, 0])
    axes[0, 0].set_title("Age Distribution", fontweight="bold")
    axes[0, 0].set_xlabel("Age (Years)")
    axes[0, 0].set_ylabel("Employee Count")

    sns.histplot(df["Years of Experience"], bins=15, kde=True, color="#2ea043", ax=axes[0, 1])
    axes[0, 1].set_title("Years of Experience Distribution", fontweight="bold")
    axes[0, 1].set_xlabel("Years of Experience")
    axes[0, 1].set_ylabel("Employee Count")

    sns.histplot(df["Salary"], bins=18, kde=True, color="#8957e5", ax=axes[0, 2])
    axes[0, 2].set_title("Salary Distribution", fontweight="bold")
    axes[0, 2].set_xlabel("Annual Salary (USD)")
    axes[0, 2].set_ylabel("Employee Count")
    axes[0, 2].xaxis.set_major_formatter(mticker.FuncFormatter(_currency_formatter))
    axes[0, 2].tick_params(axis="x", rotation=25)

    sns.countplot(
        data=df,
        x="Education Level",
        order=EDUCATION_ORDER,
        hue="Education Level",
        palette=EDU_PALETTE,
        legend=False,
        ax=axes[1, 0],
    )
    axes[1, 0].set_title("Education Level Counts", fontweight="bold")
    axes[1, 0].set_xlabel("Education Level")
    axes[1, 0].set_ylabel("Employee Count")
    for p in axes[1, 0].patches:
        axes[1, 0].annotate(
            f"{int(p.get_height())}",
            (p.get_x() + p.get_width() / 2, p.get_height()),
            ha="center",
            va="bottom",
            fontsize=10,
        )

    sns.countplot(
        data=df,
        x="Gender",
        hue="Gender",
        palette={"Male": "#2b6cb0", "Female": "#d53f8c"},
        legend=False,
        ax=axes[1, 1],
    )
    axes[1, 1].set_title("Gender Distribution", fontweight="bold")
    axes[1, 1].set_xlabel("Gender")
    axes[1, 1].set_ylabel("Employee Count")
    for p in axes[1, 1].patches:
        axes[1, 1].annotate(
            f"{int(p.get_height())}",
            (p.get_x() + p.get_width() / 2, p.get_height()),
            ha="center",
            va="bottom",
            fontsize=10,
        )

    axes[1, 2].axis("off")
    summary_text = (
        f"Cleaned Dataset Overview (n = {len(df)})\n\n"
        f"Age: {df['Age'].min()}–{df['Age'].max()} yrs (Mean {df['Age'].mean():.1f})\n"
        f"Experience: {df['Years of Experience'].min():.1f}–{df['Years of Experience'].max():.1f} yrs "
        f"(Mean {df['Years of Experience'].mean():.1f})\n"
        f"Salary: ${df['Salary'].min():,.0f}–${df['Salary'].max():,.0f}\n"
        f"  • Mean: ${df['Salary'].mean():,.0f}\n"
        f"  • Median: ${df['Salary'].median():,.0f}\n"
        f"Unique Standardized Titles: {df['Job_Title_Standardized'].nunique()}"
    )
    axes[1, 2].text(
        0.05,
        0.5,
        summary_text,
        fontsize=11,
        va="center",
        bbox={"boxstyle": "round,pad=0.8", "facecolor": "#f6f8fa", "edgecolor": "#d0d7de"},
    )

    fig.suptitle("Univariate Distributions of Cleaned Salary Dataset", fontsize=14, fontweight="bold")
    fig.tight_layout()
    p1 = figures_dir / "01_univariate_distributions.png"
    fig.savefig(p1, dpi=200, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p1)

    # 2. Box & Violin plots of Salary by Education Level
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    sns.boxplot(
        data=df,
        x="Education Level",
        y="Salary",
        order=EDUCATION_ORDER,
        hue="Education Level",
        palette=EDU_PALETTE,
        legend=False,
        ax=axes[0],
    )
    axes[0].set_title("Salary Box Plot by Education Level", fontweight="bold")
    axes[0].set_xlabel("Education Level")
    axes[0].set_ylabel("Annual Salary (USD)")
    axes[0].yaxis.set_major_formatter(mticker.FuncFormatter(_currency_formatter))

    sns.violinplot(
        data=df,
        x="Education Level",
        y="Salary",
        order=EDUCATION_ORDER,
        hue="Education Level",
        palette=EDU_PALETTE,
        inner="quartile",
        legend=False,
        ax=axes[1],
    )
    axes[1].set_title("Salary Violin Plot by Education Level", fontweight="bold")
    axes[1].set_xlabel("Education Level")
    axes[1].set_ylabel("Annual Salary (USD)")
    axes[1].yaxis.set_major_formatter(mticker.FuncFormatter(_currency_formatter))

    fig.suptitle("Salary Comparison Across Education Levels", fontsize=14, fontweight="bold")
    fig.tight_layout()
    p2 = figures_dir / "02_salary_box_violin_by_education.png"
    fig.savefig(p2, dpi=200, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p2)

    # 3. Salary vs Gender (Overall & by Education)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    sns.boxplot(
        data=df,
        x="Gender",
        y="Salary",
        hue="Gender",
        palette={"Male": "#2b6cb0", "Female": "#d53f8c"},
        legend=False,
        ax=axes[0],
    )
    axes[0].set_title("Salary Distribution by Gender", fontweight="bold")
    axes[0].set_xlabel("Gender")
    axes[0].set_ylabel("Annual Salary (USD)")
    axes[0].yaxis.set_major_formatter(mticker.FuncFormatter(_currency_formatter))

    sns.barplot(
        data=df,
        x="Education Level",
        y="Salary",
        hue="Gender",
        order=EDUCATION_ORDER,
        palette={"Male": "#2b6cb0", "Female": "#d53f8c"},
        errorbar="se",
        ax=axes[1],
    )
    axes[1].set_title("Mean Salary by Education Level and Gender (±1 SE)", fontweight="bold")
    axes[1].set_xlabel("Education Level")
    axes[1].set_ylabel("Mean Annual Salary (USD)")
    axes[1].yaxis.set_major_formatter(mticker.FuncFormatter(_currency_formatter))
    axes[1].legend(title="Gender")

    fig.tight_layout()
    p3 = figures_dir / "03_salary_vs_gender.png"
    fig.savefig(p3, dpi=200, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p3)

    # 4. Top Job Titles Frequency & Average Salary Comparison
    title_col = (
        "Job_Title_Standardized"
        if "Job_Title_Standardized" in df.columns
        else "Job Title"
    )
    top_df = (
        df.groupby(title_col)["Salary"]
        .agg(count="count", mean_salary="mean")
        .sort_values(by=["count", "mean_salary"], ascending=[False, False])
        .head(15)
        .reset_index()
    )
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.5), sharey=True)
    sns.barplot(data=top_df, y=title_col, x="count", color="#1f6feb", ax=axes[0])
    axes[0].set_title("Top 15 Job Titles by Record Count", fontweight="bold")
    axes[0].set_xlabel("Number of Records")
    axes[0].set_ylabel("Standardized Job Title")

    sns.barplot(data=top_df, y=title_col, x="mean_salary", color="#2ea043", ax=axes[1])
    axes[1].set_title("Average Salary for Top 15 Job Titles", fontweight="bold")
    axes[1].set_xlabel("Mean Annual Salary (USD)")
    axes[1].set_ylabel("")
    axes[1].xaxis.set_major_formatter(mticker.FuncFormatter(_currency_formatter))

    fig.suptitle("Job Title Frequency and Salary Comparison (Top 15 Roles)", fontsize=14, fontweight="bold")
    fig.tight_layout()
    p4 = figures_dir / "04_top_job_titles_salary.png"
    fig.savefig(p4, dpi=200, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p4)

    # 5. Bivariate Scatter & Regression Plots (Salary vs Experience, Salary vs Age)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    sns.scatterplot(
        data=df,
        x="Years of Experience",
        y="Salary",
        hue="Education Level",
        hue_order=EDUCATION_ORDER,
        palette=EDU_PALETTE,
        alpha=0.78,
        s=55,
        ax=axes[0],
    )
    sns.regplot(
        data=df,
        x="Years of Experience",
        y="Salary",
        scatter=False,
        color="#1f2328",
        line_kws={"linewidth": 2, "linestyle": "--", "label": "Overall Linear Fit"},
        ax=axes[0],
    )
    axes[0].set_title("Salary vs. Years of Experience by Education", fontweight="bold")
    axes[0].set_xlabel("Years of Experience")
    axes[0].set_ylabel("Annual Salary (USD)")
    axes[0].yaxis.set_major_formatter(mticker.FuncFormatter(_currency_formatter))
    axes[0].legend(title="Education / Trend")

    sns.regplot(
        data=df,
        x="Age",
        y="Salary",
        scatter_kws={"alpha": 0.65, "color": "#2b6cb0"},
        line_kws={"color": "#d73a49", "linewidth": 2},
        ax=axes[1],
    )
    axes[1].set_title("Salary vs. Age (with Linear Regression Trend)", fontweight="bold")
    axes[1].set_xlabel("Age (Years)")
    axes[1].set_ylabel("Annual Salary (USD)")
    axes[1].yaxis.set_major_formatter(mticker.FuncFormatter(_currency_formatter))

    fig.tight_layout()
    p5 = figures_dir / "05_salary_vs_experience_age_regression.png"
    fig.savefig(p5, dpi=200, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p5)

    # 6. Correlation Heatmap
    corr_df = df[["Age", "Years of Experience", "Salary"]].copy()
    corr_df["Education Rank (1-3)"] = df["Education Level"].cat.codes + 1
    corr = corr_df.corr()

    fig, ax = plt.subplots(figsize=(7.5, 6))
    sns.heatmap(
        corr,
        annot=True,
        fmt=".3f",
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=0.5,
        ax=ax,
    )
    ax.set_title("Correlation Matrix Heatmap (Cleaned Dataset)", fontweight="bold")
    fig.tight_layout()
    p6 = figures_dir / "06_correlation_heatmap.png"
    fig.savefig(p6, dpi=200, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p6)

    # 7. Pair Plot of Numerical Variables
    pair_grid = sns.pairplot(
        df,
        vars=["Age", "Years of Experience", "Salary"],
        hue="Education Level",
        hue_order=EDUCATION_ORDER,
        palette=EDU_PALETTE,
        diag_kind="kde",
        plot_kws={"alpha": 0.65, "s": 35},
    )
    pair_grid.fig.suptitle(
        "Pair Plot of Numerical Features Colored by Education Level",
        y=1.02,
        fontsize=13,
        fontweight="bold",
    )
    p7 = figures_dir / "07_pairplot_numerical.png"
    pair_grid.savefig(p7, dpi=180, bbox_inches="tight")
    plt.close(pair_grid.fig)
    saved_paths.append(p7)

    # 8. Multivariate Salary Comparison (Experience Band x Education Level)
    temp_df = df.copy()
    temp_df["Experience_Band"] = pd.cut(
        temp_df["Years of Experience"],
        bins=[-0.1, 3, 7, 12, 18, 30],
        labels=["0–3 yrs", "3.5–7 yrs", "7.5–12 yrs", "12.5–18 yrs", "18.5+ yrs"],
    )
    fig, ax = plt.subplots(figsize=(11, 5.5))
    sns.barplot(
        data=temp_df,
        x="Experience_Band",
        y="Salary",
        hue="Education Level",
        hue_order=EDUCATION_ORDER,
        palette=EDU_PALETTE,
        errorbar="se",
        ax=ax,
    )
    ax.set_title(
        "Multivariate Salary Comparison by Experience Band & Education Level",
        fontweight="bold",
    )
    ax.set_xlabel("Experience Band")
    ax.set_ylabel("Mean Annual Salary (USD)")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(_currency_formatter))
    ax.legend(title="Education Level")
    fig.tight_layout()
    p8 = figures_dir / "08_multivariate_salary_comparison.png"
    fig.savefig(p8, dpi=200, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p8)

    return saved_paths


def run_eda_pipeline() -> tuple[dict[str, pd.DataFrame], list[Path]]:
    """Run full EDA table and figure generation from cleaned dataset."""
    df = load_cleaned_data()
    tables = compute_eda_tables(df)
    figures = generate_eda_figures(df)
    return tables, figures


if __name__ == "__main__":
    eda_tables, eda_figures = run_eda_pipeline()
    print(f"Generated {len(eda_figures)} figures in {FIGURES_DIR}")
    for name, tbl in eda_tables.items():
        print(f"Table '{name}': shape={tbl.shape}")
