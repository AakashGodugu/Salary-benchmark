from __future__ import annotations

import re
import warnings
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    LabelEncoder,
    MinMaxScaler,
    OneHotEncoder,
    OrdinalEncoder,
    StandardScaler,
)

from src.data_preprocessing import (
    EDUCATION_ORDER,
    PROCESSED_DATA_PATH,
    PROJECT_ROOT,
)

FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
TABLES_DIR = PROJECT_ROOT / "reports" / "tables"

TARGET_COLUMN = "Salary"

EDUCATION_RANK_MAP: dict[str, int] = {
    "Bachelor's": 1,
    "Master's": 2,
    "PhD": 3,
}

SENIORITY_PATTERNS: list[tuple[re.Pattern[str], int, str]] = [
    (re.compile(r"\bchief\b|\bpresident\b|\bvp\b", re.I), 6, "Executive"),
    (re.compile(r"\bdirector\b", re.I),                   5, "Director"),
    (re.compile(r"\bmanager\b|\blead\b|\bhead\b", re.I),  4, "Manager/Lead"),
    (re.compile(r"\bsenior\b|\bsr\.?\b|\bprincipal\b", re.I), 3, "Senior"),
    (re.compile(r"\bjunior\b|\bjr\.?\b|\bassociate\b|\bintern\b", re.I), 1, "Junior"),
]
SENIORITY_DEFAULT_RANK = 2
SENIORITY_DEFAULT_LABEL = "Mid-level"

def extract_seniority(job_title: str) -> tuple[int, str]:
    if not isinstance(job_title, str) or not job_title.strip():
        return SENIORITY_DEFAULT_RANK, SENIORITY_DEFAULT_LABEL
    for pattern, rank, label in SENIORITY_PATTERNS:
        if pattern.search(job_title):
            return rank, label
    return SENIORITY_DEFAULT_RANK, SENIORITY_DEFAULT_LABEL

def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df["Education_Rank"] = df["Education Level"].map(EDUCATION_RANK_MAP)

    seniority = df["Job_Title_Standardized"].apply(extract_seniority)
    df["Seniority_Rank"] = seniority.apply(lambda t: t[0])
    df["Seniority_Label"] = seniority.apply(lambda t: t[1])

    df["Experience_Squared"] = df["Years of Experience"] ** 2
    df["Exp_x_Edu"] = df["Years of Experience"] * df["Education_Rank"]

    return df

TOP_N_JOB_TITLES = 20

def cap_job_title(
    series: pd.Series, top_n: int = TOP_N_JOB_TITLES, top_titles: list[str] | None = None
) -> pd.Series:
    if top_titles is None:
        top_titles = series.value_counts().head(top_n).index.tolist()
    return series.where(series.isin(top_titles), other="Other"), top_titles

def _gender_binary_encode(df: pd.DataFrame) -> pd.Series:
    return df["Gender"].map({"Male": 1, "Female": 0}).fillna(0).astype(int)

def _build_num_pipeline(
    df_train: pd.DataFrame, num_features: list[str], set_name: str, notes: str
) -> dict[str, Any]:
    df_feat = add_derived_features(df_train)
    if "Gender_Binary" in num_features:
        df_feat["Gender_Binary"] = _gender_binary_encode(df_feat)
    X = df_feat[num_features].copy()
    y = df_train[TARGET_COLUMN].copy()
    preprocessor = ColumnTransformer(
        transformers=[("scaler", StandardScaler(), num_features)], remainder="drop"
    )
    pipeline = Pipeline([("preprocessor", preprocessor)])
    return {
        "set_name": set_name,
        "pipeline": pipeline,
        "feature_names": num_features,
        "X_train": pipeline.fit_transform(X),
        "y_train": y.to_numpy(),
        "raw_features_used": num_features,
        "notes": notes,
    }

def build_pipeline_set_A(df_train: pd.DataFrame) -> dict[str, Any]:
    return _build_num_pipeline(
        df_train,
        ["Years of Experience", "Education_Rank", "Seniority_Rank", "Experience_Squared", "Exp_x_Edu"],
        "A — Core Numerical (no Age, no OHE)",
        "Age excluded: r(Age, Exp)=0.979 (near-perfect collinearity). Years of Experience retained: slightly stronger r with Salary (0.925 vs 0.917). Polynomial and interaction terms added to capture non-linearity.",
    )

def build_pipeline_set_B(df_train: pd.DataFrame) -> dict[str, Any]:
    return _build_num_pipeline(
        df_train,
        ["Years of Experience", "Age", "Education_Rank", "Seniority_Rank", "Experience_Squared", "Exp_x_Edu", "Gender_Binary"],
        "B — Full Numerical + Gender (Age retained, VIF documented)",
        "Age retained alongside Experience. VIF(Age) ≈ 24, VIF(Exp) ≈ 24. Acceptable for Ridge/RF/GBM; use with caution for plain OLS. Gender encoded as binary (Male=1, Female=0).",
    )

def build_pipeline_set_C(
    df_train: pd.DataFrame,
    top_n_titles: int = TOP_N_JOB_TITLES,
    _top_titles: list[str] | None = None,
) -> dict[str, Any]:
    df_feat = add_derived_features(df_train)
    df_feat["Gender_Binary"] = _gender_binary_encode(df_feat)

    df_feat["Job_Title_Capped"], top_titles = cap_job_title(
        df_feat["Job_Title_Standardized"], top_n=top_n_titles, top_titles=_top_titles
    )

    num_features = [
        "Years of Experience",
        "Age",
        "Education_Rank",
        "Seniority_Rank",
        "Experience_Squared",
        "Exp_x_Edu",
        "Gender_Binary",
    ]
    cat_features = ["Job_Title_Capped"]

    X = df_feat[num_features + cat_features].copy()
    y = df_train[TARGET_COLUMN].copy()

    preprocessor = ColumnTransformer(
        transformers=[
            ("scaler", StandardScaler(), num_features),
            (
                "ohe",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                cat_features,
            ),
        ],
        remainder="drop",
    )
    pipeline = Pipeline([("preprocessor", preprocessor)])
    X_transformed = pipeline.fit_transform(X)

    ohe_names = list(
        pipeline.named_steps["preprocessor"]
        .named_transformers_["ohe"]
        .get_feature_names_out(cat_features)
    )
    feature_names = num_features + ohe_names

    return {
        "set_name": f"C — Set B + Job Title OHE top-{top_n_titles} (high expressiveness)",
        "pipeline": pipeline,
        "feature_names": feature_names,
        "X_train": X_transformed,
        "y_train": y.to_numpy(),
        "raw_features_used": num_features + cat_features,
        "top_titles": top_titles,
        "notes": (
            f"Job_Title_Standardized OHE with top-{top_n_titles} titles; rest → 'Other'. "
            "handle_unknown='ignore' ensures new titles at inference time are silently "
            "treated as all-zero (effectively 'Other'). "
            "Overfitting risk on n=324 — compare CV scores vs Set A/B in Phase 6."
        ),
    }

def compute_vif(df_feat: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    from sklearn.linear_model import LinearRegression

    rows = []
    X = df_feat[columns].dropna().to_numpy(dtype=float)
    for i, col in enumerate(columns):
        y_vif = X[:, i]
        X_others = np.delete(X, i, axis=1)
        if X_others.shape[1] == 0:
            rows.append({"Feature": col, "VIF": 1.0})
            continue
        lr = LinearRegression().fit(X_others, y_vif)
        r2 = lr.score(X_others, y_vif)
        vif = 1.0 / (1.0 - r2) if r2 < 1.0 else float("inf")
        rows.append({"Feature": col, "VIF": round(vif, 2)})
    return pd.DataFrame(rows)

def build_feature_summary(
    results_A: dict, results_B: dict, results_C: dict
) -> pd.DataFrame:
    rows = []
    for res in [results_A, results_B, results_C]:
        rows.append(
            {
                "Feature_Set": res["set_name"],
                "Num_Features": len(res["feature_names"]),
                "Features_Used": ", ".join(res["feature_names"][:10])
                + ("…" if len(res["feature_names"]) > 10 else ""),
                "Notes": res["notes"],
            }
        )
    return pd.DataFrame(rows)

def generate_feature_figures(
    df: pd.DataFrame,
    results_A: dict,
    results_B: dict,
    results_C: dict,
    figures_dir: Path = FIGURES_DIR,
) -> list[Path]:
    figures_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    df_feat = add_derived_features(df)
    df_feat["Gender_Binary"] = _gender_binary_encode(df_feat)

    sns.set_theme(style="whitegrid", context="notebook")

    corr_cols = [
        "Years of Experience", "Age", "Education_Rank", "Seniority_Rank",
        "Experience_Squared", "Exp_x_Edu", "Gender_Binary", "Salary",
    ]
    corr_matrix = df_feat[corr_cols].corr().round(3)

    fig, ax = plt.subplots(figsize=(10, 8))
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)
    sns.heatmap(
        corr_matrix,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        linewidths=0.5,
        ax=ax,
        vmin=-1,
        vmax=1,
        square=True,
        annot_kws={"size": 8},
    )
    ax.set_title(
        "Pearson Correlation Heatmap — Engineered Features vs Salary",
        fontsize=12,
        fontweight="bold",
        pad=14,
    )
    fig.tight_layout()
    p11 = figures_dir / "11_feature_correlation_heatmap.png"
    fig.savefig(p11, dpi=200, bbox_inches="tight")
    plt.close(fig)
    saved.append(p11)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    seniority_order = ["Junior", "Mid-level", "Senior", "Manager/Lead", "Director", "Executive"]
    seniority_counts = df_feat["Seniority_Label"].value_counts().reindex(seniority_order, fill_value=0)
    axes[0].bar(seniority_counts.index, seniority_counts.values, color="#1f6feb", edgecolor="white")
    axes[0].set_title("Extracted Seniority Distribution (n=324)", fontweight="bold")
    axes[0].set_xlabel("Seniority Level")
    axes[0].set_ylabel("Count")
    axes[0].tick_params(axis="x", rotation=30)
    for i, v in enumerate(seniority_counts.values):
        axes[0].text(i, v + 0.5, str(v), ha="center", fontsize=9)

    sal_by_sen = (
        df_feat.groupby("Seniority_Label")["Salary"]
        .mean()
        .reindex(seniority_order)
        .dropna()
    )
    axes[1].bar(sal_by_sen.index, sal_by_sen.values / 1000, color="#2ea043", edgecolor="white")
    axes[1].set_title("Mean Salary by Extracted Seniority Level", fontweight="bold")
    axes[1].set_xlabel("Seniority Level")
    axes[1].set_ylabel("Mean Salary (USD thousands)")
    axes[1].tick_params(axis="x", rotation=30)
    for i, v in enumerate(sal_by_sen.values):
        axes[1].text(i, v / 1000 + 0.5, f"${v/1000:.0f}k", ha="center", fontsize=9)

    fig.suptitle("Job-Title Seniority Extraction Results", fontsize=13, fontweight="bold")
    fig.tight_layout()
    p12 = figures_dir / "12_seniority_distribution.png"
    fig.savefig(p12, dpi=200, bbox_inches="tight")
    plt.close(fig)
    saved.append(p12)

    vif_cols = ["Years of Experience", "Age", "Education_Rank", "Seniority_Rank",
                "Experience_Squared", "Exp_x_Edu"]
    vif_df = compute_vif(df_feat, vif_cols)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].scatter(df_feat["Years of Experience"], df_feat["Age"], alpha=0.5,
                    s=25, color="#8957e5", edgecolors="white", linewidths=0.3)
    r = df_feat[["Years of Experience", "Age"]].corr().iloc[0, 1]
    axes[0].set_title(
        f"Age vs Years of Experience (r = {r:.3f})\nHigh Multicollinearity Warning",
        fontweight="bold",
    )
    axes[0].set_xlabel("Years of Experience")
    axes[0].set_ylabel("Age")

    colors = ["#d73a49" if v > 10 else "#2ea043" for v in vif_df["VIF"]]
    bars = axes[1].barh(vif_df["Feature"], vif_df["VIF"], color=colors, edgecolor="white")
    axes[1].axvline(10, color="#d73a49", linestyle="--", linewidth=1.2, label="VIF=10 threshold")
    axes[1].axvline(5, color="#fb8f00", linestyle=":", linewidth=1.2, label="VIF=5 moderate")
    axes[1].set_title("Variance Inflation Factors (VIF)\nfor All Numerical Features",
                       fontweight="bold")
    axes[1].set_xlabel("VIF")
    axes[1].legend(fontsize=9)
    for bar, v in zip(bars, vif_df["VIF"]):
        axes[1].text(v + 0.3, bar.get_y() + bar.get_height() / 2,
                     f"{v:.1f}", va="center", fontsize=9)

    fig.suptitle("Multicollinearity Analysis: Age vs Experience", fontsize=13, fontweight="bold")
    fig.tight_layout()
    p13 = figures_dir / "13_multicollinearity_vif.png"
    fig.savefig(p13, dpi=200, bbox_inches="tight")
    plt.close(fig)
    saved.append(p13)

    set_names = [
        "Set A\n(Core Num.)",
        "Set B\n(+Age +Gender)",
        "Set C\n(+Job OHE)",
    ]
    n_features = [
        len(results_A["feature_names"]),
        len(results_B["feature_names"]),
        len(results_C["feature_names"]),
    ]
    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.bar(set_names, n_features, color=["#1f6feb", "#2ea043", "#8957e5"],
                  edgecolor="white", width=0.5)
    ax.set_title("Number of Features per Feature Set", fontweight="bold")
    ax.set_ylabel("Number of Features")
    for bar, v in zip(bars, n_features):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.3, str(v),
                ha="center", fontweight="bold", fontsize=11)
    fig.tight_layout()
    p14 = figures_dir / "14_feature_set_comparison.png"
    fig.savefig(p14, dpi=200, bbox_inches="tight")
    plt.close(fig)
    saved.append(p14)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    sc = axes[0].scatter(
        df_feat["Years of Experience"],
        df_feat["Salary"],
        c=df_feat["Education_Rank"],
        cmap="viridis",
        alpha=0.6,
        s=35,
        edgecolors="white",
        linewidths=0.3,
    )
    cbar = fig.colorbar(sc, ax=axes[0])
    cbar.set_label("Education Rank (1=Bach, 2=Mast, 3=PhD)")
    axes[0].set_title("Experience vs Salary (coloured by Education Rank)",
                       fontweight="bold")
    axes[0].set_xlabel("Years of Experience")
    axes[0].set_ylabel("Salary (USD)")
    axes[0].yaxis.set_major_formatter(
        plt.FuncFormatter(lambda x, _: f"${x/1000:.0f}k")
    )

    axes[1].scatter(df_feat["Exp_x_Edu"], df_feat["Salary"], alpha=0.5, s=30,
                    color="#fb8f00", edgecolors="white", linewidths=0.3)
    axes[1].set_title("Interaction Term (Exp × EduRank) vs Salary", fontweight="bold")
    axes[1].set_xlabel("Experience × Education_Rank (interaction term)")
    axes[1].set_ylabel("Salary (USD)")
    axes[1].yaxis.set_major_formatter(
        plt.FuncFormatter(lambda x, _: f"${x/1000:.0f}k")
    )

    fig.suptitle("Interaction Term Analysis", fontsize=13, fontweight="bold")
    fig.tight_layout()
    p15 = figures_dir / "15_interaction_term_analysis.png"
    fig.savefig(p15, dpi=200, bbox_inches="tight")
    plt.close(fig)
    saved.append(p15)

    return saved

def run_feature_engineering_pipeline(
    cleaned_path: Path | str = PROCESSED_DATA_PATH,
    tables_dir: Path = TABLES_DIR,
    figures_dir: Path = FIGURES_DIR,
) -> dict[str, Any]:
    tables_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(cleaned_path)

    df_feat = add_derived_features(df)
    df_feat["Gender_Binary"] = _gender_binary_encode(df_feat)

    results_A = build_pipeline_set_A(df)
    results_B = build_pipeline_set_B(df)
    results_C = build_pipeline_set_C(df)

    vif_cols = [
        "Years of Experience", "Age", "Education_Rank", "Seniority_Rank",
        "Experience_Squared", "Exp_x_Edu",
    ]
    vif_table = compute_vif(df_feat, vif_cols)

    summary_table = build_feature_summary(results_A, results_B, results_C)

    seniority_order = ["Junior", "Mid-level", "Senior", "Manager/Lead", "Director", "Executive"]
    seniority_dist = (
        df_feat.groupby("Seniority_Label")
        .agg(
            Count=("Salary", "size"),
            Mean_Salary=("Salary", "mean"),
            Median_Salary=("Salary", "median"),
        )
        .reindex(seniority_order)
        .reset_index()
    )
    seniority_dist["Mean_Salary"] = seniority_dist["Mean_Salary"].round(2)
    seniority_dist["Median_Salary"] = seniority_dist["Median_Salary"].round(2)

    corr_cols = [
        "Years of Experience", "Age", "Education_Rank", "Seniority_Rank",
        "Experience_Squared", "Exp_x_Edu", "Gender_Binary",
    ]
    corr_target = (
        df_feat[corr_cols + ["Salary"]]
        .corr()["Salary"]
        .drop("Salary")
        .reset_index()
        .rename(columns={"index": "Feature", "Salary": "Pearson_r_with_Salary"})
    )
    corr_target["Pearson_r_with_Salary"] = corr_target["Pearson_r_with_Salary"].round(4)

    vif_table.to_csv(tables_dir / "feature_vif_table.csv", index=False)
    summary_table.to_csv(tables_dir / "feature_set_summary.csv", index=False)
    seniority_dist.to_csv(tables_dir / "feature_seniority_distribution.csv", index=False)
    corr_target.to_csv(tables_dir / "feature_target_correlations.csv", index=False)

    figures = generate_feature_figures(df, results_A, results_B, results_C, figures_dir)

    return {
        "df_enriched": df_feat,
        "set_A": results_A,
        "set_B": results_B,
        "set_C": results_C,
        "vif_table": vif_table,
        "summary_table": summary_table,
        "seniority_dist": seniority_dist,
        "corr_target": corr_target,
        "figures": figures,
    }

if __name__ == "__main__":
    out = run_feature_engineering_pipeline()
    print("=== VIF TABLE ===")
    print(out["vif_table"].to_string(index=False))
    print("\n=== FEATURE-TARGET CORRELATIONS ===")
    print(out["corr_target"].to_string(index=False))
    print("\n=== FEATURE SET SUMMARY ===")
    for _, row in out["summary_table"].iterrows():
        print(f"\n  {row['Feature_Set']}")
        print(f"  Num features: {row['Num_Features']}")
        print(f"  Notes: {row['Notes']}")
    print("\n=== SENIORITY DISTRIBUTION ===")
    print(out["seniority_dist"].to_string(index=False))
    print(f"\nFigures saved: {[f.name for f in out['figures']]}")
    print(f"\nSet A X shape: {out['set_A']['X_train'].shape}")
    print(f"Set B X shape: {out['set_B']['X_train'].shape}")
    print(f"Set C X shape: {out['set_C']['X_train'].shape}")
