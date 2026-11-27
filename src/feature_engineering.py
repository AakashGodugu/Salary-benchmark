"""Feature Engineering for Salary Benchmarking Project.

This module extracts, transforms, and encodes predictors for salary regression.
It builds *three* named feature sets that offer different trade-offs between
expressiveness and interpretability, and wraps every set in a reusable
scikit-learn Pipeline so that the same transformations can be applied
consistently to training, validation, and future unseen data.

Feature sets
------------
set_A : "Core Numerical"
    Features : Years of Experience (dropped Age — see multicollinearity note),
               Education_Rank (ordinal), Seniority_Rank (ordinal from job title).
    Rationale : Minimal, interpretable, low-multicollinearity baseline.

set_B : "Full Numerical + Gender"
    Features : set_A + Gender (binary) + Age (kept deliberately for context,
               but VIF is documented).
    Rationale : Richer for regression; models handle the collinearity better
               than humans assume, and Age carries residual salary signal even
               after controlling for experience.

set_C : "High-Cardinality with Job Title OHE"
    Features : set_B + Job_Title_Standardized (one-hot encoded, top-N capped).
    Rationale : Captures role-specific salary variation; more features, more
               risk of overfitting on 324 rows — explicitly flagged.

Multicollinearity policy
------------------------
Age and Years of Experience are highly correlated (r = 0.979, VIF ≈ 24).
*Neither is automatically dropped.*  Instead:
  - set_A retains only Years of Experience (the stronger correlate with Salary
    at r = 0.925 vs 0.917 for Age; more directly captures labour-market value).
  - set_B retains both, with VIF documented so the model developer can decide.
  - Ridge regression (used in Phase 6) is robust to collinearity; plain OLS is not.

Target leakage prevention
--------------------------
Salary is never included in any feature matrix built here.  Every pipeline
function accepts a DataFrame and returns X (features) and y (target) separately.
Tests assert that 'Salary' is never a column in X.
"""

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

# ------------------------------------------------------------------
# Education ordinal mapping  (Bachelor's=1, Master's=2, PhD=3)
# ------------------------------------------------------------------
EDUCATION_RANK_MAP: dict[str, int] = {
    "Bachelor's": 1,
    "Master's": 2,
    "PhD": 3,
}

# ------------------------------------------------------------------
# Seniority extraction from job title
# ------------------------------------------------------------------
# Each regex pattern maps to a numeric rank.
# Patterns are checked in order; the *first* match wins.
# Rank scale: 1=Junior/Entry, 2=Mid, 3=Senior, 4=Manager/Lead,
#             5=Director, 6=Chief/President/VP
SENIORITY_PATTERNS: list[tuple[re.Pattern[str], int, str]] = [
    (re.compile(r"\bchief\b|\bpresident\b|\bvp\b", re.I), 6, "Executive"),
    (re.compile(r"\bdirector\b", re.I),                   5, "Director"),
    (re.compile(r"\bmanager\b|\blead\b|\bhead\b", re.I),  4, "Manager/Lead"),
    (re.compile(r"\bsenior\b|\bsr\.?\b|\bprincipal\b", re.I), 3, "Senior"),
    (re.compile(r"\bjunior\b|\bjr\.?\b|\bassociate\b|\bintern\b", re.I), 1, "Junior"),
]
SENIORITY_DEFAULT_RANK = 2  # "Mid-level" if no keyword found
SENIORITY_DEFAULT_LABEL = "Mid-level"


def extract_seniority(job_title: str) -> tuple[int, str]:
    """Return (seniority_rank, seniority_label) for a job title string.

    How it works (viva explanation):
    - We scan the job title text for keywords like 'junior', 'senior',
      'manager', 'director', 'chief'.
    - Each keyword is associated with a numeric rank (1–6).
    - If no keyword matches, we assume a mid-level position (rank 2).
    - This converts unstructured text into an ordered number that regression
      models can use directly.
    """
    if not isinstance(job_title, str) or not job_title.strip():
        return SENIORITY_DEFAULT_RANK, SENIORITY_DEFAULT_LABEL
    for pattern, rank, label in SENIORITY_PATTERNS:
        if pattern.search(job_title):
            return rank, label
    return SENIORITY_DEFAULT_RANK, SENIORITY_DEFAULT_LABEL


def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add engineered columns to a copy of df (never modifies in place).

    New columns added:
    - Education_Rank     : int (1=Bachelor's, 2=Master's, 3=PhD)
    - Seniority_Rank     : int (1=Junior … 6=Executive)
    - Seniority_Label    : str label for the rank
    - Experience_Squared : float (Years of Experience²) — captures diminishing returns
    - Exp_x_Edu          : float (Years of Experience × Education_Rank) interaction term

    Viva explanation:
    'Experience_Squared' lets a polynomial regression model capture the fact
    that an extra year of experience early in a career (say year 2 → 3) is
    worth more than the same extra year late in a career (year 22 → 23).
    'Exp_x_Edu' is an *interaction term*: it lets the model learn that
    the salary return per year of experience may differ by education level.
    """
    df = df.copy()

    # Ordered education rank
    df["Education_Rank"] = df["Education Level"].map(EDUCATION_RANK_MAP)

    # Seniority from job title
    seniority = df["Job_Title_Standardized"].apply(extract_seniority)
    df["Seniority_Rank"] = seniority.apply(lambda t: t[0])
    df["Seniority_Label"] = seniority.apply(lambda t: t[1])

    # Polynomial and interaction terms
    df["Experience_Squared"] = df["Years of Experience"] ** 2
    df["Exp_x_Edu"] = df["Years of Experience"] * df["Education_Rank"]

    return df


# ------------------------------------------------------------------
# Top-N capping for high-cardinality Job Title OHE
# ------------------------------------------------------------------
TOP_N_JOB_TITLES = 20   # titles outside top-N → "Other"


def cap_job_title(
    series: pd.Series, top_n: int = TOP_N_JOB_TITLES, top_titles: list[str] | None = None
) -> pd.Series:
    """Replace infrequent job titles with 'Other' to control OHE width.

    Parameters
    ----------
    series     : Job_Title_Standardized column.
    top_n      : How many unique titles to keep.  Ignored when top_titles given.
    top_titles : Explicit list from training set (use this on validation/test to
                 avoid introducing new categories).

    Viva explanation:
    One-hot encoding creates one binary column per unique category.  With 170
    unique job titles and only 324 rows, that is 170 columns — more features
    than are safely justified by the data.  Keeping only the top-20 most common
    titles and collapsing the rest into 'Other' reduces the matrix to 21 columns,
    limiting overfitting and sparse columns.
    """
    if top_titles is None:
        top_titles = series.value_counts().head(top_n).index.tolist()
    return series.where(series.isin(top_titles), other="Other"), top_titles


# ------------------------------------------------------------------
# scikit-learn ColumnTransformer builders for each feature set
# ------------------------------------------------------------------

def _gender_binary_encode(df: pd.DataFrame) -> pd.Series:
    """Encode Gender as binary int: Male=1, Female=0, unknown=0."""
    return df["Gender"].map({"Male": 1, "Female": 0}).fillna(0).astype(int)


def build_pipeline_set_A(df_train: pd.DataFrame) -> dict[str, Any]:
    """Feature Set A — Core Numerical (low collinearity, high interpretability).

    Features used:
    - Years of Experience (continuous, scaled)
    - Education_Rank (ordinal 1–3, scaled)
    - Seniority_Rank  (ordinal 1–6, scaled)
    - Experience_Squared (polynomial, scaled)
    - Exp_x_Edu (interaction, scaled)

    Age is *excluded* from this set to avoid multicollinearity with Experience.
    Gender and Job Title OHE are excluded to keep the model minimally parametric.

    Returns a dict with 'pipeline' (fitted), 'feature_names', 'X_train', 'y_train'.
    """
    df_feat = add_derived_features(df_train)

    num_features = [
        "Years of Experience",
        "Education_Rank",
        "Seniority_Rank",
        "Experience_Squared",
        "Exp_x_Edu",
    ]

    X = df_feat[num_features].copy()
    y = df_train[TARGET_COLUMN].copy()

    preprocessor = ColumnTransformer(
        transformers=[
            ("scaler", StandardScaler(), num_features),
        ],
        remainder="drop",
    )
    pipeline = Pipeline([("preprocessor", preprocessor)])
    X_transformed = pipeline.fit_transform(X)
    feature_names = num_features  # names preserved after StandardScaler

    return {
        "set_name": "A — Core Numerical (no Age, no OHE)",
        "pipeline": pipeline,
        "feature_names": feature_names,
        "X_train": X_transformed,
        "y_train": y.to_numpy(),
        "raw_features_used": num_features,
        "notes": (
            "Age excluded: r(Age, Exp)=0.979 (near-perfect collinearity). "
            "Years of Experience retained: slightly stronger r with Salary (0.925 vs 0.917). "
            "Polynomial and interaction terms added to capture non-linearity."
        ),
    }


def build_pipeline_set_B(df_train: pd.DataFrame) -> dict[str, Any]:
    """Feature Set B — Full Numerical + Gender (richer, documented multicollinearity).

    Features used:
    - All Set A features
    - Age (retained with VIF documented — Ridge/RF handle it; plain OLS struggles)
    - Gender_Binary (Male=1, Female=0)

    Age is included here deliberately because:
    1. It carries residual salary signal beyond Experience alone.
    2. Tree-based models (Random Forest, GBM) are immune to multicollinearity.
    3. Ridge regression penalises collinear coefficients implicitly.
    4. Excluding Age from all models would prevent studying age-salary dynamics.
    """
    df_feat = add_derived_features(df_train)
    df_feat["Gender_Binary"] = _gender_binary_encode(df_feat)

    num_features = [
        "Years of Experience",
        "Age",
        "Education_Rank",
        "Seniority_Rank",
        "Experience_Squared",
        "Exp_x_Edu",
        "Gender_Binary",
    ]

    X = df_feat[num_features].copy()
    y = df_train[TARGET_COLUMN].copy()

    preprocessor = ColumnTransformer(
        transformers=[
            ("scaler", StandardScaler(), num_features),
        ],
        remainder="drop",
    )
    pipeline = Pipeline([("preprocessor", preprocessor)])
    X_transformed = pipeline.fit_transform(X)

    return {
        "set_name": "B — Full Numerical + Gender (Age retained, VIF documented)",
        "pipeline": pipeline,
        "feature_names": num_features,
        "X_train": X_transformed,
        "y_train": y.to_numpy(),
        "raw_features_used": num_features,
        "notes": (
            "Age retained alongside Experience. VIF(Age) ≈ 24, VIF(Exp) ≈ 24. "
            "Acceptable for Ridge/RF/GBM; use with caution for plain OLS. "
            "Gender encoded as binary (Male=1, Female=0)."
        ),
    }


def build_pipeline_set_C(
    df_train: pd.DataFrame,
    top_n_titles: int = TOP_N_JOB_TITLES,
    _top_titles: list[str] | None = None,
) -> dict[str, Any]:
    """Feature Set C — Set B + Job Title OHE (maximum expressiveness, overfitting risk).

    Job_Title_Standardized is one-hot encoded after capping infrequent titles
    at 'Other'.  Only titles seen in the *training* set are retained at inference
    time (handle_unknown='ignore' in OneHotEncoder prevents crashes on new titles).

    Viva note:
    Set C has the most features and the most potential to capture role-specific
    salary differences (e.g., 'Data Scientist' vs. 'HR Manager').  However, with
    324 rows and potentially 20+ OHE columns, overfitting is a real risk.
    Cross-validation scores (computed in Phase 6) will reveal whether the extra
    features actually help generalisation.
    """
    df_feat = add_derived_features(df_train)
    df_feat["Gender_Binary"] = _gender_binary_encode(df_feat)

    # Cap job titles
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

    # Recover OHE feature names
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


# ------------------------------------------------------------------
# VIF (Variance Inflation Factor) calculation
# ------------------------------------------------------------------

def compute_vif(df_feat: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Compute Variance Inflation Factor for each numerical column.

    VIF measures how much the variance of a regression coefficient is inflated
    due to collinearity with other predictors.
      VIF = 1       → no collinearity
      VIF = 1–5     → moderate (acceptable)
      VIF > 10      → high collinearity (problematic for OLS interpretation)
      VIF > 100     → near-perfect collinearity (Age vs Experience here ≈ 24)

    Formula: VIF_i = 1 / (1 - R²_i), where R²_i is from regressing feature i
    on all other features.
    """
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


# ------------------------------------------------------------------
# Feature summary report
# ------------------------------------------------------------------

def build_feature_summary(
    results_A: dict, results_B: dict, results_C: dict
) -> pd.DataFrame:
    """Create a comparison table of the three feature sets."""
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


# ------------------------------------------------------------------
# Visualisations
# ------------------------------------------------------------------

def generate_feature_figures(
    df: pd.DataFrame,
    results_A: dict,
    results_B: dict,
    results_C: dict,
    figures_dir: Path = FIGURES_DIR,
) -> list[Path]:
    """Generate and save feature-engineering visualisation plots."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    df_feat = add_derived_features(df)
    df_feat["Gender_Binary"] = _gender_binary_encode(df_feat)

    sns.set_theme(style="whitegrid", context="notebook")

    # --- Figure 11: Correlation heatmap of engineered features ---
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

    # --- Figure 12: Seniority rank distribution by education level ---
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

    # --- Figure 13: Multicollinearity — Age vs Experience scatter + VIF bar ---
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

    # --- Figure 14: Feature set comparison — number of features bar ---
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

    # --- Figure 15: Interaction term — Exp × EduRank vs Salary ---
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


# ------------------------------------------------------------------
# Main pipeline entry point
# ------------------------------------------------------------------

def run_feature_engineering_pipeline(
    cleaned_path: Path | str = PROCESSED_DATA_PATH,
    tables_dir: Path = TABLES_DIR,
    figures_dir: Path = FIGURES_DIR,
) -> dict[str, Any]:
    """Run the complete feature-engineering pipeline and export artefacts.

    Returns a dictionary containing the three built feature sets (A, B, C),
    VIF table, feature summary, figures list, and the full enriched DataFrame
    with all derived columns added.

    This function is designed to be called from the notebook and from tests.
    It never includes Salary in any returned X matrix.
    """
    tables_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(cleaned_path)

    # Enrich with derived features (does not include Salary in features)
    df_feat = add_derived_features(df)
    df_feat["Gender_Binary"] = _gender_binary_encode(df_feat)

    # Build all three feature sets
    results_A = build_pipeline_set_A(df)
    results_B = build_pipeline_set_B(df)
    results_C = build_pipeline_set_C(df)

    # VIF table
    vif_cols = [
        "Years of Experience", "Age", "Education_Rank", "Seniority_Rank",
        "Experience_Squared", "Exp_x_Edu",
    ]
    vif_table = compute_vif(df_feat, vif_cols)

    # Feature summary
    summary_table = build_feature_summary(results_A, results_B, results_C)

    # Seniority distribution table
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

    # Feature-target correlations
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

    # Save tables
    vif_table.to_csv(tables_dir / "feature_vif_table.csv", index=False)
    summary_table.to_csv(tables_dir / "feature_set_summary.csv", index=False)
    seniority_dist.to_csv(tables_dir / "feature_seniority_distribution.csv", index=False)
    corr_target.to_csv(tables_dir / "feature_target_correlations.csv", index=False)

    # Figures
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
