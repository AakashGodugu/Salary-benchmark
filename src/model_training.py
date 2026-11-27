"""Regression Modeling & Evaluation for Salary Benchmarking Project.

Implements leak-free scikit-learn Pipelines combining custom feature building,
imputation, scaling, and regression models:
  - Linear Regression (OLS)
  - Ridge Regression (L2-regularized, handles Age/Experience multicollinearity)
  - Random Forest Regressor
  - Gradient Boosting Regressor

Evaluates models using stratified train/test split (80/20) and 5-fold CV
with MAE, RMSE, and R², checks overfitting (Train R² - Test R²), compares
feature sets (A, B, C), and saves the best end-to-end pipeline to models/.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data_preprocessing import (
    PROCESSED_DATA_PATH,
    PROJECT_ROOT,
    standardize_education_value,
    standardize_job_title,
)
from src.feature_engineering import (
    EDUCATION_RANK_MAP,
    TOP_N_JOB_TITLES,
    extract_seniority,
)

MODELS_DIR = PROJECT_ROOT / "models"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
TABLES_DIR = PROJECT_ROOT / "reports" / "tables"

BEST_MODEL_PATH = MODELS_DIR / "best_salary_model.joblib"
MODEL_METADATA_PATH = MODELS_DIR / "model_metadata.json"

RAW_INPUT_COLUMNS = [
    "Age",
    "Gender",
    "Education Level",
    "Job Title",
    "Years of Experience",
]


class SalaryFeatureBuilder(BaseEstimator, TransformerMixin):
    """Leak-free transformer converting raw input columns into engineered features.

    Learns top-N job titles strictly from the training fold during fit().
    Handles missing values, unstandardized job titles/education strings,
    and unseen categories cleanly during transform().
    """

    def __init__(self, feature_set: str = "set_B", top_n_titles: int = TOP_N_JOB_TITLES):
        if feature_set not in {"set_A", "set_B", "set_C"}:
            raise ValueError(f"Unsupported feature_set: {feature_set!r}")
        self.feature_set = feature_set
        self.top_n_titles = top_n_titles

    def fit(self, X: pd.DataFrame, y: Any = None) -> "SalaryFeatureBuilder":
        df = self._prepare_base(X)
        counts = df["Job_Title_Standardized"].value_counts()
        self.top_titles_ = counts.head(self.top_n_titles).index.tolist()
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = self._prepare_base(X)
        if self.feature_set == "set_A":
            cols = [
                "Years of Experience",
                "Education_Rank",
                "Seniority_Rank",
                "Experience_Squared",
                "Exp_x_Edu",
            ]
        elif self.feature_set == "set_B":
            cols = [
                "Years of Experience",
                "Age",
                "Education_Rank",
                "Seniority_Rank",
                "Experience_Squared",
                "Exp_x_Edu",
                "Gender_Binary",
            ]
        else:  # set_C
            top = getattr(self, "top_titles_", [])
            df["Job_Title_Capped"] = df["Job_Title_Standardized"].where(
                df["Job_Title_Standardized"].isin(top), other="Other"
            )
            cols = [
                "Years of Experience",
                "Age",
                "Education_Rank",
                "Seniority_Rank",
                "Experience_Squared",
                "Exp_x_Edu",
                "Gender_Binary",
                "Job_Title_Capped",
            ]
        return df[cols].copy()

    @staticmethod
    def _prepare_base(X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        # Standardize Job Title (support either Job_Title_Standardized or Job Title)
        if "Job_Title_Standardized" in df.columns:
            jt = df["Job_Title_Standardized"].fillna("Unknown").astype(str)
        elif "Job Title" in df.columns:
            jt = df["Job Title"].apply(standardize_job_title).fillna("Unknown").astype(str)
        else:
            jt = pd.Series(["Unknown"] * len(df), index=df.index)
        df["Job_Title_Standardized"] = jt

        # Education Rank (default to Bachelor's=1 if missing/unknown)
        edu_clean = df["Education Level"].apply(standardize_education_value)
        df["Education_Rank"] = edu_clean.map(EDUCATION_RANK_MAP).fillna(1).astype(float)

        # Numeric Age and Years of Experience (coerced to float; SimpleImputer handles NaN)
        df["Years of Experience"] = pd.to_numeric(df["Years of Experience"], errors="coerce")
        df["Age"] = pd.to_numeric(df["Age"], errors="coerce")

        # Seniority Rank from Job Title
        df["Seniority_Rank"] = df["Job_Title_Standardized"].apply(
            lambda t: extract_seniority(t)[0]
        ).astype(float)

        # Polynomial and interaction terms (propagate NaN safely for imputer)
        df["Experience_Squared"] = df["Years of Experience"] ** 2
        df["Exp_x_Edu"] = df["Years of Experience"] * df["Education_Rank"]

        # Gender binary (Male=1, Female=0, unknown=0)
        gender_norm = df["Gender"].astype(str).str.strip().str.lower()
        df["Gender_Binary"] = np.where(gender_norm == "male", 1.0, 0.0)
        return df


def build_regression_pipeline(
    estimator: Any,
    feature_set: str = "set_B",
    top_n_titles: int = TOP_N_JOB_TITLES,
) -> Pipeline:
    """Build a full leak-free Pipeline from raw columns to Salary prediction."""
    if feature_set == "set_A":
        num_cols = [
            "Years of Experience",
            "Education_Rank",
            "Seniority_Rank",
            "Experience_Squared",
            "Exp_x_Edu",
        ]
        cat_cols: list[str] = []
    elif feature_set == "set_B":
        num_cols = [
            "Years of Experience",
            "Age",
            "Education_Rank",
            "Seniority_Rank",
            "Experience_Squared",
            "Exp_x_Edu",
            "Gender_Binary",
        ]
        cat_cols = []
    elif feature_set == "set_C":
        num_cols = [
            "Years of Experience",
            "Age",
            "Education_Rank",
            "Seniority_Rank",
            "Experience_Squared",
            "Exp_x_Edu",
            "Gender_Binary",
        ]
        cat_cols = ["Job_Title_Capped"]
    else:
        raise ValueError(f"Unsupported feature_set: {feature_set!r}")

    num_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    transformers: list[tuple[str, Any, list[str]]] = [("num", num_pipe, num_cols)]
    if cat_cols:
        cat_pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )
        transformers.append(("cat", cat_pipe, cat_cols))

    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")
    return Pipeline(
        [
            ("feature_builder", SalaryFeatureBuilder(feature_set=feature_set, top_n_titles=top_n_titles)),
            ("preprocessor", preprocessor),
            ("regressor", estimator),
        ]
    )


def get_candidate_models() -> dict[str, Any]:
    """Return the four candidate regression estimators."""
    return {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=10.0),
        "Random Forest": RandomForestRegressor(
            n_estimators=200, max_depth=8, min_samples_leaf=2, random_state=42
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=150, max_depth=3, learning_rate=0.05, random_state=42
        ),
    }


def evaluate_models(
    df: pd.DataFrame,
    feature_set: str = "set_B",
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict[str, Any]:
    """Train and evaluate all candidate models with stratified split + 5-fold CV."""
    X_raw = df[RAW_INPUT_COLUMNS].copy()
    y = df["Salary"].to_numpy(dtype=float)

    X_train, X_test, y_train, y_test = train_test_split(
        X_raw,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=df["Education Level"],
    )

    cv = KFold(n_splits=5, shuffle=True, random_state=random_state)
    scoring = {
        "r2": "r2",
        "neg_mae": "neg_mean_absolute_error",
        "neg_rmse": "neg_root_mean_squared_error",
    }

    rows: list[dict[str, Any]] = []
    fitted_pipelines: dict[str, Pipeline] = {}
    predictions: dict[str, dict[str, np.ndarray]] = {}

    for name, est in get_candidate_models().items():
        pipe = build_regression_pipeline(est, feature_set=feature_set)

        cv_res = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring)
        pipe.fit(X_train, y_train)
        fitted_pipelines[name] = pipe

        y_train_pred = pipe.predict(X_train)
        y_test_pred = pipe.predict(X_test)
        predictions[name] = {"y_train_pred": y_train_pred, "y_test_pred": y_test_pred}

        train_r2 = float(r2_score(y_train, y_train_pred))
        test_r2 = float(r2_score(y_test, y_test_pred))
        train_rmse = float(root_mean_squared_error(y_train, y_train_pred))
        test_rmse = float(root_mean_squared_error(y_test, y_test_pred))
        train_mae = float(mean_absolute_error(y_train, y_train_pred))
        test_mae = float(mean_absolute_error(y_test, y_test_pred))

        rows.append(
            {
                "Model": name,
                "Feature_Set": feature_set,
                "CV_R2_Mean": round(float(np.mean(cv_res["test_r2"])), 4),
                "CV_R2_SD": round(float(np.std(cv_res["test_r2"])), 4),
                "CV_RMSE_Mean": round(float(-np.mean(cv_res["test_neg_rmse"])), 2),
                "CV_MAE_Mean": round(float(-np.mean(cv_res["test_neg_mae"])), 2),
                "Train_R2": round(train_r2, 4),
                "Test_R2": round(test_r2, 4),
                "Overfit_Gap_R2": round(train_r2 - test_r2, 4),
                "Train_RMSE": round(train_rmse, 2),
                "Test_RMSE": round(test_rmse, 2),
                "Train_MAE": round(train_mae, 2),
                "Test_MAE": round(test_mae, 2),
            }
        )

    comparison_df = pd.DataFrame(rows).sort_values(
        by=["CV_R2_Mean", "Test_R2"], ascending=[False, False]
    ).reset_index(drop=True)

    best_model_name = str(comparison_df.iloc[0]["Model"])
    return {
        "comparison_df": comparison_df,
        "best_model_name": best_model_name,
        "best_pipeline": fitted_pipelines[best_model_name],
        "fitted_pipelines": fitted_pipelines,
        "predictions": predictions,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
    }


def compare_feature_sets(df: pd.DataFrame, random_state: int = 42) -> pd.DataFrame:
    """Compare Ridge and Random Forest across Feature Sets A, B, and C."""
    rows: list[dict[str, Any]] = []
    for fset in ["set_A", "set_B", "set_C"]:
        eval_res = evaluate_models(df, feature_set=fset, random_state=random_state)
        for _, r in eval_res["comparison_df"].iterrows():
            rows.append(
                {
                    "Feature_Set": fset,
                    "Model": r["Model"],
                    "CV_R2_Mean": r["CV_R2_Mean"],
                    "Test_R2": r["Test_R2"],
                    "Test_RMSE": r["Test_RMSE"],
                    "Test_MAE": r["Test_MAE"],
                    "Overfit_Gap_R2": r["Overfit_Gap_R2"],
                }
            )
    return pd.DataFrame(rows).sort_values(
        by=["CV_R2_Mean", "Test_R2"], ascending=[False, False]
    ).reset_index(drop=True)


def generate_modeling_figures(
    df: pd.DataFrame,
    eval_res: dict[str, Any],
    figures_dir: Path = FIGURES_DIR,
) -> list[Path]:
    """Generate regression evaluation and curve-fitting plots."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    sns.set_theme(style="whitegrid", context="notebook")

    comp = eval_res["comparison_df"]
    best_name = eval_res["best_model_name"]
    y_test = eval_res["y_test"]
    y_test_pred = eval_res["predictions"][best_name]["y_test_pred"]

    # Figure 16: Model comparison (CV R2, Test R2, Test RMSE)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    x = np.arange(len(comp))
    w = 0.35
    axes[0].bar(x - w / 2, comp["CV_R2_Mean"], w, label="5-Fold CV R²", color="#1f6feb")
    axes[0].bar(x + w / 2, comp["Test_R2"], w, label="Test R²", color="#2ea043")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(comp["Model"], rotation=15)
    axes[0].set_ylim(0.75, 1.0)
    axes[0].set_ylabel("R² Score")
    axes[0].set_title("Model R² Comparison (CV vs Test)", fontweight="bold")
    axes[0].legend()

    axes[1].bar(comp["Model"], comp["Test_RMSE"], color="#8957e5", width=0.5)
    axes[1].set_title("Test Set RMSE by Model (Lower is Better)", fontweight="bold")
    axes[1].set_ylabel("RMSE (USD)")
    axes[1].tick_params(axis="x", rotation=15)
    axes[1].yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"${v:,.0f}"))
    for i, v in enumerate(comp["Test_RMSE"]):
        axes[1].text(i, v + 300, f"${v:,.0f}", ha="center", fontsize=9)

    fig.suptitle("Phase 6 — Regression Model Performance Comparison", fontsize=13, fontweight="bold")
    fig.tight_layout()
    p16 = figures_dir / "16_model_comparison_metrics.png"
    fig.savefig(p16, dpi=200, bbox_inches="tight")
    plt.close(fig)
    saved.append(p16)

    # Figure 17: Actual vs Predicted on Test Set (Best Model)
    fig, ax = plt.subplots(figsize=(7.5, 6))
    ax.scatter(y_test, y_test_pred, alpha=0.75, s=45, color="#1f6feb", edgecolors="white")
    lims = [min(y_test.min(), y_test_pred.min()) * 0.9, max(y_test.max(), y_test_pred.max()) * 1.05]
    ax.plot(lims, lims, "r--", linewidth=1.8, label="Perfect Prediction (y = x)")
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel("Actual Salary (USD)")
    ax.set_ylabel("Predicted Salary (USD)")
    ax.set_title(f"Actual vs. Predicted Salary — {best_name} (Test Set, n={len(y_test)})", fontweight="bold")
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"${v/1000:.0f}k"))
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"${v/1000:.0f}k"))
    ax.legend()
    fig.tight_layout()
    p17 = figures_dir / "17_actual_vs_predicted.png"
    fig.savefig(p17, dpi=200, bbox_inches="tight")
    plt.close(fig)
    saved.append(p17)

    # Figure 18: Residual diagnostics on Test Set
    residuals = y_test - y_test_pred
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].scatter(y_test_pred, residuals, alpha=0.7, s=40, color="#8957e5", edgecolors="white")
    axes[0].axhline(0, color="#d73a49", linestyle="--", linewidth=1.5)
    axes[0].set_title(f"Residuals vs. Predicted ({best_name})", fontweight="bold")
    axes[0].set_xlabel("Predicted Salary (USD)")
    axes[0].set_ylabel("Residual (Actual - Predicted)")
    axes[0].xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"${v/1000:.0f}k"))
    axes[0].yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"${v/1000:.0f}k"))

    sns.histplot(residuals, bins=15, kde=True, color="#2ea043", ax=axes[1])
    axes[1].axvline(0, color="#d73a49", linestyle="--", linewidth=1.5)
    axes[1].set_title("Test Residual Distribution", fontweight="bold")
    axes[1].set_xlabel("Residual (USD)")
    axes[1].xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"${v/1000:.0f}k"))

    fig.suptitle(f"Residual Diagnostics — {best_name}", fontsize=13, fontweight="bold")
    fig.tight_layout()
    p18 = figures_dir / "18_residual_diagnostics.png"
    fig.savefig(p18, dpi=200, bbox_inches="tight")
    plt.close(fig)
    saved.append(p18)

    # Figure 19: Fitted Experience-Salary Benchmark Curves by Education Level
    best_pipe = eval_res["best_pipeline"]
    exp_grid = np.linspace(0, 25, 60)
    fig, ax = plt.subplots(figsize=(10, 6))
    palette = {"Bachelor's": "#1f6feb", "Master's": "#2ea043", "PhD": "#8957e5"}
    for edu, color in palette.items():
        sub = df[df["Education Level"] == edu]
        ax.scatter(sub["Years of Experience"], sub["Salary"], alpha=0.35, s=28, color=color, label=f"{edu} (actual)")
        grid_df = pd.DataFrame(
            {
                "Age": 23.0 + exp_grid,
                "Gender": "Male",
                "Education Level": edu,
                "Job Title": "Senior Analyst",
                "Years of Experience": exp_grid,
            }
        )
        pred_curve = best_pipe.predict(grid_df)
        ax.plot(exp_grid, pred_curve, color=color, linewidth=2.5, label=f"{edu} ({best_name} curve)")

    ax.set_title(f"Salary Benchmark Curves Across Experience & Education ({best_name})", fontweight="bold")
    ax.set_xlabel("Years of Experience")
    ax.set_ylabel("Salary (USD)")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"${v/1000:.0f}k"))
    ax.legend(ncol=2, fontsize=8.5)
    fig.tight_layout()
    p19 = figures_dir / "19_regression_curves_experience.png"
    fig.savefig(p19, dpi=200, bbox_inches="tight")
    plt.close(fig)
    saved.append(p19)

    return saved


def run_modeling_pipeline(
    cleaned_path: Path | str = PROCESSED_DATA_PATH,
    models_dir: Path = MODELS_DIR,
    tables_dir: Path = TABLES_DIR,
    figures_dir: Path = FIGURES_DIR,
) -> dict[str, Any]:
    """Run full Phase 6 modeling pipeline, save best pipeline, tables, and figures."""
    models_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(cleaned_path)
    fset_comp = compare_feature_sets(df)
    best_overall_row = fset_comp.iloc[0]
    best_feature_set = str(best_overall_row["Feature_Set"])

    eval_res = evaluate_models(df, feature_set=best_feature_set)
    comp_df = eval_res["comparison_df"]
    best_name = eval_res["best_model_name"]
    best_pipe = eval_res["best_pipeline"]

    # Save best model pipeline & metadata
    model_path = models_dir / "best_salary_model.joblib"
    joblib.dump(best_pipe, model_path)

    best_row = comp_df.iloc[0].to_dict()
    metadata = {
        "best_model_name": best_name,
        "best_feature_set": best_feature_set,
        "metrics": best_row,
        "raw_input_columns": RAW_INPUT_COLUMNS,
        "valid_genders": sorted(df["Gender"].dropna().unique().tolist()),
        "valid_education_levels": ["Bachelor's", "Master's", "PhD"],
        "common_job_titles": df["Job_Title_Standardized"].value_counts().head(30).index.tolist(),
        "experience_range": [float(df["Years of Experience"].min()), float(df["Years of Experience"].max())],
        "age_range": [int(df["Age"].min()), int(df["Age"].max())],
        "salary_range": [int(df["Salary"].min()), int(df["Salary"].max())],
    }
    metadata_path = models_dir / "model_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    comp_df.to_csv(tables_dir / "model_comparison.csv", index=False)
    fset_comp.to_csv(tables_dir / "model_feature_set_comparison.csv", index=False)
    figures = generate_modeling_figures(df, eval_res, figures_dir=figures_dir)

    return {
        "best_model_name": best_name,
        "best_feature_set": best_feature_set,
        "best_pipeline": best_pipe,
        "comparison_df": comp_df,
        "feature_set_comparison": fset_comp,
        "metadata": metadata,
        "model_path": model_path,
        "metadata_path": metadata_path,
        "figures": figures,
    }


if __name__ == "__main__":
    out = run_modeling_pipeline()
    print(f"Best Feature Set: {out['best_feature_set']}")
    print(f"Best Model:       {out['best_model_name']}")
    print("\n=== MODEL COMPARISON (BEST FEATURE SET) ===")
    print(out["comparison_df"].to_string(index=False))
    print("\n=== FEATURE SET × MODEL COMPARISON ===")
    print(out["feature_set_comparison"].head(12).to_string(index=False))
    print("\nSaved model:", out["model_path"])
