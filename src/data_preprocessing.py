"""Data understanding, validation, cleaning, and data-quality reporting module.

Preserves the raw dataset untouched and writes the cleaned dataset to
data/processed/cleaned_salary_data.csv along with structured audit logs.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "Salary Data.csv"
PROCESSED_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "cleaned_salary_data.csv"
QUALITY_TABLE_PATH = PROJECT_ROOT / "reports" / "tables" / "data_quality_report.csv"
QUALITY_MD_PATH = PROJECT_ROOT / "reports" / "data_quality_report.md"

EDUCATION_ORDER = ["Bachelor's", "Master's", "PhD"]
CORE_COLUMNS = [
    "Age",
    "Gender",
    "Education Level",
    "Job Title",
    "Years of Experience",
    "Salary",
]


def load_raw_data(path: Path | str = RAW_DATA_PATH) -> pd.DataFrame:
    """Load the original raw salary CSV without modifying it."""
    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Raw dataset not found at: {csv_path}")
    return pd.read_csv(csv_path)


def inspect_dataset(df: pd.DataFrame) -> dict[str, Any]:
    """Compute programmatic data-quality and structural diagnostics."""
    non_null_df = df.dropna(how="all")
    empty_row_indices = df.index[df.isna().all(axis=1)].tolist()
    partial_null_count = int((df.isna().any(axis=1) & ~df.isna().all(axis=1)).sum())

    iqr_summary: dict[str, dict[str, float | int]] = {}
    for col in ["Age", "Years of Experience", "Salary"]:
        series = non_null_df[col].dropna()
        q1 = float(series.quantile(0.25))
        q3 = float(series.quantile(0.75))
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        outlier_count = int(((series < lower) | (series > upper)).sum())
        iqr_summary[col] = {
            "q1": q1,
            "q3": q3,
            "iqr": iqr,
            "lower_fence": lower,
            "upper_fence": upper,
            "iqr_outliers": outlier_count,
        }

    suspicious_low = non_null_df[non_null_df["Salary"] < 20000]
    age_exp_violations = non_null_df[
        (non_null_df["Age"] - non_null_df["Years of Experience"]) < 18
    ]

    return {
        "shape": df.shape,
        "columns": list(df.columns),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "missing_per_column": {col: int(cnt) for col, cnt in df.isna().sum().items()},
        "completely_empty_rows": len(empty_row_indices),
        "empty_row_indices": empty_row_indices,
        "partially_empty_rows": partial_null_count,
        "non_null_rows": len(non_null_df),
        "exact_duplicates_all_rows": int(df.duplicated().sum()),
        "exact_duplicates_non_null": int(non_null_df.duplicated().sum()),
        "unique_non_null_rows": int(len(non_null_df.drop_duplicates())),
        "unique_counts": {
            col: int(non_null_df[col].nunique()) for col in df.columns
        },
        "education_counts": non_null_df["Education Level"].value_counts().to_dict(),
        "gender_counts": non_null_df["Gender"].value_counts().to_dict(),
        "suspicious_low_salary_count": len(suspicious_low),
        "suspicious_low_salary_records": suspicious_low.to_dict(orient="records"),
        "age_experience_violations": len(age_exp_violations),
        "iqr_summary": iqr_summary,
    }


def standardize_education_value(value: Any) -> str:
    """Standardize education labels to Bachelor's, Master's, or PhD."""
    text = str(value).strip()
    lower = text.lower().replace("’", "'")
    if "bachelor" in lower:
        return "Bachelor's"
    if "master" in lower:
        return "Master's"
    if "phd" in lower or "doctor" in lower:
        return "PhD"
    return text


def standardize_job_title(title: Any) -> str:
    """Expand common job-title abbreviations while preserving seniority levels."""
    text = re.sub(r"\s+", " ", str(title).strip())
    replacements = [
        (r"\bRep\b", "Representative"),
        (r"\bHR\b", "Human Resources"),
        (r"\bVP\b", "Vice President"),
    ]
    for pattern, replacement in replacements:
        text = re.sub(pattern, replacement, text)
    return text


def clean_salary_data(
    raw_df: pd.DataFrame,
    fix_low_salary: bool = True,
    drop_duplicates: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean raw salary dataset with full audit logging.

    Parameters
    ----------
    raw_df : pd.DataFrame
        Original raw DataFrame (never mutated in place).
    fix_low_salary : bool, default=True
        If True, corrects Salary == 350 (matching an identical profile at 35000)
        to 35000 before deduplication. If False, drops suspicious Salary < 10000.
    drop_duplicates : bool, default=True
        If True, drops exact duplicate rows across the 6 original columns.
    """
    df = raw_df.copy()
    audit: dict[str, Any] = {
        "raw_rows": len(raw_df),
        "raw_cols": raw_df.shape[1],
    }

    # 1. Remove completely empty rows (,,,,, in CSV)
    empty_mask = df.isna().all(axis=1)
    audit["dropped_empty_rows"] = int(empty_mask.sum())
    audit["empty_row_indices"] = df.index[empty_mask].tolist()
    df = df.loc[~empty_mask].copy()

    # 2. Check and drop any remaining partial-null rows (none expected in this dataset)
    partial_null_mask = df.isna().any(axis=1)
    audit["dropped_partial_null_rows"] = int(partial_null_mask.sum())
    if audit["dropped_partial_null_rows"] > 0:
        df = df.loc[~partial_null_mask].copy()

    # 3. Trim whitespace and standardize education/gender strings
    for col in ["Gender", "Education Level", "Job Title"]:
        df[col] = df[col].astype(str).str.strip()
    df["Education Level"] = df["Education Level"].apply(standardize_education_value)

    # 4. Handle suspicious Salary == 350 (suspected missing-two-zeros data-entry error for 35000)
    low_salary_mask = df["Salary"] < 10000
    audit["suspicious_low_salary_rows_found"] = int(low_salary_mask.sum())
    audit["suspicious_low_salary_before"] = df.loc[low_salary_mask].to_dict(
        orient="records"
    )
    if fix_low_salary and low_salary_mask.any():
        df.loc[df["Salary"] == 350, "Salary"] = 35000
        audit["low_salary_treatment"] = "Corrected 350 -> 35000 (suspected data-entry error matching peer profile)"
    elif low_salary_mask.any():
        df = df.loc[~low_salary_mask].copy()
        audit["low_salary_treatment"] = "Dropped Salary < 10000"
    else:
        audit["low_salary_treatment"] = "None needed"

    # 5. Remove exact duplicate rows across the 6 core columns to prevent ML leakage
    dup_count = int(df.duplicated(subset=CORE_COLUMNS, keep="first").sum())
    audit["exact_duplicates_after_low_salary_fix"] = dup_count
    if drop_duplicates:
        df = df.drop_duplicates(subset=CORE_COLUMNS, keep="first").copy()
        audit["duplicates_removed"] = dup_count
    else:
        audit["duplicates_removed"] = 0

    # 6. Create non-destructive standardized job title column
    df["Job_Title_Standardized"] = df["Job Title"].apply(standardize_job_title)
    audit["unique_raw_job_titles"] = int(df["Job Title"].nunique())
    audit["unique_standardized_job_titles"] = int(
        df["Job_Title_Standardized"].nunique()
    )

    # 7. Validate domain rules & convert column types
    df["Age"] = df["Age"].astype("int64")
    df["Years of Experience"] = df["Years of Experience"].astype("float64")
    df["Salary"] = df["Salary"].astype("int64")

    if (df["Age"] - df["Years of Experience"] < 18).any():
        raise ValueError("Detected records where Age - Years of Experience < 18.")
    if (df["Years of Experience"] < 0).any():
        raise ValueError("Detected negative Years of Experience.")
    if (df["Salary"] <= 0).any():
        raise ValueError("Detected non-positive Salary.")

    df = df.reset_index(drop=True)
    audit["final_rows"] = len(df)
    audit["final_cols"] = df.shape[1]
    audit["final_dtypes"] = {col: str(dtype) for col, dtype in df.dtypes.items()}
    return df, audit


def build_data_quality_report(
    raw_df: pd.DataFrame, cleaned_df: pd.DataFrame, audit: dict[str, Any]
) -> pd.DataFrame:
    """Create a structured Data-Quality Report summarizing issues and fixes."""
    diagnostics = inspect_dataset(raw_df)
    rows = [
        {
            "Issue": "Completely blank rows (all columns NaN)",
            "Affected_Records": diagnostics["completely_empty_rows"],
            "Example_Records": f"CSV indices {diagnostics['empty_row_indices']} (all fields empty)",
            "Treatment_Applied": "Dropped rows with all values missing",
            "Justification": "Rows contain zero observed values; imputing all 6 columns would fabricate synthetic records.",
        },
        {
            "Issue": "Extreme low salary anomaly ($350)",
            "Affected_Records": diagnostics["suspicious_low_salary_count"],
            "Example_Records": "Index 259: 29, Male, Bachelor's, Junior Business Operations Analyst, 1.5 yrs, Salary=350",
            "Treatment_Applied": audit["low_salary_treatment"],
            "Justification": "Index 218 has identical attributes with Salary=35000; next lowest valid salary is $30,000, indicating a suspected missing-two-zeros data-entry error.",
        },
        {
            "Issue": "Exact duplicate non-null records",
            "Affected_Records": audit["exact_duplicates_after_low_salary_fix"],
            "Example_Records": "35, Female, Bachelor's, Senior Marketing Analyst, 8.0 yrs, $85,000 (appears 6 times)",
            "Treatment_Applied": (
                f"Removed {audit['duplicates_removed']} exact duplicate rows (kept first occurrence)"
                if audit["duplicates_removed"] > 0
                else "Retained for sensitivity comparison"
            ),
            "Justification": "Prevents train-test data leakage in ML evaluation and avoids inflating statistical significance; sensitivity check retained in EDA/ANOVA.",
        },
        {
            "Issue": "Integer columns stored as float64 due to NaNs",
            "Affected_Records": diagnostics["non_null_rows"],
            "Example_Records": "Age (32.0 -> 32), Salary (90000.0 -> 90000)",
            "Treatment_Applied": "Converted Age and Salary to int64; kept Years of Experience as float64",
            "Justification": "Age and Salary are whole numbers; Years of Experience includes valid half-year increments (0.5, 1.5).",
        },
        {
            "Issue": "Abbreviated job title variants",
            "Affected_Records": int(
                (cleaned_df["Job Title"] != cleaned_df["Job_Title_Standardized"]).sum()
            ),
            "Example_Records": "Customer Service Rep -> Customer Service Representative; Director of HR -> Director of Human Resources",
            "Treatment_Applied": "Preserved original Job Title and added Job_Title_Standardized column",
            "Justification": "Unifies equivalent abbreviations without losing seniority distinctions (Junior, Senior, Manager, Director, VP, Chief).",
        },
    ]
    return pd.DataFrame(rows)


def _df_to_markdown(df: pd.DataFrame) -> str:
    """Format a DataFrame as a GitHub-flavored markdown table without extra deps."""
    headers = [str(c) for c in df.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in df.iterrows():
        cells = [str(row[c]).replace("|", "\\|") for c in df.columns]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def run_cleaning_pipeline(
    raw_path: Path | str = RAW_DATA_PATH,
    output_path: Path | str = PROCESSED_DATA_PATH,
    report_csv_path: Path | str = QUALITY_TABLE_PATH,
    report_md_path: Path | str = QUALITY_MD_PATH,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Execute end-to-end loading, cleaning, and saving of processed data and reports."""
    raw_df = load_raw_data(raw_path)
    cleaned_df, audit = clean_salary_data(raw_df, fix_low_salary=True, drop_duplicates=True)
    quality_df = build_data_quality_report(raw_df, cleaned_df, audit)

    out_csv = Path(output_path)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    cleaned_df.to_csv(out_csv, index=False)

    rep_csv = Path(report_csv_path)
    rep_csv.parent.mkdir(parents=True, exist_ok=True)
    quality_df.to_csv(rep_csv, index=False)

    rep_md = Path(report_md_path)
    rep_md.parent.mkdir(parents=True, exist_ok=True)
    md_lines = [
        "# Data-Quality Report",
        "",
        f"- **Raw dataset shape:** `{audit['raw_rows']} rows x {audit['raw_cols']} columns`",
        f"- **Empty rows removed:** `{audit['dropped_empty_rows']}`",
        f"- **Low-salary anomaly treatment:** {audit['low_salary_treatment']}",
        f"- **Exact duplicates removed:** `{audit['duplicates_removed']}`",
        f"- **Final cleaned dataset shape:** `{audit['final_rows']} rows x {audit['final_cols']} columns`",
        f"- **Unique raw job titles:** `{audit['unique_raw_job_titles']}` | **Unique standardized job titles:** `{audit['unique_standardized_job_titles']}`",
        "",
        "## Issue Summary Table",
        "",
        _df_to_markdown(quality_df),
        "",
    ]
    rep_md.write_text("\n".join(md_lines), encoding="utf-8")

    return cleaned_df, quality_df, audit


if __name__ == "__main__":
    cleaned, report, info = run_cleaning_pipeline()
    print(f"Saved cleaned dataset: {PROCESSED_DATA_PATH} ({cleaned.shape[0]} rows, {cleaned.shape[1]} cols)")
    print(f"Saved quality report:  {QUALITY_TABLE_PATH}")
    print("Audit summary:", info)
