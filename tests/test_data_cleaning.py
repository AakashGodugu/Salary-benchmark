"""Unit tests for raw data loading, cleaning, validation, and EDA outputs."""

from pathlib import Path
import pandas as pd

from src.data_preprocessing import (
    RAW_DATA_PATH,
    clean_salary_data,
    inspect_dataset,
    load_raw_data,
    standardize_education_value,
    standardize_job_title,
)


def test_raw_dataset_shape_and_integrity() -> None:
    df = load_raw_data(RAW_DATA_PATH)
    assert df.shape == (375, 6)
    diag = inspect_dataset(df)
    assert diag["completely_empty_rows"] == 2
    assert diag["non_null_rows"] == 373
    assert diag["exact_duplicates_non_null"] == 48
    assert diag["suspicious_low_salary_count"] == 1


def test_clean_salary_data_pipeline() -> None:
    raw_df = load_raw_data(RAW_DATA_PATH)
    raw_copy = raw_df.copy()

    cleaned_df, audit = clean_salary_data(raw_df, fix_low_salary=True, drop_duplicates=True)

    # Original DataFrame must remain untouched
    pd.testing.assert_frame_equal(raw_df, raw_copy)

    assert cleaned_df.isna().sum().sum() == 0
    assert len(cleaned_df) == 324
    assert cleaned_df["Salary"].min() >= 30000
    assert cleaned_df["Salary"].max() == 250000
    assert str(cleaned_df["Age"].dtype) == "int64"
    assert str(cleaned_df["Salary"].dtype) == "int64"
    assert str(cleaned_df["Years of Experience"].dtype) == "float64"
    assert (cleaned_df["Age"] - cleaned_df["Years of Experience"] >= 18).all()
    assert audit["duplicates_removed"] == 49


def test_standardization_helpers() -> None:
    assert standardize_education_value("bachelor's") == "Bachelor's"
    assert standardize_education_value(" Master’s ") == "Master's"
    assert standardize_education_value("PhD") == "PhD"
    assert standardize_job_title("Customer Service Rep") == "Customer Service Representative"
    assert standardize_job_title("Director of HR") == "Director of Human Resources"
    assert standardize_job_title("Senior Software Engineer") == "Senior Software Engineer"
