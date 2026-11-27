"""Prediction and validation helpers for the Salary Benchmarking Streamlit App."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from src.data_preprocessing import PROCESSED_DATA_PATH, standardize_education_value
from src.model_training import BEST_MODEL_PATH, MODEL_METADATA_PATH


def load_model_and_metadata(
    model_path: Path = BEST_MODEL_PATH,
    metadata_path: Path = MODEL_METADATA_PATH,
) -> tuple[Any, dict[str, Any]]:
    """Load the saved sklearn Pipeline and its JSON metadata."""
    if not model_path.exists():
        raise FileNotFoundError(f"Saved model not found at {model_path}")
    if not metadata_path.exists():
        raise FileNotFoundError(f"Model metadata not found at {metadata_path}")
    model = joblib.load(model_path)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    return model, metadata


def load_cleaned_benchmark_data(
    cleaned_path: Path = PROCESSED_DATA_PATH,
) -> pd.DataFrame:
    """Load the cleaned salary dataset (n=324) for benchmark charts."""
    return pd.read_csv(cleaned_path)


def validate_user_inputs(
    age: int | float,
    gender: str,
    education_level: str,
    job_title: str,
    years_of_experience: float,
) -> list[str]:
    """Validate user inputs and return a list of human-readable warnings/errors."""
    errors: list[str] = []
    if age < 18 or age > 80:
        errors.append("Age must be between 18 and 80.")
    if years_of_experience < 0 or years_of_experience > 50:
        errors.append("Years of Experience must be between 0 and 50.")
    if years_of_experience > max(0.0, age - 16):
        errors.append(
            f"Years of Experience ({years_of_experience:.1f}) is inconsistent with Age ({age})."
        )
    if gender not in {"Male", "Female"}:
        errors.append("Gender must be 'Male' or 'Female'.")
    if standardize_education_value(education_level) not in {"Bachelor's", "Master's", "PhD"}:
        errors.append("Education Level must be Bachelor's, Master's, or PhD.")
    if not isinstance(job_title, str) or not job_title.strip():
        errors.append("Job Title cannot be empty.")
    return errors


def predict_salary(
    model: Any,
    age: int | float,
    gender: str,
    education_level: str,
    job_title: str,
    years_of_experience: float,
) -> float:
    """Predict annual salary in USD using the saved end-to-end Pipeline."""
    errors = validate_user_inputs(
        age=age,
        gender=gender,
        education_level=education_level,
        job_title=job_title,
        years_of_experience=years_of_experience,
    )
    if errors:
        raise ValueError(" | ".join(errors))

    input_df = pd.DataFrame(
        [
            {
                "Age": float(age),
                "Gender": gender,
                "Education Level": education_level,
                "Job Title": job_title.strip(),
                "Years of Experience": float(years_of_experience),
            }
        ]
    )
    pred = float(model.predict(input_df)[0])
    return max(0.0, round(pred, 2))
