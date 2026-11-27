"""Automated tests for prediction helpers and Streamlit app importability."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from src.salary_prediction import (
    load_cleaned_benchmark_data,
    load_model_and_metadata,
    predict_salary,
    validate_user_inputs,
)


def test_load_model_and_predict_valid():
    model, meta = load_model_and_metadata()
    assert "best_model_name" in meta
    pred = predict_salary(
        model=model,
        age=35,
        gender="Male",
        education_level="Master's",
        job_title="Senior Data Scientist",
        years_of_experience=8.0,
    )
    assert isinstance(pred, float)
    assert 20000 <= pred <= 300000


def test_input_validation_rejects_bad_inputs():
    errs = validate_user_inputs(
        age=20,
        gender="Male",
        education_level="Master's",
        job_title="Analyst",
        years_of_experience=15.0,  # impossible for age 20
    )
    assert len(errs) >= 1

    model, _ = load_model_and_metadata()
    with pytest.raises(ValueError):
        predict_salary(model, 20, "Male", "Master's", "", 15.0)


def test_benchmark_data_loads():
    df = load_cleaned_benchmark_data()
    assert len(df) == 324
    assert "Salary" in df.columns


def test_streamlit_app_renders_without_errors():
    from streamlit.testing.v1 import AppTest

    app_path = Path(__file__).resolve().parent.parent / "app" / "streamlit_app.py"
    at = AppTest.from_file(str(app_path), default_timeout=30).run()
    assert not at.exception, f"Streamlit AppTest raised: {at.exception}"
    assert len(at.metric) >= 3


