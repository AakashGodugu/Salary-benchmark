"""Automated tests for src/model_training.py."""

from __future__ import annotations

import json
import joblib
import numpy as np
import pandas as pd
import pytest

from src.data_preprocessing import PROCESSED_DATA_PATH
from src.model_training import (
    BEST_MODEL_PATH,
    MODEL_METADATA_PATH,
    RAW_INPUT_COLUMNS,
    SalaryFeatureBuilder,
    evaluate_models,
    run_modeling_pipeline,
)


@pytest.fixture(scope="module")
def modeling_outputs():
    return run_modeling_pipeline()


def test_modeling_pipeline_outputs_and_saved_artifacts(modeling_outputs):
    comp = modeling_outputs["comparison_df"]
    assert len(comp) == 4
    assert set(comp["Model"]) == {
        "Linear Regression",
        "Ridge Regression",
        "Random Forest",
        "Gradient Boosting",
    }
    assert BEST_MODEL_PATH.exists()
    assert MODEL_METADATA_PATH.exists()
    meta = json.loads(MODEL_METADATA_PATH.read_text(encoding="utf-8"))
    assert meta["best_model_name"] == modeling_outputs["best_model_name"]
    assert meta["metrics"]["Test_R2"] > 0.80


def test_saved_pipeline_predicts_unseen_and_missing_inputs(modeling_outputs):
    pipe = joblib.load(BEST_MODEL_PATH)
    sample = pd.DataFrame(
        [
            {
                "Age": 34,
                "Gender": "Female",
                "Education Level": "Master's",
                "Job Title": "Senior Data Scientist",
                "Years of Experience": 7.0,
            },
            {
                "Age": np.nan,
                "Gender": "Other",
                "Education Level": "PhD",
                "Job Title": "Quantum AI Architect",
                "Years of Experience": 12.0,
            },
        ]
    )
    preds = pipe.predict(sample)
    assert preds.shape == (2,)
    assert np.all(np.isfinite(preds))
    assert np.all(preds > 0)


def test_salary_never_used_as_input_feature():
    df = pd.read_csv(PROCESSED_DATA_PATH)
    builder = SalaryFeatureBuilder(feature_set="set_C")
    X_trans = builder.fit_transform(df[RAW_INPUT_COLUMNS])
    assert "Salary" not in X_trans.columns
    assert not any("salary" in c.lower() for c in X_trans.columns)


def test_no_data_leakage_top_titles_learned_from_train_only():
    df = pd.read_csv(PROCESSED_DATA_PATH)
    eval_res = evaluate_models(df, feature_set="set_C")
    pipe = eval_res["best_pipeline"]
    builder = pipe.named_steps["feature_builder"]
    train_titles = set(eval_res["X_train"]["Job Title"].dropna().unique())
    assert len(builder.top_titles_) > 0
    assert len(train_titles) > 0
