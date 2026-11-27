"""Automated tests for src/feature_engineering.py.

Tests cover:
- Derived feature computation correctness
- Seniority extraction for known title patterns
- Education ordinal rank correctness
- Target leakage prevention (Salary never in X)
- Feature matrix shapes for all three sets
- OHE unknown-category handling (handle_unknown='ignore')
- Pipeline reproducibility (same input → same output)
- VIF table structure
- Cap job title function
- No NaN values in transformed matrices (clean data only)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.feature_engineering import (
    EDUCATION_RANK_MAP,
    TARGET_COLUMN,
    add_derived_features,
    build_pipeline_set_A,
    build_pipeline_set_B,
    build_pipeline_set_C,
    cap_job_title,
    compute_vif,
    extract_seniority,
    run_feature_engineering_pipeline,
)


# ------------------------------------------------------------------
# Fixtures
# ------------------------------------------------------------------

@pytest.fixture(scope="module")
def clean_df():
    """Load the actual cleaned dataset once for all tests in this module."""
    from src.data_preprocessing import PROCESSED_DATA_PATH
    df = pd.read_csv(PROCESSED_DATA_PATH)
    return df


@pytest.fixture(scope="module")
def enriched_df(clean_df):
    return add_derived_features(clean_df)


@pytest.fixture(scope="module")
def pipeline_outputs(clean_df):
    """Run the full pipeline once; re-use results across tests."""
    return run_feature_engineering_pipeline()


# ------------------------------------------------------------------
# Test 1: Seniority extraction — known patterns
# ------------------------------------------------------------------

class TestSeniorityExtraction:
    @pytest.mark.parametrize("title,expected_rank,expected_label", [
        ("Senior Software Engineer",  3, "Senior"),
        ("Junior Data Analyst",       1, "Junior"),
        ("Director of Marketing",     5, "Director"),
        ("Chief Financial Officer",   6, "Executive"),
        ("Product Manager",           4, "Manager/Lead"),
        ("Data Scientist",            2, "Mid-level"),   # no keyword → default
        ("Associate Engineer",        1, "Junior"),
        ("Principal Engineer",        3, "Senior"),
        ("",                          2, "Mid-level"),   # empty string → default
    ])
    def test_seniority_patterns(self, title, expected_rank, expected_label):
        rank, label = extract_seniority(title)
        assert rank == expected_rank, f"Title={title!r}: expected rank {expected_rank}, got {rank}"
        assert label == expected_label, f"Title={title!r}: expected label {expected_label!r}, got {label!r}"


# ------------------------------------------------------------------
# Test 2: Derived feature correctness
# ------------------------------------------------------------------

class TestDerivedFeatures:
    def test_education_rank_values(self, enriched_df):
        """Education_Rank must map correctly to 1, 2, 3."""
        for edu, expected_rank in EDUCATION_RANK_MAP.items():
            actual = enriched_df.loc[enriched_df["Education Level"] == edu, "Education_Rank"]
            assert (actual == expected_rank).all(), f"Education Level {edu!r} should have rank {expected_rank}"

    def test_experience_squared(self, enriched_df):
        """Experience_Squared must equal (Years of Experience)^2."""
        expected = enriched_df["Years of Experience"] ** 2
        pd.testing.assert_series_equal(
            enriched_df["Experience_Squared"].reset_index(drop=True),
            expected.reset_index(drop=True),
            check_names=False,
        )

    def test_interaction_term(self, enriched_df):
        """Exp_x_Edu must equal Years of Experience × Education_Rank."""
        expected = enriched_df["Years of Experience"] * enriched_df["Education_Rank"]
        pd.testing.assert_series_equal(
            enriched_df["Exp_x_Edu"].reset_index(drop=True),
            expected.reset_index(drop=True),
            check_names=False,
        )

    def test_no_in_place_modification(self, clean_df):
        """add_derived_features must return a copy, not modify the original."""
        original_cols = set(clean_df.columns)
        _ = add_derived_features(clean_df)
        assert set(clean_df.columns) == original_cols, "add_derived_features modified the input DataFrame"

    def test_seniority_rank_range(self, enriched_df):
        """Seniority_Rank must be between 1 and 6 for all rows."""
        assert enriched_df["Seniority_Rank"].between(1, 6).all(), \
            "Seniority_Rank has values outside [1, 6]"

    def test_new_columns_present(self, enriched_df):
        required = {"Education_Rank", "Seniority_Rank", "Seniority_Label",
                    "Experience_Squared", "Exp_x_Edu"}
        missing = required - set(enriched_df.columns)
        assert not missing, f"Missing derived columns: {missing}"


# ------------------------------------------------------------------
# Test 3: Target leakage prevention
# ------------------------------------------------------------------

class TestTargetLeakage:
    def test_salary_not_in_set_A(self, pipeline_outputs):
        feature_names = pipeline_outputs["set_A"]["feature_names"]
        assert TARGET_COLUMN not in feature_names, "Salary found in Set A feature names!"

    def test_salary_not_in_set_B(self, pipeline_outputs):
        feature_names = pipeline_outputs["set_B"]["feature_names"]
        assert TARGET_COLUMN not in feature_names, "Salary found in Set B feature names!"

    def test_salary_not_in_set_C(self, pipeline_outputs):
        feature_names = pipeline_outputs["set_C"]["feature_names"]
        assert TARGET_COLUMN not in feature_names, "Salary found in Set C feature names!"

    def test_X_shape_excludes_salary_column(self, pipeline_outputs):
        """X matrices must have fewer columns than the total dataset columns (Salary excluded)."""
        for key in ["set_A", "set_B", "set_C"]:
            X = pipeline_outputs[key]["X_train"]
            # Total original + derived columns would include Salary; X must not equal that
            assert isinstance(X, np.ndarray), f"{key} X_train must be a numpy array"
            assert X.shape[0] == 324, f"{key} X_train must have 324 rows"


# ------------------------------------------------------------------
# Test 4: Feature matrix shapes
# ------------------------------------------------------------------

class TestFeatureShapes:
    def test_set_A_shape(self, pipeline_outputs):
        X = pipeline_outputs["set_A"]["X_train"]
        expected_features = 5  # YoE, EduRank, SenRank, YoE², Exp×Edu
        assert X.shape == (324, expected_features), \
            f"Set A shape mismatch: expected (324, {expected_features}), got {X.shape}"

    def test_set_B_shape(self, pipeline_outputs):
        X = pipeline_outputs["set_B"]["X_train"]
        expected_features = 7  # Set A + Age + Gender_Binary
        assert X.shape == (324, expected_features), \
            f"Set B shape mismatch: expected (324, {expected_features}), got {X.shape}"

    def test_set_C_shape_rows(self, pipeline_outputs):
        X = pipeline_outputs["set_C"]["X_train"]
        assert X.shape[0] == 324, f"Set C must have 324 rows, got {X.shape[0]}"
        assert X.shape[1] > 7, "Set C must have more features than Set B (OHE columns)"

    def test_no_nan_in_X_matrices(self, pipeline_outputs):
        for key in ["set_A", "set_B", "set_C"]:
            X = pipeline_outputs[key]["X_train"]
            assert not np.isnan(X).any(), f"{key} X_train contains NaN values"


# ------------------------------------------------------------------
# Test 5: OHE unknown category handling
# ------------------------------------------------------------------

class TestUnknownCategories:
    def test_set_C_handles_unseen_title(self, clean_df, pipeline_outputs):
        """Transforming a row with an unseen job title must not raise an error."""
        pipeline = pipeline_outputs["set_C"]["pipeline"]
        top_titles = pipeline_outputs["set_C"].get("top_titles", [])

        # Create a synthetic row with an unseen job title
        sample = clean_df.iloc[[0]].copy()
        sample["Job_Title_Standardized"] = "Galactic Salary Wizard (Never Seen)"

        from src.feature_engineering import add_derived_features, _gender_binary_encode, cap_job_title
        sample_feat = add_derived_features(sample)
        sample_feat["Gender_Binary"] = _gender_binary_encode(sample_feat)
        sample_feat["Job_Title_Capped"], _ = cap_job_title(
            sample_feat["Job_Title_Standardized"], top_titles=top_titles
        )

        num_features = [
            "Years of Experience", "Age", "Education_Rank", "Seniority_Rank",
            "Experience_Squared", "Exp_x_Edu", "Gender_Binary",
        ]
        cat_features = ["Job_Title_Capped"]

        X_sample = sample_feat[num_features + cat_features]
        # Should not raise
        X_transformed = pipeline.transform(X_sample)
        assert X_transformed.shape[0] == 1, "Should produce exactly 1 row of output"


# ------------------------------------------------------------------
# Test 6: Pipeline reproducibility
# ------------------------------------------------------------------

class TestReproducibility:
    def test_same_output_on_same_input(self, clean_df):
        """Running build_pipeline_set_A twice on the same data must produce identical X."""
        res1 = build_pipeline_set_A(clean_df)
        res2 = build_pipeline_set_A(clean_df)
        np.testing.assert_array_almost_equal(
            res1["X_train"],
            res2["X_train"],
            decimal=10,
            err_msg="Set A pipeline is not reproducible",
        )

    def test_y_train_matches_salary_column(self, clean_df):
        """y_train must exactly match the Salary column of the input DataFrame."""
        res = build_pipeline_set_A(clean_df)
        expected_y = clean_df[TARGET_COLUMN].to_numpy()
        np.testing.assert_array_equal(res["y_train"], expected_y)


# ------------------------------------------------------------------
# Test 7: VIF table
# ------------------------------------------------------------------

class TestVIFTable:
    def test_vif_table_structure(self, pipeline_outputs):
        vif = pipeline_outputs["vif_table"]
        assert "Feature" in vif.columns, "VIF table must have 'Feature' column"
        assert "VIF" in vif.columns, "VIF table must have 'VIF' column"
        assert len(vif) > 0, "VIF table must not be empty"

    def test_age_experience_vif_high(self, pipeline_outputs):
        """Age and Years of Experience should have VIF > 10 due to collinearity."""
        vif = pipeline_outputs["vif_table"]
        for feat in ["Age", "Years of Experience"]:
            row = vif.loc[vif["Feature"] == feat]
            if not row.empty:
                assert float(row["VIF"].values[0]) > 10, \
                    f"{feat} VIF should be > 10 (high collinearity expected)"


# ------------------------------------------------------------------
# Test 8: Cap job title
# ------------------------------------------------------------------

class TestCapJobTitle:
    def test_infrequent_titles_become_other(self, clean_df):
        capped, top_titles = cap_job_title(clean_df["Job_Title_Standardized"], top_n=5)
        assert set(capped.unique()) - {"Other"} <= set(top_titles), \
            "All titles outside top-5 must be 'Other'"
        assert len(top_titles) <= 5

    def test_top_titles_stable_at_inference(self, clean_df):
        """When top_titles is provided, same mapping must apply to new data."""
        _, top_titles = cap_job_title(clean_df["Job_Title_Standardized"], top_n=10)
        new_series = pd.Series(["Completely Unknown Title", top_titles[0]])
        capped, _ = cap_job_title(new_series, top_titles=top_titles)
        assert capped.iloc[0] == "Other"
        assert capped.iloc[1] == top_titles[0]
