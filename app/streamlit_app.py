"""Streamlit Salary Benchmarking & Statistical Analysis Dashboard."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.model_training import TABLES_DIR
from src.salary_prediction import (
    load_cleaned_benchmark_data,
    load_model_and_metadata,
    predict_salary,
    validate_user_inputs,
)

st.set_page_config(
    page_title="Salary Benchmarking Dashboard",
    page_icon="💼",
    layout="wide",
)

# Remove Streamlit deploy button and header toolbar
st.markdown(
    """
    <style>
    .stAppDeployButton, .stDeployButton, [data-testid="stAppDeployButton"], [data-testid="stToolbarActions"], header [data-testid="stToolbarActions"] {
        display: none !important;
        visibility: hidden !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_model_bundle():
    return load_model_and_metadata()


@st.cache_data
def get_data():
    return load_cleaned_benchmark_data()


@st.cache_data
def get_table(filename: str) -> pd.DataFrame | None:
    path = TABLES_DIR / filename
    return pd.read_csv(path) if path.exists() else None


def main():
    st.title("💼 Salary Benchmarking & Statistical Analysis")
    st.caption(
        "College Data Science Project — Interactive Salary Predictor, ANOVA Insights & Experience Curves (n = 324)"
    )

    try:
        model, metadata = get_model_bundle()
        df = get_data()
    except Exception as exc:
        st.error(f"Failed to load model or dataset: {exc}")
        st.stop()

    # Sidebar — Navigation & Model Summary
    page = st.sidebar.radio(
        "Navigation",
        [
            "Salary Predictor",
            "Dataset & EDA Explorer",
            "ANOVA & Education Insights",
            "Model Performance",
        ],
    )
    st.sidebar.divider()
    metrics = metadata.get("metrics", {})
    st.sidebar.markdown(f"**Active Model:** {metadata.get('best_model_name', 'N/A')}")
    st.sidebar.markdown(f"**Feature Set:** `{metadata.get('best_feature_set', 'N/A')}`")
    st.sidebar.markdown(f"**5-Fold CV R²:** `{metrics.get('CV_R2_Mean', 'N/A')}`")
    st.sidebar.markdown(f"**Test R²:** `{metrics.get('Test_R2', 'N/A')}`")
    st.sidebar.markdown(f"**Test RMSE:** `${metrics.get('Test_RMSE', 0):,.0f}`")

    if page == "Salary Predictor":
        st.subheader("Predict & Benchmark Annual Salary")
        col_in, col_out = st.columns([1, 1.4], gap="large")

        common_titles = metadata.get("common_job_titles", sorted(df["Job_Title_Standardized"].unique().tolist()))
        with col_in:
            age = st.number_input("Age", min_value=18, max_value=75, value=32, step=1)
            gender = st.selectbox("Gender", ["Male", "Female"])
            education = st.selectbox("Education Level", ["Bachelor's", "Master's", "PhD"])
            title_choice = st.selectbox(
                "Job Title (Standardized Common Roles or Custom)",
                ["-- Enter Custom Job Title --"] + common_titles,
                index=1 if common_titles else 0,
            )
            if title_choice == "-- Enter Custom Job Title --":
                job_title = st.text_input("Custom Job Title", value="Senior Data Analyst")
            else:
                job_title = title_choice
            experience = st.slider("Years of Experience", min_value=0.0, max_value=25.0, value=5.0, step=0.5)

        errors = validate_user_inputs(age, gender, education, job_title, experience)
        with col_out:
            if errors:
                for err in errors:
                    st.error(err)
            else:
                pred = predict_salary(model, age, gender, education, job_title, experience)
                edu_group = df[df["Education Level"] == education]["Salary"]
                pct_rank = float((df["Salary"] <= pred).mean() * 100)

                m1, m2, m3 = st.columns(3)
                m1.metric("Predicted Salary", f"${pred:,.0f}")
                m2.metric(f"{education} Median", f"${edu_group.median():,.0f}")
                m3.metric("Dataset Percentile", f"{pct_rank:.1f}th")

                # Benchmark curve across experience for selected profile
                exp_grid = np.linspace(0, 25, 51)
                curve_df = pd.DataFrame(
                    {
                        "Age": np.clip(22.0 + exp_grid, 18, 75),
                        "Gender": gender,
                        "Education Level": education,
                        "Job Title": job_title,
                        "Years of Experience": exp_grid,
                    }
                )
                curve_df["Predicted Salary"] = model.predict(curve_df)

                fig = px.scatter(
                    df,
                    x="Years of Experience",
                    y="Salary",
                    color="Education Level",
                    opacity=0.45,
                    title=f"Your Predicted Salary vs. Experience Curve ({education})",
                    labels={"Salary": "Annual Salary (USD)"},
                )
                fig.add_trace(
                    go.Scatter(
                        x=curve_df["Years of Experience"],
                        y=curve_df["Predicted Salary"],
                        mode="lines",
                        name="Model Benchmark Curve",
                        line=dict(color="#111827", width=3),
                    )
                )
                fig.add_trace(
                    go.Scatter(
                        x=[experience],
                        y=[pred],
                        mode="markers",
                        name="Your Profile",
                        marker=dict(color="#ef4444", size=14, symbol="diamond"),
                    )
                )
                fig.update_yaxes(tickprefix="$", tickformat=",")
                st.plotly_chart(fig, use_container_width=True)

    elif page == "Dataset & EDA Explorer":
        st.subheader("Cleaned Dataset Explorer (n = 324)")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Records", f"{len(df)}")
        c2.metric("Mean Salary", f"${df['Salary'].mean():,.0f}")
        c3.metric("Median Salary", f"${df['Salary'].median():,.0f}")
        c4.metric("Unique Standardized Titles", f"{df['Job_Title_Standardized'].nunique()}")

        edu_filter = st.multiselect(
            "Filter by Education Level",
            ["Bachelor's", "Master's", "PhD"],
            default=["Bachelor's", "Master's", "PhD"],
        )
        filtered = df[df["Education Level"].isin(edu_filter)]
        col_a, col_b = st.columns(2)
        with col_a:
            fig_hist = px.histogram(
                filtered,
                x="Salary",
                color="Education Level",
                nbins=20,
                barmode="overlay",
                title="Salary Distribution by Education Level",
            )
            fig_hist.update_xaxes(tickprefix="$", tickformat=",")
            st.plotly_chart(fig_hist, use_container_width=True)
        with col_b:
            fig_box = px.box(
                filtered,
                x="Education Level",
                y="Salary",
                color="Gender",
                title="Salary by Education Level and Gender",
            )
            fig_box.update_yaxes(tickprefix="$", tickformat=",")
            st.plotly_chart(fig_box, use_container_width=True)

        st.dataframe(filtered.head(50), use_container_width=True)

    elif page == "ANOVA & Education Insights":
        st.subheader("Statistical Hypothesis Testing Across Education Levels")
        st.info(
            "Because Shapiro-Wilk (p < 0.001) and Levene's test (p = 6.56e-05) failed equal-variance/normality "
            "assumptions, Welch ANOVA and Games-Howell post-hoc tests are our primary parametric methods, alongside Kruskal-Wallis."
        )
        for title_txt, fname in [
            ("Group Descriptive Statistics", "anova_group_descriptives.csv"),
            ("Omnibus Tests (Primary vs Sensitivity)", "anova_sensitivity_comparison.csv"),
            ("Games-Howell Post-Hoc Pairwise Comparisons", "anova_posthoc_games_howell.csv"),
        ]:
            tbl = get_table(fname)
            if tbl is not None:
                st.markdown(f"**{title_txt}**")
                st.dataframe(tbl, use_container_width=True)

    else:
        st.subheader("Regression Model Comparison & Diagnostics")
        comp_tbl = get_table("model_comparison.csv")
        fset_tbl = get_table("model_feature_set_comparison.csv")
        if comp_tbl is not None:
            st.markdown("**Model Comparison (Best Feature Set)**")
            st.dataframe(comp_tbl, use_container_width=True)
            fig_bar = px.bar(
                comp_tbl,
                x="Model",
                y="Test_R2",
                color="Model",
                text="Test_R2",
                title="Test R² by Regression Model",
            )
            fig_bar.update_yaxes(range=[0.85, 1.0])
            st.plotly_chart(fig_bar, use_container_width=True)
        if fset_tbl is not None:
            st.markdown("**All Feature Set × Model Combinations**")
            st.dataframe(fset_tbl, use_container_width=True)


if __name__ == "__main__":
    main()
