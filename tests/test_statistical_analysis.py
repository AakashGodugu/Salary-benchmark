"""Automated tests for Phase 4 ANOVA, assumptions, post-hoc tests, and effect sizes."""

import numpy as np
import pytest

from src.statistical_analysis import (
    check_anova_assumptions,
    compute_group_descriptives,
    load_analysis_datasets,
    run_games_howell,
    run_kruskal_wallis,
    run_one_way_anova,
    run_tukey_hsd,
    run_welch_anova,
)


def test_anova_datasets_and_descriptives() -> None:
    primary_df, sensitivity_df = load_analysis_datasets()
    assert len(primary_df) == 324
    assert len(sensitivity_df) == 373

    desc = compute_group_descriptives(primary_df)
    assert list(desc["Group"]) == ["Bachelor's", "Master's", "PhD"]
    assert desc["N"].sum() == 324
    assert (desc["CI_95_Low"] < desc["Mean"]).all()
    assert (desc["Mean"] < desc["CI_95_High"]).all()


def test_anova_welch_kruskal_and_effect_sizes() -> None:
    primary_df, _ = load_analysis_datasets()
    anova = run_one_way_anova(primary_df)
    welch = run_welch_anova(primary_df)
    kruskal = run_kruskal_wallis(primary_df)
    assumptions = check_anova_assumptions(primary_df)

    assert anova["df_between"] == 2
    assert anova["df_within"] == 321
    assert np.isclose(anova["ss_between"] + anova["ss_within"], anova["ss_total"])
    assert 0.0 < anova["omega_squared"] <= anova["eta_squared"] < 1.0
    assert anova["p_value"] < 0.001
    assert welch["p_value"] < 0.001
    assert kruskal["p_value"] < 0.001
    assert 0.0 < kruskal["epsilon_squared"] < 1.0
    assert len(assumptions["assumptions_table"]) == 6


def test_posthoc_tukey_and_games_howell() -> None:
    primary_df, _ = load_analysis_datasets()
    tukey = run_tukey_hsd(primary_df)
    gh = run_games_howell(primary_df)

    assert len(tukey) == 3
    assert len(gh) == 3
    assert gh["Reject_H0"].all()
    assert (gh["CI_95_Low"] < gh["Mean_Diff_G2_minus_G1"]).all()
    assert (gh["Mean_Diff_G2_minus_G1"] < gh["CI_95_High"]).all()
    assert (gh["P_Adj"] < 0.01).all()
