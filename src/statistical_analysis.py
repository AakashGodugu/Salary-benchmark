"""Statistical Hypothesis Testing (One-Way ANOVA & Non-Parametric Alternatives).

Compares Salary across Education Level groups (Bachelor's, Master's, PhD) on
both the cleaned primary dataset (n=324) and the non-deduplicated sensitivity
dataset (n=373), including assumption diagnostics, Welch ANOVA, Kruskal-Wallis,
Tukey HSD, Games-Howell post-hoc tests, and effect sizes (eta^2, omega^2, epsilon^2).
"""

from __future__ import annotations

from itertools import combinations
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import scipy.stats as stats
import seaborn as sns
from statsmodels.stats.multicomp import pairwise_tukeyhsd
from statsmodels.stats.oneway import anova_oneway

from src.data_preprocessing import (
    EDUCATION_ORDER,
    PROCESSED_DATA_PATH,
    PROJECT_ROOT,
    clean_salary_data,
    load_raw_data,
)

FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
TABLES_DIR = PROJECT_ROOT / "reports" / "tables"

sns.set_theme(style="whitegrid", context="notebook")
EDU_PALETTE = {
    "Bachelor's": "#1f6feb",
    "Master's": "#2ea043",
    "PhD": "#8957e5",
}


def _currency_formatter(x: float, _pos: int) -> str:
    return f"${x:,.0f}"


def load_analysis_datasets(
    cleaned_path: Path | str = PROCESSED_DATA_PATH,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load deduplicated primary cleaned data and non-deduplicated sensitivity data."""
    primary_df = pd.read_csv(cleaned_path)
    primary_df["Education Level"] = pd.Categorical(
        primary_df["Education Level"], categories=EDUCATION_ORDER, ordered=True
    )

    raw_df = load_raw_data()
    sensitivity_df, _ = clean_salary_data(
        raw_df, fix_low_salary=True, drop_duplicates=False
    )
    sensitivity_df["Education Level"] = pd.Categorical(
        sensitivity_df["Education Level"], categories=EDUCATION_ORDER, ordered=True
    )
    return primary_df, sensitivity_df


def compute_group_descriptives(
    df: pd.DataFrame,
    group_col: str = "Education Level",
    target_col: str = "Salary",
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Compute sample size, mean, SD, SE, 95% CI, median, IQR, min, and max per group."""
    rows: list[dict[str, Any]] = []
    for grp in EDUCATION_ORDER:
        vals = df.loc[df[group_col] == grp, target_col].dropna().to_numpy(dtype=float)
        n = len(vals)
        mean = float(np.mean(vals))
        sd = float(np.std(vals, ddof=1))
        se = sd / np.sqrt(n)
        ci_low, ci_high = stats.t.interval(1.0 - alpha, df=n - 1, loc=mean, scale=se)
        q1, median, q3 = np.percentile(vals, [25, 50, 75])
        rows.append(
            {
                "Group": grp,
                "N": n,
                "Mean": round(mean, 2),
                "SD": round(sd, 2),
                "SE": round(se, 2),
                "CI_95_Low": round(float(ci_low), 2),
                "CI_95_High": round(float(ci_high), 2),
                "Median": round(float(median), 2),
                "IQR": round(float(q3 - q1), 2),
                "Min": round(float(np.min(vals)), 2),
                "Max": round(float(np.max(vals)), 2),
            }
        )
    return pd.DataFrame(rows)


def check_anova_assumptions(
    df: pd.DataFrame,
    group_col: str = "Education Level",
    target_col: str = "Salary",
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Assess normality (Shapiro-Wilk) and variance homogeneity (Levene's test)."""
    group_arrays = [
        df.loc[df[group_col] == grp, target_col].dropna().to_numpy(dtype=float)
        for grp in EDUCATION_ORDER
    ]

    shapiro_rows: list[dict[str, Any]] = []
    for grp, arr in zip(EDUCATION_ORDER, group_arrays):
        w_stat, p_val = stats.shapiro(arr)
        shapiro_rows.append(
            {
                "Check": f"Shapiro-Wilk ({grp})",
                "Statistic": round(float(w_stat), 4),
                "P_Value": float(p_val),
                "Passed_at_0.05": bool(p_val >= alpha),
            }
        )

    # Pooled within-group ANOVA residuals: y_ij - group_mean_i
    residuals = np.concatenate([arr - np.mean(arr) for arr in group_arrays])
    res_w, res_p = stats.shapiro(residuals)
    shapiro_rows.append(
        {
            "Check": "Shapiro-Wilk (Pooled ANOVA Residuals)",
            "Statistic": round(float(res_w), 4),
            "P_Value": float(res_p),
            "Passed_at_0.05": bool(res_p >= alpha),
        }
    )

    # Levene's test (median-centered Brown-Forsythe is robust to skewness)
    lev_med_stat, lev_med_p = stats.levene(*group_arrays, center="median")
    lev_mean_stat, lev_mean_p = stats.levene(*group_arrays, center="mean")

    assumptions_table = pd.DataFrame(
        shapiro_rows
        + [
            {
                "Check": "Levene's Test (center='median' / Brown-Forsythe)",
                "Statistic": round(float(lev_med_stat), 4),
                "P_Value": float(lev_med_p),
                "Passed_at_0.05": bool(lev_med_p >= alpha),
            },
            {
                "Check": "Levene's Test (center='mean')",
                "Statistic": round(float(lev_mean_stat), 4),
                "P_Value": float(lev_mean_p),
                "Passed_at_0.05": bool(lev_mean_p >= alpha),
            },
        ]
    )

    equal_var = bool(lev_med_p >= alpha)
    normality_ok = all(row["Passed_at_0.05"] for row in shapiro_rows)

    return {
        "assumptions_table": assumptions_table,
        "residuals": residuals,
        "equal_variances_assumed": equal_var,
        "normality_passed": normality_ok,
        "levene_median_stat": float(lev_med_stat),
        "levene_median_p": float(lev_med_p),
        "recommended_test": (
            "Standard One-Way ANOVA + Tukey HSD"
            if equal_var
            else "Welch ANOVA + Games-Howell (with Kruskal-Wallis non-parametric check)"
        ),
    }


def run_one_way_anova(
    df: pd.DataFrame,
    group_col: str = "Education Level",
    target_col: str = "Salary",
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Perform classic Fisher one-way ANOVA with SS/MS breakdown and eta^2 / omega^2."""
    groups = [
        df.loc[df[group_col] == grp, target_col].dropna().to_numpy(dtype=float)
        for grp in EDUCATION_ORDER
    ]
    all_vals = np.concatenate(groups)
    n_total = len(all_vals)
    k = len(groups)
    grand_mean = float(np.mean(all_vals))

    ss_between = float(sum(len(g) * (np.mean(g) - grand_mean) ** 2 for g in groups))
    ss_within = float(sum(np.sum((g - np.mean(g)) ** 2) for g in groups))
    ss_total = ss_between + ss_within

    df_between = k - 1
    df_within = n_total - k
    ms_between = ss_between / df_between
    ms_within = ss_within / df_within

    f_stat, p_val = stats.f_oneway(*groups)
    eta_sq = ss_between / ss_total
    omega_sq = (ss_between - df_between * ms_within) / (ss_total + ms_within)

    return {
        "N": n_total,
        "k": k,
        "df_between": df_between,
        "df_within": df_within,
        "ss_between": ss_between,
        "ss_within": ss_within,
        "ss_total": ss_total,
        "ms_between": ms_between,
        "ms_within": ms_within,
        "f_statistic": float(f_stat),
        "p_value": float(p_val),
        "eta_squared": float(eta_sq),
        "omega_squared": float(omega_sq),
        "reject_h0": bool(p_val < alpha),
    }


def run_welch_anova(
    df: pd.DataFrame,
    group_col: str = "Education Level",
    target_col: str = "Salary",
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Perform Welch's heteroscedastic one-way ANOVA for unequal group variances."""
    sub = df[[group_col, target_col]].dropna()
    res = anova_oneway(
        sub[target_col].to_numpy(dtype=float),
        sub[group_col].astype(str).to_numpy(),
        use_var="unequal",
    )
    return {
        "f_welch": float(res.statistic),
        "df_num": float(res.df_num),
        "df_denom": float(res.df_denom),
        "p_value": float(res.pvalue),
        "reject_h0": bool(res.pvalue < alpha),
    }


def run_kruskal_wallis(
    df: pd.DataFrame,
    group_col: str = "Education Level",
    target_col: str = "Salary",
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Perform Kruskal-Wallis H-test: a rank-based non-parametric test that compares
    the distribution of salary ranks across groups without assuming normality or equal
    variances.  It tests whether the rank distributions differ — not whether group means
    or medians are specifically equal — making it the appropriate non-parametric
    complement to ANOVA when assumptions are violated.
    Effect size: epsilon-squared (ε²) measures the proportion of rank-variance explained
    by group membership (analogous to η² for ranks).
    """
    groups = [
        df.loc[df[group_col] == grp, target_col].dropna().to_numpy(dtype=float)
        for grp in EDUCATION_ORDER
    ]
    n_total = sum(len(g) for g in groups)
    k = len(groups)
    h_stat, p_val = stats.kruskal(*groups)
    epsilon_sq = (h_stat - k + 1) / (n_total - k)
    return {
        "h_statistic": float(h_stat),
        "df": k - 1,
        "p_value": float(p_val),
        "epsilon_squared": float(epsilon_sq),
        "reject_h0": bool(p_val < alpha),
    }


def run_tukey_hsd(
    df: pd.DataFrame,
    group_col: str = "Education Level",
    target_col: str = "Salary",
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Perform Tukey HSD pairwise post-hoc comparisons (equal-variance benchmark)."""
    sub = df[[group_col, target_col]].dropna()
    tukey = pairwise_tukeyhsd(
        endog=sub[target_col].to_numpy(dtype=float),
        groups=sub[group_col].astype(str).to_numpy(),
        alpha=alpha,
    )
    tbl = tukey.summary()
    headers = [str(h) for h in tbl.data[0]]
    tukey_df = pd.DataFrame(tbl.data[1:], columns=headers)
    tukey_df = tukey_df.rename(
        columns={
            "group1": "Group1",
            "group2": "Group2",
            "meandiff": "Mean_Diff_G2_minus_G1",
            "p-adj": "P_Adj",
            "lower": "CI_95_Low",
            "upper": "CI_95_High",
            "reject": "Reject_H0",
        }
    )
    return tukey_df


def run_games_howell(
    df: pd.DataFrame,
    group_col: str = "Education Level",
    target_col: str = "Salary",
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Perform Games-Howell post-hoc pairwise test for unequal variances/sample sizes.

    Each row reports the raw adjusted p-value (P_Adj) and a human-readable display
    string (P_Adj_Display).  When P_Adj is below 0.001 it is displayed as '< 0.001'
    instead of '0.000' or '0.0e+00', which would be numerically misleading given
    floating-point underflow for very extreme p-values.
    Effect size: Hedges' g (bias-corrected Cohen's d) measures the standardised
    mean salary difference between each pair — interpreted as an *association* measure,
    not a causal effect.
    """
    group_data = {
        grp: df.loc[df[group_col] == grp, target_col].dropna().to_numpy(dtype=float)
        for grp in EDUCATION_ORDER
    }
    k = len(EDUCATION_ORDER)
    rows: list[dict[str, Any]] = []

    for g1, g2 in combinations(EDUCATION_ORDER, 2):
        x1, x2 = group_data[g1], group_data[g2]
        n1, n2 = len(x1), len(x2)
        m1, m2 = float(np.mean(x1)), float(np.mean(x2))
        v1, v2 = float(np.var(x1, ddof=1)), float(np.var(x2, ddof=1))

        diff = m2 - m1
        var_sum = (v1 / n1) + (v2 / n2)
        se_gh = float(np.sqrt(0.5 * var_sum))
        q_stat = float(abs(diff) / se_gh)

        df_welch = float((var_sum ** 2) / (((v1 / n1) ** 2) / (n1 - 1) + ((v2 / n2) ** 2) / (n2 - 1)))
        p_adj = float(stats.studentized_range.sf(q_stat, k, df_welch))
        q_crit = float(stats.studentized_range.ppf(1.0 - alpha, k, df_welch))
        margin = q_crit * se_gh

        # Hedges' g pairwise effect size
        pooled_sd = float(np.sqrt(((n1 - 1) * v1 + (n2 - 1) * v2) / (n1 + n2 - 2)))
        hedges_g = (diff / pooled_sd) * (1.0 - (3.0 / (4.0 * (n1 + n2) - 9.0)))

        rows.append(
            {
                "Group1": g1,
                "Group2": g2,
                "Mean_Group1": round(m1, 2),
                "Mean_Group2": round(m2, 2),
                "Mean_Diff_G2_minus_G1": round(diff, 2),
                "SE_GH": round(se_gh, 2),
                "Welch_df": round(df_welch, 2),
                "q_Statistic": round(q_stat, 4),
                "P_Adj": p_adj,
                # Display column: avoids misleading "0.000" for extreme p-values caused
                # by floating-point underflow.  Values below 0.001 are shown as "< 0.001".
                "P_Adj_Display": "< 0.001" if p_adj < 0.001 else f"{p_adj:.3f}",
                "CI_95_Low": round(diff - margin, 2),
                "CI_95_High": round(diff + margin, 2),
                "Hedges_g": round(float(hedges_g), 4),
                "Reject_H0": bool(p_adj < alpha),
            }
        )

    return pd.DataFrame(rows)


def run_full_statistical_suite(
    df: pd.DataFrame,
    dataset_label: str = "Deduplicated (Primary, n=324)",
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Run descriptive stats, assumptions, ANOVA, Welch ANOVA, Kruskal-Wallis, and post-hocs."""
    descriptives = compute_group_descriptives(df, alpha=alpha)
    assumptions = check_anova_assumptions(df, alpha=alpha)
    anova = run_one_way_anova(df, alpha=alpha)
    welch = run_welch_anova(df, alpha=alpha)
    kruskal = run_kruskal_wallis(df, alpha=alpha)
    tukey = run_tukey_hsd(df, alpha=alpha)
    games_howell = run_games_howell(df, alpha=alpha)

    omnibus_table = pd.DataFrame(
        [
            {
                "Dataset": dataset_label,
                "Test": "One-Way ANOVA (Fisher)",
                "Statistic_Name": f"F({anova['df_between']}, {anova['df_within']})",
                "Statistic": round(anova["f_statistic"], 4),
                "P_Value": anova["p_value"],
                "Effect_Size_Name": "eta^2 / omega^2",
                "Effect_Size": f"{anova['eta_squared']:.4f} / {anova['omega_squared']:.4f}",
                "Reject_H0_at_0.05": anova["reject_h0"],
            },
            {
                "Dataset": dataset_label,
                "Test": "Welch One-Way ANOVA",
                "Statistic_Name": f"F_welch({welch['df_num']:.0f}, {welch['df_denom']:.2f})",
                "Statistic": round(welch["f_welch"], 4),
                "P_Value": welch["p_value"],
                # Welch ANOVA does not produce its own native omega^2 estimate because
                # it uses adjusted Welch degrees of freedom rather than a full SS
                # decomposition.  The omega^2 from the standard (Fisher) ANOVA is
                # reported here as an approximation / reference value only.
                "Effect_Size_Name": "omega^2 (approx. from standard ANOVA — see note)",
                "Effect_Size": f"{anova['omega_squared']:.4f}",
                "Reject_H0_at_0.05": welch["reject_h0"],
            },
            {
                "Dataset": dataset_label,
                "Test": "Kruskal-Wallis H-Test",
                "Statistic_Name": f"H(df={kruskal['df']})",
                "Statistic": round(kruskal["h_statistic"], 4),
                "P_Value": kruskal["p_value"],
                "Effect_Size_Name": "epsilon^2",
                "Effect_Size": f"{kruskal['epsilon_squared']:.4f}",
                "Reject_H0_at_0.05": kruskal["reject_h0"],
            },
        ]
    )

    return {
        "dataset_label": dataset_label,
        "descriptives": descriptives,
        "assumptions": assumptions,
        "anova": anova,
        "welch": welch,
        "kruskal": kruskal,
        "tukey": tukey,
        "games_howell": games_howell,
        "omnibus_table": omnibus_table,
    }


def compare_dedup_vs_sensitivity(
    primary_results: dict[str, Any],
    sensitivity_results: dict[str, Any],
) -> pd.DataFrame:
    """Create a side-by-side comparison table for deduplicated vs non-deduplicated tests."""
    return pd.concat(
        [primary_results["omnibus_table"], sensitivity_results["omnibus_table"]],
        ignore_index=True,
    )


def generate_anova_figures(
    primary_df: pd.DataFrame,
    results: dict[str, Any],
    figures_dir: Path = FIGURES_DIR,
) -> list[Path]:
    """Export ANOVA visualization and assumption diagnostic plots to reports/figures/."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    desc = results["descriptives"]
    gh = results["games_howell"]
    anova = results["anova"]
    welch = results["welch"]

    # Figure 09: Education group distributions, 95% CIs, and Games-Howell pairwise CIs
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))

    sns.boxplot(
        data=primary_df,
        x="Education Level",
        y="Salary",
        order=EDUCATION_ORDER,
        hue="Education Level",
        palette=EDU_PALETTE,
        showfliers=False,
        legend=False,
        ax=axes[0],
    )
    sns.stripplot(
        data=primary_df,
        x="Education Level",
        y="Salary",
        order=EDUCATION_ORDER,
        color="#1f2328",
        alpha=0.35,
        size=3.5,
        jitter=0.22,
        ax=axes[0],
    )
    axes[0].scatter(
        range(len(EDUCATION_ORDER)),
        desc["Mean"],
        color="#d73a49",
        marker="D",
        s=75,
        zorder=5,
        label="Group Mean",
    )
    axes[0].set_title("Salary Distribution & Group Means", fontweight="bold")
    axes[0].set_xlabel("Education Level")
    axes[0].set_ylabel("Annual Salary (USD)")
    axes[0].yaxis.set_major_formatter(mticker.FuncFormatter(_currency_formatter))
    axes[0].legend(loc="upper left")

    x_pos = np.arange(len(EDUCATION_ORDER))
    yerr = np.vstack([desc["Mean"] - desc["CI_95_Low"], desc["CI_95_High"] - desc["Mean"]])
    axes[1].errorbar(
        x_pos,
        desc["Mean"],
        yerr=yerr,
        fmt="o",
        color="#1f6feb",
        ecolor="#1f2328",
        elinewidth=2,
        capsize=7,
        markersize=8,
    )
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(
        [f"{r['Group']}\n(n={r['N']})" for _, r in desc.iterrows()]
    )
    axes[1].set_title(
        f"Group Mean Salary with 95% CI\n"
        f"ANOVA F={anova['f_statistic']:.2f} (p={anova['p_value']:.2e}), "
        f"Welch F={welch['f_welch']:.2f}",
        fontweight="bold",
        fontsize=10.5,
    )
    axes[1].set_ylabel("Mean Annual Salary (USD)")
    axes[1].yaxis.set_major_formatter(mticker.FuncFormatter(_currency_formatter))

    pair_labels = [f"{r['Group2']} - {r['Group1']}" for _, r in gh.iterrows()]
    y_pos = np.arange(len(pair_labels))
    xerr = np.vstack(
        [
            gh["Mean_Diff_G2_minus_G1"] - gh["CI_95_Low"],
            gh["CI_95_High"] - gh["Mean_Diff_G2_minus_G1"],
        ]
    )
    axes[2].errorbar(
        gh["Mean_Diff_G2_minus_G1"],
        y_pos,
        xerr=xerr,
        fmt="s",
        color="#2ea043",
        ecolor="#1f2328",
        elinewidth=2,
        capsize=6,
        markersize=7,
    )
    axes[2].axvline(0, color="#d73a49", linestyle="--", linewidth=1.2)
    axes[2].set_yticks(y_pos)
    axes[2].set_yticklabels(pair_labels)
    axes[2].set_title("Games-Howell 95% CI Pairwise Differences", fontweight="bold")
    axes[2].set_xlabel("Mean Salary Difference (USD)")
    axes[2].xaxis.set_major_formatter(mticker.FuncFormatter(_currency_formatter))
    axes[2].tick_params(axis="x", rotation=20)

    fig.suptitle(
        "One-Way ANOVA & Post-Hoc Salary Comparison Across Education Levels (n = 324)",
        fontsize=13.5,
        fontweight="bold",
    )
    fig.tight_layout()
    p9 = figures_dir / "09_anova_education_distributions_ci.png"
    fig.savefig(p9, dpi=200, bbox_inches="tight")
    plt.close(fig)
    saved.append(p9)

    # Figure 10: Assumption Diagnostics (Residual Histogram, Q-Q Plot, Spread vs Mean, Group SDs)
    residuals = results["assumptions"]["residuals"]
    fitted = primary_df["Education Level"].map(
        dict(zip(desc["Group"], desc["Mean"]))
    ).astype(float).to_numpy()

    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5))

    sns.histplot(residuals, bins=20, kde=True, color="#1f6feb", ax=axes[0, 0])
    axes[0, 0].axvline(0, color="#d73a49", linestyle="--", linewidth=1.2)
    axes[0, 0].set_title("Distribution of Within-Group ANOVA Residuals", fontweight="bold")
    axes[0, 0].set_xlabel("Residual (Salary - Group Mean)")
    axes[0, 0].xaxis.set_major_formatter(mticker.FuncFormatter(_currency_formatter))

    (osm, osr), (slope, intercept, _r) = stats.probplot(residuals, dist="norm")
    axes[0, 1].scatter(osm, osr, alpha=0.65, s=25, color="#1f6feb")
    axes[0, 1].plot(osm, slope * osm + intercept, color="#d73a49", linewidth=2)
    axes[0, 1].set_title("Normal Q-Q Plot of ANOVA Residuals", fontweight="bold")
    axes[0, 1].set_xlabel("Theoretical Quantiles")
    axes[0, 1].set_ylabel("Ordered Residual Values (USD)")
    axes[0, 1].yaxis.set_major_formatter(mticker.FuncFormatter(_currency_formatter))

    # Recompute exact residuals aligned with primary_df row order
    aligned_res = primary_df["Salary"].to_numpy(dtype=float) - fitted
    axes[1, 0].scatter(fitted, aligned_res, alpha=0.5, s=30, color="#8957e5")
    axes[1, 0].axhline(0, color="#d73a49", linestyle="--", linewidth=1.2)
    axes[1, 0].set_title("Residuals vs. Group Fitted Means (Variance Check)", fontweight="bold")
    axes[1, 0].set_xlabel("Group Fitted Mean Salary (USD)")
    axes[1, 0].set_ylabel("Residual (USD)")
    axes[1, 0].xaxis.set_major_formatter(mticker.FuncFormatter(_currency_formatter))
    axes[1, 0].yaxis.set_major_formatter(mticker.FuncFormatter(_currency_formatter))

    sns.barplot(
        data=desc,
        x="Group",
        y="SD",
        hue="Group",
        palette=EDU_PALETTE,
        legend=False,
        ax=axes[1, 1],
    )
    axes[1, 1].set_title(
        f"Group Standard Deviations (Levene p = {results['assumptions']['levene_median_p']:.4f})",
        fontweight="bold",
    )
    axes[1, 1].set_xlabel("Education Level")
    axes[1, 1].set_ylabel("Salary Standard Deviation (USD)")
    axes[1, 1].yaxis.set_major_formatter(mticker.FuncFormatter(_currency_formatter))
    for p in axes[1, 1].patches:
        axes[1, 1].annotate(
            f"${p.get_height():,.0f}",
            (p.get_x() + p.get_width() / 2, p.get_height()),
            ha="center",
            va="bottom",
            fontsize=9.5,
        )

    fig.suptitle(
        "ANOVA Assumption Diagnostics: Normality & Homogeneity of Variances",
        fontsize=13.5,
        fontweight="bold",
    )
    fig.tight_layout()
    p10 = figures_dir / "10_anova_assumption_diagnostics.png"
    fig.savefig(p10, dpi=200, bbox_inches="tight")
    plt.close(fig)
    saved.append(p10)

    return saved


def run_statistical_pipeline(
    tables_dir: Path = TABLES_DIR,
    figures_dir: Path = FIGURES_DIR,
) -> dict[str, Any]:
    """Run full ANOVA + sensitivity statistical pipeline and export tables & figures."""
    tables_dir.mkdir(parents=True, exist_ok=True)
    primary_df, sensitivity_df = load_analysis_datasets()

    primary_results = run_full_statistical_suite(
        primary_df, dataset_label=f"Deduplicated (Primary, n={len(primary_df)})"
    )
    sensitivity_results = run_full_statistical_suite(
        sensitivity_df,
        dataset_label=f"With Duplicates (Sensitivity, n={len(sensitivity_df)})",
    )
    comparison_df = compare_dedup_vs_sensitivity(primary_results, sensitivity_results)

    # Save tables
    primary_results["descriptives"].to_csv(
        tables_dir / "anova_group_descriptives.csv", index=False
    )
    primary_results["assumptions"]["assumptions_table"].to_csv(
        tables_dir / "anova_assumptions.csv", index=False
    )
    primary_results["omnibus_table"].to_csv(
        tables_dir / "anova_omnibus_tests.csv", index=False
    )
    primary_results["tukey"].to_csv(
        tables_dir / "anova_posthoc_tukey.csv", index=False
    )
    primary_results["games_howell"].to_csv(
        tables_dir / "anova_posthoc_games_howell.csv", index=False
    )
    comparison_df.to_csv(
        tables_dir / "anova_sensitivity_comparison.csv", index=False
    )

    figures = generate_anova_figures(primary_df, primary_results, figures_dir=figures_dir)
    return {
        "primary": primary_results,
        "sensitivity": sensitivity_results,
        "comparison": comparison_df,
        "figures": figures,
    }


if __name__ == "__main__":
    out = run_statistical_pipeline()
    print("=== DESCRIPTIVES (PRIMARY n=324) ===")
    print(out["primary"]["descriptives"].to_string(index=False))
    print("\n=== ASSUMPTIONS (PRIMARY) ===")
    print(out["primary"]["assumptions"]["assumptions_table"].to_string(index=False))
    print("Recommended test:", out["primary"]["assumptions"]["recommended_test"])
    print("\n=== OMNIBUS COMPARISON (PRIMARY vs SENSITIVITY) ===")
    print(out["comparison"].to_string(index=False))
    print("\n=== TUKEY HSD (PRIMARY) ===")
    print(out["primary"]["tukey"].to_string(index=False))
    print("\n=== GAMES-HOWELL (PRIMARY) ===")
    print(out["primary"]["games_howell"].to_string(index=False))
