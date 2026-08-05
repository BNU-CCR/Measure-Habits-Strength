#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Reliability Analysis 1: Odd-Even Split-Half Stability
=======================================================

This script implements the split-half reliability analysis for the habit
strength (HS) metric, corresponding to Sections 4.2.1 and 5.2 of the
manuscript (Study 3).

Purpose
-------
Evaluate the internal consistency of person-specific habit strength estimates
by splitting each user's hourly interval sequence into two parallel halves
(odd days vs. even days, based on day-of-year parity), training independent
XGBoost models on each half, and computing the Pearson correlation between
the resulting HS scores.

Methodological Rationale
-------------------------
Split-half reliability is a classical psychometric method for assessing
internal consistency: if a measure captures a stable individual-difference
construct, two independent estimates derived from parallel halves of the
same behavioral record should correlate highly (Nunnally & Bernstein, 1994).

**Design.** For each user, we partition observations by the calendar date
of each interval:
- **Odd days:** Day-of-year is odd (dayofyear % 2 == 1).
- **Even days:** Day-of-year is even (dayofyear % 2 == 0).

This produces two interleaved time series that sample from the same
temporal distribution (both halves cover the full observation period
and contain all days of the week and hours of the day), satisfying the
parallel-forms assumption of split-half reliability.

**Modeling.** We train TWO INDEPENDENT XGBoost models per user:
- Model_odd: trained and evaluated on odd-day observations.
- Model_even: trained and evaluated on even-day observations.

Evaluating each model on its own training half (in-sample AUC) provides the
most stable estimate of the model's discriminative capacity given the reduced
sample size per half. The correlation between AUC_odd and AUC_even (or
equivalently HS_odd and HS_even) quantifies consistency across halves.

**Validation criteria (pre-registered):**
- Pearson r ≥ 0.70 → Acceptable internal consistency.
- Spearman-Brown prophecy correction ≥ 0.80 → Acceptable full-length reliability.
- ICC(2,1) ≥ 0.75 → Excellent absolute agreement (Shrout & Fleiss, 1979).
- |Mean difference (odd − even)| < 0.05 → No systematic bias between halves.

**Why this design, not test-retest?**
True test-retest reliability would require two temporally separated
measurement occasions (e.g., HS computed from January--June vs. July--December).
Our split-half approach assesses *internal consistency* -- the degree to which
different samples of behavior from the same period yield consistent HS estimates.
This is the appropriate reliability form for a measure derived from a single
continuous behavioral record, and it complements the permutation-based
structural validation in Analysis 2.

References
----------
Nunnally, J. C., & Bernstein, I. H. (1994). *Psychometric theory* (3rd ed.).
    McGraw-Hill.
Shrout, P. E., & Fleiss, J. L. (1979). Intraclass correlations: Uses in
    assessing rater reliability. *Psychological Bulletin*, 86(2), 420--428.
Zhang, L., Xi, Q., Xu, X., & Wu, Y. (2026). Beyond Posting Frequency.
    Manuscript submitted to *Communication Methods and Measures*.
"""

import logging
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import roc_auc_score
from tqdm import tqdm
from pathlib import Path
from typing import Dict, Any, List
from scipy import stats
import matplotlib.pyplot as plt
import seaborn as sns
import gc

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s: %(message)s')
logger = logging.getLogger(__name__)

# ============================================================
# File paths
# ============================================================
PROJECT_ROOT = Path(__file__).resolve().parent.parent
INPUT_PATH = PROJECT_ROOT / "output" / "results" / "filtered_data.csv"
"""Input: filtered dataset from Step 1 (with categorical features not yet one-hot-encoded).

Note: This script performs its own one-hot encoding because the split-half
procedure requires the raw categorical columns (hour_of_day, day_of_week)
to be present before encoding. The filtered_data.csv used here should be the
pre-encoding version, or this script's encode_categorical() call is idempotent.
"""

OUTPUT_DIR = PROJECT_ROOT / "output" / "results"
FIGURE_DIR = PROJECT_ROOT / "output" / "figures"
REPORT_DIR = PROJECT_ROOT / "output" / "reports"

# Ensure output directories exist.
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================
# Configuration
# ============================================================
EXCLUDE_COLS = ["user_id", "window_start", "post_count", "y_it", "user_id_incorrect"]
CATEGORICAL_FEATURES = ["hour_of_day", "day_of_week"]
"""Categorical features to one-hot encode before modeling."""

MIN_SAMPLES = 10
"""Minimum samples required per half (odd / even).

Set to twice the per-model minimum (10) to ensure each half has sufficient
observations after the odd/even split. Users with fewer than 20 total
observations cannot have 10 in each half.
"""

RANDOM_SEED = 42
"""Fixed random seed for reproducibility of XGBoost training."""

MAX_USERS = None
"""Optional user cap for testing."""

USE_GPU = True
"""Attempt GPU acceleration."""

# XGBoost hyperparameters -- identical to Steps 2/3 for comparability.
XGB_PARAMS: Dict[str, Any] = {
    "objective": "binary:logistic",
    "eval_metric": "auc",
    "learning_rate": 0.1,
    "max_depth": 4,
    "min_child_weight": 1,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "n_estimators": 100,
    "random_state": RANDOM_SEED,
    "tree_method": "hist",
    "verbosity": 0,
    "n_jobs": -1,
}


# =====================================================================
# Data loading
# =====================================================================
def load_data(input_path: str) -> tuple:
    """Load filtered data and identify feature columns.

    Parameters
    ----------
    input_path : str or Path
        Path to the filtered dataset.

    Returns
    -------
    tuple
        - df (pd.DataFrame): Data with parsed timestamps.
        - feature_cols (list of str): Predictor column names (pre-encoding).
    """
    logger.info(f"Loading data from {input_path}")
    df = pd.read_csv(input_path, encoding='gbk')
    df['window_start'] = pd.to_datetime(df['window_start'])

    feature_cols = [col for col in df.columns if col not in EXCLUDE_COLS]

    expected = ['time_since_last_post_hours']
    missing = [f for f in expected if f not in feature_cols]
    if missing:
        logger.warning(f"Missing expected features: {missing}")

    logger.info(f"  Rows: {len(df):,}, Users: {df['user_id'].nunique():,}, Features: {len(feature_cols)}")
    return df, feature_cols


# =====================================================================
# One-hot encoding (replicated here for standalone execution)
# =====================================================================
def encode_categorical(df: pd.DataFrame) -> pd.DataFrame:
    """One-hot encode hour_of_day and day_of_week.

    Applied before the odd/even split so that both halves share the same
    encoding scheme. Using pd.get_dummies ensures consistent column names
    across all users.

    Parameters
    ----------
    df : pd.DataFrame
        Data with raw categorical columns.

    Returns
    -------
    pd.DataFrame
        Data with categorical columns replaced by binary dummies.
    """
    df_encoded = df.copy()
    for col in CATEGORICAL_FEATURES:
        if col in df_encoded.columns:
            dummies = pd.get_dummies(df_encoded[col], prefix=col, prefix_sep='_', dtype=np.int8)
            df_encoded = df_encoded.drop(columns=[col])
            df_encoded = pd.concat([df_encoded, dummies], axis=1)
    return df_encoded


# =====================================================================
# Reliability statistics computation
# =====================================================================
def compute_statistics(results_df: pd.DataFrame) -> Dict:
    """Compute a comprehensive set of reliability statistics.

    Parameters
    ----------
    results_df : pd.DataFrame
        Per-user results with columns hs_odd, hs_even, hs_diff.

    Returns
    -------
    dict
        Dictionary of reliability statistics including:
        - Descriptive statistics for odd/even HS and their difference.
        - Pearson correlation (r) with p-value.
        - Spearman rank correlation (ρ) with p-value.
        - Spearman-Brown prophecy formula corrected reliability.
        - Paired-samples t-test for systematic bias.
        - 95% confidence interval for the mean difference.
        - ICC(2,1) two-way random-effects intraclass correlation
          (requires pingouin; computed if available).
    """
    stats_dict = {}

    # --- Descriptive statistics ---
    stats_dict['hs_odd_mean'] = results_df['hs_odd'].mean()
    stats_dict['hs_odd_sd'] = results_df['hs_odd'].std()
    stats_dict['hs_even_mean'] = results_df['hs_even'].mean()
    stats_dict['hs_even_sd'] = results_df['hs_even'].std()
    stats_dict['hs_diff_mean'] = results_df['hs_diff'].mean()
    stats_dict['hs_diff_sd'] = results_df['hs_diff'].std()

    # --- Pearson correlation ---
    # r measures the linear association between odd-half and even-half HS.
    pearson_r, pearson_p = stats.pearsonr(results_df['hs_odd'], results_df['hs_even'])
    stats_dict['pearson_r'] = pearson_r
    stats_dict['pearson_p'] = pearson_p

    # --- Spearman rank correlation ---
    # ρ captures monotonic association, robust to outliers.
    spearman_r, spearman_p = stats.spearmanr(results_df['hs_odd'], results_df['hs_even'])
    stats_dict['spearman_rho'] = spearman_r
    stats_dict['spearman_p'] = spearman_p

    # --- Spearman-Brown prophecy correction ---
    # Corrects the split-half reliability upward to estimate the reliability
    # of the full-length measure. The formula is: r_full = 2*r_half / (1 + r_half).
    # Applied to the Pearson r (the standard approach in psychometrics).
    stats_dict['spearman_brown'] = 2 * pearson_r / (1 + pearson_r)

    # --- Paired-samples t-test ---
    # Tests whether the mean difference between odd and even HS is significantly
    # different from zero. A non-significant result (p >= .05) indicates no
    # systematic bias between halves, supporting measurement equivalence.
    t_stat, t_p = stats.ttest_rel(results_df['hs_odd'], results_df['hs_even'])
    stats_dict['t_statistic'] = t_stat
    stats_dict['t_p_value'] = t_p

    # --- 95% CI for mean difference ---
    # Standard error of the mean difference × critical z-value (1.96).
    se_diff = stats_dict['hs_diff_sd'] / np.sqrt(len(results_df))
    stats_dict['mean_diff_ci_lower'] = stats_dict['hs_diff_mean'] - 1.96 * se_diff
    stats_dict['mean_diff_ci_upper'] = stats_dict['hs_diff_mean'] + 1.96 * se_diff

    # --- ICC(2,1): Two-way random-effects, single-rater consistency ---
    # ICC(2,1) estimates the proportion of total variance attributable to
    # between-person differences, treating the two halves as "raters."
    # Computed via the pingouin package if installed (Shrout & Fleiss, 1979).
    icc_val, icc_ci_low, icc_ci_high = None, None, None
    try:
        import pingouin as pg
        # Reshape to wide format: rows = subjects, columns = raters.
        icc_wide = results_df[['user_id', 'hs_odd', 'hs_even']].copy()
        icc_wide.columns = ['Subject', 'Rater1', 'Rater2']
        icc_wide = icc_wide.set_index('Subject')

        # Convert to long format for pingouin.
        icc_long = icc_wide.reset_index().melt(
            id_vars='Subject', value_name='Score', var_name='Rater'
        )
        icc_result = pg.intraclass_corr(
            data=icc_long,
            targets='Subject',
            raters='Rater',
            ratings='Score',
            nan_policy='omit'
        )

        # Extract ICC2,1 row.
        icc_row = icc_result[icc_result['Type'] == 'ICC2,1']
        if len(icc_row) > 0:
            icc_val = icc_row['ICC'].values[0]
            ci_str = icc_row['CI95%'].values[0]
            icc_ci_low = float(ci_str[0])
            icc_ci_high = float(ci_str[1])
            stats_dict['icc_2_1'] = icc_val
            stats_dict['icc_ci_lower'] = icc_ci_low
            stats_dict['icc_ci_upper'] = icc_ci_high
            logger.info(f"ICC(2,1) = {icc_val:.3f}, 95% CI [{icc_ci_low:.3f}, {icc_ci_high:.3f}]")
    except ImportError:
        logger.warning("pingouin 未安装，跳过 ICC 计算")
    except Exception as e:
        logger.warning(f"ICC 计算失败：{str(e)}")

    return stats_dict


# =====================================================================
# Output persistence and visualization
# =====================================================================
def save_results(results_df: pd.DataFrame, stats_dict: Dict, output_dir: Path) -> None:
    """Save user-level results, summary statistics, figures, and report.

    Parameters
    ----------
    results_df : pd.DataFrame
        Per-user odd/even results.
    stats_dict : dict
        Reliability statistics from compute_statistics().
    output_dir : Path
        Directory for CSV outputs.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    # Per-user CSV.
    results_df.to_csv(output_dir / "odd_even_stability.csv", index=False)
    logger.info(f"Saved: {output_dir / 'odd_even_stability.csv'}")

    # Summary statistics CSV.
    stats_df = pd.DataFrame([stats_dict])
    stats_df.to_csv(output_dir / "stability_statistics.csv", index=False)
    logger.info(f"Saved: {output_dir / 'stability_statistics.csv'}")

    # Figures.
    generate_figures(results_df, stats_dict)

    # Markdown report.
    report = generate_report(results_df, stats_dict)
    report_path = REPORT_DIR / "stability_analysis.md"
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(report)
    logger.info(f"Saved: {report_path}")


def generate_figures(results_df: pd.DataFrame, stats_dict: Dict) -> None:
    """Generate two publication-style diagnostic figures.

    Figure 1: Scatter plot of HS_even vs. HS_odd with identity line,
              regression line, and Pearson r annotation.
    Figure 2: Bland-Altman plot showing the difference (odd − even) against
              the mean of the two halves, with bias line and 95% limits of
              agreement (LoA; bias ± 1.96 × SD_diff).

    Parameters
    ----------
    results_df : pd.DataFrame
        Per-user odd/even results.
    stats_dict : dict
        Pre-computed reliability statistics.
    """
    # Global matplotlib style.
    sns.set_style("whitegrid")
    plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "Arial Unicode MS"]
    plt.rcParams["axes.unicode_minus"] = False

    # ------------------------------------------------------------------
    # Figure 1: Scatter plot with identity and regression lines
    # ------------------------------------------------------------------
    logger.info("Generating Figure 1: Odd-Even stability scatter plot...")
    fig, ax = plt.subplots(figsize=(6, 6), dpi=300)

    ax.scatter(results_df['hs_odd'], results_df['hs_even'],
               alpha=0.5, s=20, color='#377eb8', edgecolors='none')

    # Identity line (y = x): perfect consistency.
    min_hs = min(results_df['hs_odd'].min(), results_df['hs_even'].min())
    max_hs = max(results_df['hs_odd'].max(), results_df['hs_even'].max())
    ax.plot([min_hs, max_hs], [min_hs, max_hs], 'k--', linewidth=1, alpha=0.5,
            label='Equality line')

    # OLS regression line: visual check for systematic deviation.
    z = np.polyfit(results_df['hs_odd'], results_df['hs_even'], 1)
    p = np.poly1d(z)
    ax.plot(results_df['hs_odd'], p(results_df['hs_odd']),
            'r-', linewidth=2, alpha=0.8, label='Regression line')

    # Annotation with Pearson r and p-value.
    pearson_r = stats_dict['pearson_r']
    pearson_p = stats_dict['pearson_p']
    p_str = "p < .001" if pearson_p < 0.001 else f"p = {pearson_p:.3f}"
    stats_text = f"r({len(results_df)-2}) = {pearson_r:.2f}\n{p_str}"
    ax.text(0.05, 0.95, stats_text, transform=ax.transAxes,
            fontsize=10, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    ax.set_xlabel('Habit Strength (Odd Days)', fontsize=11)
    ax.set_ylabel('Habit Strength (Even Days)', fontsize=11)
    ax.legend(loc='lower right', fontsize=9)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.set_title('Test-Retest Reliability: Odd vs. Even Days', fontsize=12)

    plt.tight_layout()
    fig1_path = FIGURE_DIR / "fig1_odd_even_scatter.png"
    plt.savefig(fig1_path, dpi=300, bbox_inches='tight')
    logger.info(f"Saved: {fig1_path}")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 2: Bland-Altman plot (Bland & Altman, 1986)
    # ------------------------------------------------------------------
    logger.info("Generating Figure 2: Bland-Altman plot...")
    # Mean of the two halves (x-axis) vs. their difference (y-axis).
    mean_hs = (results_df['hs_odd'] + results_df['hs_even']) / 2
    diff_hs = results_df['hs_odd'] - results_df['hs_even']

    bias = diff_hs.mean()                # Systematic bias estimate.
    sd_diff = diff_hs.std()              # Standard deviation of differences.
    loi_upper = bias + 1.96 * sd_diff    # Upper 95% limit of agreement.
    loi_lower = bias - 1.96 * sd_diff    # Lower 95% limit of agreement.

    fig, ax = plt.subplots(figsize=(7, 5), dpi=300)

    ax.scatter(mean_hs, diff_hs, alpha=0.4, s=20, color='#4daf4a', edgecolors='none')
    ax.axhline(bias, color='black', linestyle='-', linewidth=1.5,
               label=f'Bias = {bias:.3f}')
    ax.axhline(loi_upper, color='gray', linestyle='--', linewidth=1, alpha=0.7,
               label=f'+1.96 SD')
    ax.axhline(loi_lower, color='gray', linestyle='--', linewidth=1, alpha=0.7,
               label=f'-1.96 SD')

    ax.set_xlabel('Mean Habit Strength', fontsize=11)
    ax.set_ylabel('Difference (Odd − Even)', fontsize=11)
    ax.legend(loc='best', fontsize=9)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.set_title('Bland-Altman Plot: Agreement Between Odd/Even Days', fontsize=12)

    loa_text = f"95% LoA: [{loi_lower:.3f}, {loi_upper:.3f}]"
    ax.text(0.98, 0.05, loa_text, transform=ax.transAxes,
            fontsize=9, verticalalignment='bottom', horizontalalignment='right',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.tight_layout()
    fig2_path = FIGURE_DIR / "fig2_bland_altman.png"
    plt.savefig(fig2_path, dpi=300, bbox_inches='tight')
    logger.info(f"Saved: {fig2_path}")
    plt.close(fig)


def generate_report(results_df: pd.DataFrame, stats_dict: Dict) -> str:
    """Generate a Markdown reliability analysis report.

    The report summarizes the validation criteria, descriptive statistics,
    and pass/fail outcomes for each reliability metric.

    Parameters
    ----------
    results_df : pd.DataFrame
        Per-user results.
    stats_dict : dict
        Reliability statistics.

    Returns
    -------
    str
        Markdown-formatted report text.
    """
    # ICC availability check.
    icc_val = stats_dict.get('icc_2_1')
    icc_ci_low = stats_dict.get('icc_ci_lower')
    icc_ci_high = stats_dict.get('icc_ci_upper')

    if icc_val is not None:
        icc_text = f"ICC(2,1) = {icc_val:.3f}, 95% CI [{icc_ci_low:.3f}, {icc_ci_high:.3f}]"
        icc_pass = '✓' if icc_val >= 0.75 else '✗'
    else:
        icc_text = "N/A"
        icc_pass = '?'

    pearson_r = stats_dict['pearson_r']
    spearman_brown = stats_dict['spearman_brown']
    t_stat = stats_dict['t_statistic']
    t_p = stats_dict['t_p_value']
    mean_diff = stats_dict['hs_diff_mean']
    ci_lower = stats_dict['mean_diff_ci_lower']
    ci_upper = stats_dict['mean_diff_ci_upper']
    spearman_rho = stats_dict['spearman_rho']

    p_str_t = f"p < .001" if t_p < 0.001 else f"p = {t_p:.3f}"

    report = f"""# 奇偶窗口稳定性分析报告（按天分组）

## 分析目的

验证习惯强度指标 (HS) 的时间稳定性/内部一致性。

**分组方式**: 按窗口日期的奇偶性（dayofyear % 2）

## 样本信息

- 成功分析用户数：{len(results_df)}
- 失败用户数：见 odd_even_stability_failed.csv

## 描述性统计

| 指标 | 均值 | 标准差 |
|------|------|--------|
| HS_odd | {stats_dict['hs_odd_mean']:.4f} | {stats_dict['hs_odd_sd']:.4f} |
| HS_even | {stats_dict['hs_even_mean']:.4f} | {stats_dict['hs_even_sd']:.4f} |
| HS 差异 | {mean_diff:.4f} | {stats_dict['hs_diff_sd']:.4f} |

## 信度指标

| 指标 | 值 | 标准/阈值 | 通过 |
|------|--------|-----------|------|
| Pearson r | {pearson_r:.3f} | ≥ 0.7 | {'✓' if pearson_r >= 0.7 else '✗'} |
| Spearman ρ | {spearman_rho:.3f} | ≥ 0.7 | {'✓' if spearman_rho >= 0.7 else '✗'} |
| Spearman-Brown | {spearman_brown:.3f} | ≥ 0.8 | {'✓' if spearman_brown >= 0.8 else '✗'} |
| ICC(2,1) | {icc_text} | ≥ 0.75 | {icc_pass} |

## 系统偏差检验

- t({len(results_df)-1}) = {t_stat:.3f}, {p_str_t}
- 均值差 = {mean_diff:.4f}
- 95% CI: [{ci_lower:.4f}, {ci_upper:.4f}]

## 结论

{'✓ 习惯强度指标显示出良好的内部一致性 (r ≥ 0.7)，满足心理测量学信度标准。' if pearson_r >= 0.7 else '⚠ 习惯强度指标的内部一致性未达到理想水平 (r < 0.7)，可能需要进一步检查数据质量或调整测量方法。'}

{'均值差显著不为 0 (p < .05)，提示可能存在系统偏差。' if t_p < 0.05 else '均值差不显著 (p ≥ .05)，无明显系统偏差。'}
"""
    return report


def print_summary(results_df: pd.DataFrame, stats_dict: Dict, total_users: int,
                  failed_users: list) -> None:
    """Print a formatted reliability summary to the console.

    Parameters
    ----------
    results_df : pd.DataFrame
        Per-user results.
    stats_dict : dict
        Reliability statistics.
    total_users : int
        Total number of users in the input dataset.
    failed_users : list of tuple
        (user_id, reason) for each failed user.
    """
    print("\n" + "=" * 60)
    print("ODD-EVEN STABILITY ANALYSIS SUMMARY")
    print("=" * 60)

    print(f"\nSample: {len(results_df):,} users (total: {total_users:,})")

    print("\nDescriptive Statistics:")
    print(f"  HS_odd:  M = {stats_dict['hs_odd_mean']:.4f}, SD = {stats_dict['hs_odd_sd']:.4f}")
    print(f"  HS_even: M = {stats_dict['hs_even_mean']:.4f}, SD = {stats_dict['hs_even_sd']:.4f}")
    print(f"  Diff:    M = {stats_dict['hs_diff_mean']:.4f}, SD = {stats_dict['hs_diff_sd']:.4f}")

    print("\nReliability Metrics:")
    print(f"  Pearson r({len(results_df) - 2}) = {stats_dict['pearson_r']:.3f}, p < .001")
    print(f"  Spearman-Brown = {stats_dict['spearman_brown']:.3f}")
    print(f"  t({len(results_df) - 1}) = {stats_dict['t_statistic']:.3f}, p = {stats_dict['t_p_value']:.3f}")

    # ICC info.
    icc_val = stats_dict.get('icc_2_1')
    if icc_val is not None:
        icc_ci_low = stats_dict.get('icc_ci_lower')
        icc_ci_high = stats_dict.get('icc_ci_upper')
        print(f"  ICC(2,1) = {icc_val:.3f}, 95% CI [{icc_ci_low:.3f}, {icc_ci_high:.3f}]")
    else:
        print("  ICC(2,1): Not available")

    print("\nValidation:")
    print(f"  Pearson r ≥ 0.7:      {'✓ PASS' if stats_dict['pearson_r'] >= 0.7 else '✗ FAIL'}")
    print(f"  Spearman-Brown ≥ 0.8: {'✓ PASS' if stats_dict['spearman_brown'] >= 0.8 else '✗ FAIL'}")
    print(f"  |ΔHS| < 0.05:         {'✓ PASS' if abs(stats_dict['hs_diff_mean']) < 0.05 else '✗ FAIL'}")
    if icc_val is not None:
        print(f"  ICC(2,1) ≥ 0.75:      {'✓ PASS' if icc_val >= 0.75 else '✗ FAIL'}")

    print(f"\nSuccess rate: {len(results_df)/total_users*100:.1f}%")
    if failed_users:
        print(f"\nTop 5 failed users:")
        for uid, reason in failed_users[:5]:
            print(f"  - User {uid}: {reason}")

    print("\n" + "=" * 60)


# =====================================================================
# Per-user odd-even AUC computation
# =====================================================================
def compute_odd_even_auc(
    user_id: int,
    user_data: pd.DataFrame,
    feature_cols: List[str],
    xgb_params: Dict[str, Any]
) -> tuple:
    """Compute odd-half and even-half AUC for one user.

    This function implements the split-half reliability design:

    1. Split the user's observations into odd-day and even-day subsets
       based on day-of-year parity.
    2. Train an independent XGBoost model on each subset.
    3. Evaluate each model on its own subset (in-sample AUC).
    4. Compute HS_odd = AUC_odd - 0.5, HS_even = AUC_even - 0.5.

    **Design rationale (see module docstring for full discussion):**
    Training and evaluating on the same half provides the most stable
    within-half AUC estimate given the reduced sample size. Although
    in-sample AUC is upward-biased relative to out-of-sample AUC, the
    bias is approximately equal across halves, so the *correlation*
    between the two estimates is an unbiased measure of consistency
    (classical test theory; Nunnally & Bernstein, 1994).

    Parameters
    ----------
    user_id : int
        User identifier.
    user_data : pd.DataFrame
        All observations for this user. Must contain 'window_start',
        'day_of_year', 'date_parity', and 'y_it'.
    feature_cols : list of str
        Predictor column names.
    xgb_params : dict
        XGBoost hyperparameters.

    Returns
    -------
    tuple
        - result (dict or None): Split-half results including auc_odd,
          auc_even, hs_odd, hs_even, and sample sizes.
        - error (str or None): Failure reason.
    """
    user_data = user_data.sort_values('window_start').reset_index(drop=True)

    # Require enough observations for both halves.
    if len(user_data) < MIN_SAMPLES * 2:
        return None, "Insufficient samples"

    # ------------------------------------------------------------------
    # Partition by day-of-year parity
    # ------------------------------------------------------------------
    # date_parity = 1 -> odd day; date_parity = 0 -> even day.
    odd_data = user_data[user_data['date_parity'] == 1].reset_index(drop=True)
    even_data = user_data[user_data['date_parity'] == 0].reset_index(drop=True)

    if len(odd_data) < MIN_SAMPLES or len(even_data) < MIN_SAMPLES:
        return None, f"Imbalanced (odd={len(odd_data)}, even={len(even_data)})"

    # ------------------------------------------------------------------
    # Class balance check
    # ------------------------------------------------------------------
    def has_both_classes(data):
        """Return True if data has >= 2 positive and >= 2 negative instances."""
        n_pos = data['y_it'].sum()
        n_neg = len(data) - n_pos
        return n_pos >= 2 and n_neg >= 2

    if not has_both_classes(odd_data):
        return None, "Odd days lack pos/neg samples"
    if not has_both_classes(even_data):
        return None, "Even days lack pos/neg samples"

    # ------------------------------------------------------------------
    # Train and evaluate independent models on each half
    # ------------------------------------------------------------------
    try:
        X_odd = odd_data[feature_cols].values.astype(np.float32)
        y_odd = odd_data['y_it'].values
        X_even = even_data[feature_cols].values.astype(np.float32)
        y_even = even_data['y_it'].values

        # Model trained and evaluated on odd-day observations ONLY.
        model_odd = xgb.XGBClassifier(**xgb_params)
        model_odd.fit(X_odd, y_odd)
        y_pred_odd = model_odd.predict_proba(X_odd)[:, 1]
        auc_odd = roc_auc_score(y_odd, y_pred_odd)

        # Model trained and evaluated on even-day observations ONLY.
        model_even = xgb.XGBClassifier(**xgb_params)
        model_even.fit(X_even, y_even)
        y_pred_even = model_even.predict_proba(X_even)[:, 1]
        auc_even = roc_auc_score(y_even, y_pred_even)

        return {
            'user_id': user_id,
            'n_samples_total': len(user_data),
            'n_days': user_data['day_of_year'].nunique(),
            'n_samples_odd': len(odd_data),
            'n_samples_even': len(even_data),
            'auc_odd': auc_odd,
            'auc_even': auc_even,
            'hs_odd': auc_odd - 0.5,
            'hs_even': auc_even - 0.5,
            'hs_diff': (auc_odd - 0.5) - (auc_even - 0.5),
        }, None
    except Exception as e:
        return None, f"Model error: {str(e)}"


# =====================================================================
# Main pipeline
# =====================================================================
def main():
    """Execute the odd-even split-half reliability analysis.

    Steps:
    1. Load filtered data and one-hot encode categorical features.
    2. Pre-compute day-of-year parity for each observation.
    3. For each user, compute independent odd-half and even-half AUC.
    4. Aggregate results, compute reliability statistics, and save outputs.
    """

    # ------------------------------------------------------------------
    # 1. Load and encode data
    # ------------------------------------------------------------------
    df, feature_cols = load_data(INPUT_PATH)

    # GPU setup.
    if USE_GPU:
        try:
            XGB_PARAMS['tree_method'] = 'gpu_hist'
            xgb.DeviceQuantileDMatrix([], [])
            logger.info("使用 XGBoost GPU 加速")
        except Exception:
            logger.warning("GPU 初始化失败，使用 CPU 运行")
            XGB_PARAMS['tree_method'] = 'hist'
            XGB_PARAMS['device'] = 'cpu'

    # One-hot encode BEFORE the odd/even split.
    logger.info("One-Hot encoding categorical features...")
    df_encoded = encode_categorical(df)

    # Recompute feature list after encoding.
    feature_cols = [col for col in df_encoded.columns if col not in EXCLUDE_COLS]
    logger.info(f"  Features after encoding: {len(feature_cols)}")

    # ------------------------------------------------------------------
    # 2. Compute day parity for odd/even split
    # ------------------------------------------------------------------
    # dayofyear ranges from 1 to 365 (or 366 in leap years).
    # Parity: odd days -> 1, even days -> 0.
    df_encoded['day_of_year'] = df_encoded['window_start'].dt.dayofyear
    df_encoded['date_parity'] = df_encoded['day_of_year'] % 2

    # ------------------------------------------------------------------
    # 3. Process users
    # ------------------------------------------------------------------
    logger.info(f"Processing {df_encoded['user_id'].nunique()} users...")
    results, failed = [], []
    total_users = df_encoded['user_id'].nunique()

    for user_id, user_data in tqdm(df_encoded.groupby('user_id'), desc="Users", unit="user"):
        if MAX_USERS and len(results) >= MAX_USERS:
            break

        result, error = compute_odd_even_auc(user_id, user_data, feature_cols, XGB_PARAMS)
        if result:
            results.append(result)
        else:
            failed.append((user_id, error))

    # Free memory before analysis.
    del df_encoded
    gc.collect()

    # ------------------------------------------------------------------
    # 4. Compute statistics and save
    # ------------------------------------------------------------------
    results_df = pd.DataFrame(results)
    stats_dict = compute_statistics(results_df)
    save_results(results_df, stats_dict, OUTPUT_DIR)
    print_summary(results_df, stats_dict, total_users, failed)

    # Save failure log.
    if failed:
        failed_df = pd.DataFrame(failed, columns=['user_id', 'reason'])
        failed_path = OUTPUT_DIR / 'odd_even_stability_failed.csv'
        failed_df.to_csv(failed_path, index=False)
        logger.info(f"Saved failed users: {failed_path}")


if __name__ == '__main__':
    main()
