#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Step 4: Sample Descriptives and User-Level Statistics
=======================================================

This script computes descriptive statistics and demographic summaries for
the analytic sample, corresponding to Section 4.1.1 of the manuscript.

Purpose
-------
Produce a comprehensive statistical profile of the final analytic sample,
including: (a) overall sample size and gender composition; (b) habit
strength and AUC distributions; (c) group composition by HS tertile;
(d) gender distribution across habit-strength groups; and (e) posting
frequency and observation-span statistics.

The output is written both as a structured Excel workbook (7 sheets) for
manual inspection and as a CSV summary for programmatic use.

References
----------
Zhang, L., Xi, Q., Xu, X., & Wu, Y. (2026). Beyond Posting Frequency.
    Manuscript submitted to *Communication Methods and Measures*.
"""

import logging
import pandas as pd
import numpy as np
from pathlib import Path

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)

# ============================================================
# File paths
# ============================================================
PROJECT_ROOT = Path(__file__).resolve().parent.parent
HABIT_STRENGTH_PATH = PROJECT_ROOT / "output" / "results" / "habit_strength.csv"
"""Input: habit strength scores from Step 2 or Step 3.

Expected columns: user_id, auc, habit_strength, posting_frequency,
time_span_days, group (low/medium/high).
"""

USER_REG_PATH = PROJECT_ROOT / "data" / "user_registration.csv"
"""Input: user registration and demographic data.

Expected columns: user_id, gender, registration_date.
"""

OUTPUT_PATH = PROJECT_ROOT / "output" / "results" / "user_statistics.csv"
"""CSV summary of all computed statistics."""

OUTPUT_DIR = PROJECT_ROOT / "output" / "results"
"""Directory for the Excel workbook output."""

# ============================================================
# Configuration
# ============================================================
GROUP_ORDER = ['low', 'medium', 'high']
"""Canonical ordering of habit strength groups for tabular display."""


# =====================================================================
# Data loading
# =====================================================================
def load_data() -> tuple:
    """Load habit strength scores and user registration demographics.

    Returns
    -------
    tuple
        - hs_df (pd.DataFrame): Habit strength per user.
        - reg_df (pd.DataFrame): User registration records.
    """
    logger.info(f"Loading habit strength data from {HABIT_STRENGTH_PATH}")
    hs_df = pd.read_csv(HABIT_STRENGTH_PATH)

    logger.info(f"Loading user registration data from {USER_REG_PATH}")
    reg_df = pd.read_csv(USER_REG_PATH, encoding='gbk')

    return hs_df, reg_df


# =====================================================================
# Statistics computation
# =====================================================================
def compute_statistics(hs_df: pd.DataFrame, reg_df: pd.DataFrame) -> dict:
    """Compute all sample-level descriptive statistics.

    Parameters
    ----------
    hs_df : pd.DataFrame
        Habit strength per user (output of Step 2 or Step 3).
    reg_df : pd.DataFrame
        User registration data with demographics.

    Returns
    -------
    dict
        Nested dictionary of all computed statistics.
    """
    stats = {}

    # ------------------------------------------------------------------
    # Sample size
    # ------------------------------------------------------------------
    stats['total_users'] = len(hs_df)

    # ------------------------------------------------------------------
    # Gender composition (Section 4.1.1: Sample Characteristics)
    # ------------------------------------------------------------------
    # Merge habit strength with gender info.
    merged = hs_df.merge(reg_df[['user_id', 'gender']], on='user_id', how='left')

    gender_counts = merged['gender'].value_counts()
    stats['female_count'] = int(gender_counts.get('f', 0))
    stats['male_count'] = int(gender_counts.get('m', 0))
    stats['female_pct'] = stats['female_count'] / stats['total_users'] * 100
    stats['male_pct'] = stats['male_count'] / stats['total_users'] * 100

    # ------------------------------------------------------------------
    # Habit strength distribution
    # ------------------------------------------------------------------
    # HS is defined as AUC - 0.5 (see Sections 3.1 and 4.1.5).
    # Theoretical range: [-0.5, 0.5], but empirical values cluster
    # in [0, ~0.4] since models rarely perform worse than chance.
    stats['habit_strength_mean'] = hs_df['habit_strength'].mean()
    stats['habit_strength_sd'] = hs_df['habit_strength'].std()
    stats['habit_strength_min'] = hs_df['habit_strength'].min()
    stats['habit_strength_max'] = hs_df['habit_strength'].max()
    stats['habit_strength_median'] = hs_df['habit_strength'].median()

    # ------------------------------------------------------------------
    # AUC distribution
    # ------------------------------------------------------------------
    # Raw AUC values range from 0 to 1. Expected to center around
    # 0.65--0.75 for typical users, indicating moderate contextual
    # predictability of posting behavior.
    stats['auc_mean'] = hs_df['auc'].mean()
    stats['auc_sd'] = hs_df['auc'].std()
    stats['auc_min'] = hs_df['auc'].min()
    stats['auc_max'] = hs_df['auc'].max()
    stats['auc_median'] = hs_df['auc'].median()

    # ------------------------------------------------------------------
    # Group distribution (tertiles based on HS quartiles)
    # ------------------------------------------------------------------
    group_counts = hs_df['group'].value_counts()
    stats['low_group_count'] = int(group_counts.get('low', 0))
    stats['medium_group_count'] = int(group_counts.get('medium', 0))
    stats['high_group_count'] = int(group_counts.get('high', 0))
    stats['low_group_pct'] = stats['low_group_count'] / stats['total_users'] * 100
    stats['medium_group_pct'] = stats['medium_group_count'] / stats['total_users'] * 100
    stats['high_group_pct'] = stats['high_group_count'] / stats['total_users'] * 100

    # Group thresholds: 25th and 75th percentiles of the HS distribution.
    q1, q3 = hs_df['habit_strength'].quantile(0.25), hs_df['habit_strength'].quantile(0.75)
    stats['q1_threshold'] = q1
    stats['q3_threshold'] = q3

    # ------------------------------------------------------------------
    # Gender × Habit Strength Group cross-tabulation
    # ------------------------------------------------------------------
    # Examines whether habit strength differs systematically by gender.
    gender_by_group = merged.groupby(['group', 'gender']).size().unstack(fill_value=0)
    if 'low' in gender_by_group.index:
        stats['female_in_low'] = int(gender_by_group.loc['low', 'f']) if 'f' in gender_by_group.columns else 0
        stats['female_in_medium'] = int(gender_by_group.loc['medium', 'f']) if 'f' in gender_by_group.columns else 0
        stats['female_in_high'] = int(gender_by_group.loc['high', 'f']) if 'f' in gender_by_group.columns else 0
        stats['male_in_low'] = int(gender_by_group.loc['low', 'm']) if 'm' in gender_by_group.columns else 0
        stats['male_in_medium'] = int(gender_by_group.loc['medium', 'm']) if 'm' in gender_by_group.columns else 0
        stats['male_in_high'] = int(gender_by_group.loc['high', 'm']) if 'm' in gender_by_group.columns else 0
    else:
        for k in ['female_in_low', 'female_in_medium', 'female_in_high',
                   'male_in_low', 'male_in_medium', 'male_in_high']:
            stats[k] = 0

    # ------------------------------------------------------------------
    # Posting behavior statistics
    # ------------------------------------------------------------------
    # posting_frequency is the proportion of intervals with y=1.
    stats['posting_freq_mean'] = hs_df['posting_frequency'].mean()
    stats['posting_freq_sd'] = hs_df['posting_frequency'].std()

    # Observation span in days.
    stats['time_span_days_mean'] = hs_df['time_span_days'].mean()
    stats['time_span_days_sd'] = hs_df['time_span_days'].std()

    return stats, merged


# =====================================================================
# Output persistence
# =====================================================================
def save_results(stats: dict, merged_df: pd.DataFrame) -> None:
    """Save statistics to a structured Excel workbook and a summary CSV.

    The Excel workbook contains 7 sheets:
    1. Sample_Overview -- N, gender counts, gender percentages.
    2. Habit_Strength -- Mean, SD, range, quartiles.
    3. AUC_Statistics -- Mean, SD, range.
    4. Group_Distribution -- Low/medium/high counts and percentages.
    5. Gender_by_Group -- Cross-tabulation.
    6. Additional_Stats -- Posting frequency and time span descriptives.
    7. Full_Data -- The complete merged user-level dataset.

    Parameters
    ----------
    stats : dict
        Computed statistics.
    merged_df : pd.DataFrame
        Full merged dataset (habit strength + demographics).
    """
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Excel workbook with multiple sheets for manual inspection.
    excel_path = OUTPUT_DIR / "user_statistics.xlsx"

    with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
        # Sheet 1: Sample overview.
        sample_data = {
            'Statistic': [
                'Total Users',
                'Female (count)', 'Male (count)',
                'Female (%)', 'Male (%)',
            ],
            'Value': [
                stats['total_users'],
                stats['female_count'], stats['male_count'],
                f"{stats['female_pct']:.2f}", f"{stats['male_pct']:.2f}",
            ]
        }
        pd.DataFrame(sample_data).to_excel(writer, sheet_name='01_Sample_Overview', index=False)

        # Sheet 2: Habit strength distribution.
        hs_data = {
            'Statistic': ['Mean', 'SD', 'Min', 'Max', 'Median', 'Q1 (25%)', 'Q3 (75%)'],
            'Value': [
                f"{stats['habit_strength_mean']:.4f}",
                f"{stats['habit_strength_sd']:.4f}",
                f"{stats['habit_strength_min']:.4f}",
                f"{stats['habit_strength_max']:.4f}",
                f"{stats['habit_strength_median']:.4f}",
                f"{stats['q1_threshold']:.4f}",
                f"{stats['q3_threshold']:.4f}",
            ]
        }
        pd.DataFrame(hs_data).to_excel(writer, sheet_name='02_Habit_Strength', index=False)

        # Sheet 3: AUC distribution.
        auc_data = {
            'Statistic': ['Mean', 'SD', 'Min', 'Max', 'Median'],
            'Value': [
                f"{stats['auc_mean']:.4f}",
                f"{stats['auc_sd']:.4f}",
                f"{stats['auc_min']:.4f}",
                f"{stats['auc_max']:.4f}",
                f"{stats['auc_median']:.4f}",
            ]
        }
        pd.DataFrame(auc_data).to_excel(writer, sheet_name='03_AUC_Statistics', index=False)

        # Sheet 4: HS group distribution.
        group_data = {
            'Group': ['Low', 'Medium', 'High'],
            'Count': [
                stats['low_group_count'],
                stats['medium_group_count'],
                stats['high_group_count'],
            ],
            'Percentage': [
                f"{stats['low_group_pct']:.2f}",
                f"{stats['medium_group_pct']:.2f}",
                f"{stats['high_group_pct']:.2f}",
            ]
        }
        pd.DataFrame(group_data).to_excel(writer, sheet_name='04_Group_Distribution', index=False)

        # Sheet 5: Gender x Group cross-tabulation.
        gender_group_data = {
            'Group': ['Low', 'Medium', 'High'],
            'Female': [
                stats['female_in_low'],
                stats['female_in_medium'],
                stats['female_in_high'],
            ],
            'Male': [
                stats['male_in_low'],
                stats['male_in_medium'],
                stats['male_in_high'],
            ]
        }
        pd.DataFrame(gender_group_data).to_excel(writer, sheet_name='05_Gender_by_Group', index=False)

        # Sheet 6: Additional behavioral statistics.
        add_data = {
            'Statistic': [
                'Posting Frequency (Mean)',
                'Posting Frequency (SD)',
                'Time Span Days (Mean)',
                'Time Span Days (SD)',
            ],
            'Value': [
                f"{stats['posting_freq_mean']:.4f}",
                f"{stats['posting_freq_sd']:.4f}",
                f"{stats['time_span_days_mean']:.2f}",
                f"{stats['time_span_days_sd']:.2f}",
            ]
        }
        pd.DataFrame(add_data).to_excel(writer, sheet_name='06_Additional_Stats', index=False)

        # Sheet 7: Full merged data for downstream use.
        merged_df.to_excel(writer, sheet_name='07_Full_Data', index=False)

    logger.info(f"Saved: {excel_path}")

    # Summary CSV for programmatic use.
    summary_df = pd.DataFrame([stats])
    summary_df.to_csv(OUTPUT_PATH, index=False)
    logger.info(f"Saved: {OUTPUT_PATH}")


def print_summary(stats: dict) -> None:
    """Print a formatted statistics summary to the console.

    Parameters
    ----------
    stats : dict
        Computed descriptive statistics.
    """
    print("\n" + "=" * 60)
    print("USER STATISTICS SUMMARY")
    print("=" * 60)

    print(f"\nSample Size: {stats['total_users']:,} users")

    print("\nGender Distribution:")
    print(f"  Female: {stats['female_count']:,} ({stats['female_pct']:.2f}%)")
    print(f"  Male: {stats['male_count']:,} ({stats['male_pct']:.2f}%)")

    print("\nHabit Strength Distribution:")
    print(f"  Mean: {stats['habit_strength_mean']:.4f}")
    print(f"  SD: {stats['habit_strength_sd']:.4f}")
    print(f"  Range: [{stats['habit_strength_min']:.4f}, {stats['habit_strength_max']:.4f}]")

    print("\nGroup Distribution (by quartiles):")
    print(f"  Low (< {stats['q1_threshold']:.4f}): {stats['low_group_count']:,} ({stats['low_group_pct']:.2f}%)")
    print(f"  Medium ({stats['q1_threshold']:.4f} - {stats['q3_threshold']:.4f}): {stats['medium_group_count']:,} ({stats['medium_group_pct']:.2f}%)")
    print(f"  High (>= {stats['q3_threshold']:.4f}): {stats['high_group_count']:,} ({stats['high_group_pct']:.2f}%)")

    print("\nGender by Habit Strength Group:")
    print(f"  Low Group: F={stats['female_in_low']:,}, M={stats['male_in_low']:,}")
    print(f"  Medium Group: F={stats['female_in_medium']:,}, M={stats['male_in_medium']:,}")
    print(f"  High Group: F={stats['female_in_high']:,}, M={stats['male_in_high']:,}")

    print("\n" + "=" * 60)


# =====================================================================
# Main
# =====================================================================
def main():
    """Load data, compute statistics, and save results."""

    # Load inputs.
    hs_df, reg_df = load_data()

    # Report overlap between the two data sources.
    n_overlap = len(set(hs_df['user_id']) & set(reg_df['user_id']))
    logger.info(f"Users with gender info: {n_overlap:,} / {len(hs_df):,}")

    # Compute all statistics.
    stats, merged_df = compute_statistics(hs_df, reg_df)

    # Persist outputs.
    save_results(stats, merged_df)

    # Console summary.
    print_summary(stats)


if __name__ == '__main__':
    main()
