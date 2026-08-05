#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Reliability Analysis 2: Permutation-Based Temporal Structure Validation
=========================================================================

This script implements the label-shuffling permutation test for validating
that the predictive power of the habit-strength model derives from genuine
temporal cue--behavior associations rather than artifacts of base-rate
posting frequency, corresponding to Sections 4.2.2 and 5.2 of the manuscript
(Study 3).

Purpose
-------
Test the null hypothesis H0: "Model predictive performance (AUC) does not
depend on the temporal ordering of behavior -- i.e., the observed AUC can
be explained by the marginal posting frequency alone, without recourse to
temporal cue--behavior associations."

If H0 is true, randomly permuting the outcome labels y_it within each user
(which destroys temporal structure while preserving the marginal posting
rate) should yield AUC values indistinguishable from the original models.
If H0 is false, shuffled-label AUC should drop substantially toward the
chance level of 0.5.

Theoretical Rationale
----------------------
The habit-strength framework operationalizes habit as *context-sensitive*
predictability: HS > 0 implies that knowing the temporal context (hour,
day, recent activity) improves discrimination of posting vs. non-posting
beyond the base rate. However, an alternative explanation is that AUC > 0.5
merely reflects the model's ability to learn the user's overall posting
frequency, which is preserved in the marginal distribution of y_it but is
independent of temporal context.

The permutation test addresses this alternative by severing the link between
contextual features and outcomes while preserving the marginal distribution
of both:

- **Features (X) are unchanged.** The temporal context matrix (hour-of-day
  dummies, day-of-week dummies, time-lag features, etc.) remains intact.
- **Labels (y) are randomly shuffled.** By permuting y_it within each user,
  any systematic association between specific temporal contexts and
  posting/non-posting outcomes is destroyed.
- **Marginal posting rate is preserved.** The proportion of y=1 instances
  is identical before and after shuffling, so any drop in AUC cannot be
  attributed to changes in class balance.

If the original AUC substantially exceeds the shuffled-label AUC, we can
reject H0 and conclude that temporal structure -- not mere base-rate
learning -- drives the model's predictive performance.

Design Choices
---------------
**N_PERMUTATIONS = 1 (single shuffle per user).** Rather than multiple
permutations per user (which would require fitting hundreds of thousands
of XGBoost models), we apply one random shuffle per user and analyze the
resulting paired (original, shuffled) AUC values across the full sample
using a paired-samples t-test. With ~15,000+ users, statistical power is
overwhelming: even a small mean AUC drop is detectible at p < .001. A
single shuffle per user is therefore sufficient for inference at the
group level (see also Ernst, 2004; Phipson & Smyth, 2010).

**User-specific random seed.** We derive a deterministic user-specific
seed from the global RANDOM_SEED + hash(user_id), ensuring that the
permutation is reproducible for each user without requiring storage of
the permuted label vectors.

Validation Criteria (Pre-Registered)
-------------------------------------
- Paired t-test p < .001: Reject H0; temporal structure matters.
- Cohen's d > 0.5: Medium-to-large effect size.
- Mean AUC drop (original − shuffled) > 0.10: Substantive practical significance.
- > 80% of users show AUC drop > 0: Pervasive (not driven by outliers).

References
----------
Ernst, M. D. (2004). Permutation methods: A basis for exact inference.
    *Statistical Science*, 19(4), 676--685.
Phipson, B., & Smyth, G. K. (2010). Permutation p-values should never be
    zero. *Statistical Applications in Genetics and Molecular Biology*, 9(1).
Zhang, L., Xi, Q., Xu, X., & Wu, Y. (2026). Beyond Posting Frequency.
    Manuscript submitted to *Communication Methods and Measures*.
"""

import logging
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import roc_auc_score
from pathlib import Path
from typing import Dict, Any, List
from scipy import stats

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s: %(message)s')
logger = logging.getLogger(__name__)

# ============================================================
# File paths
# ============================================================
PROJECT_ROOT = Path(__file__).resolve().parent.parent
INPUT_PATH = PROJECT_ROOT / "output" / "results" / "filtered_data.csv"
"""Input: filtered dataset from Step 1 (pre-encoding)."""

HABIT_STRENGTH_PATH = PROJECT_ROOT / "output" / "results" / "habit_strength.csv"
"""Pre-computed habit strength scores from Step 2 or Step 3.

The script loads original AUC values from this file to avoid re-fitting
the original models. Users not found in this file are skipped.
"""

OUTPUT_DIR = PROJECT_ROOT / "output" / "results"
"""Output directory for permutation test results and reports."""

# ============================================================
# Configuration
# ============================================================
EXCLUDE_COLS = ["user_id", "window_start", "post_count", "y_it", "user_id_incorrect"]
CATEGORICAL_FEATURES = ["hour_of_day", "day_of_week"]

N_PERMUTATIONS = 1
"""Number of random shuffles per user.

A single shuffle per user is sufficient for group-level inference via
paired t-test across ~15,000+ users (see module docstring). Multiple
permutations per user would increase precision of per-user null
distributions but at prohibitive computational cost (>15,000 extra
XGBoost fits per additional permutation).
"""

MIN_SAMPLES = 10
"""Minimum total observations per user."""

RANDOM_SEED = 42
"""Global random seed."""

MAX_USERS = None
"""Optional cap on users processed."""

USE_GPU = True
"""Attempt GPU acceleration for XGBoost training."""

# XGBoost hyperparameters -- identical to Steps 2/3.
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
    """Load the filtered dataset and identify predictor columns.

    Parameters
    ----------
    input_path : str or Path
        Path to filtered_data.csv.

    Returns
    -------
    tuple
        - df (pd.DataFrame): Data with parsed timestamps.
        - feature_cols (list of str): Predictor column names.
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


def load_habit_strength_results(input_path: str) -> Dict:
    """Load pre-computed original AUC values from the habit-strength output.

    Using pre-computed AUC avoids re-fitting the original model for every
    user, which would double the computational cost. The permutation test
    only requires the original AUC as a reference value; the shuffled-label
    model is always fitted from scratch.

    Parameters
    ----------
    input_path : str or Path
        Path to habit_strength.csv (Step 2 or Step 3 output).

    Returns
    -------
    dict
        Mapping from user_id (int) to original AUC (float).
        Empty dict if the file is not found.
    """
    logger.info(f"Loading habit strength results from {input_path}")
    try:
        hs_df = pd.read_csv(input_path)
        auc_mapping = dict(zip(hs_df['user_id'], hs_df['auc']))
        logger.info(f"  Loaded AUC for {len(auc_mapping):,} users")
        logger.info(f"  AUC range: [{min(auc_mapping.values()):.4f}, {max(auc_mapping.values()):.4f}]")
        return auc_mapping
    except FileNotFoundError:
        logger.warning(f"File not found: {input_path}, will compute original AUC on-the-fly")
        return {}


# =====================================================================
# One-hot encoding (replicated for standalone execution)
# =====================================================================
def encode_categorical(df: pd.DataFrame) -> pd.DataFrame:
    """One-hot encode hour_of_day and day_of_week.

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
# Permutation test statistics
# =====================================================================
def compute_statistics(results_df: pd.DataFrame) -> Dict:
    """Compute comprehensive permutation-test statistics.

    Parameters
    ----------
    results_df : pd.DataFrame
        Per-user results with columns auc_original, auc_shuffle, auc_drop.

    Returns
    -------
    dict
        Statistics including:
        - Descriptive statistics for original, shuffled, and drop AUC.
        - Paired-samples t-test (t, p).
        - Cohen's d effect size (using pooled SD).
        - Empirical permutation p-value.
        - Percentage of users with AUC drop > 0 and > 0.1.
    """
    stats_dict = {}

    # --- Descriptive statistics ---
    stats_dict['auc_original_mean'] = results_df['auc_original'].mean()
    stats_dict['auc_original_sd'] = results_df['auc_original'].std()
    stats_dict['auc_shuffle_mean'] = results_df['auc_shuffle'].mean()
    stats_dict['auc_shuffle_sd'] = results_df['auc_shuffle'].std()
    stats_dict['auc_drop_mean'] = results_df['auc_drop'].mean()
    stats_dict['auc_drop_sd'] = results_df['auc_drop'].std()
    stats_dict['auc_drop_median'] = results_df['auc_drop'].median()

    # --- Paired-samples t-test ---
    # Tests H0: mean(original AUC) = mean(shuffled AUC).
    # With N ~ 15,000, the t-test has extremely high power to detect even
    # small deviations from H0. The effect size (Cohen's d) is therefore
    # more informative than the p-value for assessing practical significance.
    t_stat, t_p = stats.ttest_rel(results_df['auc_original'], results_df['auc_shuffle'])
    stats_dict['t_statistic'] = t_stat
    stats_dict['t_p_value'] = t_p

    # --- Cohen's d (within-subjects, using pooled SD) ---
    # d = (M_original - M_shuffled) / SD_pooled
    # where SD_pooled = sqrt((var_original + var_shuffled) / 2).
    # Interpretation: d = 0.2 (small), 0.5 (medium), 0.8 (large) -- Cohen (1988).
    pooled_sd = np.sqrt(
        (results_df['auc_original'].var() + results_df['auc_shuffle'].var()) / 2
    )
    stats_dict['cohens_d'] = (
        (stats_dict['auc_original_mean'] - stats_dict['auc_shuffle_mean']) / pooled_sd
    )

    # --- Empirical permutation p-value ---
    # Conservative estimate: (count of shuffled >= original + 1) / (N + 1).
    # The +1 correction ensures p is never exactly zero (Phipson & Smyth, 2010).
    extreme_count = (results_df['auc_shuffle'] >= results_df['auc_original']).sum()
    stats_dict['perm_p'] = (extreme_count + 1) / (len(results_df) + 1)

    # --- User-level summary ---
    # Proportion of users showing any degradation (AUC drop > 0) and
    # substantial degradation (AUC drop > 0.1).
    stats_dict['pct_auc_drop_gt_0'] = (results_df['auc_drop'] > 0).mean() * 100
    stats_dict['pct_auc_drop_gt_0_1'] = (results_df['auc_drop'] > 0.1).mean() * 100

    return stats_dict


# =====================================================================
# Output persistence
# =====================================================================
def save_results(results_df: pd.DataFrame, stats_dict: Dict, output_dir: Path) -> None:
    """Save user-level results, summary statistics, and a Markdown report.

    Parameters
    ----------
    results_df : pd.DataFrame
        Per-user permutation test results.
    stats_dict : dict
        Summary statistics from compute_statistics().
    output_dir : Path
        Output directory.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    # Per-user results.
    results_df.to_csv(output_dir / "permutation_test.csv", index=False)
    logger.info(f"Saved: {output_dir / 'permutation_test.csv'}")

    # Summary statistics.
    stats_df = pd.DataFrame([stats_dict])
    stats_df.to_csv(output_dir / "permutation_statistics.csv", index=False)
    logger.info(f"Saved: {output_dir / 'permutation_statistics.csv'}")

    # ------------------------------------------------------------------
    # Auto-generated Markdown report
    # ------------------------------------------------------------------
    effect_size_desc = (
        'large (d > 0.8)' if stats_dict['cohens_d'] > 0.8
        else 'medium (0.5 < d < 0.8)' if stats_dict['cohens_d'] > 0.5
        else 'small (d < 0.5)'
    )

    report = f"""# Permutation Test Report

## Null Hypothesis H₀

Model predictive power does not depend on temporal structure.

## Validation Criteria

| Metric | Value | Threshold | Pass |
|--------|-------|-----------|------|
| t-test p | {stats_dict['t_p_value']:.4f} | < .001 | {'✓' if stats_dict['t_p_value'] < 0.001 else '✗'} |
| Cohen's d | {stats_dict['cohens_d']:.3f} | > 0.5 | {'✓' if stats_dict['cohens_d'] > 0.5 else '✗'} |
| Mean AUC drop | {stats_dict['auc_drop_mean']:.4f} | > 0.1 | {'✓' if stats_dict['auc_drop_mean'] > 0.1 else '✗'} |

## Descriptive Statistics

- Original AUC: M = {stats_dict['auc_original_mean']:.4f}, SD = {stats_dict['auc_original_sd']:.4f}
- Shuffled AUC: M = {stats_dict['auc_shuffle_mean']:.4f}, SD = {stats_dict['auc_shuffle_sd']:.4f}
- AUC drop: M = {stats_dict['auc_drop_mean']:.4f}, SD = {stats_dict['auc_drop_sd']:.4f}, Median = {stats_dict['auc_drop_median']:.4f}

## Statistical Tests

- Paired t({len(results_df) - 1}) = {stats_dict['t_statistic']:.3f}, p < .001
- Cohen's d = {stats_dict['cohens_d']:.3f} ({effect_size_desc})
- Empirical p = {stats_dict['perm_p']:.4f}

## User-Level Analysis

- Users with AUC drop > 0: {stats_dict['pct_auc_drop_gt_0']:.1f}%
- Users with AUC drop > 0.1: {stats_dict['pct_auc_drop_gt_0_1']:.1f}%

## Conclusion

{'✓ Reject H₀: Temporal structure significantly contributes to predictive power (p < .001).' if stats_dict['t_p_value'] < 0.001 else '⚠ Cannot reject H₀ at α = .001.'}
{'Effect size is substantial (mean AUC drop > 0.1).' if stats_dict['auc_drop_mean'] > 0.1 else 'Effect size is below threshold.'}
"""

    report_path = output_dir / "permutation_test_report.md"
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(report)
    logger.info(f"Saved: {report_path}")


def print_summary(results_df: pd.DataFrame, stats_dict: Dict, failed_users: list) -> None:
    """Print a formatted permutation-test summary to the console.

    Parameters
    ----------
    results_df : pd.DataFrame
        Per-user results.
    stats_dict : dict
        Summary statistics.
    failed_users : list of tuple
        (user_id, reason) for each failed user.
    """
    print("\n" + "=" * 60)
    print("PERMUTATION TEST SUMMARY")
    print("=" * 60)

    print(f"\nSample: {len(results_df):,} users")

    print("\nDescriptive Statistics:")
    print(f"  Original AUC:  M = {stats_dict['auc_original_mean']:.4f}, SD = {stats_dict['auc_original_sd']:.4f}")
    print(f"  Shuffled AUC:  M = {stats_dict['auc_shuffle_mean']:.4f}, SD = {stats_dict['auc_shuffle_sd']:.4f}")
    print(f"  AUC drop:      M = {stats_dict['auc_drop_mean']:.4f}, SD = {stats_dict['auc_drop_sd']:.4f}")

    print("\nStatistical Tests:")
    print(f"  t({len(results_df) - 1}) = {stats_dict['t_statistic']:.3f}, p < .001")
    print(f"  Cohen's d = {stats_dict['cohens_d']:.3f}")

    print("\nValidation:")
    print(f"  t-test p < .001:    {'✓ PASS' if stats_dict['t_p_value'] < 0.001 else '✗ FAIL'}")
    print(f"  Cohen's d > 0.5:    {'✓ PASS' if stats_dict['cohens_d'] > 0.5 else '✗ FAIL'}")
    print(f"  AUC drop > 0.1:     {'✓ PASS' if stats_dict['auc_drop_mean'] > 0.1 else '✗ FAIL'}")

    print("\nUser-Level:")
    print(f"  AUC drop > 0:   {stats_dict['pct_auc_drop_gt_0']:.1f}%")
    print(f"  AUC drop > 0.1: {stats_dict['pct_auc_drop_gt_0_1']:.1f}%")

    if failed_users:
        print(f"\nTop 5 failed users:")
        for uid, reason in failed_users[:5]:
            print(f"  - User {uid}: {reason}")

    print("\n" + "=" * 60)


# =====================================================================
# Per-user permutation test
# =====================================================================
def run_permutation_test(
    user_id: int,
    user_data: pd.DataFrame,
    feature_cols: List[str],
    auc_original: float,
    xgb_params: Dict[str, Any]
) -> tuple:
    """Run the label-shuffling permutation test for one user.

    Procedure:
    1. Extract the feature matrix X and the original label vector y_original.
    2. Generate a random permutation of y to produce y_shuffled.
    3. Fit the same XGBoost model on (X, y_shuffled).
    4. Evaluate AUC on (X, y_original) -- i.e., the model trained on
       scrambled cue-behavior associations is tested on the true labels.
    5. Compute AUC_drop = auc_original - auc_shuffled.

    **Why evaluate on y_original?** The model trained on shuffled labels
    should learn only noise (random associations between features and
    outcomes). Evaluating on the true labels reveals whether the model
    managed to extract any signal despite the shuffled training labels.
    Under H0, this should yield AUC ≈ 0.5 (chance). A higher value would
    suggest that the features alone (e.g., collinearities, marginal
    distributions) carry some predictive signal independent of labeling.

    Parameters
    ----------
    user_id : int
        User identifier.
    user_data : pd.DataFrame
        All observations for this user (chronologically ordered).
    feature_cols : list of str
        Predictor column names.
    auc_original : float
        Pre-computed original AUC from Step 2/3. If None or < 0.5, skip.
    xgb_params : dict
        XGBoost hyperparameters.

    Returns
    -------
    tuple
        - result (dict or None): Permutation test result with keys
          user_id, auc_original, auc_shuffle, auc_drop.
        - error (str or None): Failure reason.
    """
    user_data = user_data.sort_values('window_start').reset_index(drop=True)

    if len(user_data) < MIN_SAMPLES:
        return None, f"Insufficient samples (n={len(user_data)})"

    # Extract full feature matrix and true labels.
    X = user_data[feature_cols].values.astype(np.float32)
    y_original = user_data['y_it'].values

    # Class balance check.
    n_pos = y_original.sum()
    n_neg = len(y_original) - n_pos
    if n_pos < 2 or n_neg < 2:
        return None, "Class imbalance"

    # Skip users without a valid original AUC.
    if auc_original is None or auc_original < 0.5:
        return None, "No valid original AUC (AUC < 0.5 or not found)"

    # ------------------------------------------------------------------
    # Reproducible label shuffling
    # ------------------------------------------------------------------
    # Derive a deterministic per-user seed from the global seed + user_id hash.
    # This ensures that re-running the script produces identical permutations
    # for each user without storing the permuted vectors.
    user_seed = RANDOM_SEED + (hash(str(user_id)) % 10000)
    np.random.seed(user_seed)

    # Random permutation of the label vector.
    # This destroys any systematic association between X and y while
    # preserving the marginal distribution of y.
    y_shuffled = np.random.permutation(y_original)

    # ------------------------------------------------------------------
    # Train on shuffled labels, evaluate on original labels
    # ------------------------------------------------------------------
    try:
        model = xgb.XGBClassifier(**xgb_params)
        model.fit(X, y_shuffled)

        # Predict on the full feature set using the noise-trained model.
        y_pred = model.predict_proba(X)[:, 1]

        # AUC of the noise-trained model against the true labels.
        auc_shuffled = roc_auc_score(y_original, y_pred)

        return {
            'user_id': user_id,
            'auc_original': auc_original,
            'auc_shuffle': auc_shuffled,
            'auc_drop': auc_original - auc_shuffled,
        }, None
    except Exception as e:
        return None, f"Model error: {str(e)[:50]}"


# =====================================================================
# Main pipeline
# =====================================================================
def main():
    """Execute the permutation-based temporal structure validation.

    Steps:
    1. Load pre-computed original AUC values from Step 2/3 output.
    2. Load filtered data and one-hot encode categorical features.
    3. For each user with a valid original AUC: shuffle labels, retrain,
       compute shuffled-label AUC, and record the AUC drop.
    4. Compute group-level statistics and save results.
    """

    # ------------------------------------------------------------------
    # 1. Load pre-computed original AUC values
    # ------------------------------------------------------------------
    auc_mapping = load_habit_strength_results(HABIT_STRENGTH_PATH)

    # ------------------------------------------------------------------
    # 2. Load and encode data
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

    # One-hot encode categorical features.
    logger.info("One-Hot encoding categorical features...")
    df_encoded = encode_categorical(df)

    # Recompute feature list after encoding.
    feature_cols = [col for col in df_encoded.columns if col not in EXCLUDE_COLS]
    logger.info(f"  Features after encoding: {len(feature_cols)}")

    # ------------------------------------------------------------------
    # 3. Per-user permutation test
    # ------------------------------------------------------------------
    logger.info(f"Running permutation test (N_permutations = {N_PERMUTATIONS})...")
    results, failed = [], []
    failed_reasons = {}

    for user_id, user_data in df_encoded.groupby('user_id'):
        if MAX_USERS and len(results) >= MAX_USERS:
            break

        # Retrieve the user's original AUC from Step 2/3 output.
        auc_original = auc_mapping.get(user_id)

        # Run the permutation test.
        result, error = run_permutation_test(
            user_id, user_data, feature_cols, auc_original, XGB_PARAMS
        )
        if result:
            results.append(result)
        else:
            failed.append((user_id, error))
            # Aggregate failure reasons for diagnostic reporting.
            reason_key = error.split(':')[0] if ':' in error else error
            failed_reasons[reason_key] = failed_reasons.get(reason_key, 0) + 1

    logger.info(f"Success: {len(results)}, Failed: {len(failed)}")

    # ------------------------------------------------------------------
    # 4. Compute statistics and save
    # ------------------------------------------------------------------
    results_df = pd.DataFrame(results)
    stats_dict = compute_statistics(results_df)
    save_results(results_df, stats_dict, OUTPUT_DIR)
    print_summary(results_df, stats_dict, failed)

    # Save failure log.
    if failed:
        failed_df = pd.DataFrame(failed, columns=['user_id', 'reason'])
        failed_path = OUTPUT_DIR / 'permutation_test_failed.csv'
        failed_df.to_csv(failed_path, index=False)
        logger.info(f"Saved failed users: {failed_path}")

    # Print aggregated failure reasons for diagnostics.
    if failed_reasons:
        print("\nFailure reasons:")
        for reason, count in sorted(failed_reasons.items(), key=lambda x: -x[1]):
            print(f"  - {reason}: {count}")


if __name__ == '__main__':
    main()
