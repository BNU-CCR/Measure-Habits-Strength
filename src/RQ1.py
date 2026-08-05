#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Step 2: Person-Specific XGBoost Modeling and Habit Strength Computation
=======================================================================

This script implements the core predictive modeling and habit strength
operationalization described in Sections 3.1, 4.1.4, and 4.1.5 of the
manuscript.

Purpose
-------
For each user in the filtered dataset, train a person-specific XGBoost
classifier to predict momentary posting behavior (y = 1) from contextual
cues, evaluate discriminative performance on a held-out future period via
AUC, and derive a scalar habit-strength score: HS = AUC - 0.5.

Theoretical Foundation (Section 3.1)
-------------------------------------
Habit strength is conceptualized as **cue-dependent automaticity**: the
extent to which observable contextual features (temporal rhythms, recent
activity patterns) can discriminate between moments of social media use
and non-use. Formally, stronger cue-dependent automaticity implies greater
separability between the conditional predictive-score distributions for
use instances (s+) and non-use instances (s-).

The Area Under the ROC Curve (AUC) equals the probability that a randomly
drawn use-instance receives a higher model-predicted score than a randomly
drawn non-use instance: AUC = P(s+ > s-) + (1/2) * P(s+ = s-). Under the
null model of no contextual predictability (random guessing), AUC = 0.5.
Thus, the excess over chance -- HS = AUC - 0.5 -- quantifies how much
contextual information improves discrimination beyond the user's base rate
(see Appendix for formal proof).

Why XGBoost? (Section 4.1.4)
-----------------------------
XGBoost (eXtreme Gradient Boosting; Chen & Guestrin, 2016) is chosen for
four reasons:

1. **Nonlinearity.** Tree-based ensembles capture complex, non-monotonic
   relationships between temporal cues and posting probability without
   requiring explicit specification of interaction terms.

2. **Mixed feature types.** XGBoost handles binary indicators (one-hot
   encoded hours/days), continuous variables (time lags, activity counts),
   and their interactions within a unified framework.

3. **Class imbalance robustness.** The binary posting outcome is heavily
   imbalanced (most users post in a minority of hourly intervals).
   XGBoost's gradient-boosting objective with logistic loss handles
   imbalanced classification effectively, and we further apply training-set
   undersampling (see below).

4. **Computational tractability.** Fitting ~19,000 person-specific models
   is feasible because each XGBoost model trains on a single user's
   observations (~2,000--8,000 intervals) with 100 trees of depth 4,
   completing in seconds per user.

Time-Based Train/Test Split
----------------------------
To approximate real-world prediction and prevent temporal leakage, we use
a **time-based holdout split** rather than random cross-validation. For
each user, the earliest 80% of hourly intervals (sorted chronologically)
form the training set; the most recent 20% form the test set. This design
ensures that the model is evaluated on *future* behavior relative to its
training data, mimicking the forward-prediction scenario implied by the
habit construct (predicting future behavior from past context).

Training-Set Undersampling
---------------------------
Because posting is sparse for most users (typical base rate 1--10%),
training on the raw class distribution can produce a model biased toward
predicting the majority class (non-use). We apply **random undersampling**
of the majority class within each user's training set, equalizing the
number of positive and negative instances. The temporal ordering of
retained instances is preserved. The test set remains untouched (natural
class distribution) to produce an unbiased AUC estimate.

Habit Strength Groups
----------------------
After computing HS for all users, we assign each user to a tertile-based
group using the 25th and 75th percentiles of the HS distribution:
- Low:    HS < Q1
- Medium: Q1 <= HS < Q3
- High:   HS >= Q3

These groups are used for descriptive comparisons in Sections 4.1.5 and 5.1.

References
----------
Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system.
    *Proceedings of the 22nd ACM SIGKDD*, 785--794.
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

# ---------------------------------------------------------------------------
# Logging configuration -- includes timestamps for duration tracking.
# ---------------------------------------------------------------------------
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s: %(message)s')
logger = logging.getLogger(__name__)

# ============================================================
# File paths -- resolved relative to the project root.
# ============================================================
PROJECT_ROOT = Path(__file__).resolve().parent.parent
INPUT_PATH = PROJECT_ROOT / "output" / "results" / "filtered_data.csv"
"""Input: output of preprocess.py (Section 4.1 data preparation).

Contains the user-filtered, feature-engineered dataset with one-hot
encoded temporal variables. Expected to have 38 feature columns after
one-hot encoding (see preprocess.py for the full feature list).
"""

OUTPUT_PATH = PROJECT_ROOT / "output" / "results" / "habit_strength.csv"
"""Output: per-user habit strength scores.

Columns: user_id, auc, habit_strength, n_samples, n_train, n_test,
         posting_frequency, time_span_days, group.
"""

# ============================================================
# Column specification
# ============================================================
EXCLUDE_COLS = ["user_id", "window_start", "post_count", "y_it", "user_id_incorrect"]
"""Non-feature columns excluded from the predictor matrix.

- user_id: Subject identifier.
- window_start: Timestamp; chronological ordering is used for the
  time-based split but the timestamp itself is not a predictor.
- post_count: Raw count per interval. Highly collinear with y_it
  (y_it = 1 iff post_count > 0) and would cause target leakage.
- y_it: Binary target variable.
- user_id_incorrect: Corrupted integer-overflow column.
"""

# ============================================================
# Model configuration
# ============================================================
TRAIN_RATIO = 0.8
"""Proportion of each user's intervals used for training (float).

The remaining 20% forms the test set. An 80/20 split balances two
considerations: (a) the training set must be large enough to fit 100
tree estimators reliably, and (b) the test set must contain enough
positive instances (>= 2) for a stable AUC estimate. For a user with
~4,000 hourly intervals at a 5% posting rate, the test set contains
~800 intervals with ~40 positive instances -- adequate for AUC.
"""

MIN_SAMPLES = 10
"""Minimum number of total observations required to attempt modeling.

Users with fewer than 10 intervals are skipped. With an 80/20 split,
the test set would have 2 observations, which is insufficient for
meaningful AUC computation.
"""

USE_GPU = True
"""Whether to attempt GPU acceleration via XGBoost's 'gpu_hist' tree method.

Falls back gracefully to CPU ('hist') if CUDA is unavailable.
"""

MAX_USERS = None
"""Optional cap on the number of users to process (None = all users).

Set to an integer (e.g., 100) for quick validation runs.
"""

# ============================================================
# XGBoost hyperparameters (fixed across all users)
# ============================================================
XGB_PARAMS: Dict[str, Any] = {
    # Loss function: binary cross-entropy (logistic regression loss).
    # The model outputs predicted probabilities P(posting | context) in [0, 1].
    # This is the standard objective for binary classification with
    # probabilistic outputs, consistent with the probabilistic formulation
    # in Section 3.1.
    "objective": "binary:logistic",

    # Internal evaluation metric: Area Under the ROC Curve.
    # AUC is monitored during training for early-stopping decisions
    # (though we fix n_estimators = 100 for comparability across users).
    "eval_metric": "auc",

    # Step-size shrinkage (eta) applied to each tree's contribution.
    # A value of 0.1 is a standard default that balances convergence speed
    # and regularization. Lower learning rates (e.g., 0.01) would require
    # more trees; higher rates risk overfitting on small per-user datasets.
    "learning_rate": 0.1,

    # Maximum depth of each decision tree.
    # Depth 4 allows up to 2^4 = 16 leaf nodes, capturing up to 3-way
    # interactions among features (e.g., hour_of_day × day_of_week ×
    # time_since_last_post). Deeper trees would risk overfitting to
    # individual users' idiosyncratic patterns.
    "max_depth": 4,

    # Minimum sum of instance weights in a child node.
    # A value of 1 (the default) imposes minimal regularization. Given
    # the small per-user sample sizes (hundreds to low thousands),
    # stronger regularization through max_depth and subsampling is
    # preferred over increasing this parameter.
    "min_child_weight": 1,

    # Fraction of training instances randomly sampled for each tree.
    # Stochastic subsampling reduces overfitting by decorrelating trees
    # (Friedman, 2002). At 0.8, each tree sees 80% of training instances.
    "subsample": 0.8,

    # Fraction of features randomly sampled for each tree.
    # Column subsampling further decorrelates trees and is especially
    # important when features include groups of correlated dummies
    # (e.g., adjacent hours may carry similar signal).
    "colsample_bytree": 0.8,

    # Number of boosting rounds (trees).
    # Fixed at 100 across all users to ensure comparability of AUC values.
    # While some users might benefit from more trees, fixing n_estimators
    # prevents the habit-strength metric from conflating model capacity
    # with behavioral predictability. Pilot analyses showed that 100 trees
    # with max_depth=4 saturate performance for the vast majority of users.
    "n_estimators": 100,

    # Random seed for reproducibility of subsampling and column selection.
    # Fixed across users so that differences in HS reflect behavioral
    # differences rather than stochastic variation in model fitting.
    "random_state": 42,

    # Tree construction algorithm.
    # 'hist' (histogram-based) is the default CPU method providing a good
    # balance of speed and accuracy. Switched to 'gpu_hist' if GPU is
    # available and USE_GPU is True.
    "tree_method": "hist",

    # Silence XGBoost's training output to avoid flooding the log.
    "verbosity": 0,

    # Use all available CPU cores for parallel tree construction.
    "n_jobs": -1,
}


# =====================================================================
# Data loading
# =====================================================================
def load_data(input_path: str) -> tuple:
    """Load the filtered dataset and identify feature columns.

    Parameters
    ----------
    input_path : str or Path
        Path to the CSV produced by Step 1 (filtered_data.csv).

    Returns
    -------
    tuple
        - df (pd.DataFrame): Full dataset with parsed timestamps.
        - feature_cols (list of str): Names of columns to use as
          predictors (all columns except those in EXCLUDE_COLS).
    """
    logger.info(f"Loading data from {input_path}")
    df = pd.read_csv(input_path, encoding='gbk')
    df['window_start'] = pd.to_datetime(df['window_start'])

    # Derive feature columns by exclusion: everything that is not an
    # identifier, timestamp, raw count, or the target variable.
    feature_cols = [col for col in df.columns if col not in EXCLUDE_COLS]

    # Verify that the expected engineered feature exists.
    expected = ['time_since_last_post_hours']
    missing = [f for f in expected if f not in feature_cols]
    if missing:
        logger.warning(f"Missing expected features: {missing}")

    logger.info(f"  Rows: {len(df):,}, Users: {df['user_id'].nunique():,}, Features: {len(feature_cols)}")
    return df, feature_cols


# =====================================================================
# Per-user model training
# =====================================================================
def train_user_model(
    user_id: int,
    user_data: pd.DataFrame,
    feature_cols: List[str],
    xgb_params: Dict[str, Any]
) -> tuple:
    """Train a person-specific XGBoost model and compute habit strength.

    This function implements the core estimation procedure for one user:

    1. Sort observations chronologically.
    2. Split into training (earliest TRAIN_RATIO fraction) and test
       (most recent 1 - TRAIN_RATIO fraction) sets by time.
    3. Check class balance in both partitions; skip if insufficient.
    4. Apply random undersampling to the training set to balance classes.
    5. Fit an XGBoost classifier on the balanced training set.
    6. Predict on the (untouched) test set and compute AUC.
    7. Derive habit strength: HS = AUC - 0.5.

    Parameters
    ----------
    user_id : int
        Unique user identifier.
    user_data : pd.DataFrame
        All observations for this user (must include 'window_start' and 'y_it').
    feature_cols : list of str
        Names of predictor columns.
    xgb_params : dict
        XGBoost hyperparameters (shared across all users).

    Returns
    -------
    tuple
        - result (dict or None): Dictionary with keys user_id, auc,
          habit_strength, n_samples, n_train, n_test, posting_frequency,
          time_span_days. None if the user could not be modeled.
        - error (str or None): Reason for failure, or None on success.
    """
    # ------------------------------------------------------------------
    # Chronological ordering
    # ------------------------------------------------------------------
    user_data = user_data.sort_values('window_start').reset_index(drop=True)

    # ------------------------------------------------------------------
    # Minimum sample check
    # ------------------------------------------------------------------
    if len(user_data) < MIN_SAMPLES:
        return None, "Insufficient samples"

    # ------------------------------------------------------------------
    # Time-based train/test split (Section 4.1.4)
    # ------------------------------------------------------------------
    # The split point is determined by position in the temporally ordered
    # sequence, NOT by random sampling. This ensures the model is evaluated
    # on future behavior -- a stricter and more ecologically valid test of
    # predictive performance than k-fold cross-validation.
    train_size = int(len(user_data) * TRAIN_RATIO)
    train_data, test_data = user_data.iloc[:train_size], user_data.iloc[train_size:]

    # Extract feature matrices as float32 and target vectors.
    X_train = train_data[feature_cols].values.astype(np.float32)
    y_train = train_data['y_it'].values
    X_test = test_data[feature_cols].values.astype(np.float32)
    y_test = test_data['y_it'].values

    # ------------------------------------------------------------------
    # Class-balance guards
    # ------------------------------------------------------------------
    # AUC is undefined when either class is absent from the evaluation set.
    # Require at least 2 positive and 2 negative instances in each partition.
    n_pos, n_neg = y_test.sum(), len(y_test) - y_test.sum()
    if n_pos < 2 or n_neg < 2:
        return None, "Test set imbalance"

    train_n_pos, train_n_neg = y_train.sum(), len(y_train) - y_train.sum()
    if train_n_pos < 2 or train_n_neg < 2:
        return None, "Training set imbalance"

    # ------------------------------------------------------------------
    # Training-set undersampling (class balancing)
    # ------------------------------------------------------------------
    # For users with low posting rates, the training set may be heavily
    # imbalanced (e.g., 95% y=0, 5% y=1). Training on such data biases
    # the model toward predicting the majority class. We apply random
    # undersampling of the majority class to achieve a 1:1 ratio.
    #
    # Important: undersampling is applied ONLY to the training set.
    # The test set retains its natural class distribution to produce
    # an unbiased estimate of real-world discriminative performance.
    if train_n_pos > 0 and train_n_neg > 0:
        minority_class = 1 if train_n_pos < train_n_neg else 0
        majority_class = 1 - minority_class
        n_minority = min(train_n_pos, train_n_neg)

        # Indices of minority and majority instances.
        minority_idx = np.where(y_train == minority_class)[0]
        majority_idx = np.where(y_train == majority_class)[0]

        # Randomly sample majority instances without replacement.
        # Seed is fixed (from XGB_PARAMS['random_state']) for reproducibility.
        np.random.seed(XGB_PARAMS['random_state'])
        majority_idx_sampled = np.random.choice(majority_idx, n_minority, replace=False)

        # Combine and sort indices to preserve temporal ordering.
        # Sorting is essential: the model should see events in the order
        # they occurred, even after undersampling.
        balanced_idx = np.sort(np.concatenate([minority_idx, majority_idx_sampled]))

        X_train = X_train[balanced_idx]
        y_train = y_train[balanced_idx]

    # ------------------------------------------------------------------
    # Model fitting and evaluation
    # ------------------------------------------------------------------
    try:
        model = xgb.XGBClassifier(**xgb_params)
        model.fit(X_train, y_train)

        # Predicted probability of posting for each test interval.
        y_pred_proba = model.predict_proba(X_test)[:, 1]

        # Area Under the ROC Curve on the held-out test set.
        auc = roc_auc_score(y_test, y_pred_proba)

        # Habit strength: excess discriminability over chance (Section 4.1.5).
        # HS = 0 indicates no contextual predictability beyond base rate;
        # HS > 0 indicates cue-dependent structure in posting behavior.
        return {
            'user_id': user_id,
            'auc': auc,
            'habit_strength': auc - 0.5,
            'n_samples': len(user_data),
            'n_train': len(X_train),
            'n_test': len(X_test),
            'posting_frequency': user_data['y_it'].mean(),
            'time_span_days': (user_data['window_start'].max() - user_data['window_start'].min()).days,
        }, None
    except Exception as e:
        return None, str(e)


# =====================================================================
# Habit strength group assignment
# =====================================================================
def assign_groups(df: pd.DataFrame) -> None:
    """Assign habit-strength tertile groups based on the HS distribution.

    Groups are defined by the 25th (Q1) and 75th (Q3) percentiles of the
    empirical habit-strength distribution across all successfully modeled
    users. This is a relative, sample-dependent grouping; absolute cutoffs
    would require external validation against behavioral criteria.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing at minimum a 'habit_strength' column.
        Modified in-place: a 'group' column is added with values
        'low', 'medium', or 'high'.
    """
    q1, q3 = df['habit_strength'].quantile(0.25), df['habit_strength'].quantile(0.75)
    def assign(hs):
        return 'low' if hs < q1 else ('medium' if hs < q3 else 'high')
    df['group'] = df['habit_strength'].apply(assign)
    logger.info(f"Groups: low={q1:.4f}, medium=[{q1:.4f},{q3:.4f}), high={q3:.4f}")


# =====================================================================
# Main execution
# =====================================================================
def main():
    """Run the full habit-strength modeling pipeline.

    Steps:
    1. Load the filtered, feature-engineered dataset.
    2. Optionally enable GPU acceleration.
    3. For each user: train a person-specific model, compute AUC and HS.
    4. Assign habit-strength groups.
    5. Save results and a failure log.
    """

    # ------------------------------------------------------------------
    # 1. Load data
    # ------------------------------------------------------------------
    df, feature_cols = load_data(INPUT_PATH)

    # ------------------------------------------------------------------
    # 2. GPU setup (optional)
    # ------------------------------------------------------------------
    if USE_GPU:
        try:
            XGB_PARAMS['tree_method'] = 'gpu_hist'
            # DeviceQuantileDMatrix probe: if this succeeds, GPU is usable.
            xgb.DeviceQuantileDMatrix([], [])
            logger.info("使用 XGBoost GPU 加速")
        except Exception:
            logger.warning("GPU 初始化失败，使用 CPU 运行")

    # ------------------------------------------------------------------
    # 3. Train person-specific models
    # ------------------------------------------------------------------
    logger.info(f"Training models for {df['user_id'].nunique()} users")
    results, failed = [], []

    # Iterate over users grouped by user_id.
    # tqdm provides a progress bar for long-running batch jobs.
    for user_id, user_data in tqdm(df.groupby('user_id'), desc="Users", unit="user"):
        if MAX_USERS and len(results) >= MAX_USERS:
            break

        result, error = train_user_model(user_id, user_data, feature_cols, XGB_PARAMS)
        if result:
            results.append(result)
        else:
            failed.append((user_id, error))

    # ------------------------------------------------------------------
    # 4. Assemble results and assign groups
    # ------------------------------------------------------------------
    results_df = pd.DataFrame(results)
    assign_groups(results_df)

    # ------------------------------------------------------------------
    # 5. Persist outputs
    # ------------------------------------------------------------------
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(OUTPUT_PATH, index=False)
    logger.info(f"Saved: {OUTPUT_PATH}")

    # Log users for whom modeling failed (insufficient data, class imbalance, etc.).
    if failed:
        failed_df = pd.DataFrame(failed, columns=['user_id', 'reason'])
        failed_path = OUTPUT_PATH.parent / 'habit_strength_failed.csv'
        failed_df.to_csv(failed_path, index=False)
        logger.info(f"Saved failed users: {failed_path} ({len(failed)} users)")

    # ------------------------------------------------------------------
    # Console summary
    # ------------------------------------------------------------------
    print("\n" + "=" * 50)
    print(f"Success: {len(results_df)}, Failed: {len(failed)}")
    print(f"Mean AUC: {results_df['auc'].mean():.4f}")
    print(f"Mean HS: {results_df['habit_strength'].mean():.4f}")
    print("=" * 50)


if __name__ == '__main__':
    main()
