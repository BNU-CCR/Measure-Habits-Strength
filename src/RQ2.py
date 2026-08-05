#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Step 3: SHAP-Based Model Interpretation and Feature Attribution
================================================================

This script performs TreeSHAP explainability analysis on the person-specific
XGBoost models and simultaneously computes habit-strength scores (incorporating
Step 2 functionality). It corresponds to Sections 4.1.4, 4.1.5, and 5.1 of
the manuscript.

Purpose
-------
For each user, train an XGBoost classifier, compute habit strength (HS = AUC - 0.5),
and decompose the model's predictions into additive feature contributions using
TreeSHAP (Lundberg & Lee, 2017; Lundberg et al., 2018). Aggregate SHAP values
across users to identify which contextual cues most strongly drive the
predictability of posting behavior.

Theoretical Motivation (Section 5.1)
-------------------------------------
While AUC quantifies *how much* contextual information improves prediction
(Study 1), SHAP addresses *which cues* contribute to this predictability
(Study 2, RQ2). SHAP (SHapley Additive exPlanations) is a game-theoretic
approach to model interpretation that satisfies three desirable properties:

1. **Local accuracy.** For each observation, the sum of all feature
   contributions equals the model's prediction for that observation:
   f(x) = φ₀ + Σⱼ φⱼ, where φ₀ is the baseline (average prediction) and
   φⱼ is the SHAP value for feature j.

2. **Missingness.** A feature that does not influence the prediction
   receives a SHAP value of zero.

3. **Consistency.** If a model changes so that a feature's contribution
   increases or stays the same (regardless of other features), that
   feature's SHAP value does not decrease.

TreeSHAP is a computationally efficient variant that exploits the internal
structure of tree ensembles to compute exact SHAP values in O(TLD²) time,
where T = number of trees, L = maximum number of leaves, and D = maximum
tree depth. For our models (T=100, L≤16, D=4), this is tractable even
across thousands of users.

Feature Importance Metrics
---------------------------
For each feature j, we compute two aggregate importance metrics:

- **Mean SHAP (φ̄ⱼ):** Average signed contribution of feature j across all
  test-set observations for a user. A positive mean SHAP indicates that,
  on average, higher values of the feature increase the predicted posting
  probability; a negative value indicates a suppressive effect.

- **Mean |SHAP| (|φ̄|ⱼ):** Average absolute contribution. This metric
  captures the magnitude of a feature's influence regardless of direction
  and is the primary ranking criterion for global feature importance,
  consistent with the SHAP literature (Lundberg et al., 2020).

References
----------
Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting
    model predictions. *Advances in Neural Information Processing Systems*, 30.
Lundberg, S. M., Erion, G. G., & Lee, S.-I. (2018). Consistent individualized
    feature attribution for tree ensembles. *arXiv:1802.03888*.
Lundberg, S. M., Erion, G., Chen, H., et al. (2020). From local explanations
    to global understanding with explainable AI for trees. *Nature Machine
    Intelligence*, 2(1), 56--67.
Zhang, L., Xi, Q., Xu, X., & Wu, Y. (2026). Beyond Posting Frequency.
    Manuscript submitted to *Communication Methods and Measures*.
"""

import logging
import numpy as np
import pandas as pd
import xgboost as xgb
import shap
from sklearn.metrics import roc_auc_score
from tqdm import tqdm
from pathlib import Path
from typing import Dict, Any, List

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s: %(message)s')
logger = logging.getLogger(__name__)

# ============================================================
# File paths
# ============================================================
PROJECT_ROOT = Path(__file__).resolve().parent.parent
INPUT_PATH = PROJECT_ROOT / "output" / "results" / "filtered_data.csv"
"""Input: filtered and feature-engineered dataset from Step 1."""

OUTPUT_PATH = PROJECT_ROOT / "output" / "shap"
"""Output directory for SHAP results.

Files produced:
- global_feature_importance.csv: Mean |SHAP| and mean SHAP per feature,
  averaged across all users.
- user_shap_summary.csv: Per-user SHAP values (signed and absolute) for
  each feature.
- shap_failed.csv: Users for whom SHAP computation failed.
"""

HABIT_STRENGTH_OUTPUT_PATH = PROJECT_ROOT / "output" / "results" / "habit_strength.csv"
"""Output path for habit strength scores (same format as Step 2 output).

This script duplicates Step 2's habit-strength computation so that it can
be run as a standalone pipeline (Steps 2 + 3 combined). The output is
identical to that of RQ1.py.
"""

# ============================================================
# Configuration
# ============================================================
EXCLUDE_COLS = ["user_id", "window_start", "post_count", "y_it", "user_id_incorrect"]
"""Columns excluded from the feature matrix (see RQ1.py)."""

TRAIN_RATIO = 0.8
"""Fraction of each user's intervals used for training (time-based split)."""

MIN_SAMPLES = 10
"""Minimum total observations per user required for modeling."""

MAX_USERS = None
"""Cap on users processed (None = all). Set to an integer for testing."""

USE_GPU = True
"""Attempt GPU acceleration for XGBoost training."""

# XGBoost hyperparameters -- identical to those in Step 2 for consistency.
XGB_PARAMS: Dict[str, Any] = {
    "objective": "binary:logistic",
    "eval_metric": "auc",
    "learning_rate": 0.1,
    "max_depth": 4,
    "min_child_weight": 1,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "n_estimators": 100,
    "random_state": 42,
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
        Path to filtered_data.csv (Step 1 output).

    Returns
    -------
    tuple
        - df (pd.DataFrame): Full dataset with parsed timestamps.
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


# =====================================================================
# Per-user model training (Step 2 logic, reproduced for standalone use)
# =====================================================================
def train_user_model(
    user_id: int,
    user_data: pd.DataFrame,
    feature_cols: List[str],
    xgb_params: Dict[str, Any]
) -> tuple:
    """Train a person-specific XGBoost model and compute habit strength.

    This function replicates the core logic of Step 2
    (RQ1.py) so that Step 3 can run independently
    as a combined pipeline. See RQ1.py for detailed
    documentation of each step.

    The key difference from Step 2 is that this function also returns
    the fitted model object, which is passed directly to the SHAP
    computation to avoid redundant model fitting.

    Parameters
    ----------
    user_id : int
        Unique user identifier.
    user_data : pd.DataFrame
        All observations for this user.
    feature_cols : list of str
        Predictor column names.
    xgb_params : dict
        XGBoost hyperparameters.

    Returns
    -------
    tuple
        - result (dict or None): Habit strength record.
        - error (str or None): Failure reason.
        - model (xgb.XGBClassifier or None): Fitted model, passed to SHAP.
    """
    user_data = user_data.sort_values('window_start').reset_index(drop=True)

    if len(user_data) < MIN_SAMPLES:
        return None, "Insufficient samples", None

    # Time-based split: earliest 80% -> train, most recent 20% -> test.
    train_size = int(len(user_data) * TRAIN_RATIO)
    train_data, test_data = user_data.iloc[:train_size], user_data.iloc[train_size:]

    X_train = train_data[feature_cols].values.astype(np.float32)
    y_train = train_data['y_it'].values
    X_test = test_data[feature_cols].values.astype(np.float32)
    y_test = test_data['y_it'].values

    # Guard against degenerate class distributions.
    n_pos, n_neg = y_test.sum(), len(y_test) - y_test.sum()
    if n_pos < 2 or n_neg < 2:
        return None, "Test set imbalance", None

    train_n_pos, train_n_neg = y_train.sum(), len(y_train) - y_train.sum()
    if train_n_pos < 2 or train_n_neg < 2:
        return None, "Training set imbalance", None

    # Random undersampling of the training-set majority class to achieve
    # 1:1 class balance. The test set is left untouched.
    if train_n_pos > 0 and train_n_neg > 0:
        minority_class = 1 if train_n_pos < train_n_neg else 0
        majority_class = 1 - minority_class
        n_minority = min(train_n_pos, train_n_neg)

        minority_idx = np.where(y_train == minority_class)[0]
        majority_idx = np.where(y_train == majority_class)[0]

        np.random.seed(XGB_PARAMS['random_state'])
        majority_idx_sampled = np.random.choice(majority_idx, n_minority, replace=False)

        balanced_idx = np.sort(np.concatenate([minority_idx, majority_idx_sampled]))

        X_train = X_train[balanced_idx]
        y_train = y_train[balanced_idx]

    try:
        model = xgb.XGBClassifier(**xgb_params)
        model.fit(X_train, y_train)
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test, y_pred_proba)

        return {
            'user_id': user_id,
            'auc': auc,
            'habit_strength': auc - 0.5,
            'n_samples': len(user_data),
            'n_train': len(X_train),
            'n_test': len(X_test),
            'posting_frequency': user_data['y_it'].mean(),
            'time_span_days': (user_data['window_start'].max() - user_data['window_start'].min()).days,
        }, None, model
    except Exception as e:
        return None, str(e), None


# =====================================================================
# SHAP computation for a single user
# =====================================================================
def compute_shap_user(
    user_id: int,
    user_data: pd.DataFrame,
    feature_cols: List[str],
    xgb_params: Dict[str, Any],
    trained_model: xgb.XGBClassifier = None
) -> tuple:
    """Compute TreeSHAP values for one user's model.

    This function performs the following steps:

    1. Split the user's data into training and test sets (time-based).
    2. Use a pre-trained model (from train_user_model) or fit a new one.
    3. Initialize a TreeExplainer on the fitted XGBoost model.
    4. Compute SHAP values for all test-set observations.
    5. Aggregate into per-feature mean signed SHAP and mean absolute SHAP.

    **Why TreeSHAP and not KernelSHAP?**
    TreeSHAP exploits the internal tree structure to compute exact SHAP
    values in polynomial time. KernelSHAP, by contrast, is model-agnostic
    but requires sampling from the feature space and is exponentially
    slower. For tree-based models with 100 estimators, TreeSHAP is the
    appropriate and efficient choice (Lundberg et al., 2018).

    **SHAP value interpretation in the habit-strength context:**
    - A positive SHAP value for feature j at observation i means that
      the value of feature j *increased* the predicted posting probability
      relative to the baseline for that observation.
    - In our theoretical framework, features with large mean |SHAP|
      values are those most strongly implicated in cue-dependent
      automaticity -- they are the contextual cues that most reliably
      modulate posting behavior.

    Parameters
    ----------
    user_id : int
        User identifier.
    user_data : pd.DataFrame
        All observations for this user.
    feature_cols : list of str
        Predictor column names.
    xgb_params : dict
        XGBoost hyperparameters (used only if trained_model is None).
    trained_model : xgb.XGBClassifier or None
        Pre-fitted model from train_user_model(). If None, a new model
        is trained internally.

    Returns
    -------
    tuple
        - result (dict or None): Dictionary with user_id, auc, n_test,
          n_samples, and a feature_importance DataFrame.
        - error (str or None): Failure reason.
    """
    user_data = user_data.sort_values('window_start').reset_index(drop=True)

    if len(user_data) < MIN_SAMPLES:
        return None, "Insufficient samples"

    # Time-based split.
    train_size = int(len(user_data) * TRAIN_RATIO)
    train_data, test_data = user_data.iloc[:train_size], user_data.iloc[train_size:]

    X_train = train_data[feature_cols].values.astype(np.float32)
    y_train = train_data['y_it'].values
    X_test = test_data[feature_cols].values.astype(np.float32)
    y_test = test_data['y_it'].values

    # Ensure both classes are present in the test set for valid AUC.
    n_pos, n_neg = y_test.sum(), len(y_test) - y_test.sum()
    if n_pos < 2 or n_neg < 2:
        return None, "Test imbalance"

    try:
        # Use the pre-trained model if provided; otherwise fit a new one.
        if trained_model is None:
            model = xgb.XGBClassifier(**xgb_params)
            model.fit(X_train, y_train)
        else:
            model = trained_model

        # ------------------------------------------------------------------
        # TreeSHAP explainer initialization
        # ------------------------------------------------------------------
        # TreeExplainer uses the internal tree structure for exact SHAP
        # computation. The 'model' argument must be an XGBoost, LightGBM,
        # CatBoost, or scikit-learn tree model.
        explainer = shap.TreeExplainer(model)

        # shap_values shape: (n_test_samples, n_features).
        # For binary classification with XGBoost's binary:logistic objective,
        # shap_values returns a single array for the positive class (class 1).
        # If a list is returned (multi-class case), we take the second element.
        shap_values = explainer.shap_values(X_test)
        if isinstance(shap_values, list):
            shap_values = shap_values[1]

        # ------------------------------------------------------------------
        # Aggregate feature importance from SHAP values
        # ------------------------------------------------------------------
        # Mean absolute SHAP: average magnitude of influence (direction-agnostic).
        # This is the primary feature importance metric used in the paper.
        mean_abs_shap = np.mean(np.abs(shap_values), axis=0)

        # Mean signed SHAP: average directional influence.
        # A large positive value means the feature generally increases
        # predicted posting probability; a negative value means suppression.
        mean_shap = np.mean(shap_values, axis=0)

        # ------------------------------------------------------------------
        # AUC on the test set (for diagnostic consistency)
        # ------------------------------------------------------------------
        y_pred = model.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test, y_pred)

        return {
            'user_id': user_id,
            'auc': auc,
            'n_test': len(X_test),
            'n_samples': len(user_data),
            'feature_importance': pd.DataFrame({
                'feature': feature_cols,
                'mean_abs_shap': mean_abs_shap,
                'mean_shap': mean_shap,
            }),
        }, None
    except Exception as e:
        return None, str(e)


# =====================================================================
# Habit strength group assignment
# =====================================================================
def assign_groups(df: pd.DataFrame) -> None:
    """Assign tertile-based habit strength groups (low/medium/high).

    Groups are defined by the empirical quartiles of the HS distribution
    across all successfully modeled users (see Section 4.1.5).

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with a 'habit_strength' column. Modified in-place.
    """
    q1, q3 = df['habit_strength'].quantile(0.25), df['habit_strength'].quantile(0.75)
    def assign(hs):
        return 'low' if hs < q1 else ('medium' if hs < q3 else 'high')
    df['group'] = df['habit_strength'].apply(assign)
    logger.info(f"Groups: low={q1:.4f}, medium=[{q1:.4f},{q3:.4f}), high={q3:.4f}")


# =====================================================================
# Main pipeline
# =====================================================================
def main():
    """Execute the combined Step 2 + Step 3 pipeline.

    Workflow:
    1. Load filtered data.
    2. For each user: train model, compute HS, compute SHAP values.
    3. Aggregate SHAP values across users -> global feature importance.
    4. Save habit-strength scores, global SHAP summary, and per-user SHAP.
    """

    # ------------------------------------------------------------------
    # 1. Load data
    # ------------------------------------------------------------------
    df, feature_cols = load_data(INPUT_PATH)

    # ------------------------------------------------------------------
    # 2. GPU setup
    # ------------------------------------------------------------------
    if USE_GPU:
        try:
            XGB_PARAMS['tree_method'] = 'gpu_hist'
            xgb.DeviceQuantileDMatrix([], [])
            logger.info("使用 XGBoost GPU 加速")
        except Exception:
            logger.warning("GPU 初始化失败，使用 CPU 运行")
            XGB_PARAMS['tree_method'] = 'hist'
            XGB_PARAMS['device'] = 'cpu'

    # ================================================================
    # 3. Per-user loop: train model → compute habit strength → compute SHAP
    # ================================================================
    # This loop combines Step 2 (habit strength) and Step 3 (SHAP) into a
    # single pass over users. The trained model from Step 2 is reused for
    # SHAP computation, avoiding redundant fitting.
    logger.info(f"Training models and computing SHAP for {df['user_id'].nunique()} users")
    habit_results, failed_habit = [], []
    shap_results, failed_shap = [], []

    for user_id, user_data in tqdm(df.groupby('user_id'), desc="Users", unit="user"):
        if MAX_USERS and len(habit_results) >= MAX_USERS:
            break

        # --- Step 2: Model training and habit strength ---
        habit_result, error, model = train_user_model(
            user_id, user_data, feature_cols, XGB_PARAMS
        )
        if habit_result:
            habit_results.append(habit_result)

            # --- Step 3: SHAP computation (reuses the trained model) ---
            shap_result, shap_error = compute_shap_user(
                user_id, user_data, feature_cols, XGB_PARAMS, model
            )
            if shap_result:
                shap_results.append(shap_result)
            else:
                failed_shap.append((user_id, shap_error))
        else:
            failed_habit.append((user_id, error))

    # ================================================================
    # 4a. Save habit strength results
    # ================================================================
    habit_df = pd.DataFrame(habit_results)
    assign_groups(habit_df)

    HABIT_STRENGTH_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    habit_df.to_csv(HABIT_STRENGTH_OUTPUT_PATH, index=False)
    logger.info(f"Saved: {HABIT_STRENGTH_OUTPUT_PATH}")

    if failed_habit:
        failed_df = pd.DataFrame(failed_habit, columns=['user_id', 'reason'])
        failed_path = HABIT_STRENGTH_OUTPUT_PATH.parent / 'habit_strength_failed.csv'
        failed_df.to_csv(failed_path, index=False)
        logger.info(f"Saved failed users: {failed_path} ({len(failed_habit)} users)")

    # ================================================================
    # 4b. Aggregate and save SHAP results
    # ================================================================
    # Concatenate per-user feature-importance DataFrames.
    all_fi = pd.concat([r['feature_importance'] for r in shap_results])

    # Global feature importance: average across all users.
    # Features are ranked by mean |SHAP| (descending), which reflects the
    # average magnitude of each feature's contribution to prediction,
    # irrespective of direction.
    global_imp = all_fi.groupby('feature').agg({
        'mean_abs_shap': 'mean',
        'mean_shap': 'mean'
    }).sort_values('mean_abs_shap', ascending=False).reset_index()

    OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

    # --- Global feature importance CSV ---
    global_imp.to_csv(OUTPUT_PATH / 'global_feature_importance.csv', index=False)
    logger.info(f"Saved: global_feature_importance.csv")

    # --- Per-user SHAP summary ---
    # Each row = one user; columns = signed and absolute SHAP for each feature.
    user_summary = []
    for r in shap_results:
        fi = r['feature_importance'].set_index('feature')
        row = {
            'user_id': r['user_id'],
            'auc': r['auc'],
            'n_test': r['n_test'],
            'n_samples': r['n_samples']
        }
        # Append both signed and absolute mean SHAP for every feature.
        for feat in feature_cols:
            if feat in fi.index:
                row[f'{feat}_shap'] = fi.loc[feat, 'mean_shap']
                row[f'{feat}_abs_shap'] = fi.loc[feat, 'mean_abs_shap']
        user_summary.append(row)
    pd.DataFrame(user_summary).to_csv(OUTPUT_PATH / 'user_shap_summary.csv', index=False)
    logger.info(f"Saved: user_shap_summary.csv")

    if failed_shap:
        failed_df = pd.DataFrame(failed_shap, columns=['user_id', 'reason'])
        failed_path = OUTPUT_PATH / 'shap_failed.csv'
        failed_df.to_csv(failed_path, index=False)
        logger.info(f"Saved failed users: {failed_path} ({len(failed_shap)} users)")

    # ================================================================
    # Console summary
    # ================================================================
    print("\n" + "=" * 50)
    print(f"Habit Strength - Success: {len(habit_df)}, Failed: {len(failed_habit)}")
    print(f"SHAP Analysis  - Success: {len(shap_results)}, Failed: {len(failed_shap)}")
    print(f"Mean AUC: {habit_df['auc'].mean():.4f}")
    print(f"Mean HS: {habit_df['habit_strength'].mean():.4f}")
    print("\nTop 5 features by mean |SHAP|:")
    for i, row in global_imp.head(5).iterrows():
        print(f"  {i+1}. {row['feature']}: |SHAP| = {row['mean_abs_shap']:.6f}, "
              f"SHAP = {row['mean_shap']:+.6f}")
    print("=" * 50)


if __name__ == '__main__':
    main()
