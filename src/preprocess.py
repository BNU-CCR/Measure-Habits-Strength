#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Step 1: Data Preparation and Feature Engineering
================================================

This script implements the data filtering and feature engineering procedures
described in the manuscript (Sections 4.1.1 and 4.1.3).

Purpose
-------
Transform raw hourly-interval posting sequences into an analysis-ready dataset
by (a) excluding users who fail quality thresholds, (b) converting time-based
features to a consistent hourly unit, (c) removing collinear redundant features,
and (d) one-hot encoding categorical temporal variables.

Theoretical Motivation
----------------------
Social media habit strength is operationalized as the extent to which contextual
cues (temporal rhythms, recent activity patterns) can discriminate between
moments of posting (y = 1) and non-posting (y = 0). To estimate person-specific
models reliably, we require users with sufficient behavioral signal: enough
posting events to train a classifier, and enough temporal spread to capture
diurnal and weekly rhythms (see Section 4.1.1: Data and Sample).

Feature Engineering Decisions
-----------------------------
1. **Unit consistency (hours).** All time-lag features are expressed in hours.
   The raw `time_since_last_post_minutes` is divided by 60 to produce
   `time_since_last_post_hours`. This ensures that coefficient magnitudes
   are interpretable on a common temporal scale and avoids numerical
   precision issues from large minute-valued features.

2. **Collinearity removal.** `time_since_last_post_log` is dropped because
   it is a deterministic log-transform of the minutes variable and thus
   perfectly collinear. Retaining both would inflate feature importance
   estimates in SHAP analyses without adding information (see Section 4.1.3).

3. **One-hot encoding of cyclic temporal variables.** `hour_of_day` (0--23)
   and `day_of_week` (1--7) are nominal categories representing qualitatively
   distinct temporal contexts. Unlike continuous circular encodings (sine/cosine),
   one-hot encoding allows the model to learn non-monotonic, hour-specific
   effects (e.g., elevated posting probability at 09:00 and 21:00 but not at
   intermediate hours). This choice prioritizes flexibility over parsimony
   and yields 24 + 7 = 31 binary indicators.

User Filtering Criteria (Section 4.1.1)
---------------------------------------
- **Minimum posting rate (0.1 posts/day):** Excludes users with fewer than
  approximately 3 posts per month, for whom there is insufficient behavioral
  signal to estimate habit strength reliably.
- **Maximum posting rate (10 posts/day):** Excludes suspected bots and
  institutional accounts. Human posting rarely exceeds 10 posts/day sustained
  over months; higher rates suggest automated activity.
- **Minimum observation span (90 days):** Ensures users have a sufficiently
  long temporal window to capture weekly rhythms and seasonal patterns.

References
----------
Zhang, L., Xi, Q., Xu, X., & Wu, Y. (2026). Beyond Posting Frequency:
Measuring Social Media Posting Habit Strength Through Context-Sensitive
Predictability. Manuscript submitted to *Communication Methods and Measures*.
"""

import logging
import numpy as np
import pandas as pd
from pathlib import Path

# ---------------------------------------------------------------------------
# Logging configuration
# ---------------------------------------------------------------------------
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

# ============================================================
# File paths -- resolved relative to this script's location
# within the project tree (src/ -> project root).
# ============================================================
PROJECT_ROOT = Path(__file__).resolve().parent.parent
INPUT_PATH = PROJECT_ROOT / "data" / "features_with_labels.csv"
"""Path to the raw feature-label dataset.

This CSV contains one row per user-interval pair with columns:
- user_id: Unique user identifier (integer).
- window_start: Timestamp marking the start of the hourly interval.
- post_count: Number of posts in the interval.
- y_it: Binary outcome (1 = posted at least once, 0 = otherwise).
- hour_of_day: Integer 0--23.
- day_of_week: Integer 1--7 (Monday = 1).
- is_weekend: Binary indicator (1 = Saturday or Sunday).
- time_since_last_post_minutes: Elapsed minutes since the user's prior post.
- time_since_last_post_log: Natural log of the above.
- short_term_activity_6h: Number of posts in the preceding 6 hours.
- short_term_activity_24h: Number of posts in the preceding 24 hours.
- short_term_activity_7d: Number of posts in the preceding 7 days.
- window_posting_streak: Number of consecutive prior windows with posting.
- daily_posting_streak: Number of consecutive prior days with >= 1 post.
- cumulative_post_rate: Cumulative posts / cumulative intervals up to t.
- user_id_incorrect: Corrupted integer-overflow column (to be excluded).
"""

OUTPUT_PATH = PROJECT_ROOT / "output" / "results" / "filtered_data.csv"
"""Path where the filtered, feature-engineered dataset is saved.

This output is the input to Steps 2 and 3 (model training and SHAP analysis).
"""

# ============================================================
# Column classification
# ============================================================
EXCLUDE_COLS = ["user_id", "window_start", "post_count", "y_it", "user_id_incorrect"]
"""Columns that are NOT predictive features.

- user_id: Subject identifier, not a predictor.
- window_start: Timestamp; temporal information is encoded in features.
- post_count: Used only to compute y_it; including it would cause leakage.
- y_it: The target variable; must not appear among predictors.
- user_id_incorrect: Corrupted overflow column from data export.
"""

# ============================================================
# Feature engineering: columns to remove
# ============================================================
DROP_COLS = ["time_since_last_post_minutes", "time_since_last_post_log"]
"""Features dropped during engineering.

- time_since_last_post_minutes: Replaced by the hours-scaled equivalent
  (see engineer_features() below). Retaining both would be redundant.
- time_since_last_post_log: Deterministic monotonic transform of the
  minutes variable. Dropped to avoid collinearity. The XGBoost model
  can learn nonlinear effects of time_since_last_post_hours directly,
  making an explicit log-transform unnecessary (see Section 4.1.3).
"""

# ============================================================
# Categorical encoding targets
# ============================================================
CATEGORICAL_FEATURES = ["hour_of_day", "day_of_week"]
"""Temporal variables to one-hot encode.

Hour-of-day (0--23) and day-of-week (1--7) are treated as nominal categories
rather than continuous or circular variables. This encoding allows the model
to capture non-monotonic, hour-specific posting patterns (e.g., elevated
activity during commuting hours and late evening, with a midday trough).

The alternative -- sine/cosine circular encoding -- assumes a single
sinusoidal rhythm (one peak, one trough per cycle), which is too restrictive
for social media behavior that often shows bimodal or trimodal diurnal patterns
(Golder, Wilkinson, & Huberman, 2007; Golder & Macy, 2011).
"""

# ============================================================
# User-level quality thresholds (Section 4.1.1)
# ============================================================
MIN_POSTING_RATE = 0.1
"""Minimum average posts per day (float).

Users below this threshold (~3 posts/month) have too few positive instances
for reliable person-specific model estimation. With a typical observation
span of 180--365 days at hourly resolution, a user at 0.1 posts/day has
roughly 18--36 posting events -- near the minimum for an 80/20 time-based
train/test split to retain at least 2 positive instances in each partition.
"""

MAX_POSTING_RATE = 10.0
"""Maximum average posts per day (float).

Accounts exceeding 10 posts/day sustained over the observation period are
treated as likely bots, institutional accounts, or automated content feeds.
This threshold is conservative: even heavy human users rarely sustain
double-digit daily posting across months (see boyd, Golder, & Lotan, 2010
for typical human posting rates).
"""

MIN_TIME_SPAN_DAYS = 90
"""Minimum observation period in days (integer).

Users with fewer than 90 days between their first and last recorded post are
excluded. A minimum of ~3 months ensures sufficient temporal coverage to
capture weekly cyclicity (at least 12 full weeks) and provides enough hourly
intervals (~2,160) for stable model estimation.
"""


# =====================================================================
# Feature engineering function
# =====================================================================
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Apply feature engineering transformations to the raw dataset.

    This function performs two operations in sequence:

    1. **Unit conversion (minutes -> hours).** The raw feature
       `time_since_last_post_minutes` is divided by 60 to produce
       `time_since_last_post_hours`. Expressing time lags in hours
       (rather than minutes) yields coefficients on a scale comparable
       to other hourly-aggregated features (e.g., short_term_activity_6h).

    2. **Collinearity removal.** The log-transformed time variable and
       the original minutes variable are dropped. XGBoost's tree-based
       structure can approximate nonlinear transformations of continuous
       inputs through recursive partitioning, making explicit log
       transforms redundant (Chen & Guestrin, 2016).

    Parameters
    ----------
    df : pd.DataFrame
        Raw input data with columns including
        `time_since_last_post_minutes` and `time_since_last_post_log`.

    Returns
    -------
    pd.DataFrame
        Transformed DataFrame with `time_since_last_post_hours` added
        and the two redundant columns removed.
    """
    df = df.copy()

    # Convert minutes to hours before dropping the source column.
    # Guard against re-running on already-engineered data.
    if "time_since_last_post_hours" not in df.columns:
        if "time_since_last_post_minutes" in df.columns:
            logger.info("Creating time_since_last_post_hours (minutes / 60)")
            df["time_since_last_post_hours"] = df["time_since_last_post_minutes"] / 60.0

    # Remove redundant/collinear columns.
    # Drop only those that actually exist (idempotent on re-run).
    logger.info(f"Dropping collinear features: {DROP_COLS}")
    df = df.drop(columns=[c for c in DROP_COLS if c in df.columns])

    return df


# =====================================================================
# Categorical encoding function
# =====================================================================
def encode_categorical(df: pd.DataFrame) -> tuple:
    """One-hot encode categorical temporal features.

    Converts `hour_of_day` (24 levels) and `day_of_week` (7 levels) into
    31 binary indicator columns using dummy coding. The original categorical
    columns are dropped after encoding.

    **Why one-hot instead of ordinal or circular encoding?**
    Hour-of-day and day-of-week effects on posting behavior are typically
    non-monotonic: for example, posting probability may be elevated at
    hours 8, 12, and 20 but depressed at hours 3 and 15. An ordinal
    encoding (0--23 as a single numeric feature) would force the model
    to learn a single monotonic or quadratic relationship, which is
    insufficient to capture such multi-modal patterns. One-hot encoding
    gives the model full flexibility to learn a separate effect for each
    hour and each day.

    The trade-off is increased dimensionality (31 additional features),
    but XGBoost handles this efficiently through its column-subsampling
    and regularization mechanisms.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing `hour_of_day` and `day_of_week` columns.

    Returns
    -------
    tuple
        - df_encoded (pd.DataFrame): Data with one-hot columns appended
          and original categorical columns removed.
        - feature_cols (list of str): Names of all columns to be used
          as model features (i.e., excluding ID, timestamp, and target).
        - encoded_cols (list of str): Names of the newly created dummy
          columns, for logging and verification.
    """
    df_encoded = df.copy()
    encoded_cols = []

    for col in CATEGORICAL_FEATURES:
        if col not in df.columns:
            continue
        # pd.get_dummies with dtype=np.int8 minimizes memory footprint.
        # prefix_sep="_" yields names like "hour_of_day_0", "hour_of_day_1", ...
        dummies = pd.get_dummies(df[col], prefix=col, prefix_sep="_", dtype=np.int8)
        df_encoded = df_encoded.drop(columns=[col])
        df_encoded = pd.concat([df_encoded, dummies], axis=1)
        encoded_cols.extend(dummies.columns.tolist())

    # Recompute feature list after encoding: all columns except identifiers,
    # timestamps, post counts, and the target variable.
    feature_cols = [col for col in df_encoded.columns if col not in EXCLUDE_COLS]
    return df_encoded, feature_cols, encoded_cols


# =====================================================================
# Main pipeline
# =====================================================================
def main():
    """Execute the full data preparation pipeline.

    Workflow:
    1. Load the raw feature-label dataset.
    2. Compute per-user posting statistics (rate, duration).
    3. Apply quality filters (minimum rate, maximum rate, minimum span).
    4. Engineer features (unit conversion, collinearity removal).
    5. One-hot encode categorical temporal variables.
    6. Save the filtered, engineered dataset and a feature manifest.
    """

    # ------------------------------------------------------------------
    # 1. Load raw data
    # ------------------------------------------------------------------
    logger.info(f"Loading data from {INPUT_PATH}")
    df = pd.read_csv(INPUT_PATH, encoding="gbk")
    df["window_start"] = pd.to_datetime(df["window_start"])

    logger.info(f"  Total rows: {len(df):,}")
    logger.info(f"  Total users: {df['user_id'].nunique():,}")
    logger.info(
        f"  Hourly observations per user: {len(df)/df['user_id'].nunique():.1f}"
    )
    logger.info(f"  Original features: {list(df.columns)}")

    # ------------------------------------------------------------------
    # 2. Compute per-user posting statistics
    # ------------------------------------------------------------------
    # Aggregate to user level: total posts and temporal span.
    user_stats = df.groupby("user_id").agg(
        {"post_count": "sum", "window_start": ["min", "max"]}
    )
    user_stats.columns = ["total_posts", "first_post", "last_post"]

    # Duration in days between first and last observed post.
    # Clipped at 1 day to avoid division-by-zero for single-day users.
    user_stats["duration_days"] = (
        (user_stats["last_post"] - user_stats["first_post"]).dt.total_seconds()
        / (24 * 3600)
    ).clip(lower=1)

    # Average posting rate: total posts / observation duration in days.
    user_stats["posting_rate"] = user_stats["total_posts"] / user_stats["duration_days"]

    # ------------------------------------------------------------------
    # 3. Apply quality filters (Section 4.1.1)
    # ------------------------------------------------------------------
    # Retain only users satisfying all three criteria simultaneously.
    valid_users = user_stats[
        (user_stats["posting_rate"] >= MIN_POSTING_RATE)
        & (user_stats["posting_rate"] <= MAX_POSTING_RATE)
        & (user_stats["duration_days"] >= MIN_TIME_SPAN_DAYS)
    ].index.tolist()

    n_filtered = len(user_stats) - len(valid_users)
    df = df[df["user_id"].isin(valid_users)].copy()

    logger.info(f"  Filtered {n_filtered} users")
    logger.info(f"  Remaining users: {len(valid_users):,}")
    logger.info(f"  Remaining rows: {len(df):,}")

    # ------------------------------------------------------------------
    # 4. Feature engineering
    # ------------------------------------------------------------------
    logger.info("Feature engineering...")
    df = engineer_features(df)
    logger.info(f"  Features after engineering: {list(df.columns)}")

    # ------------------------------------------------------------------
    # 5. One-hot encoding (Section 4.1.3)
    # ------------------------------------------------------------------
    logger.info("One-Hot encoding categorical features...")
    logger.info(f"  Categorical: {CATEGORICAL_FEATURES}")

    df_encoded, feature_cols, encoded_cols = encode_categorical(df)

    logger.info(f"  Encoded columns: {len(encoded_cols)}")
    logger.info(f"  Total features: {len(feature_cols)}")
    logger.info(f"  Final features: {feature_cols}")

    # ------------------------------------------------------------------
    # 6. Persist outputs
    # ------------------------------------------------------------------
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df_encoded.to_csv(OUTPUT_PATH, index=False)

    # Save a plain-text manifest of feature names for downstream scripts.
    feature_path = OUTPUT_PATH.parent / "feature_cols.txt"
    with open(feature_path, "w", encoding="utf-8") as f:
        for feat in feature_cols:
            f.write(f"{feat}\n")

    logger.info(f"  Saved: {OUTPUT_PATH}")
    logger.info(f"  Feature list: {feature_path}")


if __name__ == "__main__":
    main()
