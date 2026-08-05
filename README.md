# Beyond Posting Frequency: Measuring Social Media Posting Habit Strength Through Context-Sensitive Predictability

> Companion code repository for the manuscript submitted to *Communication Methods and Measures*.

## Paper Overview

Social media posting is commonly treated as intentional and goal-directed, yet repeated posting can also develop into a habit — a learned context–response disposition shaped by recurring situational cues. This study operationalizes **posting habit strength as person-specific, out-of-sample context-sensitive predictability** derived from longitudinal digital traces.

Using time-stamped Weibo posting records (N = 18,782 users, ~4.2M posts), we organize each user's behavioral stream into hourly posting and non-posting intervals, train person-specific XGBoost models to predict posting from temporal context indicators and sequential behavioral-history features, and quantify habit strength via held-out AUC. Three studies:

- **Study 1** establishes the digital-trace-based measure and demonstrates that posting behavior contains systematic contextual structure beyond chance-level predictability.
- **Study 2** uses SHAP to decompose feature contributions, revealing that posting recency, recent behavioral activity, and daily continuity dominate predictions, with weekly temporal recurrence providing additional structure.
- **Study 3** evaluates reliability (odd/even split-sample consistency, *r* = 0.918) and structural robustness (permutation-based validation).

## Repository Structure

```
Measure-Habits-Strength/
├── README.md                          # This file
├── requirements.txt                   # Python dependencies
├── src/                               # Analysis pipeline scripts
│   ├── preprocess.py                  # Section 4.1: Data filtering + feature engineering
│   ├── RQ1.py                         # Study 1 / RQ1: Per-user XGBoost, HS = AUC − 0.5
│   ├── RQ2.py                         # Study 2 / RQ2: TreeSHAP explainability (+ RQ1)
│   ├── Fig3.py                        # Study 3 / Figure 3: Odd-even split-half reliability
│   ├── Fig4.py                        # Study 3 / Figure 4: Permutation-based validation
│   ├── descriptives.py                # Section 4.1.1: Sample descriptives + demographics
│   ├── figures.py                     # Publication-quality figures (panels a–e)
│   └── shap_process.ipynb             # SHAP post-processing notebook
├── output/                            # Generated outputs (git-ignored)
│   ├── figures/                       # PNG/PDF figures
│   ├── results/                       # CSVs (habit_strength, stability, etc.)
│   ├── shap/                          # SHAP summary CSVs
│   └── reports/                       # Auto-generated analysis reports (.md)
└── data/                              # Input data (see Data section below)
    ├── features_with_labels.csv       # Main modeling input
    └── user_registration.csv          # Demographics
```

## Key Dependencies

- Python ≥ 3.9
- `xgboost` ≥ 1.7 — person-specific gradient-boosted tree models
- `shap` ≥ 0.42 — TreeSHAP feature attribution
- `scikit-learn` ≥ 1.2 — AUC computation, train/test splitting
- `pandas` ≥ 1.5, `numpy` ≥ 1.23 — data manipulation
- `matplotlib` ≥ 3.6, `seaborn` ≥ 0.12 — visualization
- `scipy` — statistical tests
- `tqdm` — progress bars

Install: `pip install -r requirements.txt`

## Data

The anonymized dataset supporting the findings of this study will be deposited in an OSF repository and made publicly available upon publication. The raw data consist of time-stamped Weibo posting logs (user ID, posting time, post type).

**Required input files** (place in `data/`):

| File | Description |
|------|-------------|
| `features_with_labels.csv` | Hourly interval sequences with contextual features and binary `y_it` labels |
| `user_registration.csv` | User demographics (`user_id`, `gender`, `registration_date`) |

## Usage

Scripts should be run from the project root (`Measure-Habits-Strength/`). All paths are relative to the project root via `Path(__file__).resolve().parent.parent`.

```bash
# Section 4.1: Preprocess data — filter users + One-Hot encode categorical features
python src/preprocess.py

# Study 1 / RQ1: Train per-user XGBoost models and compute habit-strength scores
python src/RQ1.py

# Study 2 / RQ2: Run SHAP analysis (also computes habit strength — can replace RQ1)
python src/RQ2.py

# Section 4.1.1: Sample descriptives and user statistics
python src/descriptives.py

# Study 3 / Figure 3: Split-sample reliability (odd/even day split-half)
python src/Fig3.py

# Study 3 / Figure 4: Permutation-based structural validation
python src/Fig4.py

# Generate publication figures (requires RQ1/RQ2 + Fig3 + Fig4 outputs)
python src/figures.py
```

### Typical Workflow

```bash
# Study 1 (RQ1): Measure Establishment
python src/preprocess.py
python src/RQ1.py

# Study 2 (RQ2): SHAP Interpretation
python src/RQ2.py

# Study 3: Reliability & Robustness
python src/Fig3.py   # Split-sample reliability → Figure 3
python src/Fig4.py   # Permutation validation → Figure 4

# Descriptive statistics & figures
python src/descriptives.py
python src/figures.py
```

### Model Parameters (XGBoost)

```python
{
    "objective": "binary:logistic",
    "eval_metric": "auc",
    "learning_rate": 0.1,
    "max_depth": 4,
    "min_child_weight": 1,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "n_estimators": 100,
    "random_state": 42,
}
```

### Habit Strength Operationalization

Habit strength is defined as **HS = AUC − 0.5**, where AUC is the area under the ROC curve from a user-specific XGBoost model predicting momentary posting behavior from contextual cues.

Users are grouped by quartiles:
- **Low**: HS < Q₁ (25th percentile)
- **Medium**: Q₁ ≤ HS < Q₃ (75th percentile)
- **High**: HS ≥ Q₃

### Feature Engineering

| Original Feature | Action | Reason |
|-----------------|--------|--------|
| `time_since_last_post_minutes` | → `time_since_last_post_hours` | Unit consistency (hours) |
| `time_since_last_post_log` | **DROPPED** | Collinear with minutes (log transform) |
| `hour_of_day` | One-Hot (24 dummies) | Categorical |
| `day_of_week` | One-Hot (7 dummies) | Categorical |

**Final features (38 after One-Hot encoding):**
- Temporal: `hour_of_day_*` (24), `day_of_week_*` (7), `is_weekend`
- Time-lag: `time_since_last_post_hours`
- Recent activity: `short_term_activity_6h`, `24h`, `7d`
- Streak: `window_posting_streak`, `daily_posting_streak`
- Baseline: `cumulative_post_rate`

### Output Files

| File | Description |
|------|-------------|
| `output/results/habit_strength.csv` | User-level habit strength (AUC, HS, group) |
| `output/results/filtered_data.csv` | Preprocessed data after filtering + One-Hot encoding |
| `output/shap/global_feature_importance.csv` | Aggregated SHAP importance across users |
| `output/shap/user_shap_summary.csv` | Per-user SHAP values |
| `output/results/odd_even_stability.csv` | Odd-even split-half results |
| `output/results/permutation_test.csv` | Permutation test results |
| `output/figures/fig1–5_*.png/pdf` | Publication-quality figures |

## Citation

If you use this code or the habit-strength measurement framework in your research, please cite the accompanying paper:

> Zhang, L., Xi, Q., Xu, X., & Wu, Y. (2026). Beyond Posting Frequency: Measuring Social Media Posting Habit Strength Through Context-Sensitive Predictability. Manuscript submitted to *Communication Methods and Measures*.

## License

Code will be released under the MIT License upon publication. Anonymized data will be available under CC-BY 4.0.
