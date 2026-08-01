# Beyond Posting Frequency: Measuring Social Media Posting Habit Strength Through Context-Sensitive Predictability

> Companion code repository for the manuscript submitted to *Communication Methods and Measures*.

## Paper Overview

Social media posting is commonly treated as intentional and goal-directed, yet repeated posting can also develop into a habit — a learned context–response disposition shaped by recurring situational cues. This study operationalizes **posting habit strength as person-specific, out-of-sample context-sensitive predictability** derived from longitudinal digital traces.

Using time-stamped Weibo posting records (N = 18,782 users, ~4.2M posts), we organize each user's behavioral stream into hourly posting and non-posting intervals, train person-specific XGBoost models to predict posting from temporal context indicators and sequential behavioral-history features, and quantify habit strength via held-out AUC. Three studies:

- **Study 1** establishes the digital-trace-based measure and demonstrates that posting behavior contains systematic contextual structure beyond chance-level predictability.
- **Study 2** uses SHAP to decompose feature contributions, revealing that posting recency, recent behavioral activity, and daily continuity dominate predictions, with weekly temporal recurrence providing additional structure.
- **Study 3** evaluates reliability (odd/even split-sample consistency, *r* = 0.918) and structural robustness (permutation-based validation).

## Repository Structure



## Key Dependencies

- Python ≥ 3.9
- `xgboost` — person-specific gradient-boosted tree models
- `shap` — TreeSHAP feature attribution
- `scikit-learn` — AUC computation, train/test splitting
- `pandas`, `numpy` — data manipulation
- `matplotlib`, `seaborn` — visualization

Install: `pip install -r requirements.txt`

## Data

The anonymized dataset supporting the findings of this study will be deposited in an OSF repository and made publicly available upon publication. The raw data consist of time-stamped Weibo posting logs (user ID, posting time, post type). The preprocessing pipeline (`src/preprocess.py`) transforms these into the hourly interval sequences used for modeling.

## Usage

```bash
# 1. Preprocess raw posting logs into hourly interval sequences
python ...

# 2. Engineer temporal and sequential features
python ...

# 3. Train person-specific models and compute habit-strength scores
python ...

# 4. Run SHAP analysis
python ...

# 5. Split-sample reliability
python ...

# 6. Permutation-based structural validation
python ...
```

## Citation

If you use this code or the habit-strength measurement framework in your research, please cite the accompanying paper:

> Zhang, L., Xi, Q., Xu, X., & Wu, Y. (2026). Beyond Posting Frequency: Measuring Social Media Posting Habit Strength Through Context-Sensitive Predictability. Manuscript submitted to *Communication Methods and Measures*.

## License

Code will be released under the MIT License upon publication. Anonymized data will be available under CC-BY 4.0.
