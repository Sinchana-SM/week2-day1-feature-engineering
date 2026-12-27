# Week 2 – Feature Engineering & Encoding

## Learning objective
Practice categorical encoding, numerical feature scaling, and univariate feature selection using scikit-learn.

## Dataset
`data/student_performance_sample.csv` is a **synthetic demonstration dataset** created for this project. It is not collected from real students and must not be represented as real-world research data. Replace it with the approved dataset for your internship if one was assigned.

The sample target is `final_score`. The script expects these columns:
- Numeric: `study_hours`, `attendance_pct`, `previous_score`, `sleep_hours`
- Ordinal: `parental_education` (High School < Bachelor's < Master's < PhD)
- Nominal: `lunch_type`, `test_prep`
- Label-encoding demonstration: `gender`
- Target: `final_score`

If your dataset has different columns, edit the configuration constants near the top of `src/feature_engineering.py`.

## Setup
```bash
python -m venv venv
# Windows Git Bash:
source venv/Scripts/activate
# macOS/Linux:
source venv/bin/activate
pip install -r requirements.txt
python src/feature_engineering.py
```

## Tasks completed
### 1. Categorical encoding
- **LabelEncoder:** maps each class in the demonstration `gender` column to an integer. The numeric labels are identifiers, not a meaningful ranking. For ordinary input features, one-hot encoding is often safer for nominal categories.
- **OneHotEncoder:** creates one binary feature per category for `lunch_type` and `test_prep`. It avoids artificial ordering, but increases the number of columns.
- **OrdinalEncoder:** maps `parental_education` using an explicitly defined education order. This is appropriate because the categories have a meaningful order. It can still impose an assumption that category steps are comparable.

### 2. Scaling
The script compares:
- **StandardScaler:** subtracts the mean and divides by standard deviation. Useful for many distance- and gradient-based methods; sensitive to outliers.
- **MinMaxScaler:** maps each feature to [0, 1]. Preserves relative range but outliers can compress most observations.
- **RobustScaler:** subtracts the median and divides by the interquartile range. More robust to extreme values, though not immune to all distribution issues.

`outputs/scaling_distributions.png` contains original and transformed distributions. Scaling is fitted to the dataset in this educational demonstration; in a production ML workflow, fit transformations on training data only and apply the fitted transformer to validation/test data to prevent leakage.

### 3. Feature selection
`SelectKBest(score_func=f_regression, k=5)` ranks encoded predictors against numeric `final_score`. Results are saved to `outputs/feature_selection_scores.csv` and `outputs/top_5_features.csv`.

The `why_it_matters` descriptions are domain-level interpretations, not causal conclusions. F-scores measure univariate statistical association; they do not prove that a feature causes a higher score. Validate feature usefulness on a held-out dataset and with domain knowledge.

## Output files
- `label_encoding_results.csv`
- `onehot_encoding_results.csv`
- `ordinal_encoding_results.csv`
- `encoded_features.csv`
- `standard_scaled_features.csv`
- `minmax_scaled_features.csv`
- `robust_scaled_features.csv`
- `scaling_distributions.png`
- `feature_selection_scores.csv`
- `top_5_features.csv`
- `top_5_features.png`
- `analysis_summary.json`

## Git workflow
Use your own public repository and confirm the correct remote before pushing:
```bash
git status
git switch main
git pull origin main
git switch -c feat/aiml-W2-sinchana
git add .
git commit -m "feat: implement categorical encoding and feature scaling"
# Run the script and review generated outputs, then:
git add .
git commit -m "feat: add feature selection and engineering analysis"
git push -u origin feat/aiml-W2-sinchana
```

The requested commit phrase `feat: feature engineering — encoding and scaling` can be used for a further meaningful change if required. Do not create empty commits just to repeat a message.

## Note on the approved AI/ML 3M stack
This assignment's hands-on requirements are implemented with pandas, NumPy, Matplotlib, seaborn and scikit-learn. CrewAI, LangGraph, MLflow, Ragas and MLOps are not required to perform these three classical feature-engineering tasks unless your mentor separately asks for an experiment-tracking or agent workflow. MLflow can be added later to track runs; do not add unnecessary agent frameworks to a basic encoding/scaling exercise.
