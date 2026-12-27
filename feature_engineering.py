from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, OrdinalEncoder, StandardScaler, MinMaxScaler, RobustScaler
from sklearn.feature_selection import SelectKBest, f_regression

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "student_performance_sample.csv"
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

# Change DATA_PATH and TARGET if using your own dataset.
TARGET = "final_score"
ORDINAL_COLUMNS = ["parental_education"]
ORDINAL_ORDER = [["High School", "Bachelor's", "Master's", "PhD"]]
NOMINAL_COLUMNS = ["lunch_type", "test_prep"]
LABEL_COLUMN = "gender"
NUMERIC_CANDIDATES = ["study_hours", "attendance_pct", "previous_score", "sleep_hours"]

df = pd.read_csv(DATA_PATH)
if TARGET not in df:
    raise ValueError(f"Target '{TARGET}' not found. Update TARGET in src/feature_engineering.py.")
print("Dataset shape:", df.shape)
print(df.head())

# 1) Encoding demonstrations. LabelEncoder is demonstrated on one single categorical column.
le = LabelEncoder()
encoded_label = df[[LABEL_COLUMN]].copy()
encoded_label[LABEL_COLUMN + "_label_encoded"] = le.fit_transform(df[LABEL_COLUMN].astype(str))
encoded_label.to_csv(OUT / "label_encoding_results.csv", index=False)

ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
ohe_array = ohe.fit_transform(df[NOMINAL_COLUMNS].astype(str))
ohe_names = ohe.get_feature_names_out(NOMINAL_COLUMNS)
ohe_df = pd.DataFrame(ohe_array, columns=ohe_names)
ohe_df.to_csv(OUT / "onehot_encoding_results.csv", index=False)

oe = OrdinalEncoder(categories=ORDINAL_ORDER, handle_unknown="use_encoded_value", unknown_value=-1)
ordinal_df = pd.DataFrame(
    oe.fit_transform(df[ORDINAL_COLUMNS].astype(str)),
    columns=[c + "_ordinal_encoded" for c in ORDINAL_COLUMNS]
)
ordinal_df.to_csv(OUT / "ordinal_encoding_results.csv", index=False)

# Combined encoded feature matrix, excluding target.
numeric_cols = [c for c in NUMERIC_CANDIDATES if c in df.columns]
if not numeric_cols:
    raise ValueError("No configured numeric feature columns found. Update NUMERIC_CANDIDATES.")
combined = pd.concat([
    df[numeric_cols].reset_index(drop=True),
    ordinal_df.reset_index(drop=True),
    ohe_df.reset_index(drop=True)
], axis=1)
combined.to_csv(OUT / "encoded_features.csv", index=False)

# 2) Scaling. Fit scalers on the numeric columns only.
scalers = {
    "standard": StandardScaler(),
    "minmax": MinMaxScaler(),
    "robust": RobustScaler()
}
fig, axes = plt.subplots(4, 4, figsize=(16, 12))
for row, col in enumerate(numeric_cols[:4]):
    axes[row, 0].hist(df[col].dropna(), bins=18, density=True)
    axes[row, 0].set_title(f"{col}: original")
    for j, (name, scaler) in enumerate(scalers.items(), start=1):
        transformed = scaler.fit_transform(df[[col]]).ravel()
        axes[row, j].hist(transformed, bins=18, density=True)
        axes[row, j].set_title(f"{col}: {name}")
plt.tight_layout()
plt.savefig(OUT / "scaling_distributions.png", dpi=160)
plt.close()

scaled_frames = {}
for name, scaler in scalers.items():
    scaled = scaler.fit_transform(df[numeric_cols])
    scaled_frames[name] = pd.DataFrame(scaled, columns=numeric_cols)
for name, frame in scaled_frames.items():
    frame.to_csv(OUT / f"{name}_scaled_features.csv", index=False)

# 3) SelectKBest: regression target, numeric + ordinal + one-hot encoded predictors.
X = combined.copy()
y = pd.to_numeric(df[TARGET], errors="coerce")
valid = y.notna()
X, y = X.loc[valid], y.loc[valid]
selector = SelectKBest(score_func=f_regression, k=min(5, X.shape[1]))
selector.fit(X, y)
scores = pd.DataFrame({"feature": X.columns, "f_score": selector.scores_, "p_value": selector.pvalues_})
scores = scores.sort_values("f_score", ascending=False)
scores.to_csv(OUT / "feature_selection_scores.csv", index=False)
top5 = scores.head(5).copy()
top5["why_it_matters"] = top5["feature"].map({
    "study_hours": "Study time can directly reflect preparation and practice.",
    "attendance_pct": "Attendance can capture consistency and exposure to instruction.",
    "previous_score": "Prior achievement can indicate existing knowledge and learning progress.",
    "sleep_hours": "Sleep can be associated with attention, memory and learning readiness.",
    "parental_education_ordinal_encoded": "A proxy for educational background and available learning support.",
    "test_prep_Completed": "Indicates completion of structured test preparation.",
    "test_prep_Not Completed": "Indicates no structured test preparation.",
    "lunch_type_Free/Reduced": "May act as a socioeconomic-context proxy; interpret carefully.",
    "lunch_type_Standard": "May act as a socioeconomic-context proxy; interpret carefully."
}).fillna("This feature showed a comparatively strong statistical association in this sample; validate its meaning on the real dataset.")
top5.to_csv(OUT / "top_5_features.csv", index=False)

plt.figure(figsize=(9, 5))
plt.barh(top5["feature"][::-1], top5["f_score"][::-1])
plt.title("Top 5 features selected by SelectKBest (f_regression)")
plt.xlabel("F-statistic")
plt.ylabel("Feature")
plt.tight_layout()
plt.savefig(OUT / "top_5_features.png", dpi=160)
plt.close()

summary = {
    "rows": int(len(df)),
    "target": TARGET,
    "categorical_encoding": {
        "LabelEncoder": "Maps labels to integers. Useful for demonstrating label conversion; avoid using arbitrary label numbers as ordered model inputs.",
        "OneHotEncoder": "Creates binary columns for nominal categories. Avoids implying a ranking, but can increase dimensionality.",
        "OrdinalEncoder": "Maps ordered categories to integers. Use only when a real order exists; category order must be specified."
    },
    "scaling": {
        "StandardScaler": "Centers at mean 0 and scales to standard deviation 1; sensitive to outliers.",
        "MinMaxScaler": "Maps values to [0, 1] by default; strongly affected by outliers.",
        "RobustScaler": "Uses median and interquartile range; more resistant to outliers."
    },
    "feature_selection": "SelectKBest with f_regression selected the top five predictors based on univariate linear association with the numeric target. Scores do not prove causation."
}
(OUT / "analysis_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print("Completed. Outputs saved in:", OUT)
print(top5[["feature", "f_score", "why_it_matters"]].to_string(index=False))
