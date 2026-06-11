import pandas as pd
import numpy as np
import joblib
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(SCRIPT_DIR, 'diabetes_data_upload.csv')
MODEL_DIR = os.path.join(SCRIPT_DIR, 'saved_models')
os.makedirs(MODEL_DIR, exist_ok=True)

# 1. Load Dataset
df = pd.read_csv(DATASET_PATH)
print(f"Loaded dataset: {df.shape[0]} rows, {df.shape[1]} columns")

# 2. Encode categorical columns
le_dict = {}
for col in df.columns:
    if not pd.api.types.is_numeric_dtype(df[col]):
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        le_dict[col] = le
        print(f"Encoded '{col}': {list(le.classes_)}")

feature_names = [c for c in df.columns if c != 'class']
X = df[feature_names].values.astype(float)
y = df['class'].values.astype(int)

# 3. Train & Save Baseline Model (All 16 features)
rf_baseline = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
rf_baseline.fit(X, y)
print("Trained Baseline Random Forest (16 features)")

# 4. Train & Save PSO Model (13 features)
# PSO Selected mask from report.log: [1 1 1 1 0 1 1 1 1 1 0 1 1 0 1 1]
pso_mask = np.array([1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 0, 1, 1, 0, 1, 1], dtype=bool)
pso_feature_names = [feature_names[i] for i in range(len(feature_names)) if pso_mask[i]]
X_pso = X[:, pso_mask]

rf_pso = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
rf_pso.fit(X_pso, y)
print(f"Trained PSO Random Forest ({len(pso_feature_names)} features): {pso_feature_names}")

# 5. Save all assets
joblib.dump(rf_baseline, os.path.join(MODEL_DIR, 'rf_baseline.joblib'))
joblib.dump(rf_pso, os.path.join(MODEL_DIR, 'rf_pso.joblib'))
joblib.dump(le_dict, os.path.join(MODEL_DIR, 'label_encoders.joblib'))
joblib.dump(feature_names, os.path.join(MODEL_DIR, 'feature_names.joblib'))
joblib.dump(pso_feature_names, os.path.join(MODEL_DIR, 'pso_feature_names.joblib'))
joblib.dump(pso_mask, os.path.join(MODEL_DIR, 'pso_mask.joblib'))

print(f"\nAll models and encoders saved to: {MODEL_DIR}")
print("Files saved:")
for f in os.listdir(MODEL_DIR):
    print(f"  - {f}")
