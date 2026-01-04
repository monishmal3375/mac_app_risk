import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

DATA_PATH = "data/processed/dataset.csv"
MODEL_PATH = "models/risk_model.joblib"
META_PATH = "models/feature_cols.joblib"

feature_cols = [
    "cpu_mean", "cpu_max", "cpu_std",
    "mem_mean", "frontmost_rate", "samples",
    "cpu_mean_log1p", "cpu_max_log1p"
]

df = pd.read_csv(DATA_PATH)
X = df[feature_cols]
y = df["high_cpu_event"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

model = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    class_weight="balanced",
    n_jobs=-1
)

model.fit(X_train, y_train)
proba = model.predict_proba(X_test)[:, 1]

print("ROC-AUC:", roc_auc_score(y_test, proba))

# Save
import os
os.makedirs("models", exist_ok=True)
joblib.dump(model, MODEL_PATH)
joblib.dump(feature_cols, META_PATH)

print("✅ Saved model to:", MODEL_PATH)
print("✅ Saved feature list to:", META_PATH)