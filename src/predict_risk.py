import pandas as pd
import joblib

DATA_PATH = "data/processed/dataset.csv"
MODEL_PATH = "models/risk_model.joblib"
META_PATH = "models/feature_cols.joblib"

model = joblib.load(MODEL_PATH)
feature_cols = joblib.load(META_PATH)

df = pd.read_csv(DATA_PATH)

# Use the most recent minute in your dataset
latest_minute = df["minute"].max()
latest = df[df["minute"] == latest_minute].copy()

X = latest[feature_cols]
latest["risk_score"] = model.predict_proba(X)[:, 1]

def bucket(score: float) -> str:
    if score >= 0.80:
        return "HIGH"
    elif score >= 0.40:
        return "MED"
    else:
        return "LOW"

latest["risk_level"] = latest["risk_score"].apply(bucket)

# Show top risky apps first
out = latest.sort_values("risk_score", ascending=False)[
    ["minute", "app_name", "risk_score", "risk_level", "cpu_max", "cpu_mean", "mem_mean"]
]

print("\n=== Risk Scores (Latest Minute) ===")
print(out.to_string(index=False))