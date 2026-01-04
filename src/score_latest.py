import pandas as pd
import joblib
from pathlib import Path

DATA_PATH = Path("data/processed/dataset.csv")
MODEL_PATH = Path("models/risk_model.pkl")

FEATURES = [
    "cpu_mean","cpu_max","cpu_std","mem_mean","frontmost_rate","samples",
    "cpu_mean_log1p","cpu_max_log1p"
]

def risk_level(score: float) -> str:
    if score >= 0.80: return "HIGH"
    if score >= 0.40: return "MED"
    return "LOW"

def main():
    df = pd.read_csv(DATA_PATH)
    df["minute"] = pd.to_datetime(df["minute"], errors="coerce")

    model = joblib.load(MODEL_PATH)

    latest_minute = df["minute"].max()
    latest = df[df["minute"] == latest_minute].dropna(subset=FEATURES).copy()

    if len(latest) == 0:
        print("No rows found for latest minute.")
        return

    proba = model.predict_proba(latest[FEATURES])[:, 1]
    latest["risk_score"] = proba
    latest["risk_level"] = latest["risk_score"].apply(risk_level)

    out = latest[["minute","app_name","risk_score","risk_level","cpu_max","cpu_mean","mem_mean"]]
    out = out.sort_values("risk_score", ascending=False)

    print("\n=== Risk Scores (Latest Minute) ===")
    print(out.to_string(index=False))

if __name__ == "__main__":
    main()
