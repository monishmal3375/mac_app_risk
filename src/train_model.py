import pandas as pd
import joblib
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.ensemble import RandomForestClassifier

DATA_PATH = Path("data/processed/dataset.csv")
MODEL_PATH = Path("models/risk_model.pkl")

FEATURES = [
    "cpu_mean","cpu_max","cpu_std","mem_mean","frontmost_rate","samples",
    "cpu_mean_log1p","cpu_max_log1p"
]
TARGET = "high_cpu_event"

def main():
    df = pd.read_csv(DATA_PATH).dropna(subset=FEATURES+[TARGET])
    X = df[FEATURES]
    y = df[TARGET].astype(int)

    print("Rows:", len(df))
    print("High CPU events:", int(y.sum()))

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42,
        stratify=y if y.nunique() > 1 else None
    )

    model = RandomForestClassifier(
        n_estimators=300, random_state=42, class_weight="balanced", n_jobs=-1
    )
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    print("\n=== Classification Report ===")
    print(classification_report(y_test, preds))

    if y_test.nunique() == 2:
        proba = model.predict_proba(X_test)[:, 1]
        print("ROC-AUC:", roc_auc_score(y_test, proba))
    else:
        print("ROC-AUC skipped (only one class in test set)")

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print(f"\n✅ Saved model to: {MODEL_PATH}")

if __name__ == "__main__":
    main()
