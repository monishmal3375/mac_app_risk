import pandas as pd
import numpy as np
from pathlib import Path

RAW_PATH = Path("data/raw/mac_app_logs.csv")
OUT_PATH = Path("data/processed/dataset.csv")

# Threshold: cpu_percent is usually 0–100 for one core; sometimes can be >100 on multi-core.
# Pick something reasonable for "high CPU" based on what you saw (max ~23.2).
# If you want more positives, lower it. If you want only extreme spikes, raise it.
CPU_THRESHOLD = 10.0

def build_dataset(raw_path: Path = RAW_PATH, out_path: Path = OUT_PATH) -> pd.DataFrame:
    if not raw_path.exists():
        raise FileNotFoundError(f"Raw file not found: {raw_path}")

    df = pd.read_csv(raw_path)

    # --- Basic cleaning ---
    required = {"timestamp", "app_name", "cpu_percent", "memory_percent"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns in raw data: {missing}. Found: {list(df.columns)}")

    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = df.dropna(subset=["timestamp", "app_name"]).copy()

    df["cpu_percent"] = pd.to_numeric(df["cpu_percent"], errors="coerce").fillna(0.0)
    df["memory_percent"] = pd.to_numeric(df["memory_percent"], errors="coerce").fillna(0.0)

    if "frontmost" in df.columns:
        df["frontmost"] = df["frontmost"].fillna(False).astype(bool)
    else:
        df["frontmost"] = False

    # --- Feature engineering: aggregate per minute per app ---
    df["minute"] = df["timestamp"].dt.floor("min")

    agg = (
        df.groupby(["minute", "app_name"])
        .agg(
            cpu_mean=("cpu_percent", "mean"),
            cpu_max=("cpu_percent", "max"),
            cpu_std=("cpu_percent", "std"),
            mem_mean=("memory_percent", "mean"),
            frontmost_rate=("frontmost", "mean"),
            samples=("cpu_percent", "size"),
        )
        .reset_index()
    )

    agg["cpu_std"] = agg["cpu_std"].fillna(0.0)

    # --- Label: high cpu event ---
    agg["high_cpu_event"] = (agg["cpu_max"] >= CPU_THRESHOLD).astype(int)

    # Optional log features
    agg["cpu_mean_log1p"] = np.log1p(agg["cpu_mean"])
    agg["cpu_max_log1p"] = np.log1p(agg["cpu_max"])

    # --- Save ---
    out_path.parent.mkdir(parents=True, exist_ok=True)
    agg.to_csv(out_path, index=False)

    # Debug prints so you can see it’s working
    print("✅ Built dataset!")
    print(f"Saved to: {out_path}")
    print("Rows:", len(agg))
    print("High CPU events:", int(agg["high_cpu_event"].sum()))
    print("cpu_max range:", float(agg["cpu_max"].min()), "->", float(agg["cpu_max"].max()))
    print("\nPreview:")
    print(agg.head())

    return agg

if __name__ == "__main__":
    build_dataset()
