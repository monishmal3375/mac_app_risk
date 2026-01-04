import psutil
import pandas as pd
import time
import os
import argparse
from datetime import datetime

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seconds", type=int, default=300, help="How long to collect data")
    parser.add_argument("--interval", type=float, default=1.0, help="Sampling interval in seconds")
    parser.add_argument("--append", action="store_true", help="Append to existing CSV instead of overwriting")
    args = parser.parse_args()

    out_path = "data/raw/mac_app_logs.csv"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    records = []
    print("Starting Mac app monitoring... Press Ctrl+C to stop.")

    # Prime cpu_percent to avoid zeros
    for proc in psutil.process_iter(['pid', 'name']):
        try:
            psutil.Process(proc.info['pid']).cpu_percent(interval=None)
        except Exception:
            pass

    start = time.time()
    try:
        while time.time() - start < args.seconds:
            timestamp = datetime.now().isoformat()

            for proc in psutil.process_iter(['pid', 'name', 'memory_percent']):
                try:
                    p = psutil.Process(proc.info['pid'])
                    cpu = p.cpu_percent(interval=None)  # non-blocking
                    mem = proc.info.get('memory_percent', 0.0)

                    name = proc.info.get('name') or "UNKNOWN"

                    records.append({
                        "timestamp": timestamp,
                        "app_name": name,
                        "cpu_percent": float(cpu),
                        "memory_percent": float(mem),
                        "frontmost": False  # placeholder (fine for now)
                    })
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    continue
                except Exception:
                    continue

            time.sleep(args.interval)

    except KeyboardInterrupt:
        print("Monitoring stopped by user.")

    df_new = pd.DataFrame(records)

    if args.append and os.path.exists(out_path):
        df_old = pd.read_csv(out_path)
        df = pd.concat([df_old, df_new], ignore_index=True)
    else:
        df = df_new

    df.to_csv(out_path, index=False)
    print(f"Saved data to {out_path}")
    print(df.tail(5))

if __name__ == "__main__":
    main()