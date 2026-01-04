import subprocess
import time

def run_cmd(cmd: str):
    r = subprocess.run(cmd, shell=True)
    if r.returncode != 0:
        raise RuntimeError(f"Command failed: {cmd}")

def main():
    print("Starting live monitor (Ctrl+C to stop)...")
    try:
        while True:
            run_cmd("python src/collect_data.py --seconds 10 --append")
            run_cmd("python src/build_dataset.py")
            run_cmd("python src/score_latest.py")
            print("-" * 60)
            time.sleep(5)
    except KeyboardInterrupt:
        print("\nStopped by user ✅")

if __name__ == "__main__":
    main()
