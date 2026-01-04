# Mac App Risk Monitor (AI)

A local, privacy-first system monitor that tracks per-application CPU and memory usage on macOS and assigns real-time risk scores using machine learning.

## Features
- Live process monitoring (CPU, memory, frontmost status)
- Per-minute aggregation by application
- Risk scoring using statistical + ML techniques
- LOW / MEDIUM / HIGH risk categorization
- Designed for real-time, on-device inference

## Architecture
1. Data Collection (`collect_data.py`)
2. Feature Aggregation (`build_dataset.py`)
3. Risk Prediction (`predict_risk.py`)
4. Live Monitoring Pipeline (`run_live_monitor.py`)

## Tech Stack
- Python
- psutil
- pandas
- scikit-learn
- macOS

## Current Status
- ✅ Live data collection
- ✅ Dataset generation
- ✅ Risk scoring
- 🚧 UI + advanced AI models in progress

## Future Work
- Isolation Forest anomaly detection
- Adaptive baseline learning per app
- Native macOS menu bar UI
- Alerting and visualization

## Author
Monish Malla
