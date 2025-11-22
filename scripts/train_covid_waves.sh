#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONFIG_PATH="$PROJECT_ROOT/configs/tasks/covid_waves.yaml"
CHECKPOINT_DIR="$PROJECT_ROOT/checkpoints/covid_waves"

cd "$PROJECT_ROOT"

# Activate virtual environment
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
fi
source venv/bin/activate

# Fix pip if corrupted (common issue with Python 3.13)
if ! python3 -m pip --version >/dev/null 2>&1; then
    echo "Fixing corrupted pip..."
    curl -sS https://bootstrap.pypa.io/get-pip.py | python3
fi

# Install dependencies if needed
if ! python3 -c "import torch" 2>/dev/null; then
    echo "Installing dependencies..."
    python3 -m pip install --upgrade pip setuptools wheel || {
        echo "Pip upgrade failed, reinstalling pip..."
        curl -sS https://bootstrap.pypa.io/get-pip.py | python3
        python3 -m pip install --upgrade pip setuptools wheel
    }
    python3 -m pip install -r requirements.txt
    # Clean any old build artifacts
    find . -name "*.egg-info" -type d -exec rm -rf {} + 2>/dev/null || true
    find . -name "build" -type d -exec rm -rf {} + 2>/dev/null || true
    python3 -m pip install -e . || {
        echo "Package install failed, fixing pip and retrying..."
        curl -sS https://bootstrap.pypa.io/get-pip.py | python3
        python3 -m pip install -e .
    }
fi

echo "[COVID] Downloading OWID data (expected runtime: ~5 min)"
python3 -m health_ca_marl.data.loaders \
  --source OWID \
  --indicators new_cases_smoothed_per_million \
  --countries 30 \
  --start_year 2020 \
  --end_year 2023

echo "[COVID] Training MAPPO policy (expected GPU memory: ~3GB, runtime: 3-4 hours on V100)"
python3 run_experiment.py --config "$CONFIG_PATH"

echo "[COVID] Archiving checkpoint to $CHECKPOINT_DIR/final_checkpoint.tar.gz"
tar -czf "$CHECKPOINT_DIR/final_checkpoint.tar.gz" -C "$CHECKPOINT_DIR" final_checkpoint.pt
