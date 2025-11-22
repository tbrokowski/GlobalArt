#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

cd "$PROJECT_ROOT"

# Activate virtual environment
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
    source venv/bin/activate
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
else
    source venv/bin/activate
    # Fix pip if corrupted (common issue with Python 3.13)
    if ! python3 -m pip --version >/dev/null 2>&1; then
        echo "Fixing corrupted pip..."
        curl -sS https://bootstrap.pypa.io/get-pip.py | python3
    fi
fi

echo "Starting Streamlit visualization interface..."
echo "Open http://localhost:8501 in your browser"
streamlit run src/health_ca_marl/visualization/interface.py
