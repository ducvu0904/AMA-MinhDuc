#!/usr/bin/env bash
# Build ama_colab.zip: only the files needed to run the backtest on Colab.
# No .env (API keys), no raw news, no old results.
# Usage: bash colab/make_bundle.sh
set -euo pipefail
cd "$(dirname "$0")/.."

rm -f ama_colab.zip
zip -qr ama_colab.zip agents core run_backtest.py config.yaml data/processed/dataset \
    -x '*/__pycache__/*' '*.pyc' '*.env*'
unzip -l ama_colab.zip
echo "Created $(pwd)/ama_colab.zip"
