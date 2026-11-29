#!/usr/bin/env bash
# Rebuild the whole project from the raw data.
# Run from the repo root with the virtual environment active:  bash run_all.sh
set -euo pipefail
cd "$(dirname "$0")"

echo "[1/3] Downloading data"
python src/download_data.py

echo "[2/3] Running each step (processed data, model, reports, tables)"
for script in cleaning features scaling pipeline train interpret evaluate residuals; do
    echo "  -> src/${script}.py"
    python "src/${script}.py" > /dev/null
done

echo "[3/3] Re-executing notebooks (regenerates figures), then rebuilding the README"
for nb in notebooks/0[2-9]_*.ipynb notebooks/10_*.ipynb; do
    echo "  -> ${nb}"
    jupyter nbconvert --to notebook --execute --inplace --log-level=ERROR "${nb}"
done
python src/make_readme.py > /dev/null

echo "Done."
