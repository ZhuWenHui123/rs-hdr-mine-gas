#!/usr/bin/env bash
set -euo pipefail

python -m src.train_router
python -m src.grid_search
python -m src.evaluate_router

echo
echo "Done. See results/metrics.json"
