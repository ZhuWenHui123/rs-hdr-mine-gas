$ErrorActionPreference = "Stop"

python -m src.train_router
python -m src.grid_search
python -m src.evaluate_router

Write-Host ""
Write-Host "Done. See results/metrics.json"
