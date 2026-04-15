# Arboretum ML

Machine learning pipeline for:
- tree detection from CHM
- DBH estimation from CHM patches

## Setup

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Architecture

The repo is now library-first:

- `src/arboretum_ml/config/` for defaults and species metadata
- `src/arboretum_ml/data/` for export validation, dataset indexing, and PyTorch datasets
- `src/arboretum_ml/training/` for DBH models, training, and sweeps
- `src/arboretum_ml/visualization/` for matplotlib figures
- `src/arboretum_ml/pipelines/` for higher-level workflows such as refinement and end-to-end preparation
- `src/arboretum_ml/api/` for the localhost API that can back the Vue app later
- `scripts/` as thin CLI wrappers around the library modules

Default modeling species: `2`

## Control Panel

Launch the local GUI:

```powershell
.\.venv\Scripts\python.exe scripts\launch_control_panel.py
```

Default URL: `http://127.0.0.1:7860`

The control panel can:
- run each existing export, dataset, training, and inspection script
- stream logs while a job is running
- render saved figures inline instead of opening separate matplotlib windows
- launch DBH hyperparameter sweeps and show the summary table/figure

Generated GUI artifacts are stored under `runs/control_panel/`.

## Local API

Launch the localhost API:

```powershell
.\.venv\Scripts\python.exe scripts\launch_local_api.py --reload
```

Default URL: `http://127.0.0.1:8001`

Current endpoints include:
- `GET /health`
- `GET /workspace`
- `POST /validate-export`
- `POST /create-dataset-index`
- `POST /refine-tree-positions`
- `POST /full-pipeline`
- `POST /train-dbh`
- `POST /run-dbh-sweep`

## Core Scripts

Examples:

```powershell
.\.venv\Scripts\python.exe scripts\validate_export.py --export-name 1117b_2026-03-10
.\.venv\Scripts\python.exe scripts\make_dataset_index.py --export-name 1117b_2026-03-10
.\.venv\Scripts\python.exe scripts\refine_tree_positions.py --processed-name 1117b_2026-03-10
.\.venv\Scripts\python.exe scripts\train_dbh_cnn.py --processed-name 1117b_2026-03-10 --show-history
.\.venv\Scripts\python.exe scripts\inspect_dbh_predictions.py --processed-name 1117b_2026-03-10 --model-name dbh_cnn_1117b_2026-03-10.pt
```

Plotting scripts now support:
- `--figure-path` to save a PNG
- `--no-show` to suppress the matplotlib window

Training now supports:
- `--run-name` to avoid overwriting prior runs
- `--history-figure` to save the loss/validation chart

## Hyperparameter Sweeps

Run a sweep from the terminal:

```powershell
.\.venv\Scripts\python.exe scripts\run_dbh_sweep.py `
  --processed-name 1117b_2026-03-10 `
  --index-csv tree_index_refined.csv `
  --patch-sizes 33 45 `
  --batch-sizes 16 32 `
  --epochs-list 15 25 `
  --learning-rates 0.001 0.0003 `
  --seeds 42 1337 `
  --position-modes refined original `
  --strategy grid
```

Sweep outputs are written to:
- `models/` for each trained checkpoint
- `runs/*_metrics.json` for each individual run
- `runs/sweeps/*_summary.csv` and `runs/sweeps/*_summary.json` for aggregate results

If `--max-runs` is provided, it must be at least `1`.

## Tests

Run the lightweight unit tests:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests
```
