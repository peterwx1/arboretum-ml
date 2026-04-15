from pathlib import Path

from arboretum_ml.config.methodologies import normalize_methodology_key

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROJECTS_ROOT = PROJECT_ROOT.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
EXPORTS_DIR = DATA_DIR / "exports"
MODELS_DIR = PROJECT_ROOT / "models"
RUNS_DIR = PROJECT_ROOT / "runs"
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
ARBORETUM_REPO_DIR = PROJECTS_ROOT / "arboretum"
ARBORETUM_MODELS_DIR = ARBORETUM_REPO_DIR / "models"


def get_models_dir(methodology_key: str | None = None) -> Path:
    if methodology_key is None:
        return MODELS_DIR
    return MODELS_DIR / normalize_methodology_key(methodology_key)


def get_runs_dir(methodology_key: str | None = None) -> Path:
    if methodology_key is None:
        return RUNS_DIR
    return RUNS_DIR / normalize_methodology_key(methodology_key)


def get_sweeps_dir(methodology_key: str | None = None) -> Path:
    return get_runs_dir(methodology_key) / "sweeps"


def get_model_sweeps_dir(methodology_key: str | None = None) -> Path:
    return get_models_dir(methodology_key) / "sweeps"


def get_sweep_model_dir(methodology_key: str, sweep_name: str) -> Path:
    return get_model_sweeps_dir(methodology_key) / sweep_name


def get_arboretum_repo_dir() -> Path:
    return ARBORETUM_REPO_DIR


def get_arboretum_models_dir(subdir: str | None = None) -> Path:
    if not subdir:
        return ARBORETUM_MODELS_DIR
    return ARBORETUM_MODELS_DIR / subdir
