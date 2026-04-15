from __future__ import annotations

import random
from dataclasses import dataclass

import matplotlib.pyplot as plt
import pandas as pd

from arboretum_ml.artifacts import resolve_model_path
from arboretum_ml.config.defaults import (
    DEFAULT_NUM_SAMPLES,
    DEFAULT_PATCH_SIZE,
    DEFAULT_POSITION_MODE,
    DEFAULT_REFINED_INDEX_CSV,
    DEFAULT_SEED,
)
from arboretum_ml.data.dbh_dataset import DBHPatchDataset
from arboretum_ml.paths import PROCESSED_DIR
from arboretum_ml.training.dbh import build_model_from_checkpoint, load_checkpoint, set_seed, split_by_plot
from arboretum_ml.visualization.dbh import build_patch_figure, build_prediction_figure


@dataclass(slots=True)
class PatchInspectionConfig:
    processed_name: str
    index_csv: str = "tree_index.csv"
    patch_size: int = DEFAULT_PATCH_SIZE
    num_samples: int = DEFAULT_NUM_SAMPLES
    figure_columns: int = 1


@dataclass(slots=True)
class PatchInspectionResult:
    figure: plt.Figure
    dataset: DBHPatchDataset
    chosen_indices: list[int]


@dataclass(slots=True)
class PredictionInspectionConfig:
    processed_name: str
    model_name: str
    index_csv: str = DEFAULT_REFINED_INDEX_CSV
    patch_size: int | None = None
    position_mode: str | None = None
    num_samples: int = DEFAULT_NUM_SAMPLES
    seed: int = DEFAULT_SEED
    split: str = "test"
    figure_columns: int = 1
    summary_only: bool = False


@dataclass(slots=True)
class PredictionInspectionResult:
    figure: plt.Figure
    dataset: DBHPatchDataset
    chosen_indices: list[int]
    patch_size: int
    position_mode: str


def choose_indices(df: pd.DataFrame, split: str, seed: int) -> list[int]:
    train_idx, val_idx, test_idx = split_by_plot(df, seed=seed)
    if split == "train":
        return train_idx
    if split == "val":
        return val_idx
    if split == "test":
        return test_idx
    return list(range(len(df)))


def inspect_dbh_patches(config: PatchInspectionConfig) -> PatchInspectionResult:
    index_csv = PROCESSED_DIR / config.processed_name / config.index_csv
    if not index_csv.exists():
        raise FileNotFoundError(f"Missing index CSV: {index_csv}")

    df = pd.read_csv(index_csv)
    if len(df) == 0:
        raise ValueError("Index CSV is empty.")

    dataset = DBHPatchDataset(index_csv=index_csv, patch_size=config.patch_size, normalize_mode="none")
    n = min(config.num_samples, len(dataset))
    chosen_indices = random.sample(range(len(dataset)), k=n)
    figure = build_patch_figure(
        dataset=dataset,
        patch_size=config.patch_size,
        chosen_indices=chosen_indices,
        figure_columns=config.figure_columns,
    )
    return PatchInspectionResult(figure=figure, dataset=dataset, chosen_indices=chosen_indices)


def inspect_dbh_predictions(config: PredictionInspectionConfig) -> PredictionInspectionResult:
    set_seed(config.seed)

    processed_root = PROCESSED_DIR / config.processed_name
    index_csv = processed_root / config.index_csv
    model_path = resolve_model_path(config.model_name)
    if not index_csv.exists():
        raise FileNotFoundError(f"Missing index CSV: {index_csv}")

    checkpoint = load_checkpoint(model_path)
    patch_size = config.patch_size if config.patch_size is not None else int(checkpoint.get("patch_size", DEFAULT_PATCH_SIZE))
    position_mode = config.position_mode if config.position_mode is not None else str(checkpoint.get("position_mode", DEFAULT_POSITION_MODE))

    dataset = DBHPatchDataset(
        index_csv=index_csv,
        patch_size=patch_size,
        include_height=bool(checkpoint.get("include_height_scalar", False)),
        normalize_mode="none",
        position_mode=position_mode,
    )
    if len(dataset) == 0:
        raise ValueError("Dataset is empty after filtering.")

    eligible_indices = choose_indices(dataset.df, split=config.split, seed=config.seed)
    if len(eligible_indices) == 0:
        raise ValueError(f"No samples available for split '{config.split}'.")

    n = min(config.num_samples, len(eligible_indices))
    chosen_indices = random.sample(eligible_indices, k=n)

    model = build_model_from_checkpoint(checkpoint, patch_size=patch_size)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    figure = build_prediction_figure(
        dataset=dataset,
        model=model,
        patch_size=patch_size,
        chosen_indices=chosen_indices,
        processed_name=config.processed_name,
        split=config.split,
        figure_columns=config.figure_columns,
        summary_only=config.summary_only,
    )

    return PredictionInspectionResult(
        figure=figure,
        dataset=dataset,
        chosen_indices=chosen_indices,
        patch_size=patch_size,
        position_mode=position_mode,
    )
