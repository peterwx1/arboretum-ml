from __future__ import annotations

import random
from dataclasses import dataclass

import matplotlib.pyplot as plt
import pandas as pd

from arboretum_ml.artifacts import resolve_model_path
from arboretum_ml.config.defaults import (
    DEFAULT_NUM_SAMPLES,
    DEFAULT_POSITION_MODE,
    DEFAULT_REFINED_INDEX_CSV,
    DEFAULT_SEED,
    DEFAULT_TREE_CENTER_HEATMAP_SIGMA_DISTANCE_SCALE,
    DEFAULT_TREE_CENTER_HEATMAP_SIGMA_MIN_PX,
    DEFAULT_TREE_CENTER_HEATMAP_SIGMA_MODE,
    DEFAULT_TREE_CENTER_HEATMAP_SIGMA_PX,
    DEFAULT_TREE_CENTER_MIN_PEAK_DISTANCE_PX,
    DEFAULT_TREE_CENTER_PEAK_THRESHOLD,
    DEFAULT_TREE_CENTER_TILE_SIZE,
)
from arboretum_ml.data.tree_center_dataset import TreeCenterTileDataset
from arboretum_ml.paths import PROCESSED_DIR
from arboretum_ml.training.tree_center_heatmap import (
    build_tree_center_model,
    resolve_tree_center_output_species_ids,
    resolve_tree_center_output_species_labels,
    resolve_tree_center_input_feature_keys,
    set_seed,
)
from arboretum_ml.training.splits import build_dataset_split
from arboretum_ml.visualization.tree_center import build_tree_center_prediction_figure, build_tree_center_tile_figure
import torch


@dataclass(slots=True)
class TreeCenterTileInspectionConfig:
    processed_name: str
    index_csv: str = DEFAULT_REFINED_INDEX_CSV
    tile_size: int = DEFAULT_TREE_CENTER_TILE_SIZE
    heatmap_sigma_px: float = DEFAULT_TREE_CENTER_HEATMAP_SIGMA_PX
    heatmap_sigma_mode: str = DEFAULT_TREE_CENTER_HEATMAP_SIGMA_MODE
    heatmap_sigma_min_px: float = DEFAULT_TREE_CENTER_HEATMAP_SIGMA_MIN_PX
    heatmap_sigma_distance_scale: float = DEFAULT_TREE_CENTER_HEATMAP_SIGMA_DISTANCE_SCALE
    num_samples: int = DEFAULT_NUM_SAMPLES
    position_mode: str = DEFAULT_POSITION_MODE
    figure_columns: int = 5


@dataclass(slots=True)
class TreeCenterTileInspectionResult:
    figure: plt.Figure
    dataset: TreeCenterTileDataset
    chosen_indices: list[int]


@dataclass(slots=True)
class TreeCenterPredictionInspectionConfig:
    processed_name: str
    model_name: str
    index_csv: str = DEFAULT_REFINED_INDEX_CSV
    tile_size: int | None = None
    position_mode: str | None = None
    heatmap_sigma_px: float | None = None
    heatmap_sigma_mode: str | None = None
    heatmap_sigma_min_px: float | None = None
    heatmap_sigma_distance_scale: float | None = None
    peak_threshold: float | None = None
    min_peak_distance_px: int | None = None
    num_samples: int = DEFAULT_NUM_SAMPLES
    seed: int = DEFAULT_SEED
    split: str = "test"
    figure_columns: int = 5
    summary_only: bool = False


@dataclass(slots=True)
class TreeCenterPredictionInspectionResult:
    figure: plt.Figure
    dataset: TreeCenterTileDataset
    chosen_indices: list[int]
    tile_size: int
    position_mode: str


def _choose_indices(df: pd.DataFrame, split: str, seed: int) -> list[int]:
    split_result = build_dataset_split(df, seed=seed, split_mode="plot_random")
    if split == "train":
        return split_result.train_idx
    if split == "val":
        return split_result.val_idx
    if split == "test":
        return split_result.test_idx
    return list(range(len(df)))


def _choose_preview_subset(df: pd.DataFrame, eligible_indices: list[int], num_samples: int, seed: int) -> list[int]:
    if not eligible_indices:
        return []
    if "valid_fraction" in df.columns:
        ranked = sorted(
            eligible_indices,
            key=lambda idx: float(df.at[idx, "valid_fraction"]) if pd.notna(df.at[idx, "valid_fraction"]) else -1.0,
            reverse=True,
        )
        candidate_pool = ranked[: max(num_samples, min(len(ranked), num_samples * 4))]
    else:
        candidate_pool = list(eligible_indices)
    rng = random.Random(seed)
    n = min(num_samples, len(candidate_pool))
    return rng.sample(candidate_pool, k=n)


def inspect_tree_center_tiles(config: TreeCenterTileInspectionConfig) -> TreeCenterTileInspectionResult:
    from arboretum_ml.data.tree_center_tile_cache import prepare_tree_center_tile_cache

    index_csv = PROCESSED_DIR / config.processed_name / config.index_csv
    if not index_csv.exists():
        raise FileNotFoundError(f"Missing index CSV: {index_csv}")

    cache_info = prepare_tree_center_tile_cache(
        index_path=index_csv,
        tile_size=config.tile_size,
        position_mode=config.position_mode,
        heatmap_sigma_px=config.heatmap_sigma_px,
        heatmap_sigma_mode=config.heatmap_sigma_mode,
        heatmap_sigma_min_px=config.heatmap_sigma_min_px,
        heatmap_sigma_distance_scale=config.heatmap_sigma_distance_scale,
        force=False,
    )
    dataset = TreeCenterTileDataset(
        tile_cache_dirs=[cache_info.cache_dir],
        tile_size=config.tile_size,
        normalize_mode="none",
        position_mode=config.position_mode,
        heatmap_sigma_px=config.heatmap_sigma_px,
        heatmap_sigma_mode=config.heatmap_sigma_mode,
        heatmap_sigma_min_px=config.heatmap_sigma_min_px,
        heatmap_sigma_distance_scale=config.heatmap_sigma_distance_scale,
    )
    if len(dataset) == 0:
        raise ValueError("Tree-center tile dataset is empty.")

    chosen_indices = _choose_preview_subset(dataset.df, list(range(len(dataset))), config.num_samples, seed=0)
    figure = build_tree_center_tile_figure(
        dataset=dataset,
        tile_size=config.tile_size,
        chosen_indices=chosen_indices,
        processed_name=config.processed_name,
        figure_columns=config.figure_columns,
    )
    return TreeCenterTileInspectionResult(figure=figure, dataset=dataset, chosen_indices=chosen_indices)


def inspect_tree_center_predictions(config: TreeCenterPredictionInspectionConfig) -> TreeCenterPredictionInspectionResult:
    from arboretum_ml.data.tree_center_tile_cache import prepare_tree_center_tile_cache

    set_seed(config.seed)
    model_path = resolve_model_path(config.model_name)
    checkpoint = torch.load(model_path, map_location="cpu")

    tile_size = int(config.tile_size if config.tile_size is not None else checkpoint.get("tile_size", checkpoint.get("patch_size", DEFAULT_TREE_CENTER_TILE_SIZE)))
    position_mode = str(config.position_mode if config.position_mode is not None else checkpoint.get("position_mode", DEFAULT_POSITION_MODE))
    heatmap_sigma_px = float(config.heatmap_sigma_px if config.heatmap_sigma_px is not None else checkpoint.get("heatmap_sigma_px", DEFAULT_TREE_CENTER_HEATMAP_SIGMA_PX))
    heatmap_sigma_mode = str(config.heatmap_sigma_mode if config.heatmap_sigma_mode is not None else checkpoint.get("heatmap_sigma_mode", DEFAULT_TREE_CENTER_HEATMAP_SIGMA_MODE))
    heatmap_sigma_min_px = float(config.heatmap_sigma_min_px if config.heatmap_sigma_min_px is not None else checkpoint.get("heatmap_sigma_min_px", DEFAULT_TREE_CENTER_HEATMAP_SIGMA_MIN_PX))
    heatmap_sigma_distance_scale = float(config.heatmap_sigma_distance_scale if config.heatmap_sigma_distance_scale is not None else checkpoint.get("heatmap_sigma_distance_scale", DEFAULT_TREE_CENTER_HEATMAP_SIGMA_DISTANCE_SCALE))
    peak_threshold = float(config.peak_threshold if config.peak_threshold is not None else checkpoint.get("peak_threshold", DEFAULT_TREE_CENTER_PEAK_THRESHOLD))
    min_peak_distance_px = int(config.min_peak_distance_px if config.min_peak_distance_px is not None else checkpoint.get("min_peak_distance_px", DEFAULT_TREE_CENTER_MIN_PEAK_DISTANCE_PX))

    index_csv = PROCESSED_DIR / config.processed_name / config.index_csv
    if not index_csv.exists():
        raise FileNotFoundError(f"Missing index CSV: {index_csv}")

    cache_info = prepare_tree_center_tile_cache(
        index_path=index_csv,
        tile_size=tile_size,
        position_mode=position_mode,
        heatmap_sigma_px=heatmap_sigma_px,
        heatmap_sigma_mode=heatmap_sigma_mode,
        heatmap_sigma_min_px=heatmap_sigma_min_px,
        heatmap_sigma_distance_scale=heatmap_sigma_distance_scale,
        force=False,
    )
    dataset = TreeCenterTileDataset(
        tile_cache_dirs=[cache_info.cache_dir],
        tile_size=tile_size,
        normalize_mode="none",
        position_mode=position_mode,
        heatmap_sigma_px=heatmap_sigma_px,
        heatmap_sigma_mode=heatmap_sigma_mode,
        heatmap_sigma_min_px=heatmap_sigma_min_px,
        heatmap_sigma_distance_scale=heatmap_sigma_distance_scale,
    )
    if len(dataset) == 0:
        raise ValueError("Tree-center tile dataset is empty.")

    eligible_indices = _choose_indices(dataset.df, split=config.split, seed=config.seed)
    if not eligible_indices:
        raise ValueError(f"No samples available for split '{config.split}'.")
    chosen_indices = _choose_preview_subset(dataset.df, eligible_indices, config.num_samples, seed=config.seed)

    model, _ = build_tree_center_model(
        checkpoint.get("cnn_variant", "small"),
        model_architecture=checkpoint.get("model_architecture", "cnn"),
        image_channels=int(checkpoint.get("image_channels", 1)),
        species_feature_dim=int(checkpoint.get("species_feature_dim", 0)),
        include_valid_mask=bool(checkpoint.get("include_valid_mask", False)),
        output_channels=int(checkpoint.get("output_channels", 1)),
    )
    model.input_feature_keys = resolve_tree_center_input_feature_keys(
        checkpoint.get("input_feature_keys"),
        image_channels=int(checkpoint.get("image_channels", 1)),
        available_stack=checkpoint.get("raster_feature_stack"),
    )
    if checkpoint.get("output_species_ids") is not None or int(checkpoint.get("output_channels", 1)) > 1:
        model.output_species_ids = resolve_tree_center_output_species_ids(checkpoint.get("output_species_ids"))
        model.output_species_labels = resolve_tree_center_output_species_labels(model.output_species_ids)
    else:
        model.output_species_ids = []
        model.output_species_labels = []
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    figure = build_tree_center_prediction_figure(
        dataset=dataset,
        model=model,
        tile_size=tile_size,
        chosen_indices=chosen_indices,
        processed_name=config.processed_name,
        split=config.split,
        peak_threshold=peak_threshold,
        min_peak_distance_px=min_peak_distance_px,
        figure_columns=config.figure_columns,
        summary_only=config.summary_only,
    )
    return TreeCenterPredictionInspectionResult(
        figure=figure,
        dataset=dataset,
        chosen_indices=chosen_indices,
        tile_size=tile_size,
        position_mode=position_mode,
    )
