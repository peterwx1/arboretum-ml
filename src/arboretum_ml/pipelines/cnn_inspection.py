from __future__ import annotations

import random
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import torch

from arboretum_ml.artifacts import resolve_model_path
from arboretum_ml.config.defaults import (
    DEFAULT_NUM_SAMPLES,
    DEFAULT_POSITION_MODE,
    DEFAULT_REFINED_INDEX_CSV,
    DEFAULT_SEED,
    DEFAULT_TREE_CENTER_HEATMAP_SIGMA_DISTANCE_SCALE,
    DEFAULT_TREE_CENTER_HEATMAP_SIGMA_MIN_PX,
    DEFAULT_TREE_CENTER_HEATMAP_SIGMA_MODE,
)
from arboretum_ml.config.species import get_species_name
from arboretum_ml.data.dbh_dataset import DBHPatchDataset, normalize_patch
from arboretum_ml.data.tree_center_dataset import TreeCenterTileDataset
from arboretum_ml.data.tree_center_tile_cache import prepare_tree_center_tile_cache
from arboretum_ml.paths import PROCESSED_DIR
from arboretum_ml.pipelines.dbh_inspection import choose_indices as choose_dbh_indices
from arboretum_ml.pipelines.tree_center_inspection import _choose_indices as choose_tree_center_indices
from arboretum_ml.pipelines.tree_center_inspection import _choose_preview_subset as choose_tree_center_preview_subset
from arboretum_ml.training.dbh import list_dbh_input_feature_options, load_checkpoint, set_seed
from arboretum_ml.training.tree_center_heatmap import (
    build_tree_center_feature_map_dict,
    list_tree_center_input_feature_options,
    resolve_tree_center_input_feature_keys,
)
from arboretum_ml.visualization.cnn_inspection import KernelInspectionSample, KernelOverlay, build_kernel_inspection_figure


@dataclass(slots=True)
class CNNKernelInspectionConfig:
    processed_name: str
    model_name: str
    index_csv: str = DEFAULT_REFINED_INDEX_CSV
    patch_size: int | None = None
    tile_size: int | None = None
    position_mode: str | None = None
    heatmap_sigma_px: float | None = None
    heatmap_sigma_mode: str | None = None
    heatmap_sigma_min_px: float | None = None
    heatmap_sigma_distance_scale: float | None = None
    num_samples: int = DEFAULT_NUM_SAMPLES
    seed: int = DEFAULT_SEED
    split: str = "test"
    figure_columns: int = 1
    kernel_key: str | None = None


@dataclass(slots=True)
class CNNKernelInspectionResult:
    figure: plt.Figure
    chosen_indices: list[int]
    dataset_rows: int
    selected_kernel_key: str
    selected_kernel_label: str
    kernel_options: list[dict[str, object]]
    model_family: str
    processed_name: str
    split: str


def _infer_model_family(checkpoint: dict) -> str:
    return str(checkpoint.get("model_family", checkpoint.get("model_type", "global_dbh"))).strip().lower()


def list_checkpoint_kernel_options(checkpoint: dict) -> list[dict[str, object]]:
    model_family = _infer_model_family(checkpoint)
    if model_family == "tree_center_heatmap":
        return list_tree_center_input_feature_options(
            resolve_tree_center_input_feature_keys(
                checkpoint.get("input_feature_keys"),
                image_channels=checkpoint.get("image_channels"),
                available_stack=checkpoint.get("raster_feature_stack"),
            )
        )
    return list_dbh_input_feature_options()


def list_model_kernel_options(model_name: str) -> list[dict[str, object]]:
    checkpoint = load_checkpoint(resolve_model_path(model_name))
    return list_checkpoint_kernel_options(checkpoint)


def _resolve_kernel_option(options: list[dict[str, object]], kernel_key: str | None) -> dict[str, object]:
    if not options:
        raise ValueError("Selected model does not expose any saved input channels for inspection.")
    for option in options:
        if str(option.get("key")) == str(kernel_key or ""):
            return option
    return options[0]


def _dbh_sample_title(sample: dict[str, object], split: str) -> str:
    dbh_value = float(sample["dbh_cm"].item()) if isinstance(sample.get("dbh_cm"), torch.Tensor) else float(sample.get("dbh_cm", 0.0))
    height_scalar = sample.get("height_m")
    if isinstance(height_scalar, torch.Tensor):
        height_label = f"{float(height_scalar.item()):.1f} m"
    else:
        height_label = "-"
    species_label = get_species_name(sample.get("species"))
    return (
        f"tree={sample['tree_id']} | plot={sample['plot_id']} | split={split}\n"
        f"dbh={dbh_value:.1f} cm | height={height_label} | species={species_label}"
    )


def _tree_center_sample_title(sample: dict[str, object], split: str) -> str:
    target_count = int(sample.get("target_count", 0))
    valid_fraction = sample.get("valid_fraction")
    valid_label = ""
    try:
        valid_fraction_value = float(valid_fraction)
    except (TypeError, ValueError):
        valid_fraction_value = None
    if valid_fraction_value is not None and valid_fraction_value < 0.995:
        valid_label = f" | valid={valid_fraction_value * 100.0:.0f}%"
    species_summary = str(sample.get("species_summary", "") or "").strip()
    if not species_summary:
        species_summary = get_species_name(sample.get("anchor_species", sample.get("species")))
    return (
        f"seed={sample['anchor_tree_id']} | plot={sample['plot_id']} | split={split}\n"
        f"targets={target_count} | mix={species_summary}{valid_label}"
    )


def _build_dbh_kernel_samples(
    *,
    config: CNNKernelInspectionConfig,
    checkpoint: dict,
    selected_option: dict[str, object],
) -> tuple[list[KernelInspectionSample], list[int], int]:
    patch_size = int(config.patch_size if config.patch_size is not None else checkpoint.get("patch_size", 33))
    position_mode = str(config.position_mode if config.position_mode is not None else checkpoint.get("position_mode", DEFAULT_POSITION_MODE))
    index_csv = PROCESSED_DIR / config.processed_name / config.index_csv
    if not index_csv.exists():
        raise FileNotFoundError(f"Missing index CSV: {index_csv}")
    dataset = DBHPatchDataset(
        index_csv=index_csv,
        patch_size=patch_size,
        include_height=bool(checkpoint.get("include_height_scalar", False)),
        normalize_mode="none",
        position_mode=position_mode,
    )
    try:
        if len(dataset) == 0:
            raise ValueError("DBH dataset is empty after filtering.")
        eligible_indices = choose_dbh_indices(dataset.df, split=config.split, seed=config.seed)
        if not eligible_indices:
            raise ValueError(f"No samples available for split '{config.split}'.")
        chosen_indices = random.sample(eligible_indices, k=min(int(config.num_samples), len(eligible_indices)))

        selected_key = str(selected_option["key"])
        samples: list[KernelInspectionSample] = []
        for idx in chosen_indices:
            sample = dataset[idx]
            raw_patch = sample["image"].squeeze(0).numpy()
            if selected_key == "normalized_patch":
                feature_map = normalize_patch(raw_patch, "per_patch")
            else:
                raise ValueError(f"Unsupported DBH input feature: {selected_key}")
            samples.append(
                KernelInspectionSample(
                    input_image=raw_patch,
                    activation_map=feature_map,
                    title=_dbh_sample_title(sample, config.split),
                    input_cmap="viridis",
                    activation_cmap=str(selected_option.get("cmap") or "coolwarm"),
                    input_overlays=[
                        KernelOverlay(
                            points=[(patch_size // 2, patch_size // 2)],
                            marker="o",
                            color="none",
                            edgecolor="#111827",
                            linewidth=1.1,
                            label="Focal tree center",
                            size=34.0,
                        )
                    ],
                )
            )
        return samples, chosen_indices, len(dataset)
    finally:
        dataset.close()


def _build_tree_center_kernel_samples(
    *,
    config: CNNKernelInspectionConfig,
    checkpoint: dict,
    selected_option: dict[str, object],
) -> tuple[list[KernelInspectionSample], list[int], int]:
    tile_size = int(config.tile_size if config.tile_size is not None else checkpoint.get("tile_size", checkpoint.get("patch_size", 129)))
    position_mode = str(config.position_mode if config.position_mode is not None else checkpoint.get("position_mode", DEFAULT_POSITION_MODE))
    heatmap_sigma_px = float(config.heatmap_sigma_px if config.heatmap_sigma_px is not None else checkpoint.get("heatmap_sigma_px", 2.5))
    heatmap_sigma_mode = str(config.heatmap_sigma_mode if config.heatmap_sigma_mode is not None else checkpoint.get("heatmap_sigma_mode", DEFAULT_TREE_CENTER_HEATMAP_SIGMA_MODE))
    heatmap_sigma_min_px = float(config.heatmap_sigma_min_px if config.heatmap_sigma_min_px is not None else checkpoint.get("heatmap_sigma_min_px", DEFAULT_TREE_CENTER_HEATMAP_SIGMA_MIN_PX))
    heatmap_sigma_distance_scale = float(config.heatmap_sigma_distance_scale if config.heatmap_sigma_distance_scale is not None else checkpoint.get("heatmap_sigma_distance_scale", DEFAULT_TREE_CENTER_HEATMAP_SIGMA_DISTANCE_SCALE))
    selected_feature_keys = resolve_tree_center_input_feature_keys(
        checkpoint.get("input_feature_keys"),
        image_channels=checkpoint.get("image_channels"),
        available_stack=checkpoint.get("raster_feature_stack"),
    )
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
    try:
        if len(dataset) == 0:
            raise ValueError("Tree-center tile dataset is empty.")
        eligible_indices = choose_tree_center_indices(dataset.df, split=config.split, seed=config.seed)
        if not eligible_indices:
            raise ValueError(f"No samples available for split '{config.split}'.")
        chosen_indices = choose_tree_center_preview_subset(dataset.df, eligible_indices, int(config.num_samples), seed=config.seed)

        selected_key = str(selected_option["key"])
        if selected_key not in selected_feature_keys:
            raise ValueError(f"Selected feature '{selected_key}' is not part of this checkpoint input stack.")

        samples: list[KernelInspectionSample] = []
        for idx in chosen_indices:
            sample = dataset[idx]
            raw_tile = sample["image"].reshape(1, 1, tile_size, tile_size).float()
            valid_mask_tensor = sample["valid_mask"].reshape(1, 1, tile_size, tile_size).float()
            feature_maps = build_tree_center_feature_map_dict(raw_tile, valid_mask_tensor)
            feature_map = feature_maps[selected_key][0, 0].numpy()
            valid_mask_array = sample["valid_mask"].squeeze(0).numpy()
            target_points = dataset.get_target_points(idx)
            anchor_x = float(sample.get("anchor_x_local", tile_size // 2))
            anchor_y = float(sample.get("anchor_y_local", tile_size // 2))
            samples.append(
                KernelInspectionSample(
                    input_image=sample["image"].squeeze(0).numpy(),
                    activation_map=feature_map,
                    title=_tree_center_sample_title(sample, config.split),
                    input_cmap="viridis",
                    activation_cmap=str(selected_option.get("cmap") or "magma"),
                    input_valid_mask=valid_mask_array,
                    activation_valid_mask=valid_mask_array,
                    input_overlays=[
                        KernelOverlay(
                            points=[(anchor_x, anchor_y)],
                            marker="*",
                            color="#fbbf24",
                            edgecolor="#111827",
                            linewidth=0.9,
                            label="Sampling anchor",
                            size=68.0,
                        ),
                        KernelOverlay(
                            points=[(float(x_value), float(y_value)) for x_value, y_value in target_points],
                            marker="o",
                            color="white",
                            edgecolor="#111827",
                            linewidth=0.8,
                            label="Labeled center",
                            size=30.0,
                        ),
                    ],
                )
            )
        return samples, chosen_indices, len(dataset)
    finally:
        dataset.close()


def inspect_cnn_kernels(config: CNNKernelInspectionConfig) -> CNNKernelInspectionResult:
    set_seed(config.seed)
    checkpoint = load_checkpoint(resolve_model_path(config.model_name))
    model_family = _infer_model_family(checkpoint)
    kernel_options = list_checkpoint_kernel_options(checkpoint)
    selected_option = _resolve_kernel_option(kernel_options, config.kernel_key)

    if model_family == "tree_center_heatmap":
        samples, chosen_indices, dataset_rows = _build_tree_center_kernel_samples(
            config=config,
            checkpoint=checkpoint,
            selected_option=selected_option,
        )
        suptitle = f"Input channel inspection | tree-center | processed={config.processed_name} | split={config.split}"
    else:
        samples, chosen_indices, dataset_rows = _build_dbh_kernel_samples(
            config=config,
            checkpoint=checkpoint,
            selected_option=selected_option,
        )
        suptitle = f"Input channel inspection | DBH | processed={config.processed_name} | split={config.split}"

    figure = build_kernel_inspection_figure(
        samples=samples,
        kernel_label=str(selected_option["label"]),
        figure_columns=config.figure_columns,
        suptitle=suptitle,
    )
    return CNNKernelInspectionResult(
        figure=figure,
        chosen_indices=chosen_indices,
        dataset_rows=dataset_rows,
        selected_kernel_key=str(selected_option["key"]),
        selected_kernel_label=str(selected_option["label"]),
        kernel_options=kernel_options,
        model_family=model_family,
        processed_name=config.processed_name,
        split=config.split,
    )
