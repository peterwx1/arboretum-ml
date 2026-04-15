from __future__ import annotations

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
    DEFAULT_TREE_CENTER_HEATMAP_SIGMA_PX,
    DEFAULT_TREE_CENTER_TILE_SIZE,
)
from arboretum_ml.data.tree_center_dataset import TreeCenterTileDataset
from arboretum_ml.data.tree_center_tile_cache import prepare_tree_center_tile_cache
from arboretum_ml.paths import PROCESSED_DIR
from arboretum_ml.pipelines.tree_center_inspection import _choose_indices, _choose_preview_subset
from arboretum_ml.training.dbh import load_checkpoint
from arboretum_ml.training.tree_center_heatmap import (
    TreeCenterHeatmapUNet,
    build_tree_center_input_tensor,
    build_tree_center_model,
    resolve_tree_center_input_feature_keys,
    set_seed,
    trace_tree_center_unet_transitions,
)
from arboretum_ml.visualization.unet_inspection import TransitionOverlay, UnetTransitionPanel, UnetTransitionSample, build_unet_transition_figure


@dataclass(slots=True)
class UnetTransitionInspectionConfig:
    processed_name: str
    model_name: str
    index_csv: str = DEFAULT_REFINED_INDEX_CSV
    tile_size: int | None = None
    position_mode: str | None = None
    heatmap_sigma_px: float | None = None
    heatmap_sigma_mode: str | None = None
    heatmap_sigma_min_px: float | None = None
    heatmap_sigma_distance_scale: float | None = None
    num_samples: int = DEFAULT_NUM_SAMPLES
    seed: int = DEFAULT_SEED
    split: str = "test"
    figure_columns: int = 3


@dataclass(slots=True)
class UnetTransitionInspectionResult:
    figure: plt.Figure
    dataset: TreeCenterTileDataset
    chosen_indices: list[int]
    tile_size: int
    position_mode: str
    model_architecture: str
    panel_labels: list[str]


def _tensor_to_display_map(tensor: torch.Tensor) -> tuple[np.ndarray, int, tuple[int, int], bool]:
    array = tensor.detach().cpu().float().numpy()
    if array.ndim == 4:
        array = array[0]
    if array.ndim == 3:
        channel_count = int(array.shape[0])
        spatial_shape = (int(array.shape[1]), int(array.shape[2]))
        if channel_count == 1:
            image = array[0]
            signed = bool(np.nanmin(image) < 0.0 < np.nanmax(image))
            return image.astype(np.float32, copy=False), channel_count, spatial_shape, signed
        image = np.mean(np.abs(array), axis=0).astype(np.float32, copy=False)
        return image, channel_count, spatial_shape, False
    if array.ndim == 2:
        spatial_shape = (int(array.shape[0]), int(array.shape[1]))
        signed = bool(np.nanmin(array) < 0.0 < np.nanmax(array))
        return array.astype(np.float32, copy=False), 1, spatial_shape, signed
    raise ValueError(f"Unsupported tensor shape for U-Net inspection: {tuple(array.shape)}")


def _sample_title(sample: dict[str, object], split: str) -> str:
    target_count = int(sample.get("target_count", 0))
    valid_fraction = sample.get("valid_fraction")
    valid_label = ""
    try:
        valid_fraction_value = float(valid_fraction)
    except (TypeError, ValueError):
        valid_fraction_value = None
    if valid_fraction_value is not None:
        valid_label = f" | valid={valid_fraction_value * 100.0:.0f}%"
    return (
        f"seed={sample['anchor_tree_id']} | plot={sample['plot_id']} | split={split}\n"
        f"targets={target_count}{valid_label}"
    )


def inspect_unet_transitions(config: UnetTransitionInspectionConfig) -> UnetTransitionInspectionResult:
    set_seed(config.seed)
    checkpoint = load_checkpoint(resolve_model_path(config.model_name))
    model_architecture = str(checkpoint.get("model_architecture", "cnn")).strip().lower()
    if model_architecture != "unet":
        raise ValueError("This checkpoint is not a U-Net. Select a tree-center U-Net model to inspect encoder and decoder transitions.")

    tile_size = int(config.tile_size if config.tile_size is not None else checkpoint.get("tile_size", checkpoint.get("patch_size", DEFAULT_TREE_CENTER_TILE_SIZE)))
    position_mode = str(config.position_mode if config.position_mode is not None else checkpoint.get("position_mode", DEFAULT_POSITION_MODE))
    heatmap_sigma_px = float(config.heatmap_sigma_px if config.heatmap_sigma_px is not None else checkpoint.get("heatmap_sigma_px", DEFAULT_TREE_CENTER_HEATMAP_SIGMA_PX))
    heatmap_sigma_mode = str(config.heatmap_sigma_mode if config.heatmap_sigma_mode is not None else checkpoint.get("heatmap_sigma_mode", DEFAULT_TREE_CENTER_HEATMAP_SIGMA_MODE))
    heatmap_sigma_min_px = float(config.heatmap_sigma_min_px if config.heatmap_sigma_min_px is not None else checkpoint.get("heatmap_sigma_min_px", DEFAULT_TREE_CENTER_HEATMAP_SIGMA_MIN_PX))
    heatmap_sigma_distance_scale = float(config.heatmap_sigma_distance_scale if config.heatmap_sigma_distance_scale is not None else checkpoint.get("heatmap_sigma_distance_scale", DEFAULT_TREE_CENTER_HEATMAP_SIGMA_DISTANCE_SCALE))
    input_feature_keys = resolve_tree_center_input_feature_keys(
        checkpoint.get("input_feature_keys"),
        image_channels=int(checkpoint.get("image_channels", 1)),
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
    if len(dataset) == 0:
        raise ValueError("Tree-center tile dataset is empty.")

    eligible_indices = _choose_indices(dataset.df, split=config.split, seed=config.seed)
    if not eligible_indices:
        raise ValueError(f"No samples available for split '{config.split}'.")
    chosen_indices = _choose_preview_subset(dataset.df, eligible_indices, max(1, int(config.num_samples)), seed=config.seed)

    model, _ = build_tree_center_model(
        checkpoint.get("cnn_variant", "small"),
        model_architecture=model_architecture,
        image_channels=int(checkpoint.get("image_channels", 1)),
        species_feature_dim=int(checkpoint.get("species_feature_dim", 0)),
        include_valid_mask=bool(checkpoint.get("include_valid_mask", False)),
        output_channels=int(checkpoint.get("output_channels", 1)),
    )
    if not isinstance(model, TreeCenterHeatmapUNet):
        raise ValueError("U-Net transition inspection is only implemented for tree-center U-Net checkpoints.")
    model.input_feature_keys = list(input_feature_keys)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    samples: list[UnetTransitionSample] = []
    panel_labels: list[str] = []
    for idx in chosen_indices:
        sample = dataset[idx]
        raw_tile = sample["image"].reshape(1, 1, tile_size, tile_size).float()
        valid_mask_tensor = sample["valid_mask"].reshape(1, 1, tile_size, tile_size).float()
        species_feature_tensor = sample.get("species_feature")
        if isinstance(species_feature_tensor, torch.Tensor):
            species_feature_tensor = species_feature_tensor.reshape(1, -1).float()
        else:
            species_feature_tensor = None

        input_tensor = build_tree_center_input_tensor(
            raw_tile,
            valid_mask_tensor,
            image_channels=int(checkpoint.get("image_channels", len(input_feature_keys))),
            feature_keys=input_feature_keys,
        )
        traced_stages = trace_tree_center_unet_transitions(
            model,
            input_tensor,
            valid_mask=valid_mask_tensor,
            species_features=species_feature_tensor,
        )
        target_points = dataset.get_target_points(idx)
        anchor_x = float(sample.get("anchor_x_local", tile_size // 2))
        anchor_y = float(sample.get("anchor_y_local", tile_size // 2))
        base_overlays = [
            TransitionOverlay(
                points=[(anchor_x, anchor_y)],
                marker="*",
                color="#fbbf24",
                edgecolor="#111827",
                linewidth=0.9,
                label="Sampling anchor",
                size=68.0,
            ),
            TransitionOverlay(
                points=[(float(x_value), float(y_value)) for x_value, y_value in target_points],
                marker="o",
                color="white",
                edgecolor="#111827",
                linewidth=0.8,
                label="Labeled center",
                size=28.0,
            ),
        ]
        panels: list[UnetTransitionPanel] = [
            UnetTransitionPanel(
                label="Raw CHM tile",
                image=sample["image"].squeeze(0).numpy().astype(np.float32, copy=False),
                cmap="viridis",
                valid_mask=sample["valid_mask"].squeeze(0).numpy().astype(np.float32, copy=False),
                overlays=base_overlays,
                channel_count=1,
                spatial_shape=(int(tile_size), int(tile_size)),
                signed=False,
            ),
            UnetTransitionPanel(
                label="Input feature stack",
                image=np.mean(np.abs(input_tensor[0].detach().cpu().numpy()), axis=0).astype(np.float32, copy=False),
                cmap="magma",
                valid_mask=sample["valid_mask"].squeeze(0).numpy().astype(np.float32, copy=False),
                channel_count=int(input_tensor.shape[1]),
                spatial_shape=(int(input_tensor.shape[-2]), int(input_tensor.shape[-1])),
                signed=False,
            ),
        ]

        for stage in traced_stages:
            display_map, channel_count, spatial_shape, signed = _tensor_to_display_map(stage["tensor"])
            stage_valid_mask = stage.get("valid_mask")
            if isinstance(stage_valid_mask, torch.Tensor):
                stage_valid_mask = stage_valid_mask[0, 0].numpy().astype(np.float32, copy=False)
            else:
                stage_valid_mask = None
            overlays = base_overlays if str(stage.get("key")) == "output_probability" else []
            panels.append(
                UnetTransitionPanel(
                    label=str(stage["label"]),
                    image=display_map,
                    cmap="magma" if not signed else "coolwarm",
                    valid_mask=stage_valid_mask,
                    overlays=overlays,
                    channel_count=channel_count,
                    spatial_shape=spatial_shape,
                    signed=signed,
                )
            )

        if not panel_labels:
            panel_labels = [panel.label for panel in panels]
        samples.append(UnetTransitionSample(title=_sample_title(sample, config.split), panels=panels))

    figure = build_unet_transition_figure(
        samples=samples,
        suptitle=f"U-Net transition inspection | processed={config.processed_name} | split={config.split}",
        figure_columns=max(1, int(config.figure_columns)),
    )
    return UnetTransitionInspectionResult(
        figure=figure,
        dataset=dataset,
        chosen_indices=chosen_indices,
        tile_size=tile_size,
        position_mode=position_mode,
        model_architecture=model_architecture,
        panel_labels=panel_labels,
    )
