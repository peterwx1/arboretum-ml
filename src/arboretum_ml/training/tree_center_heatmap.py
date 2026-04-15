from __future__ import annotations

import gc
import itertools
import json
import random
import shutil
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.ndimage import maximum_filter
from torch import nn
from torch.utils.data import DataLoader, Subset

from arboretum_ml.config.defaults import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_LEARNING_RATE,
    DEFAULT_NUM_WORKERS,
    DEFAULT_PATCH_CACHE_MODE,
    DEFAULT_POSITION_MODE,
    DEFAULT_REFINED_INDEX_CSV,
    DEFAULT_SEED,
    DEFAULT_TREE_CENTER_CNN_VARIANT,
    DEFAULT_TREE_CENTER_EPOCHS,
    DEFAULT_TREE_CENTER_HEATMAP_SIGMA_DISTANCE_SCALE,
    DEFAULT_TREE_CENTER_HEATMAP_SIGMA_MIN_PX,
    DEFAULT_TREE_CENTER_HEATMAP_SIGMA_MODE,
    DEFAULT_TREE_CENTER_HEATMAP_SIGMA_PX,
    DEFAULT_TREE_CENTER_BACKGROUND_LOSS_WEIGHT,
    DEFAULT_TREE_CENTER_DICE_LOSS_WEIGHT,
    DEFAULT_TREE_CENTER_FOCAL_GAMMA,
    DEFAULT_TREE_CENTER_MIN_PEAK_DISTANCE_PX,
    DEFAULT_TREE_CENTER_PEAK_THRESHOLD,
    DEFAULT_TREE_CENTER_POSITIVE_LOSS_WEIGHT,
    DEFAULT_TREE_CENTER_PRECISION_RANKING_WEIGHT,
    DEFAULT_TREE_CENTER_RECALL_RANKING_WEIGHT,
    DEFAULT_TREE_CENTER_SPECIES_RANKING_WEIGHT,
    DEFAULT_TREE_CENTER_TILE_SIZE,
)
from arboretum_ml.config.methodologies import infer_methodology_key
from arboretum_ml.config.species import (
    get_species_name,
    list_model_output_species_ids,
    list_model_output_species_labels,
    normalize_species_id,
)
from arboretum_ml.data.tree_center_dataset import TreeCenterTileDataset
from arboretum_ml.data.tree_center_tile_cache import (
    TREE_CENTER_DATA_REPRESENTATION_KEY,
    TreeCenterTileCacheInfo,
    normalize_tree_center_sigma_mode,
    prepare_tree_center_tile_cache,
)
from arboretum_ml.paths import (
    PROCESSED_DIR,
    get_models_dir,
    get_runs_dir,
    get_sweep_model_dir,
    get_sweeps_dir,
)
from arboretum_ml.training.dbh import (
    MODEL_SPECIES_FEATURE_DIM,
    build_optimizer,
    describe_processed_scope,
    extract_species_feature_tensor,
    generate_run_name,
    normalize_cnn_variant,
    normalize_optimizer_name,
    normalize_patch_cache_mode,
    resolve_cnn_variant_spec,
    resolve_processed_names,
    resolve_training_device,
    set_seed,
)
from arboretum_ml.training.splits import (
    SPLIT_MODE_PLOT_RANDOM,
    build_dataset_split,
    normalize_group_ids,
    normalize_split_mode,
)


ProgressCallback = Callable[[str], None]
TREE_CENTER_METHODOLOGY_KEY = infer_methodology_key(model_family="tree_center_heatmap")
TREE_CENTER_FEATURE_STACK = (
    "zscore",
    "minmax",
    "gradient",
    "prominence_5",
    "prominence_11",
    "dog_1p2_2p4",
    "dog_2p4_4p8",
    "convexity",
    "radial_symmetry",
)
TREE_CENTER_IMAGE_CHANNELS = len(TREE_CENTER_FEATURE_STACK)
TREE_CENTER_MODEL_ARCHITECTURES = ("cnn", "unet")


@dataclass(frozen=True, slots=True)
class TreeCenterInputFeatureSpec:
    key: str
    label: str
    description: str
    cmap: str


TREE_CENTER_INPUT_FEATURE_SPECS = (
    TreeCenterInputFeatureSpec("zscore", "Z-score", "Normalized CHM height relative to local mean and spread.", "coolwarm"),
    TreeCenterInputFeatureSpec("minmax", "Min-max", "Local CHM scaled to the tile min and max.", "viridis"),
    TreeCenterInputFeatureSpec("gradient", "Gradient", "Edge strength from local height changes.", "magma"),
    TreeCenterInputFeatureSpec("prominence_5", "Prominence 5", "Local crown prominence above a 5x5 neighborhood average.", "magma"),
    TreeCenterInputFeatureSpec("prominence_11", "Prominence 11", "Local crown prominence above an 11x11 neighborhood average.", "magma"),
    TreeCenterInputFeatureSpec("dog_1p2_2p4", "DoG 1.2/2.4", "Blob response between fine and medium Gaussian scales.", "magma"),
    TreeCenterInputFeatureSpec("dog_2p4_4p8", "DoG 2.4/4.8", "Blob response between medium and coarse Gaussian scales.", "magma"),
    TreeCenterInputFeatureSpec("convexity", "Convexity", "Positive crown-like curvature from the blurred CHM surface.", "inferno"),
    TreeCenterInputFeatureSpec("radial_symmetry", "Radial symmetry", "Radial peak response from normalized gradient flow.", "plasma"),
)
TREE_CENTER_INPUT_FEATURE_LOOKUP = {spec.key: spec for spec in TREE_CENTER_INPUT_FEATURE_SPECS}


@dataclass(slots=True)
class TreeCenterTrainingConfig:
    processed_name: str | None = None
    processed_names: list[str] | None = None
    use_all_processed: bool = False
    index_csv: str = DEFAULT_REFINED_INDEX_CSV
    tile_size: int = DEFAULT_TREE_CENTER_TILE_SIZE
    batch_size: int = DEFAULT_BATCH_SIZE
    epochs: int = DEFAULT_TREE_CENTER_EPOCHS
    lr: float = DEFAULT_LEARNING_RATE
    optimizer_name: str = "adam"
    model_architecture: str = "cnn"
    cnn_variant: str = DEFAULT_TREE_CENTER_CNN_VARIANT
    seed: int = DEFAULT_SEED
    num_workers: int = DEFAULT_NUM_WORKERS
    position_mode: str = DEFAULT_POSITION_MODE
    patch_cache_mode: str = DEFAULT_PATCH_CACHE_MODE
    include_species_features: bool = True
    input_feature_keys: list[str] = field(default_factory=lambda: list(TREE_CENTER_FEATURE_STACK))
    split_mode: str = SPLIT_MODE_PLOT_RANDOM
    holdout_stand_ids: list[str] = field(default_factory=list)
    heatmap_sigma_px: float = DEFAULT_TREE_CENTER_HEATMAP_SIGMA_PX
    heatmap_sigma_mode: str = DEFAULT_TREE_CENTER_HEATMAP_SIGMA_MODE
    heatmap_sigma_min_px: float = DEFAULT_TREE_CENTER_HEATMAP_SIGMA_MIN_PX
    heatmap_sigma_distance_scale: float = DEFAULT_TREE_CENTER_HEATMAP_SIGMA_DISTANCE_SCALE
    peak_threshold: float = DEFAULT_TREE_CENTER_PEAK_THRESHOLD
    min_peak_distance_px: int = DEFAULT_TREE_CENTER_MIN_PEAK_DISTANCE_PX
    positive_loss_weight: float = DEFAULT_TREE_CENTER_POSITIVE_LOSS_WEIGHT
    background_loss_weight: float = DEFAULT_TREE_CENTER_BACKGROUND_LOSS_WEIGHT
    dice_loss_weight: float = DEFAULT_TREE_CENTER_DICE_LOSS_WEIGHT
    focal_gamma: float = DEFAULT_TREE_CENTER_FOCAL_GAMMA
    recall_ranking_weight: float = DEFAULT_TREE_CENTER_RECALL_RANKING_WEIGHT
    precision_ranking_weight: float = DEFAULT_TREE_CENTER_PRECISION_RANKING_WEIGHT
    species_ranking_weight: float = DEFAULT_TREE_CENTER_SPECIES_RANKING_WEIGHT
    run_name: str | None = None
    model_output_dir: str | Path | None = None


@dataclass(slots=True)
class TreeCenterTrainingResult:
    run_name: str
    model_path: Path
    metrics_path: Path
    metrics: dict


@dataclass(slots=True)
class TreeCenterSweepConfig:
    processed_name: str | None = None
    processed_names: list[str] | None = None
    use_all_processed: bool = False
    index_csv: str = DEFAULT_REFINED_INDEX_CSV
    tile_sizes: list[int] = field(default_factory=lambda: [DEFAULT_TREE_CENTER_TILE_SIZE])
    batch_sizes: list[int] = field(default_factory=lambda: [DEFAULT_BATCH_SIZE])
    epoch_options: list[int] = field(default_factory=lambda: [DEFAULT_TREE_CENTER_EPOCHS])
    learning_rates: list[float] = field(default_factory=lambda: [DEFAULT_LEARNING_RATE])
    optimizer_names: list[str] = field(default_factory=lambda: ["adam"])
    model_architecture: str = "cnn"
    cnn_variants: list[str] = field(default_factory=lambda: [DEFAULT_TREE_CENTER_CNN_VARIANT])
    seeds: list[int] = field(default_factory=lambda: [DEFAULT_SEED])
    position_modes: list[str] = field(default_factory=lambda: [DEFAULT_POSITION_MODE])
    heatmap_sigmas: list[float] = field(default_factory=lambda: [DEFAULT_TREE_CENTER_HEATMAP_SIGMA_PX])
    heatmap_sigma_mode: str = DEFAULT_TREE_CENTER_HEATMAP_SIGMA_MODE
    heatmap_sigma_min_px: float = DEFAULT_TREE_CENTER_HEATMAP_SIGMA_MIN_PX
    heatmap_sigma_distance_scale: float = DEFAULT_TREE_CENTER_HEATMAP_SIGMA_DISTANCE_SCALE
    peak_thresholds: list[float] = field(default_factory=lambda: [DEFAULT_TREE_CENTER_PEAK_THRESHOLD])
    min_peak_distance_px: int = DEFAULT_TREE_CENTER_MIN_PEAK_DISTANCE_PX
    positive_loss_weights: list[float] = field(default_factory=lambda: [DEFAULT_TREE_CENTER_POSITIVE_LOSS_WEIGHT])
    background_loss_weights: list[float] = field(default_factory=lambda: [DEFAULT_TREE_CENTER_BACKGROUND_LOSS_WEIGHT])
    dice_loss_weights: list[float] = field(default_factory=lambda: [DEFAULT_TREE_CENTER_DICE_LOSS_WEIGHT])
    focal_gammas: list[float] = field(default_factory=lambda: [DEFAULT_TREE_CENTER_FOCAL_GAMMA])
    recall_ranking_weights: list[float] = field(default_factory=lambda: [DEFAULT_TREE_CENTER_RECALL_RANKING_WEIGHT])
    precision_ranking_weights: list[float] = field(default_factory=lambda: [DEFAULT_TREE_CENTER_PRECISION_RANKING_WEIGHT])
    species_ranking_weights: list[float] = field(default_factory=lambda: [DEFAULT_TREE_CENTER_SPECIES_RANKING_WEIGHT])
    num_workers: int = DEFAULT_NUM_WORKERS
    patch_cache_mode: str = DEFAULT_PATCH_CACHE_MODE
    include_species_features: bool = True
    input_feature_keys: list[str] = field(default_factory=lambda: list(TREE_CENTER_FEATURE_STACK))
    sweep_input_feature_combinations: bool = False
    split_mode: str = SPLIT_MODE_PLOT_RANDOM
    holdout_stand_ids: list[str] = field(default_factory=list)
    strategy: str = "grid"
    max_runs: int | None = None
    sweep_name: str | None = None


@dataclass(slots=True)
class TreeCenterSweepResult:
    sweep_name: str
    summary_csv: Path
    summary_json: Path
    records: list[dict]
    promoted_run_name: str | None = None
    promoted_model_path: Path | None = None


def _emit(progress: ProgressCallback | None, message: str) -> None:
    if progress is not None:
        progress(message)


def list_tree_center_input_feature_options(
    feature_keys: Iterable[str] | None = None,
) -> list[dict[str, str]]:
    resolved_keys = resolve_tree_center_input_feature_keys(feature_keys)
    return [
        {
            "key": key,
            "label": TREE_CENTER_INPUT_FEATURE_LOOKUP[key].label,
            "description": TREE_CENTER_INPUT_FEATURE_LOOKUP[key].description,
            "cmap": TREE_CENTER_INPUT_FEATURE_LOOKUP[key].cmap,
        }
        for key in resolved_keys
    ]


def resolve_tree_center_input_feature_keys(
    feature_keys: Iterable[str] | None = None,
    *,
    image_channels: int | None = None,
    available_stack: Iterable[str] | None = None,
    strict: bool = False,
) -> list[str]:
    available = [
        key
        for key in [str(value or "").strip().lower() for value in (available_stack or TREE_CENTER_FEATURE_STACK)]
        if key in TREE_CENTER_INPUT_FEATURE_LOOKUP
    ]
    if not available:
        available = list(TREE_CENTER_FEATURE_STACK)

    requested = [str(value or "").strip().lower() for value in (feature_keys or []) if str(value or "").strip()]
    invalid = [value for value in requested if value not in available]
    if invalid and strict:
        raise ValueError(f"Unsupported tree-center input features: {', '.join(sorted(set(invalid)))}.")

    if requested:
        selected = [key for key in available if key in set(requested)]
        if selected:
            return selected
        if strict:
            raise ValueError("No valid tree-center input features were selected.")

    if image_channels is not None:
        resolved_image_channels = max(1, int(image_channels))
        return available[: min(resolved_image_channels, len(available))]

    return list(available)


def expand_tree_center_input_feature_selections(
    feature_keys: Iterable[str] | None = None,
    *,
    sweep_combinations: bool = False,
) -> list[list[str]]:
    resolved_keys = resolve_tree_center_input_feature_keys(feature_keys, strict=True)
    if not sweep_combinations or len(resolved_keys) <= 1:
        return [list(resolved_keys)]

    selections: list[list[str]] = []
    for selection_size in range(len(resolved_keys), 0, -1):
        for combo in itertools.combinations(resolved_keys, selection_size):
            selections.append(list(combo))
    return selections


def _ensure_unique_stem(stem: str, existing_paths: Iterable[Path]) -> str:
    cleaned = str(stem or "").strip()
    if not cleaned:
        return cleaned
    if not any(path.exists() for path in existing_paths):
        return cleaned
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    return f"{cleaned}_{timestamp}"


def _normalize_threshold(value: float) -> float:
    threshold = float(value)
    return min(max(threshold, 0.0), 1.0)


def _normalize_min_peak_distance(value: int) -> int:
    return max(1, int(value))


def resolve_tree_center_output_species_ids(
    output_species_ids: Iterable[int | None] | None = None,
    *,
    include_other: bool = True,
) -> list[int | None]:
    if output_species_ids is None:
        return list_model_output_species_ids(include_other=include_other)
    resolved: list[int | None] = []
    for value in output_species_ids:
        if value is None or str(value).strip().lower() in {"", "none", "null", "other"}:
            if include_other:
                resolved.append(None)
            continue
        normalized = normalize_species_id(value)
        if normalized is None:
            continue
        resolved.append(normalized)
    if include_other and None not in resolved:
        resolved.append(None)
    return resolved or list_model_output_species_ids(include_other=include_other)


def resolve_tree_center_output_species_labels(output_species_ids: Iterable[int | None] | None = None) -> list[str]:
    resolved_ids = resolve_tree_center_output_species_ids(output_species_ids)
    return [get_species_name(species_id) if species_id is not None else list_model_output_species_labels(include_other=True)[-1] for species_id in resolved_ids]


def normalize_tree_center_model_architecture(value: str | None) -> str:
    architecture = str(value or "cnn").strip().lower().replace("-", "").replace("_", "")
    if architecture not in TREE_CENTER_MODEL_ARCHITECTURES:
        raise ValueError(f"model_architecture must be one of: {', '.join(TREE_CENTER_MODEL_ARCHITECTURES)}.")
    return architecture


def list_tree_center_model_architectures() -> list[str]:
    return list(TREE_CENTER_MODEL_ARCHITECTURES)


def _format_tree_center_architecture_label(value: str | None) -> str:
    architecture = normalize_tree_center_model_architecture(value)
    return "U-Net" if architecture == "unet" else "CNN"


def _append_tree_center_context_channels(
    x: torch.Tensor,
    *,
    include_valid_mask: bool,
    species_feature_dim: int,
    valid_mask: torch.Tensor | None = None,
    species_features: torch.Tensor | None = None,
) -> torch.Tensor:
    current = x
    if include_valid_mask:
        if valid_mask is None:
            valid_mask = torch.ones((current.shape[0], 1, current.shape[-2], current.shape[-1]), device=current.device, dtype=current.dtype)
        elif valid_mask.ndim == 3:
            valid_mask = valid_mask.unsqueeze(1)
        valid_mask = valid_mask.to(device=current.device, dtype=current.dtype)
        current = torch.cat([current, valid_mask], dim=1)
    if species_feature_dim > 0:
        if species_features is None:
            species_features = torch.zeros((current.shape[0], species_feature_dim), device=current.device, dtype=current.dtype)
        elif species_features.ndim == 1:
            species_features = species_features.unsqueeze(0)
        elif species_features.ndim != 2:
            species_features = species_features.reshape(species_features.shape[0], species_feature_dim)
        species_planes = species_features.to(device=current.device, dtype=current.dtype).unsqueeze(-1).unsqueeze(-1)
        species_planes = species_planes.expand(-1, -1, current.shape[-2], current.shape[-1])
        current = torch.cat([current, species_planes], dim=1)
    return current


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, *, dropout: float = 0.0, use_batch_norm: bool = False) -> None:
        super().__init__()
        layers: list[nn.Module] = [
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
        ]
        if use_batch_norm:
            layers.append(nn.BatchNorm2d(out_channels))
        layers.append(nn.ReLU(inplace=True))
        layers.append(nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1))
        if use_batch_norm:
            layers.append(nn.BatchNorm2d(out_channels))
        layers.append(nn.ReLU(inplace=True))
        if float(dropout) > 0.0:
            layers.append(nn.Dropout2d(float(dropout)))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class TreeCenterHeatmapCNN(nn.Module):
    def __init__(
        self,
        channels: Iterable[int],
        image_channels: int = TREE_CENTER_IMAGE_CHANNELS,
        species_feature_dim: int = 0,
        include_valid_mask: bool = True,
        output_channels: int = 1,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        channel_list = [int(value) for value in channels]
        if len(channel_list) < 2:
            raise ValueError("TreeCenterHeatmapCNN requires at least two channel stages.")
        self.image_channels = max(1, int(image_channels))
        self.species_feature_dim = max(0, int(species_feature_dim))
        self.include_species_features = self.species_feature_dim > 0
        self.include_valid_mask = bool(include_valid_mask)
        self.output_channels = max(1, int(output_channels))

        self.encoder_blocks = nn.ModuleList()
        self.decoder_blocks = nn.ModuleList()
        self.pool = nn.MaxPool2d(2)

        in_channels = self.image_channels + (1 if self.include_valid_mask else 0) + self.species_feature_dim
        for out_channels in channel_list:
            self.encoder_blocks.append(ConvBlock(in_channels, out_channels, dropout=dropout))
            in_channels = out_channels

        bottleneck_channels = channel_list[-1] * 2
        self.bottleneck = ConvBlock(channel_list[-1], bottleneck_channels, dropout=dropout)

        decoder_in_channels = bottleneck_channels
        for skip_channels in reversed(channel_list):
            self.decoder_blocks.append(ConvBlock(decoder_in_channels + skip_channels, skip_channels, dropout=dropout))
            decoder_in_channels = skip_channels

        self.head = nn.Conv2d(channel_list[0], self.output_channels, kernel_size=1)

    def forward(
        self,
        x: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
        species_features: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = _append_tree_center_context_channels(
            x,
            include_valid_mask=self.include_valid_mask,
            species_feature_dim=self.species_feature_dim,
            valid_mask=valid_mask,
            species_features=species_features,
        )
        skips: list[torch.Tensor] = []
        current = x
        for idx, block in enumerate(self.encoder_blocks):
            current = block(current)
            skips.append(current)
            if idx < len(self.encoder_blocks) - 1:
                current = self.pool(current)

        current = self.bottleneck(current)

        for skip, block in zip(reversed(skips), self.decoder_blocks, strict=False):
            current = F.interpolate(current, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            current = torch.cat([current, skip], dim=1)
            current = block(current)
        return self.head(current)


class TreeCenterHeatmapUNet(nn.Module):
    def __init__(
        self,
        channels: Iterable[int],
        image_channels: int = TREE_CENTER_IMAGE_CHANNELS,
        species_feature_dim: int = 0,
        include_valid_mask: bool = True,
        output_channels: int = 1,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        channel_list = [int(value) for value in channels]
        if len(channel_list) < 2:
            raise ValueError("TreeCenterHeatmapUNet requires at least two encoder stages.")
        self.image_channels = max(1, int(image_channels))
        self.species_feature_dim = max(0, int(species_feature_dim))
        self.include_species_features = self.species_feature_dim > 0
        self.include_valid_mask = bool(include_valid_mask)
        self.output_channels = max(1, int(output_channels))

        in_channels = self.image_channels + (1 if self.include_valid_mask else 0) + self.species_feature_dim
        self.stem = ConvBlock(in_channels, channel_list[0], dropout=dropout * 0.35, use_batch_norm=True)
        self.pool = nn.MaxPool2d(2)
        self.encoder_blocks = nn.ModuleList()
        for in_ch, out_ch in zip(channel_list[:-1], channel_list[1:], strict=False):
            self.encoder_blocks.append(ConvBlock(in_ch, out_ch, dropout=dropout * 0.45, use_batch_norm=True))

        bottleneck_channels = channel_list[-1] * 2
        self.bottleneck = ConvBlock(channel_list[-1], bottleneck_channels, dropout=max(dropout, 0.1), use_batch_norm=True)

        self.up_convs = nn.ModuleList()
        self.decoder_blocks = nn.ModuleList()
        decoder_in_channels = bottleneck_channels
        for skip_channels in reversed(channel_list):
            self.up_convs.append(nn.ConvTranspose2d(decoder_in_channels, skip_channels, kernel_size=2, stride=2))
            self.decoder_blocks.append(ConvBlock(skip_channels * 2, skip_channels, dropout=dropout * 0.35, use_batch_norm=True))
            decoder_in_channels = skip_channels

        self.head = nn.Conv2d(channel_list[0], self.output_channels, kernel_size=1)

    def forward(
        self,
        x: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
        species_features: torch.Tensor | None = None,
    ) -> torch.Tensor:
        current = _append_tree_center_context_channels(
            x,
            include_valid_mask=self.include_valid_mask,
            species_feature_dim=self.species_feature_dim,
            valid_mask=valid_mask,
            species_features=species_features,
        )
        skips = [self.stem(current)]
        current = skips[0]
        for block in self.encoder_blocks:
            current = self.pool(current)
            current = block(current)
            skips.append(current)

        current = self.pool(current)
        current = self.bottleneck(current)

        for up_conv, block, skip in zip(self.up_convs, self.decoder_blocks, reversed(skips), strict=False):
            current = up_conv(current)
            if current.shape[-2:] != skip.shape[-2:]:
                current = F.interpolate(current, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            current = torch.cat([skip, current], dim=1)
            current = block(current)
        return self.head(current)


def trace_tree_center_unet_transitions(
    model: nn.Module,
    x: torch.Tensor,
    *,
    valid_mask: torch.Tensor | None = None,
    species_features: torch.Tensor | None = None,
) -> list[dict[str, object]]:
    if not isinstance(model, TreeCenterHeatmapUNet):
        raise ValueError("U-Net transition inspection is only available for TreeCenterHeatmapUNet checkpoints.")

    def _append_stage(
        stages: list[dict[str, object]],
        key: str,
        label: str,
        tensor: torch.Tensor,
        *,
        valid_mask_hint: torch.Tensor | None = None,
    ) -> None:
        stage_mask = None
        if valid_mask_hint is not None:
            stage_mask = F.interpolate(
                valid_mask_hint.float(),
                size=tensor.shape[-2:],
                mode="nearest",
            )
        stages.append(
            {
                "key": key,
                "label": label,
                "tensor": tensor.detach().cpu(),
                "valid_mask": None if stage_mask is None else stage_mask.detach().cpu(),
                "shape": tuple(int(value) for value in tensor.shape),
            }
        )

    with torch.no_grad():
        base_mask = None
        if valid_mask is not None:
            base_mask = valid_mask.float()
            if base_mask.ndim == 3:
                base_mask = base_mask.unsqueeze(1)
        current = _append_tree_center_context_channels(
            x,
            include_valid_mask=model.include_valid_mask,
            species_feature_dim=model.species_feature_dim,
            valid_mask=valid_mask,
            species_features=species_features,
        )
        stages: list[dict[str, object]] = []
        _append_stage(stages, "context_input", "Context input", current, valid_mask_hint=base_mask)

        stem = model.stem(current)
        skips = [stem]
        _append_stage(stages, "stem_output", "Stem output", stem, valid_mask_hint=base_mask)

        current = stem
        for stage_idx, block in enumerate(model.encoder_blocks, start=1):
            current = model.pool(current)
            current = block(current)
            skips.append(current)
            _append_stage(stages, f"encoder_{stage_idx}", f"Encoder {stage_idx} output", current, valid_mask_hint=base_mask)

        current = model.pool(current)
        bottleneck = model.bottleneck(current)
        _append_stage(stages, "bottleneck", "Bottleneck", bottleneck, valid_mask_hint=base_mask)
        current = bottleneck

        decoder_stage_count = len(model.decoder_blocks)
        for stage_idx, (up_conv, block, skip) in enumerate(zip(model.up_convs, model.decoder_blocks, reversed(skips), strict=False), start=1):
            current = up_conv(current)
            if current.shape[-2:] != skip.shape[-2:]:
                current = F.interpolate(current, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            decoder_label_index = decoder_stage_count - stage_idx + 1
            _append_stage(
                stages,
                f"decoder_{decoder_label_index}_pre_skip",
                f"Decoder {decoder_label_index} before skip",
                current,
                valid_mask_hint=base_mask,
            )
            _append_stage(
                stages,
                f"decoder_{decoder_label_index}_skip",
                f"Decoder {decoder_label_index} skip feature",
                skip,
                valid_mask_hint=base_mask,
            )
            merged = torch.cat([skip, current], dim=1)
            _append_stage(
                stages,
                f"decoder_{decoder_label_index}_merged",
                f"Decoder {decoder_label_index} merged",
                merged,
                valid_mask_hint=base_mask,
            )
            current = block(merged)
            _append_stage(
                stages,
                f"decoder_{decoder_label_index}_output",
                f"Decoder {decoder_label_index} output",
                current,
                valid_mask_hint=base_mask,
            )

        logits = model.head(current)
        probabilities = torch.sigmoid(logits).amax(dim=1, keepdim=True)
        _append_stage(stages, "output_probability", "Output probability", probabilities, valid_mask_hint=base_mask)
        return stages


def build_tree_center_model(
    cnn_variant: str | None = None,
    *,
    model_architecture: str | None = None,
    image_channels: int = TREE_CENTER_IMAGE_CHANNELS,
    species_feature_dim: int = 0,
    include_valid_mask: bool = True,
    output_channels: int = 1,
) -> tuple[nn.Module, dict[str, object]]:
    spec = resolve_cnn_variant_spec(cnn_variant)
    architecture = normalize_tree_center_model_architecture(model_architecture)
    common_kwargs = {
        "channels": spec["channels"],
        "image_channels": image_channels,
        "species_feature_dim": species_feature_dim,
        "include_valid_mask": include_valid_mask,
        "output_channels": output_channels,
        "dropout": float(spec["dropout"]),
    }
    if architecture == "unet":
        model = TreeCenterHeatmapUNet(**common_kwargs)
    else:
        model = TreeCenterHeatmapCNN(**common_kwargs)
    model.model_architecture = architecture
    model.architecture_label = _format_tree_center_architecture_label(architecture)
    spec = {
        **spec,
        "model_architecture": architecture,
        "architecture_label": _format_tree_center_architecture_label(architecture),
    }
    return model, spec


def make_tree_center_loader(
    dataset: TreeCenterTileDataset,
    indices: list[int],
    batch_size: int,
    shuffle: bool,
    num_workers: int,
) -> DataLoader:
    subset = Subset(dataset, indices)
    loader_kwargs = {
        "batch_size": int(batch_size),
        "shuffle": shuffle,
        "num_workers": int(num_workers),
        "pin_memory": torch.cuda.is_available(),
    }
    if int(num_workers) > 0:
        loader_kwargs["persistent_workers"] = True
        loader_kwargs["prefetch_factor"] = 2
    return DataLoader(subset, **loader_kwargs)


def _shutdown_loader_workers(loader: DataLoader | None) -> None:
    if loader is None:
        return
    iterator = getattr(loader, "_iterator", None)
    shutdown = getattr(iterator, "_shutdown_workers", None)
    if callable(shutdown):
        shutdown()
        loader._iterator = None


def extract_valid_mask_tensor(batch: dict[str, object], device: torch.device) -> torch.Tensor | None:
    raw_mask = batch.get("valid_mask") if isinstance(batch, dict) else None
    if raw_mask is None:
        return None
    if not isinstance(raw_mask, torch.Tensor):
        raw_mask = torch.tensor(raw_mask, dtype=torch.float32)
    if raw_mask.ndim == 3:
        raw_mask = raw_mask.unsqueeze(1)
    return raw_mask.to(device, non_blocking=device.type == "cuda").float()


def _masked_mean_std(raw: torch.Tensor, valid_mask: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
    if valid_mask is None:
        mean = raw.mean(dim=(-2, -1), keepdim=True)
        std = raw.std(dim=(-2, -1), keepdim=True, unbiased=False)
        return mean, std

    weights = valid_mask.expand_as(raw).to(dtype=raw.dtype)
    weight_sum = weights.sum(dim=(-2, -1), keepdim=True).clamp_min(1.0)
    mean = (raw * weights).sum(dim=(-2, -1), keepdim=True) / weight_sum
    variance = ((raw - mean) ** 2 * weights).sum(dim=(-2, -1), keepdim=True) / weight_sum
    std = torch.sqrt(variance.clamp_min(1e-6))
    return mean, std


def _masked_minmax(raw: torch.Tensor, valid_mask: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
    if valid_mask is None:
        return raw.amin(dim=(-2, -1), keepdim=True), raw.amax(dim=(-2, -1), keepdim=True)

    positive_mask = valid_mask.expand_as(raw) > 0.5
    safe_min = raw.masked_fill(~positive_mask, float("inf")).amin(dim=(-2, -1), keepdim=True)
    safe_max = raw.masked_fill(~positive_mask, float("-inf")).amax(dim=(-2, -1), keepdim=True)
    empty_mask = ~torch.isfinite(safe_min) | ~torch.isfinite(safe_max)
    if empty_mask.any():
        fallback_min = raw.amin(dim=(-2, -1), keepdim=True)
        fallback_max = raw.amax(dim=(-2, -1), keepdim=True)
        safe_min = torch.where(empty_mask, fallback_min, safe_min)
        safe_max = torch.where(empty_mask, fallback_max, safe_max)
    return safe_min, safe_max


def _normalize_feature_map(feature: torch.Tensor, valid_mask: torch.Tensor | None) -> torch.Tensor:
    if valid_mask is None:
        scale = feature.abs().amax(dim=(-2, -1), keepdim=True).clamp_min(1e-6)
        return feature / scale
    weights = valid_mask.expand_as(feature)
    masked_abs = feature.abs() * weights
    scale = masked_abs.amax(dim=(-2, -1), keepdim=True).clamp_min(1e-6)
    normalized = feature / scale
    return normalized * weights


def _gaussian_kernel2d(sigma: float, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    radius = max(1, int(round(float(sigma) * 3.0)))
    coords = torch.arange(-radius, radius + 1, device=device, dtype=dtype)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    kernel = torch.exp(-((xx**2) + (yy**2)) / (2.0 * float(sigma) ** 2))
    kernel = kernel / kernel.sum().clamp_min(1e-6)
    return kernel.view(1, 1, kernel.shape[0], kernel.shape[1])


def _masked_kernel_response(image: torch.Tensor, kernel: torch.Tensor, valid_mask: torch.Tensor | None) -> torch.Tensor:
    padding_y = kernel.shape[-2] // 2
    padding_x = kernel.shape[-1] // 2
    if valid_mask is None:
        return F.conv2d(image, kernel, padding=(padding_y, padding_x))
    weighted_image = F.conv2d(image * valid_mask, kernel, padding=(padding_y, padding_x))
    weighted_mask = F.conv2d(valid_mask, kernel, padding=(padding_y, padding_x))
    return weighted_image / weighted_mask.clamp_min(1e-6)


def _masked_local_average(image: torch.Tensor, kernel_size: int, valid_mask: torch.Tensor | None) -> torch.Tensor:
    kernel = torch.full(
        (1, 1, int(kernel_size), int(kernel_size)),
        1.0 / float(int(kernel_size) * int(kernel_size)),
        device=image.device,
        dtype=image.dtype,
    )
    return _masked_kernel_response(image, kernel, valid_mask)


def _gaussian_blur(image: torch.Tensor, sigma: float, valid_mask: torch.Tensor | None) -> torch.Tensor:
    kernel = _gaussian_kernel2d(sigma=float(sigma), device=image.device, dtype=image.dtype)
    return _masked_kernel_response(image, kernel, valid_mask)


def _relu_normalized(feature: torch.Tensor, valid_mask: torch.Tensor | None) -> torch.Tensor:
    return _normalize_feature_map(F.relu(feature), valid_mask)


def _central_difference_kernels(device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    dx = torch.tensor(
        [[-0.5, 0.0, 0.5], [-0.5, 0.0, 0.5], [-0.5, 0.0, 0.5]],
        device=device,
        dtype=dtype,
    ).view(1, 1, 3, 3) / 3.0
    dy = torch.tensor(
        [[-0.5, -0.5, -0.5], [0.0, 0.0, 0.0], [0.5, 0.5, 0.5]],
        device=device,
        dtype=dtype,
    ).view(1, 1, 3, 3) / 3.0
    return dx, dy


def _laplacian_kernel(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    return torch.tensor(
        [[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]],
        device=device,
        dtype=dtype,
    ).view(1, 1, 3, 3)


def tree_center_ranking_metric(
    metrics: dict[str, float] | None,
    *,
    recall_weight: float = DEFAULT_TREE_CENTER_RECALL_RANKING_WEIGHT,
    precision_weight: float = DEFAULT_TREE_CENTER_PRECISION_RANKING_WEIGHT,
    species_weight: float = DEFAULT_TREE_CENTER_SPECIES_RANKING_WEIGHT,
) -> float:
    payload = metrics or {}
    center_distance = float(payload.get("center_distance_px", np.nan))
    recall = float(payload.get("recall_3px", np.nan))
    precision = float(payload.get("precision_3px", np.nan))
    species_accuracy = float(payload.get("species_accuracy_3px", np.nan))
    if not np.isfinite(center_distance):
        center_distance = float(payload.get("loss", np.nan))
    if not np.isfinite(center_distance):
        center_distance = 1e6
    if not np.isfinite(recall):
        recall = 0.0
    if not np.isfinite(precision):
        precision = 0.0
    if not np.isfinite(species_accuracy):
        species_accuracy = 0.0
    recall = min(max(recall, 0.0), 1.0)
    precision = min(max(precision, 0.0), 1.0)
    species_accuracy = min(max(species_accuracy, 0.0), 1.0)
    return float(
        center_distance
        + ((1.0 - recall) * max(float(recall_weight), 0.0))
        + ((1.0 - precision) * max(float(precision_weight), 0.0))
        + ((1.0 - species_accuracy) * max(float(species_weight), 0.0))
    )


def build_tree_center_feature_map_dict(
    raw_image: torch.Tensor,
    valid_mask: torch.Tensor | None,
) -> dict[str, torch.Tensor]:
    image = raw_image.float()
    if valid_mask is not None:
        valid_mask = valid_mask.float()
        if valid_mask.ndim == 3:
            valid_mask = valid_mask.unsqueeze(1)

    mean, std = _masked_mean_std(image, valid_mask)
    zscore = (image - mean) / std.clamp_min(1e-6)

    min_value, max_value = _masked_minmax(image, valid_mask)
    minmax = (image - min_value) / (max_value - min_value).clamp_min(1e-6)

    sobel_x = image.new_tensor([[1.0, 0.0, -1.0], [2.0, 0.0, -2.0], [1.0, 0.0, -1.0]]).view(1, 1, 3, 3) / 4.0
    sobel_y = image.new_tensor([[1.0, 2.0, 1.0], [0.0, 0.0, 0.0], [-1.0, -2.0, -1.0]]).view(1, 1, 3, 3) / 4.0
    grad_x = F.conv2d(zscore, sobel_x, padding=1)
    grad_y = F.conv2d(zscore, sobel_y, padding=1)
    gradient = torch.sqrt((grad_x**2) + (grad_y**2) + 1e-6)
    gradient = _normalize_feature_map(gradient, valid_mask)

    prominence_5 = _relu_normalized(zscore - _masked_local_average(zscore, kernel_size=5, valid_mask=valid_mask), valid_mask)
    prominence_11 = _relu_normalized(zscore - _masked_local_average(zscore, kernel_size=11, valid_mask=valid_mask), valid_mask)

    blur_1p2 = _gaussian_blur(zscore, sigma=1.2, valid_mask=valid_mask)
    blur_2p4 = _gaussian_blur(zscore, sigma=2.4, valid_mask=valid_mask)
    blur_4p8 = _gaussian_blur(zscore, sigma=4.8, valid_mask=valid_mask)
    dog_1p2_2p4 = _normalize_feature_map(blur_1p2 - blur_2p4, valid_mask)
    dog_2p4_4p8 = _normalize_feature_map(blur_2p4 - blur_4p8, valid_mask)

    laplacian = F.conv2d(blur_1p2, _laplacian_kernel(image.device, image.dtype), padding=1)
    convexity = _relu_normalized(-laplacian, valid_mask)

    radial_base = blur_1p2
    radial_grad_x = F.conv2d(radial_base, sobel_x, padding=1)
    radial_grad_y = F.conv2d(radial_base, sobel_y, padding=1)
    radial_grad_mag = torch.sqrt((radial_grad_x**2) + (radial_grad_y**2) + 1e-6)
    unit_grad_x = radial_grad_x / radial_grad_mag.clamp_min(1e-4)
    unit_grad_y = radial_grad_y / radial_grad_mag.clamp_min(1e-4)
    diff_x, diff_y = _central_difference_kernels(image.device, image.dtype)
    div_x = F.conv2d(unit_grad_x, diff_x, padding=1)
    div_y = F.conv2d(unit_grad_y, diff_y, padding=1)
    radial_response = -(div_x + div_y) * torch.sqrt(radial_grad_mag.clamp_min(0.0))
    radial_symmetry = _relu_normalized(radial_response, valid_mask)

    feature_maps = {
        "zscore": zscore,
        "minmax": minmax,
        "gradient": gradient,
        "prominence_5": prominence_5,
        "prominence_11": prominence_11,
        "dog_1p2_2p4": dog_1p2_2p4,
        "dog_2p4_4p8": dog_2p4_4p8,
        "convexity": convexity,
        "radial_symmetry": radial_symmetry,
    }
    if valid_mask is not None:
        feature_maps = {key: value * valid_mask for key, value in feature_maps.items()}
    return feature_maps


def build_tree_center_input_tensor(
    raw_image: torch.Tensor,
    valid_mask: torch.Tensor | None,
    image_channels: int = TREE_CENTER_IMAGE_CHANNELS,
    feature_keys: Iterable[str] | None = None,
) -> torch.Tensor:
    resolved_feature_keys = resolve_tree_center_input_feature_keys(
        feature_keys,
        image_channels=image_channels,
        strict=False,
    )
    feature_maps = build_tree_center_feature_map_dict(raw_image, valid_mask)
    return torch.cat([feature_maps[key] for key in resolved_feature_keys], dim=1)


def masked_heatmap_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    valid_mask: torch.Tensor | None,
    *,
    positive_loss_weight: float = DEFAULT_TREE_CENTER_POSITIVE_LOSS_WEIGHT,
    background_loss_weight: float = DEFAULT_TREE_CENTER_BACKGROUND_LOSS_WEIGHT,
    dice_loss_weight: float = DEFAULT_TREE_CENTER_DICE_LOSS_WEIGHT,
    focal_gamma: float = DEFAULT_TREE_CENTER_FOCAL_GAMMA,
) -> torch.Tensor:
    positive_scale = max(float(positive_loss_weight), 0.0)
    background_scale = max(float(background_loss_weight), 0.0)
    focal_gamma = max(float(focal_gamma), 0.0)
    bce_map = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    probs = torch.sigmoid(logits)
    pt = torch.where(target >= 0.5, probs, 1.0 - probs).clamp_min(1e-6)
    focal_factor = (1.0 - pt) ** focal_gamma if focal_gamma > 0 else 1.0
    class_weights = torch.where(
        target >= 0.5,
        torch.full_like(target, 1.0 + positive_scale),
        torch.full_like(target, background_scale),
    )
    loss_map = bce_map * focal_factor * class_weights
    if valid_mask is None:
        bce_loss = loss_map.mean()
        masked_target = target
        masked_probs = probs
    else:
        weights = valid_mask.expand_as(loss_map).to(dtype=loss_map.dtype)
        weight_sum = torch.clamp(weights.sum(), min=1.0)
        bce_loss = (loss_map * weights).sum() / weight_sum
        masked_target = target * weights
        masked_probs = probs * weights

    intersection = (masked_probs * masked_target).sum(dim=(-2, -1))
    denominator = masked_probs.sum(dim=(-2, -1)) + masked_target.sum(dim=(-2, -1))
    dice_loss = 1.0 - ((2.0 * intersection + 1.0) / (denominator + 1.0))
    return bce_loss + (max(float(dice_loss_weight), 0.0) * dice_loss.mean())


def augment_tree_center_batch(
    image: torch.Tensor,
    target_heatmap: torch.Tensor,
    valid_mask: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    if random.random() < 0.5:
        image = torch.flip(image, dims=(-1,))
        target_heatmap = torch.flip(target_heatmap, dims=(-1,))
        if valid_mask is not None:
            valid_mask = torch.flip(valid_mask, dims=(-1,))
    if random.random() < 0.5:
        image = torch.flip(image, dims=(-2,))
        target_heatmap = torch.flip(target_heatmap, dims=(-2,))
        if valid_mask is not None:
            valid_mask = torch.flip(valid_mask, dims=(-2,))
    rotations = random.randint(0, 3)
    if rotations:
        image = torch.rot90(image, k=rotations, dims=(-2, -1))
        target_heatmap = torch.rot90(target_heatmap, k=rotations, dims=(-2, -1))
        if valid_mask is not None:
            valid_mask = torch.rot90(valid_mask, k=rotations, dims=(-2, -1))
    return image.contiguous(), target_heatmap.contiguous(), valid_mask.contiguous() if valid_mask is not None else None


def _parse_points_json(raw_value: str | None) -> list[tuple[float, float]]:
    try:
        payload = json.loads(str(raw_value or "[]"))
    except json.JSONDecodeError:
        return []
    points: list[tuple[float, float]] = []
    for item in payload:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            continue
        try:
            points.append((float(item[0]), float(item[1])))
        except (TypeError, ValueError):
            continue
    return points


def _parse_target_records_json(raw_value: str | None) -> list[dict[str, object]]:
    try:
        payload = json.loads(str(raw_value or "[]"))
    except json.JSONDecodeError:
        return []
    records: list[dict[str, object]] = []
    for item in payload:
        if not isinstance(item, dict):
            continue
        try:
            records.append(
                {
                    "x": float(item.get("x")),
                    "y": float(item.get("y")),
                    "species": normalize_species_id(item.get("species")),
                }
            )
        except (TypeError, ValueError):
            continue
    return records


def decode_heatmap_peaks(
    heatmap: np.ndarray,
    peak_threshold: float = 0.35,
    min_peak_distance_px: int = 4,
) -> list[tuple[float, float, float]]:
    threshold = _normalize_threshold(peak_threshold)
    min_distance = _normalize_min_peak_distance(min_peak_distance_px)
    array = np.asarray(heatmap, dtype=np.float32)
    if array.ndim != 2:
        raise ValueError(f"Expected a 2D heatmap, received shape {tuple(array.shape)}.")

    local_max = maximum_filter(array, size=(min_distance * 2) + 1, mode="nearest")
    peak_mask = (array >= threshold) & np.isclose(array, local_max)
    yx_points = np.argwhere(peak_mask)
    peaks = [(float(x_idx), float(y_idx), float(array[y_idx, x_idx])) for y_idx, x_idx in yx_points]
    peaks.sort(key=lambda item: item[2], reverse=True)
    return peaks


def collapse_tree_center_heatmap_channels(heatmap: np.ndarray) -> np.ndarray:
    array = np.asarray(heatmap, dtype=np.float32)
    if array.ndim == 2:
        return array
    if array.ndim != 3:
        raise ValueError(f"Expected a 2D or 3D heatmap, received shape {tuple(array.shape)}.")
    return np.max(array, axis=0).astype(np.float32, copy=False)


def _softmax_probabilities(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=np.float32).reshape(-1)
    if array.size == 0:
        return array
    shifted = array - np.max(array)
    exps = np.exp(shifted)
    denom = np.sum(exps)
    if not np.isfinite(denom) or denom <= 0.0:
        return np.full_like(array, 1.0 / float(array.size))
    return (exps / denom).astype(np.float32, copy=False)


def _normalize_positive_probabilities(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=np.float32).reshape(-1)
    if array.size == 0:
        return array
    clipped = np.clip(array, 0.0, None)
    denom = float(np.sum(clipped))
    if not np.isfinite(denom) or denom <= 0.0:
        return np.full_like(array, 1.0 / float(array.size))
    return (clipped / denom).astype(np.float32, copy=False)


def decode_tree_center_species_peaks(
    heatmap: np.ndarray,
    *,
    logits: np.ndarray | None = None,
    peak_threshold: float = 0.35,
    min_peak_distance_px: int = 4,
    output_species_ids: Iterable[int | None] | None = None,
) -> list[dict[str, object]]:
    array = np.asarray(heatmap, dtype=np.float32)
    if array.ndim == 2:
        return [
            {
                "x": float(x_value),
                "y": float(y_value),
                "score": float(score),
                "species_id": None,
                "species_label": "Unlabeled tree",
                "species_probability": 1.0,
                "species_probabilities": [],
            }
            for x_value, y_value, score in decode_heatmap_peaks(
                array,
                peak_threshold=peak_threshold,
                min_peak_distance_px=min_peak_distance_px,
            )
        ]

    if array.ndim != 3:
        raise ValueError(f"Expected a 2D or 3D heatmap, received shape {tuple(array.shape)}.")

    resolved_species_ids = resolve_tree_center_output_species_ids(output_species_ids)
    resolved_species_labels = resolve_tree_center_output_species_labels(resolved_species_ids)
    detection_map = collapse_tree_center_heatmap_channels(array)
    peaks = decode_heatmap_peaks(
        detection_map,
        peak_threshold=peak_threshold,
        min_peak_distance_px=min_peak_distance_px,
    )
    if logits is not None:
        logits_array = np.asarray(logits, dtype=np.float32)
        if logits_array.shape != array.shape:
            logits_array = None
    else:
        logits_array = None

    decoded: list[dict[str, object]] = []
    for x_value, y_value, score in peaks:
        x_idx = int(round(float(x_value)))
        y_idx = int(round(float(y_value)))
        if y_idx < 0 or x_idx < 0 or y_idx >= array.shape[1] or x_idx >= array.shape[2]:
            continue
        if logits_array is not None:
            channel_probabilities = _softmax_probabilities(logits_array[:, y_idx, x_idx])
        else:
            channel_probabilities = _normalize_positive_probabilities(array[:, y_idx, x_idx])
        best_index = int(np.argmax(channel_probabilities)) if channel_probabilities.size else 0
        species_probabilities = [
            {
                "species_id": resolved_species_ids[channel_index] if channel_index < len(resolved_species_ids) else None,
                "species_label": resolved_species_labels[channel_index] if channel_index < len(resolved_species_labels) else f"Class {channel_index + 1}",
                "probability": float(channel_probabilities[channel_index]),
            }
            for channel_index in range(int(channel_probabilities.size))
        ]
        decoded.append(
            {
                "x": float(x_value),
                "y": float(y_value),
                "score": float(score),
                "species_id": species_probabilities[best_index]["species_id"] if species_probabilities else None,
                "species_label": species_probabilities[best_index]["species_label"] if species_probabilities else "Unlabeled tree",
                "species_probability": float(channel_probabilities[best_index]) if channel_probabilities.size else 1.0,
                "species_probabilities": species_probabilities,
            }
        )
    return decoded


def _point_distance(point_a: tuple[float, float], point_b: tuple[float, float]) -> float:
    return float(np.sqrt(((point_a[0] - point_b[0]) ** 2) + ((point_a[1] - point_b[1]) ** 2)))


def _match_point_sets(
    gt_points: list[tuple[float, float]],
    pred_points: list[tuple[float, float]],
    tolerance_px: float = 3.0,
) -> tuple[list[tuple[int, int, float]], list[int], list[int]]:
    candidates: list[tuple[float, int, int]] = []
    for gt_idx, gt_point in enumerate(gt_points):
        for pred_idx, pred_point in enumerate(pred_points):
            distance = _point_distance(gt_point, pred_point)
            if distance <= tolerance_px:
                candidates.append((distance, gt_idx, pred_idx))
    candidates.sort(key=lambda item: item[0])

    matched_gt: set[int] = set()
    matched_pred: set[int] = set()
    matches: list[tuple[int, int, float]] = []
    for distance, gt_idx, pred_idx in candidates:
        if gt_idx in matched_gt or pred_idx in matched_pred:
            continue
        matched_gt.add(gt_idx)
        matched_pred.add(pred_idx)
        matches.append((gt_idx, pred_idx, float(distance)))

    unmatched_gt = [idx for idx in range(len(gt_points)) if idx not in matched_gt]
    unmatched_pred = [idx for idx in range(len(pred_points)) if idx not in matched_pred]
    return matches, unmatched_gt, unmatched_pred


def _match_localization_metrics(
    gt_points: list[tuple[float, float]],
    pred_points: list[tuple[float, float, float]],
    tolerance_px: float = 3.0,
) -> dict[str, float]:
    if not gt_points and not pred_points:
        return {
            "center_distance_px": 0.0,
            "recall_3px": 1.0,
            "precision_3px": 1.0,
            "f1_3px": 1.0,
            "ap_3px": 1.0,
            "peak_count": 0.0,
            "gt_count": 0.0,
        }
    if not gt_points:
        return {
            "center_distance_px": 0.0,
            "recall_3px": 1.0,
            "precision_3px": 1.0 if not pred_points else 0.0,
            "f1_3px": 1.0 if not pred_points else 0.0,
            "ap_3px": 1.0 if not pred_points else 0.0,
            "peak_count": float(len(pred_points)),
            "gt_count": 0.0,
        }

    pred_xy = [(float(point[0]), float(point[1])) for point in pred_points]
    matches, unmatched_gt, unmatched_pred = _match_point_sets(gt_points, pred_xy, tolerance_px=tolerance_px)
    matched_distance_map = {gt_idx: distance for gt_idx, _, distance in matches}
    distances = [matched_distance_map.get(gt_idx, float("inf")) for gt_idx in range(len(gt_points))]
    finite_distances = [value for value in distances if np.isfinite(value)]
    fallback_distance = float(tolerance_px * 2.0)
    mean_distance = float(np.mean(finite_distances)) if finite_distances else fallback_distance
    if len(finite_distances) != len(distances):
        missing = len(distances) - len(finite_distances)
        mean_distance = float(((mean_distance * len(finite_distances)) + (fallback_distance * missing)) / len(distances))
    precision = float(len(matches) / max(len(pred_xy), 1)) if pred_xy else 0.0
    recall = float(len(matches) / max(len(gt_points), 1))
    f1 = float((2.0 * precision * recall) / (precision + recall)) if (precision + recall) > 0 else 0.0

    scored_predictions = sorted(
        [(float(point[0]), float(point[1]), float(point[2])) for point in pred_points],
        key=lambda item: item[2],
        reverse=True,
    )
    matched_gt_for_ap: set[int] = set()
    tp_cumsum = 0.0
    fp_cumsum = 0.0
    precision_curve: list[float] = []
    recall_curve: list[float] = []
    for pred_x, pred_y, _score in scored_predictions:
        best_gt_idx = None
        best_distance = None
        for gt_idx, gt_point in enumerate(gt_points):
            if gt_idx in matched_gt_for_ap:
                continue
            distance = _point_distance(gt_point, (pred_x, pred_y))
            if distance > tolerance_px:
                continue
            if best_distance is None or distance < best_distance:
                best_distance = distance
                best_gt_idx = gt_idx
        if best_gt_idx is not None:
            matched_gt_for_ap.add(best_gt_idx)
            tp_cumsum += 1.0
        else:
            fp_cumsum += 1.0
        precision_curve.append(tp_cumsum / max(tp_cumsum + fp_cumsum, 1.0))
        recall_curve.append(tp_cumsum / max(float(len(gt_points)), 1.0))

    if recall_curve:
        mrec = np.concatenate(([0.0], np.asarray(recall_curve, dtype=np.float32), [1.0]))
        mpre = np.concatenate(([1.0], np.asarray(precision_curve, dtype=np.float32), [0.0]))
        for idx in range(mpre.size - 2, -1, -1):
            mpre[idx] = max(mpre[idx], mpre[idx + 1])
        ap = float(np.sum((mrec[1:] - mrec[:-1]) * mpre[1:]))
    else:
        ap = 0.0

    return {
        "center_distance_px": mean_distance,
        "recall_3px": recall,
        "precision_3px": precision,
        "f1_3px": f1,
        "ap_3px": ap,
        "peak_count": float(len(pred_xy)),
        "gt_count": float(len(gt_points)),
    }


def _match_species_metrics(
    target_records: list[dict[str, object]],
    pred_points: list[dict[str, object]],
    tolerance_px: float = 3.0,
) -> dict[str, object]:
    gt_points = [
        (float(record.get("x", 0.0)), float(record.get("y", 0.0)))
        for record in target_records
    ]
    pred_xy = [(float(point.get("x", 0.0)), float(point.get("y", 0.0))) for point in pred_points]
    matches, unmatched_gt, unmatched_pred = _match_point_sets(gt_points, pred_xy, tolerance_px=tolerance_px)

    species_stats: dict[str, dict[str, int]] = {}
    correct_species = 0
    for gt_idx, pred_idx, _distance in matches:
        gt_species = normalize_species_id(target_records[gt_idx].get("species"))
        pred_species = normalize_species_id(pred_points[pred_idx].get("species_id"))
        species_label = get_species_name(gt_species)
        bucket = species_stats.setdefault(
            species_label,
            {"matched": 0, "correct": 0, "incorrect": 0, "missed": 0, "total": 0},
        )
        bucket["total"] += 1
        bucket["matched"] += 1
        if gt_species == pred_species:
            bucket["correct"] += 1
            correct_species += 1
        else:
            bucket["incorrect"] += 1

    for gt_idx in unmatched_gt:
        gt_species = normalize_species_id(target_records[gt_idx].get("species"))
        species_label = get_species_name(gt_species)
        bucket = species_stats.setdefault(
            species_label,
            {"matched": 0, "correct": 0, "incorrect": 0, "missed": 0, "total": 0},
        )
        bucket["total"] += 1
        bucket["missed"] += 1

    matched_total = len(matches)
    target_total = len(target_records)
    pred_total = len(pred_points)
    return {
        "species_accuracy_3px": float(correct_species / max(matched_total, 1)) if matched_total else (1.0 if not target_total and not pred_total else 0.0),
        "species_recall_3px": float(correct_species / max(target_total, 1)) if target_total else (1.0 if pred_total == 0 else 0.0),
        "species_precision_3px": float(correct_species / max(pred_total, 1)) if pred_total else (1.0 if target_total == 0 else 0.0),
        "species_match_count": matched_total,
        "species_false_positive_count": len(unmatched_pred),
        "species_stats": species_stats,
    }


def evaluate_tree_center(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    peak_threshold: float,
    min_peak_distance_px: int,
    positive_loss_weight: float,
    background_loss_weight: float,
    dice_loss_weight: float,
    focal_gamma: float,
    input_feature_keys: Iterable[str] | None = None,
) -> dict[str, float]:
    model.eval()
    losses: list[float] = []
    center_distances: list[float] = []
    recalls: list[float] = []
    precisions: list[float] = []
    f1_scores: list[float] = []
    average_precisions: list[float] = []
    species_accuracies: list[float] = []
    species_recalls: list[float] = []
    species_precisions: list[float] = []
    peak_counts: list[float] = []
    gt_counts: list[float] = []
    requires_species_features = bool(getattr(model, "include_species_features", False))
    output_species_ids = getattr(model, "output_species_ids", None)

    with torch.no_grad():
        for batch in loader:
            raw_x = batch["image"].to(device, non_blocking=device.type == "cuda")
            if "species_heatmap" in batch and int(getattr(model, "output_channels", 1)) > 1:
                y = batch["species_heatmap"].to(device, non_blocking=device.type == "cuda")
            else:
                y = batch["heatmap"].to(device, non_blocking=device.type == "cuda")
            valid_mask = extract_valid_mask_tensor(batch, device)
            x = build_tree_center_input_tensor(
                raw_x,
                valid_mask,
                image_channels=int(getattr(model, "image_channels", 1)),
                feature_keys=input_feature_keys,
            )
            species_features = extract_species_feature_tensor(batch, device, required=requires_species_features)
            logits = model(x, valid_mask=valid_mask, species_features=species_features)
            losses.append(
                float(
                    masked_heatmap_loss(
                        logits,
                        y,
                        valid_mask,
                        positive_loss_weight=positive_loss_weight,
                        background_loss_weight=background_loss_weight,
                        dice_loss_weight=dice_loss_weight,
                        focal_gamma=focal_gamma,
                    ).item()
                )
            )

            pred_maps = torch.sigmoid(logits).detach().cpu().numpy()
            pred_logits = logits.detach().cpu().numpy()
            if valid_mask is not None:
                mask_values = valid_mask.detach().cpu().numpy()[:, 0]
                pred_maps = pred_maps * mask_values[:, None, :, :]
            raw_target_records = batch.get("target_records_json")
            for batch_idx, raw_points in enumerate(batch["target_points_json"]):
                gt_points = _parse_points_json(raw_points)
                pred_sample = pred_maps[batch_idx]
                logit_sample = pred_logits[batch_idx]
                if pred_sample.ndim == 3 and pred_sample.shape[0] == 1:
                    pred_sample = pred_sample[0]
                    logit_sample = None
                pred_points = decode_tree_center_species_peaks(
                    pred_sample,
                    logits=logit_sample if isinstance(logit_sample, np.ndarray) and logit_sample.ndim == 3 else None,
                    peak_threshold=peak_threshold,
                    min_peak_distance_px=min_peak_distance_px,
                    output_species_ids=output_species_ids,
                )
                metrics = _match_localization_metrics(
                    gt_points,
                    [(float(point["x"]), float(point["y"]), float(point["score"])) for point in pred_points],
                )
                center_distances.append(metrics["center_distance_px"])
                recalls.append(metrics["recall_3px"])
                precisions.append(metrics["precision_3px"])
                f1_scores.append(metrics["f1_3px"])
                average_precisions.append(metrics["ap_3px"])
                peak_counts.append(metrics["peak_count"])
                gt_counts.append(metrics["gt_count"])
                target_record_value = None
                if isinstance(raw_target_records, (list, tuple)) and batch_idx < len(raw_target_records):
                    target_record_value = raw_target_records[batch_idx]
                target_records = _parse_target_records_json(target_record_value)
                if target_records:
                    species_metrics = _match_species_metrics(target_records, pred_points)
                    species_accuracies.append(float(species_metrics["species_accuracy_3px"]))
                    species_recalls.append(float(species_metrics["species_recall_3px"]))
                    species_precisions.append(float(species_metrics["species_precision_3px"]))

    return {
        "loss": float(np.mean(losses)) if losses else float("nan"),
        "center_distance_px": float(np.mean(center_distances)) if center_distances else float("nan"),
        "recall_3px": float(np.mean(recalls)) if recalls else float("nan"),
        "precision_3px": float(np.mean(precisions)) if precisions else float("nan"),
        "f1_3px": float(np.mean(f1_scores)) if f1_scores else float("nan"),
        "ap_3px": float(np.mean(average_precisions)) if average_precisions else float("nan"),
        "species_accuracy_3px": float(np.mean(species_accuracies)) if species_accuracies else float("nan"),
        "species_recall_3px": float(np.mean(species_recalls)) if species_recalls else float("nan"),
        "species_precision_3px": float(np.mean(species_precisions)) if species_precisions else float("nan"),
        "mean_peak_count": float(np.mean(peak_counts)) if peak_counts else float("nan"),
        "mean_gt_count": float(np.mean(gt_counts)) if gt_counts else float("nan"),
    }


def prepare_tree_center_caches(
    index_paths: Iterable[str | Path],
    tile_size: int,
    position_mode: str,
    heatmap_sigma_px: float,
    heatmap_sigma_mode: str,
    heatmap_sigma_min_px: float,
    heatmap_sigma_distance_scale: float,
    patch_cache_mode: str,
    progress: ProgressCallback | None = None,
) -> list[TreeCenterTileCacheInfo]:
    force = normalize_patch_cache_mode(patch_cache_mode) == "regenerate"
    cache_infos = [
        prepare_tree_center_tile_cache(
            index_path=index_path,
            tile_size=tile_size,
            position_mode=position_mode,
            heatmap_sigma_px=heatmap_sigma_px,
            heatmap_sigma_mode=heatmap_sigma_mode,
            heatmap_sigma_min_px=heatmap_sigma_min_px,
            heatmap_sigma_distance_scale=heatmap_sigma_distance_scale,
            force=force,
            progress=progress,
        )
        for index_path in index_paths
    ]
    reused = sum(1 for info in cache_infos if info.reused)
    created = len(cache_infos) - reused
    summary_bits = []
    if reused:
        summary_bits.append(f"reused={reused}")
    if created:
        summary_bits.append(f"created={created}")
    if summary_bits:
        _emit(progress, f"Tile cache summary: {', '.join(summary_bits)}")
    return cache_infos


def _coerce_index_paths(processed_names: list[str], index_csv: str) -> list[Path]:
    index_paths = []
    for processed_name in processed_names:
        index_path = PROCESSED_DIR / processed_name / index_csv
        if not index_path.exists():
            raise FileNotFoundError(f"Missing index CSV: {index_path}")
        index_paths.append(index_path)
    return index_paths


def _resolve_model_output_dir(model_output_dir: str | Path | None, methodology_key: str) -> Path:
    if model_output_dir is None:
        return get_models_dir(methodology_key)
    return Path(model_output_dir)


def _promote_sweep_model(
    source_model_path: str | Path | None,
    methodology_key: str,
) -> Path | None:
    if not source_model_path:
        return None
    source_path = Path(source_model_path)
    if not source_path.exists():
        return None
    destination_dir = get_models_dir(methodology_key)
    destination_dir.mkdir(parents=True, exist_ok=True)
    destination_path = destination_dir / source_path.name
    shutil.copy2(source_path, destination_path)
    return destination_path


def _tree_center_promotion_sort_key(record: dict) -> tuple[float, float, float, float, str]:
    ap_value = record.get("best_val_ap_3px")
    precision_value = record.get("best_val_precision_3px")
    recall_value = record.get("best_val_recall_3px")
    ranking_metric = record.get("ranking_metric")
    try:
        ap_score = float(ap_value)
    except (TypeError, ValueError):
        ap_score = float("-inf")
    try:
        precision_score = float(precision_value)
    except (TypeError, ValueError):
        precision_score = float("-inf")
    try:
        recall_score = float(recall_value)
    except (TypeError, ValueError):
        recall_score = float("-inf")
    try:
        ranking_score = float(ranking_metric)
    except (TypeError, ValueError):
        ranking_score = float("inf")
    if not np.isfinite(ap_score):
        ap_score = float("-inf")
    if not np.isfinite(precision_score):
        precision_score = float("-inf")
    if not np.isfinite(recall_score):
        recall_score = float("-inf")
    if not np.isfinite(ranking_score):
        ranking_score = float("inf")
    return (ap_score, precision_score, recall_score, -ranking_score, str(record.get("run_name", "")))


def _update_metrics_with_promotion_info(metrics_path_value: str | Path | None, promoted_model_path: Path | None) -> None:
    if not metrics_path_value or promoted_model_path is None:
        return
    metrics_path = Path(metrics_path_value)
    if not metrics_path.exists():
        return
    try:
        payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    except Exception:
        return
    if not isinstance(payload, dict):
        return
    payload["promoted_model_path"] = str(promoted_model_path)
    payload["is_promoted_best_model"] = True
    with metrics_path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2)


def _update_metrics_with_sweep_info(metrics_path_value: str | Path | None, sweep_name: str | None) -> None:
    if not metrics_path_value or not sweep_name:
        return
    metrics_path = Path(metrics_path_value)
    if not metrics_path.exists():
        return
    try:
        payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    except Exception:
        return
    if not isinstance(payload, dict):
        return
    payload["sweep_name"] = sweep_name
    with metrics_path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2)


def train_tree_center_heatmap(
    config: TreeCenterTrainingConfig,
    progress: ProgressCallback | None = None,
) -> TreeCenterTrainingResult:
    set_seed(config.seed)

    processed_names = resolve_processed_names(
        processed_name=config.processed_name,
        processed_names=config.processed_names,
        use_all_processed=config.use_all_processed,
    )
    processed_scope = describe_processed_scope(processed_names, use_all_processed=config.use_all_processed)
    index_paths = _coerce_index_paths(processed_names, config.index_csv)
    patch_cache_mode = normalize_patch_cache_mode(config.patch_cache_mode)
    optimizer_name = normalize_optimizer_name(config.optimizer_name)
    model_architecture = normalize_tree_center_model_architecture(config.model_architecture)
    peak_threshold = _normalize_threshold(config.peak_threshold)
    min_peak_distance_px = _normalize_min_peak_distance(config.min_peak_distance_px)
    input_feature_keys = resolve_tree_center_input_feature_keys(config.input_feature_keys, strict=True)
    heatmap_sigma_mode = normalize_tree_center_sigma_mode(config.heatmap_sigma_mode)
    heatmap_sigma_min_px = min(max(float(config.heatmap_sigma_min_px), 1e-3), max(float(config.heatmap_sigma_px), 1e-3))
    heatmap_sigma_distance_scale = max(float(config.heatmap_sigma_distance_scale), 1e-3)
    positive_loss_weight = max(float(config.positive_loss_weight), 0.0)
    background_loss_weight = max(float(config.background_loss_weight), 0.0)
    dice_loss_weight = max(float(config.dice_loss_weight), 0.0)
    focal_gamma = max(float(config.focal_gamma), 0.0)
    recall_ranking_weight = max(float(config.recall_ranking_weight), 0.0)
    precision_ranking_weight = max(float(config.precision_ranking_weight), 0.0)
    species_ranking_weight = max(float(config.species_ranking_weight), 0.0)

    models_dir = _resolve_model_output_dir(config.model_output_dir, TREE_CENTER_METHODOLOGY_KEY)
    runs_dir = get_runs_dir(TREE_CENTER_METHODOLOGY_KEY)
    models_dir.mkdir(parents=True, exist_ok=True)
    runs_dir.mkdir(parents=True, exist_ok=True)

    cache_infos = prepare_tree_center_caches(
        index_paths=index_paths,
        tile_size=config.tile_size,
        position_mode=config.position_mode,
        heatmap_sigma_px=config.heatmap_sigma_px,
        heatmap_sigma_mode=heatmap_sigma_mode,
        heatmap_sigma_min_px=heatmap_sigma_min_px,
        heatmap_sigma_distance_scale=heatmap_sigma_distance_scale,
        patch_cache_mode=patch_cache_mode,
        progress=progress,
    )
    dataset = TreeCenterTileDataset(
        tile_cache_dirs=[info.cache_dir for info in cache_infos],
        tile_size=config.tile_size,
        normalize_mode="none",
        position_mode=config.position_mode,
        heatmap_sigma_px=config.heatmap_sigma_px,
        heatmap_sigma_mode=heatmap_sigma_mode,
        heatmap_sigma_min_px=heatmap_sigma_min_px,
        heatmap_sigma_distance_scale=heatmap_sigma_distance_scale,
    )
    output_species_ids = resolve_tree_center_output_species_ids()
    output_species_labels = resolve_tree_center_output_species_labels(output_species_ids)
    effective_species_features = bool(config.include_species_features) and bool(getattr(dataset, "has_species_context", False))
    species_summary = None
    mean_valid_fraction = float(dataset.df["valid_fraction"].mean()) if "valid_fraction" in dataset.df.columns else None
    if bool(config.include_species_features) and not effective_species_features:
        _emit(progress, "Tile species context: unavailable in the selected datasets; running without it.")
    if effective_species_features and "tile_species_counts_json" in dataset.df.columns:
        aggregated_counts: dict[str, int] = {}
        for raw_counts in dataset.df["tile_species_counts_json"].dropna().astype(str).tolist():
            try:
                counts = json.loads(raw_counts)
            except json.JSONDecodeError:
                continue
            if not isinstance(counts, dict):
                continue
            for label, count in counts.items():
                try:
                    aggregated_counts[str(label)] = aggregated_counts.get(str(label), 0) + int(count)
                except (TypeError, ValueError):
                    continue
        species_summary = {label: count for label, count in aggregated_counts.items() if int(count) > 0} or None
    train_loader: DataLoader | None = None
    val_loader: DataLoader | None = None
    test_loader: DataLoader | None = None
    try:
        split = build_dataset_split(
            dataset.df,
            seed=config.seed,
            split_mode=config.split_mode,
            holdout_stand_ids=config.holdout_stand_ids,
        )
        train_idx, val_idx, test_idx = split.train_idx, split.val_idx, split.test_idx
        train_loader = make_tree_center_loader(dataset, train_idx, config.batch_size, shuffle=True, num_workers=config.num_workers)
        val_loader = make_tree_center_loader(dataset, val_idx, config.batch_size, shuffle=False, num_workers=config.num_workers)
        test_loader = make_tree_center_loader(dataset, test_idx, config.batch_size, shuffle=False, num_workers=config.num_workers)

        device = resolve_training_device()
        model, cnn_spec = build_tree_center_model(
            config.cnn_variant,
            model_architecture=model_architecture,
            image_channels=len(input_feature_keys),
            species_feature_dim=MODEL_SPECIES_FEATURE_DIM if effective_species_features else 0,
            include_valid_mask=True,
            output_channels=len(output_species_ids),
        )
        model.input_feature_keys = list(input_feature_keys)
        model.output_species_ids = list(output_species_ids)
        model.output_species_labels = list(output_species_labels)
        model.model_architecture = model_architecture
        model = model.to(device)
        optimizer = build_optimizer(model, optimizer_name=optimizer_name, lr=config.lr)

        best_val_metric = float("inf")
        best_val_summary: dict[str, float] | None = None
        best_state = None
        best_epoch = 0
        history: list[dict[str, float]] = []

        run_name = generate_run_name(
            processed_scope,
            config.run_name,
            prefix="tree_center",
            methodology_key=TREE_CENTER_METHODOLOGY_KEY,
        )
        _emit(progress, f"Run name: {run_name}")
        _emit(progress, f"Processed datasets: {', '.join(processed_names)}")
        _emit(progress, f"Tile cache mode: {patch_cache_mode}")
        _emit(progress, f"Optimizer: {optimizer_name}")
        _emit(progress, f"Architecture: {cnn_spec['architecture_label']} | backbone={config.cnn_variant} {cnn_spec['channels']} hidden={cnn_spec['hidden_dim']} dropout={cnn_spec['dropout']:.2f}")
        _emit(progress, f"Input features: {', '.join(input_feature_keys)}")
        _emit(progress, f"Output species: {', '.join(output_species_labels)}")
        sigma_summary = f"sigma={config.heatmap_sigma_px:.2f}"
        if heatmap_sigma_mode == "dynamic":
            sigma_summary += f" | mode=dynamic | min_sigma={heatmap_sigma_min_px:.2f} | distance_scale={heatmap_sigma_distance_scale:.2f}"
        else:
            sigma_summary += " | mode=fixed"
        _emit(progress, f"Tile size: {config.tile_size} | {sigma_summary} | threshold={peak_threshold:.2f}")
        _emit(progress, f"Tile species context: {'on' if effective_species_features else 'off'}")
        if species_summary:
            _emit(progress, "Tile species mix: " + ", ".join(f"{label}={count}" for label, count in species_summary.items()))
        if mean_valid_fraction is not None:
            _emit(progress, f"Mean valid tile coverage: {mean_valid_fraction * 100.0:.1f}%")
            if mean_valid_fraction < 0.5:
                _emit(progress, "Coverage warning: most tiles contain substantial padding. Try a smaller tile size for this dataset.")
        _emit(progress, f"Split mode: {normalize_split_mode(config.split_mode)}")
        if split.holdout_stand_ids:
            _emit(progress, f"Holdout stands: {', '.join(split.holdout_stand_ids)}")
        _emit(progress, f"Dataset rows: {len(dataset)} | train={len(train_idx)} val={len(val_idx)} test={len(test_idx)}")
        _emit(
            progress,
            "Loss config: "
            f"positive={positive_loss_weight:.2f} | "
            f"background={background_loss_weight:.2f} | "
            f"dice={dice_loss_weight:.2f} | "
            f"focal_gamma={focal_gamma:.2f}",
        )
        _emit(
            progress,
            "Ranking config: "
            f"recall={recall_ranking_weight:.2f} | "
            f"precision={precision_ranking_weight:.2f} | "
            f"species={species_ranking_weight:.2f}",
        )
        if device.type == "cuda":
            _emit(progress, f"Device: {device} ({torch.cuda.get_device_name(device)}, CUDA {torch.version.cuda})")
        else:
            _emit(progress, f"Device: {device}")

        for epoch in range(1, config.epochs + 1):
            model.train()
            train_losses = []
            for batch in train_loader:
                raw_x = batch["image"].to(device, non_blocking=device.type == "cuda")
                y = batch["species_heatmap"].to(device, non_blocking=device.type == "cuda")
                valid_mask = extract_valid_mask_tensor(batch, device)
                species_features = extract_species_feature_tensor(batch, device, required=effective_species_features)
                raw_x, y, valid_mask = augment_tree_center_batch(raw_x, y, valid_mask)
                x = build_tree_center_input_tensor(
                    raw_x,
                    valid_mask,
                    image_channels=int(getattr(model, "image_channels", TREE_CENTER_IMAGE_CHANNELS)),
                    feature_keys=input_feature_keys,
                )

                optimizer.zero_grad()
                logits = model(x, valid_mask=valid_mask, species_features=species_features)
                loss = masked_heatmap_loss(
                    logits,
                    y,
                    valid_mask,
                    positive_loss_weight=positive_loss_weight,
                    background_loss_weight=background_loss_weight,
                    dice_loss_weight=dice_loss_weight,
                    focal_gamma=focal_gamma,
                )
                loss.backward()
                optimizer.step()
                train_losses.append(float(loss.item()))

            train_loss = float(np.mean(train_losses)) if train_losses else float("nan")
            val_metrics = evaluate_tree_center(
                model,
                val_loader,
                device=device,
                peak_threshold=peak_threshold,
                min_peak_distance_px=min_peak_distance_px,
                positive_loss_weight=positive_loss_weight,
                background_loss_weight=background_loss_weight,
                dice_loss_weight=dice_loss_weight,
                focal_gamma=focal_gamma,
                input_feature_keys=input_feature_keys,
            )
            history.append(
                {
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "val_loss": val_metrics["loss"],
                    "val_center_distance_px": val_metrics["center_distance_px"],
                    "val_recall_3px": val_metrics["recall_3px"],
                    "val_precision_3px": val_metrics["precision_3px"],
                    "val_f1_3px": val_metrics["f1_3px"],
                    "val_ap_3px": val_metrics["ap_3px"],
                    "val_species_accuracy_3px": val_metrics["species_accuracy_3px"],
                    "val_species_precision_3px": val_metrics["species_precision_3px"],
                }
            )
            _emit(
                progress,
                "Epoch "
                f"{epoch:03d} | "
                f"train_loss={train_loss:.4f} | "
                f"val_loss={val_metrics['loss']:.4f} | "
                f"val_dist={val_metrics['center_distance_px']:.3f}px | "
                f"val_recall@3px={val_metrics['recall_3px']:.3f} | "
                f"val_precision@3px={val_metrics['precision_3px']:.3f} | "
                f"val_f1@3px={val_metrics['f1_3px']:.3f} | "
                f"val_ap@3px={val_metrics['ap_3px']:.3f} | "
                f"val_species_acc@3px={val_metrics['species_accuracy_3px']:.3f}",
            )

            ranking_metric = tree_center_ranking_metric(
                val_metrics,
                recall_weight=recall_ranking_weight,
                precision_weight=precision_ranking_weight,
                species_weight=species_ranking_weight,
            )
            if ranking_metric < best_val_metric:
                best_val_metric = float(ranking_metric)
                best_val_summary = dict(val_metrics)
                best_epoch = epoch
                best_state = {key: value.cpu().clone() for key, value in model.state_dict().items()}

        if best_state is None:
            raise RuntimeError("Tree-center training did not produce a valid best model state.")

        model.load_state_dict(best_state)
        test_metrics = evaluate_tree_center(
            model,
            test_loader,
            device=device,
            peak_threshold=peak_threshold,
            min_peak_distance_px=min_peak_distance_px,
            positive_loss_weight=positive_loss_weight,
            background_loss_weight=background_loss_weight,
            dice_loss_weight=dice_loss_weight,
            focal_gamma=focal_gamma,
            input_feature_keys=input_feature_keys,
        )
        holdout_summary = split.build_holdout_summary(
            {
                "mae": test_metrics["center_distance_px"],
                "rmse": test_metrics["center_distance_px"],
                "bias": 0.0,
                "r2": float("nan"),
            }
        )

        model_path = models_dir / f"{run_name}.pt"
        metrics_path = runs_dir / f"{run_name}_metrics.json"

        model_storage_scope = "sweep" if models_dir.parent.name == "sweeps" else "primary"

        torch.save(
            {
                "model_family": "tree_center_heatmap",
                "model_type": "tree_center_heatmap",
                "model_state_dict": model.state_dict(),
                "patch_size": int(config.tile_size),
                "tile_size": int(config.tile_size),
                "position_mode": config.position_mode,
                "index_csvs": [str(path) for path in index_paths],
                "processed_name": processed_scope,
                "processed_names": processed_names,
                "use_all_processed": config.use_all_processed,
                "seed": config.seed,
                "optimizer_name": optimizer_name,
                "model_architecture": model_architecture,
                "cnn_variant": config.cnn_variant,
                "cnn_config": cnn_spec,
                "image_channels": len(input_feature_keys),
                "output_channels": len(output_species_ids),
                "raster_feature_stack": list(TREE_CENTER_FEATURE_STACK),
                "input_feature_keys": list(input_feature_keys),
                "input_feature_signature": "|".join(str(item).strip() for item in input_feature_keys if str(item).strip()),
                "output_species_ids": list(output_species_ids),
                "output_species_labels": list(output_species_labels),
                "loss_name": "weighted_focal_bce_plus_dice" if focal_gamma > 0 else "weighted_bce_plus_dice",
                "run_name": run_name,
                "patch_cache_mode": patch_cache_mode,
                "patch_cache_dirs": [str(info.cache_dir) for info in cache_infos],
                "data_representation": TREE_CENTER_DATA_REPRESENTATION_KEY,
                "include_valid_mask": True,
                "include_species_features": effective_species_features,
                "species_feature_dim": MODEL_SPECIES_FEATURE_DIM if effective_species_features else 0,
                "species_context_mode": "tile_mix_distribution" if effective_species_features else "none",
                "species_summary": species_summary or {},
                "split_mode": split.split_mode,
                "holdout_stand_ids": split.holdout_stand_ids,
                "holdout_summary": holdout_summary,
                "heatmap_sigma_px": float(config.heatmap_sigma_px),
                "heatmap_sigma_mode": heatmap_sigma_mode,
                "heatmap_sigma_min_px": heatmap_sigma_min_px,
                "heatmap_sigma_distance_scale": heatmap_sigma_distance_scale,
                "peak_threshold": peak_threshold,
                "min_peak_distance_px": min_peak_distance_px,
                "positive_loss_weight": positive_loss_weight,
                "background_loss_weight": background_loss_weight,
                "dice_loss_weight": dice_loss_weight,
                "focal_gamma": focal_gamma,
                "recall_ranking_weight": recall_ranking_weight,
                "precision_ranking_weight": precision_ranking_weight,
                "species_ranking_weight": species_ranking_weight,
                "mean_valid_fraction": mean_valid_fraction,
                "ranking_metric_label": "Val center distance + recall/precision/species penalty",
                "output_prediction_mode": "species_heatmap_softmax",
                "best_val_ranking_metric": best_val_metric,
                "model_storage_scope": model_storage_scope,
                "best_val_loss": None if best_val_summary is None else float(best_val_summary["loss"]),
                "best_val_center_distance_px": None if best_val_summary is None else float(best_val_summary["center_distance_px"]),
                "best_val_recall_3px": None if best_val_summary is None else float(best_val_summary["recall_3px"]),
                "best_val_precision_3px": None if best_val_summary is None else float(best_val_summary["precision_3px"]),
                "best_val_f1_3px": None if best_val_summary is None else float(best_val_summary["f1_3px"]),
                "best_val_ap_3px": None if best_val_summary is None else float(best_val_summary["ap_3px"]),
                "best_val_species_accuracy_3px": None if best_val_summary is None else float(best_val_summary["species_accuracy_3px"]),
                "best_val_species_precision_3px": None if best_val_summary is None else float(best_val_summary["species_precision_3px"]),
            },
            model_path,
        )

        output = {
            "model_family": "tree_center_heatmap",
            "model_type": "tree_center_heatmap",
            "run_name": run_name,
            "processed_name": processed_scope,
            "processed_names": processed_names,
            "use_all_processed": config.use_all_processed,
            "index_csv": config.index_csv,
            "index_csvs": [str(path) for path in index_paths],
            "patch_size": int(config.tile_size),
            "tile_size": int(config.tile_size),
            "position_mode": config.position_mode,
            "seed": config.seed,
            "epochs": config.epochs,
            "batch_size": config.batch_size,
            "learning_rate": config.lr,
            "optimizer_name": optimizer_name,
            "model_architecture": model_architecture,
            "cnn_variant": config.cnn_variant,
            "cnn_config": cnn_spec,
            "image_channels": len(input_feature_keys),
            "output_channels": len(output_species_ids),
            "raster_feature_stack": list(TREE_CENTER_FEATURE_STACK),
            "input_feature_keys": list(input_feature_keys),
            "input_feature_signature": "|".join(str(item).strip() for item in input_feature_keys if str(item).strip()),
            "output_species_ids": list(output_species_ids),
            "output_species_labels": list(output_species_labels),
            "loss_name": "weighted_focal_bce_plus_dice" if focal_gamma > 0 else "weighted_bce_plus_dice",
            "device": str(device),
            "patch_cache_mode": patch_cache_mode,
            "patch_cache_dirs": [str(info.cache_dir) for info in cache_infos],
            "data_representation": TREE_CENTER_DATA_REPRESENTATION_KEY,
            "include_valid_mask": True,
            "include_species_features": effective_species_features,
            "species_feature_dim": MODEL_SPECIES_FEATURE_DIM if effective_species_features else 0,
            "species_context_mode": "tile_mix_distribution" if effective_species_features else "none",
            "species_summary": species_summary or {},
            "split_mode": split.split_mode,
            "holdout_stand_ids": split.holdout_stand_ids,
            "heatmap_sigma_px": float(config.heatmap_sigma_px),
            "heatmap_sigma_mode": heatmap_sigma_mode,
            "heatmap_sigma_min_px": heatmap_sigma_min_px,
            "heatmap_sigma_distance_scale": heatmap_sigma_distance_scale,
            "peak_threshold": peak_threshold,
            "min_peak_distance_px": min_peak_distance_px,
            "positive_loss_weight": positive_loss_weight,
            "background_loss_weight": background_loss_weight,
            "dice_loss_weight": dice_loss_weight,
            "focal_gamma": focal_gamma,
            "recall_ranking_weight": recall_ranking_weight,
            "precision_ranking_weight": precision_ranking_weight,
            "species_ranking_weight": species_ranking_weight,
            "mean_valid_fraction": mean_valid_fraction,
            "patch_cache": [
                {
                    "processed_name": info.processed_name,
                    "cache_dir": str(info.cache_dir),
                    "row_count": info.row_count,
                    "reused": info.reused,
                    "heatmap_sigma_mode": info.heatmap_sigma_mode,
                    "heatmap_sigma_min_px": info.heatmap_sigma_min_px,
                    "heatmap_sigma_distance_scale": info.heatmap_sigma_distance_scale,
                }
                for info in cache_infos
            ],
            "n_total": len(dataset),
            "n_train": len(train_idx),
            "n_val": len(val_idx),
            "n_test": len(test_idx),
            "best_epoch": best_epoch,
            "ranking_metric_label": "Val center distance + recall/precision/species penalty",
            "output_prediction_mode": "species_heatmap_softmax",
            "best_val_ranking_metric": best_val_metric,
            "model_storage_scope": model_storage_scope,
            "best_val_loss": None if best_val_summary is None else float(best_val_summary["loss"]),
            "best_val_center_distance_px": None if best_val_summary is None else float(best_val_summary["center_distance_px"]),
            "best_val_recall_3px": None if best_val_summary is None else float(best_val_summary["recall_3px"]),
            "best_val_precision_3px": None if best_val_summary is None else float(best_val_summary["precision_3px"]),
            "best_val_f1_3px": None if best_val_summary is None else float(best_val_summary["f1_3px"]),
            "best_val_ap_3px": None if best_val_summary is None else float(best_val_summary["ap_3px"]),
            "best_val_species_accuracy_3px": None if best_val_summary is None else float(best_val_summary["species_accuracy_3px"]),
            "best_val_species_precision_3px": None if best_val_summary is None else float(best_val_summary["species_precision_3px"]),
            "test_metrics": test_metrics,
            "holdout_summary": holdout_summary,
            "history": history,
            "model_path": str(model_path),
        }

        with metrics_path.open("w", encoding="utf-8") as file:
            json.dump(output, file, indent=2)

        _emit(progress, "")
        _emit(progress, "Training complete")
        _emit(progress, f"  model: {model_path}")
        _emit(progress, f"  metrics: {metrics_path}")
        _emit(progress, f"  best_epoch: {best_epoch}")
        if best_val_summary is not None:
            _emit(progress, f"  best_val_dist_px: {best_val_summary['center_distance_px']:.3f}")
            _emit(progress, f"  best_val_recall@3px: {best_val_summary['recall_3px']:.3f}")
            _emit(progress, f"  best_val_precision@3px: {best_val_summary['precision_3px']:.3f}")
            _emit(progress, f"  best_val_f1@3px: {best_val_summary['f1_3px']:.3f}")
            _emit(progress, f"  best_val_ap@3px: {best_val_summary['ap_3px']:.3f}")
            _emit(progress, f"  best_val_species_acc@3px: {best_val_summary['species_accuracy_3px']:.3f}")
        _emit(progress, f"  test_loss: {test_metrics['loss']:.4f}")
        _emit(progress, f"  test_center_distance_px: {test_metrics['center_distance_px']:.3f}")
        _emit(progress, f"  test_recall@3px: {test_metrics['recall_3px']:.3f}")
        _emit(progress, f"  test_precision@3px: {test_metrics['precision_3px']:.3f}")
        _emit(progress, f"  test_f1@3px: {test_metrics['f1_3px']:.3f}")
        _emit(progress, f"  test_ap@3px: {test_metrics['ap_3px']:.3f}")
        _emit(progress, f"  test_species_acc@3px: {test_metrics['species_accuracy_3px']:.3f}")

        return TreeCenterTrainingResult(run_name=run_name, model_path=model_path, metrics_path=metrics_path, metrics=output)
    finally:
        _shutdown_loader_workers(train_loader)
        _shutdown_loader_workers(val_loader)
        _shutdown_loader_workers(test_loader)
        dataset.close()
        gc.collect()


def build_tree_center_sweep_name(processed_name: str, explicit_name: str | None = None) -> str:
    sweeps_dir = get_sweeps_dir(TREE_CENTER_METHODOLOGY_KEY)
    if explicit_name:
        return _ensure_unique_stem(
            explicit_name,
            [
                sweeps_dir / f"{explicit_name}_summary.json",
                sweeps_dir / f"{explicit_name}_summary.csv",
            ],
        )
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    return f"tree_center_sweep_{processed_name}_{timestamp}"


def expand_tree_center_sweep_configs(
    config: TreeCenterSweepConfig,
    sweep_name: str | None = None,
) -> list[TreeCenterTrainingConfig]:
    strategy = str(config.strategy or "grid").strip().lower()
    model_architecture = normalize_tree_center_model_architecture(config.model_architecture)
    input_feature_selections = expand_tree_center_input_feature_selections(
        config.input_feature_keys,
        sweep_combinations=bool(config.sweep_input_feature_combinations),
    )
    heatmap_sigma_mode = normalize_tree_center_sigma_mode(config.heatmap_sigma_mode)
    heatmap_sigma_min_px = max(float(config.heatmap_sigma_min_px), 1e-3)
    heatmap_sigma_distance_scale = max(float(config.heatmap_sigma_distance_scale), 1e-3)
    min_peak_distance_px = _normalize_min_peak_distance(config.min_peak_distance_px)
    processed_names = resolve_processed_names(
        processed_name=config.processed_name,
        processed_names=config.processed_names,
        use_all_processed=config.use_all_processed,
    )
    processed_scope = describe_processed_scope(processed_names, use_all_processed=config.use_all_processed)
    combos = list(
        itertools.product(
            config.tile_sizes,
            config.batch_sizes,
            config.epoch_options,
            config.learning_rates,
            [normalize_optimizer_name(value) for value in config.optimizer_names],
            [normalize_cnn_variant(value) for value in config.cnn_variants],
            config.seeds,
            config.position_modes,
            config.heatmap_sigmas,
            config.peak_thresholds,
            config.positive_loss_weights,
            config.background_loss_weights,
            config.dice_loss_weights,
            config.focal_gammas,
            config.recall_ranking_weights,
            config.precision_ranking_weights,
            config.species_ranking_weights,
            input_feature_selections,
        )
    )
    if not combos:
        raise ValueError("Tree-center sweep configuration did not produce any combinations.")
    if strategy not in {"grid", "random"}:
        raise ValueError("strategy must be 'grid' or 'random'.")
    if config.max_runs is not None and config.max_runs < 1:
        raise ValueError("max_runs must be at least 1 when provided.")

    if strategy == "random":
        if config.max_runs is None:
            raise ValueError("Random sweeps require max_runs >= 1.")
        rng = random.Random(42)
        sample_size = min(config.max_runs, len(combos))
        combos = rng.sample(combos, k=sample_size)
    elif config.max_runs is not None:
        combos = combos[: config.max_runs]

    resolved_sweep_name = sweep_name or build_tree_center_sweep_name(processed_scope, config.sweep_name)
    return [
        TreeCenterTrainingConfig(
            processed_name=processed_names[0] if len(processed_names) == 1 else None,
            processed_names=processed_names,
            use_all_processed=config.use_all_processed,
            index_csv=config.index_csv,
            tile_size=int(tile_size),
            batch_size=int(batch_size),
            epochs=int(epochs),
            lr=float(lr),
            optimizer_name=str(optimizer_name),
            model_architecture=model_architecture,
            cnn_variant=str(cnn_variant),
            seed=int(seed),
            num_workers=int(config.num_workers),
            position_mode=str(position_mode),
            patch_cache_mode=str(config.patch_cache_mode),
            include_species_features=bool(config.include_species_features),
            input_feature_keys=list(input_feature_keys),
            split_mode=str(config.split_mode),
            holdout_stand_ids=normalize_group_ids(config.holdout_stand_ids),
            heatmap_sigma_px=float(heatmap_sigma_px),
            heatmap_sigma_mode=heatmap_sigma_mode,
            heatmap_sigma_min_px=heatmap_sigma_min_px,
            heatmap_sigma_distance_scale=heatmap_sigma_distance_scale,
            peak_threshold=float(peak_threshold),
            positive_loss_weight=float(positive_loss_weight),
            background_loss_weight=float(background_loss_weight),
            dice_loss_weight=float(dice_loss_weight),
            focal_gamma=float(focal_gamma),
            recall_ranking_weight=float(recall_ranking_weight),
            precision_ranking_weight=float(precision_ranking_weight),
            species_ranking_weight=float(species_ranking_weight),
            min_peak_distance_px=min_peak_distance_px,
            run_name=f"{resolved_sweep_name}_{idx:03d}",
        )
        for idx, (
            tile_size,
            batch_size,
            epochs,
            lr,
            optimizer_name,
            cnn_variant,
            seed,
            position_mode,
            heatmap_sigma_px,
            peak_threshold,
            positive_loss_weight,
            background_loss_weight,
            dice_loss_weight,
            focal_gamma,
            recall_ranking_weight,
            precision_ranking_weight,
            species_ranking_weight,
            input_feature_keys,
        ) in enumerate(combos, start=1)
    ]


def run_tree_center_sweep(
    config: TreeCenterSweepConfig,
    progress: ProgressCallback | None = None,
) -> TreeCenterSweepResult:
    runs_dir = get_runs_dir(TREE_CENTER_METHODOLOGY_KEY)
    sweeps_dir = get_sweeps_dir(TREE_CENTER_METHODOLOGY_KEY)
    runs_dir.mkdir(parents=True, exist_ok=True)
    sweeps_dir.mkdir(parents=True, exist_ok=True)

    processed_names = resolve_processed_names(
        processed_name=config.processed_name,
        processed_names=config.processed_names,
        use_all_processed=config.use_all_processed,
    )
    processed_scope = describe_processed_scope(processed_names, use_all_processed=config.use_all_processed)
    sweep_name = build_tree_center_sweep_name(processed_scope, config.sweep_name)
    sweep_models_dir = get_sweep_model_dir(TREE_CENTER_METHODOLOGY_KEY, sweep_name)
    sweep_models_dir.mkdir(parents=True, exist_ok=True)
    training_configs = expand_tree_center_sweep_configs(config, sweep_name=sweep_name)
    total = len(training_configs)

    records = []
    regenerated_cache_keys: set[tuple[tuple[str, ...], str, int, str, float, str, float, float]] = set()
    for idx, training_config in enumerate(training_configs, start=1):
        _emit(progress, f"[{idx}/{total}] Starting {training_config.run_name}")
        cache_key = (
            tuple(training_config.processed_names or []),
            training_config.index_csv,
            int(training_config.tile_size),
            str(training_config.position_mode),
            float(training_config.heatmap_sigma_px),
            str(training_config.heatmap_sigma_mode),
            float(training_config.heatmap_sigma_min_px),
            float(training_config.heatmap_sigma_distance_scale),
        )
        normalized_patch_cache_mode = normalize_patch_cache_mode(training_config.patch_cache_mode)
        effective_training_config = training_config
        if normalized_patch_cache_mode == "regenerate":
            if cache_key in regenerated_cache_keys:
                effective_training_config = replace(training_config, patch_cache_mode="reuse")
                _emit(progress, f"[{idx}/{total}] Tile cache already refreshed for this setting; reusing it.")
            else:
                regenerated_cache_keys.add(cache_key)
        effective_training_config = replace(effective_training_config, model_output_dir=sweep_models_dir)

        result = train_tree_center_heatmap(
            effective_training_config,
            progress=lambda message, idx=idx, total=total: _emit(progress, f"[{idx}/{total}] {message}"),
        )
        metrics = result.metrics
        _update_metrics_with_sweep_info(result.metrics_path, sweep_name)
        holdout_summary = metrics.get("holdout_summary") if isinstance(metrics, dict) else None
        ranking_metric = metrics.get("best_val_ranking_metric")
        ranking_label = metrics.get("ranking_metric_label", "Val center distance + recall/precision/species penalty")
        if holdout_summary and np.isfinite(float(holdout_summary.get("rmse", np.nan))):
            ranking_metric = float(holdout_summary["rmse"])
            ranking_label = "Holdout center distance (px)"
        records.append(
            {
                "sweep_name": sweep_name,
                "run_name": metrics["run_name"],
                "processed_name": metrics["processed_name"],
                "processed_names": metrics.get("processed_names", processed_names),
                "tile_size": metrics["tile_size"],
                "patch_size": metrics["tile_size"],
                "batch_size": metrics["batch_size"],
                "epochs": metrics["epochs"],
                "learning_rate": metrics["learning_rate"],
                "optimizer_name": metrics.get("optimizer_name"),
                "model_architecture": metrics.get("model_architecture", "cnn"),
                "cnn_variant": metrics.get("cnn_variant"),
                "seed": metrics["seed"],
                "position_mode": metrics["position_mode"],
                "heatmap_sigma_px": metrics.get("heatmap_sigma_px"),
                "heatmap_sigma_mode": metrics.get("heatmap_sigma_mode"),
                "heatmap_sigma_min_px": metrics.get("heatmap_sigma_min_px"),
                "heatmap_sigma_distance_scale": metrics.get("heatmap_sigma_distance_scale"),
                "peak_threshold": metrics.get("peak_threshold"),
                "min_peak_distance_px": metrics.get("min_peak_distance_px"),
                "positive_loss_weight": metrics.get("positive_loss_weight"),
                "background_loss_weight": metrics.get("background_loss_weight"),
                "dice_loss_weight": metrics.get("dice_loss_weight"),
                "focal_gamma": metrics.get("focal_gamma"),
                "recall_ranking_weight": metrics.get("recall_ranking_weight"),
                "precision_ranking_weight": metrics.get("precision_ranking_weight"),
                "species_ranking_weight": metrics.get("species_ranking_weight"),
                "best_epoch": metrics["best_epoch"],
                "best_val_center_distance_px": metrics["best_val_center_distance_px"],
                "best_val_recall_3px": metrics.get("best_val_recall_3px"),
                "best_val_precision_3px": metrics.get("best_val_precision_3px"),
                "best_val_f1_3px": metrics.get("best_val_f1_3px"),
                "best_val_ap_3px": metrics.get("best_val_ap_3px"),
                "best_val_species_accuracy_3px": metrics.get("best_val_species_accuracy_3px"),
                "best_val_species_precision_3px": metrics.get("best_val_species_precision_3px"),
                "test_loss": metrics["test_metrics"]["loss"],
                "test_center_distance_px": metrics["test_metrics"]["center_distance_px"],
                "test_recall_3px": metrics["test_metrics"]["recall_3px"],
                "test_precision_3px": metrics["test_metrics"]["precision_3px"],
                "test_f1_3px": metrics["test_metrics"]["f1_3px"],
                "test_ap_3px": metrics["test_metrics"]["ap_3px"],
                "test_species_accuracy_3px": metrics["test_metrics"].get("species_accuracy_3px"),
                "test_species_precision_3px": metrics["test_metrics"].get("species_precision_3px"),
                "split_mode": metrics.get("split_mode"),
                "holdout_stand_ids": metrics.get("holdout_stand_ids", []),
                "holdout_summary": holdout_summary,
                "include_species_features": metrics.get("include_species_features", False),
                "input_feature_keys": metrics.get("input_feature_keys", []),
                "input_feature_signature": "|".join(metrics.get("input_feature_keys", [])),
                "output_species_ids": metrics.get("output_species_ids", []),
                "output_species_labels": metrics.get("output_species_labels", []),
                "ranking_metric": ranking_metric,
                "ranking_metric_label": ranking_label,
                "model_path": metrics["model_path"],
                "model_storage_scope": "sweep",
                "promoted_model_path": None,
                "is_promoted_best_model": False,
                "metrics_path": str(result.metrics_path),
                "patch_cache_mode": metrics.get("patch_cache_mode"),
                "patch_cache": metrics.get("patch_cache", []),
            }
        )

    if not records:
        raise RuntimeError("Tree-center sweep finished without any completed runs.")

    best_record = max(records, key=_tree_center_promotion_sort_key)
    promoted_model_path = _promote_sweep_model(best_record.get("model_path"), TREE_CENTER_METHODOLOGY_KEY)
    if promoted_model_path is not None:
        best_record["promoted_model_path"] = str(promoted_model_path)
        best_record["is_promoted_best_model"] = True
        _update_metrics_with_promotion_info(best_record.get("metrics_path"), promoted_model_path)

    summary_df = pd.DataFrame(records).sort_values("ranking_metric", ascending=True).reset_index(drop=True)
    summary_csv = sweeps_dir / f"{sweep_name}_summary.csv"
    summary_json = sweeps_dir / f"{sweep_name}_summary.json"
    summary_df.to_csv(summary_csv, index=False)
    with summary_json.open("w", encoding="utf-8") as file:
        json.dump(records, file, indent=2)

    _emit(progress, "")
    _emit(progress, f"Sweep complete: {sweep_name}")
    _emit(progress, f"  runs: {len(records)}")
    if promoted_model_path is not None:
        _emit(progress, f"  promoted best model: {promoted_model_path}")
    _emit(progress, f"  summary csv: {summary_csv}")
    _emit(progress, f"  summary json: {summary_json}")

    return TreeCenterSweepResult(
        sweep_name=sweep_name,
        summary_csv=summary_csv,
        summary_json=summary_json,
        records=records,
        promoted_run_name=str(best_record.get("run_name")) if best_record else None,
        promoted_model_path=promoted_model_path,
    )
