from __future__ import annotations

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
from torch import nn
from torch.utils.data import DataLoader, Subset

from arboretum_ml.artifacts import (
    list_run_metrics_paths,
    list_run_metrics_paths_for_sweep,
    list_sweep_summary_paths,
    resolve_model_path,
    resolve_run_metrics_path,
    resolve_sweep_summary_path,
)
from arboretum_ml.config.methodologies import DEFAULT_DATA_REPRESENTATION_KEY, infer_methodology_key
from arboretum_ml.config.species import encode_species_one_hot, get_species_name
from arboretum_ml.config.defaults import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_EPOCHS,
    DEFAULT_LEARNING_RATE,
    DEFAULT_NUM_WORKERS,
    DEFAULT_PATCH_SIZE,
    DEFAULT_PATCH_CACHE_MODE,
    DEFAULT_POSITION_MODE,
    DEFAULT_REFINED_INDEX_CSV,
    DEFAULT_SEED,
)
from arboretum_ml.data.dbh_patch_cache import PatchCacheInfo, prepare_patch_cache
from arboretum_ml.data.dbh_dataset import DBHPatchDataset, normalize_patch
from arboretum_ml.paths import (
    PROCESSED_DIR,
    get_models_dir,
    get_runs_dir,
    get_sweep_model_dir,
    get_sweeps_dir,
)
from arboretum_ml.training.splits import (
    SPLIT_MODE_PLOT_RANDOM,
    build_dataset_split,
    normalize_group_ids,
    normalize_split_mode,
)


ProgressCallback = Callable[[str], None]
DBH_METHODOLOGY_KEY = infer_methodology_key(model_family="global_dbh")
DBH_DATA_REPRESENTATION_KEY = DEFAULT_DATA_REPRESENTATION_KEY
MODEL_SPECIES_FEATURE_DIM = len(encode_species_one_hot(None))
DBH_INPUT_FEATURE_OPTIONS = (
    {
        "key": "normalized_patch",
        "label": "Normalized patch",
        "description": "Per-patch normalized CHM input used by the DBH CNN.",
        "cmap": "coolwarm",
    },
)


OPTIMIZER_NAMES = ("adam", "adamw", "sgd", "rmsprop", "nag")
CNN_VARIANT_SPECS = {
    "small":  {"channels": (16, 32, 64), "hidden_dim": 128, "dropout": 0.20},
    "medium": {"channels": (24, 48, 96), "hidden_dim": 192, "dropout": 0.25},
    "large":  {"channels": (32, 64, 128, 192), "hidden_dim": 256, "dropout": 0.30},

    "xl":     {"channels": (40, 80, 160, 192), "hidden_dim": 320, "dropout": 0.30},
    "xxl":    {"channels": (48, 96, 192, 256), "hidden_dim": 384, "dropout": 0.35},
    "xxxl":   {"channels": (64, 128, 256, 320), "hidden_dim": 512, "dropout": 0.40},
}


class DBHCNN(nn.Module):
    def __init__(
        self,
        patch_size: int,
        channels: Iterable[int],
        hidden_dim: int,
        dropout: float,
        include_height_scalar: bool = False,
        species_feature_dim: int = 0,
    ) -> None:
        super().__init__()

        channel_list = [int(value) for value in channels]
        if not channel_list:
            raise ValueError("CNN channels must contain at least one layer width.")
        pooled_size = max(1, min(4, int(patch_size) // (2 ** len(channel_list))))
        self.include_height_scalar = bool(include_height_scalar)
        self.species_feature_dim = max(0, int(species_feature_dim))
        self.include_species_features = self.species_feature_dim > 0

        feature_layers: list[nn.Module] = []
        in_channels = 1
        for out_channels in channel_list:
            feature_layers.extend(
                [
                    nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
                    nn.ReLU(),
                    nn.MaxPool2d(2),
                ]
            )
            in_channels = out_channels
        feature_layers.append(nn.AdaptiveAvgPool2d((pooled_size, pooled_size)))
        self.features = nn.Sequential(*feature_layers)
        feature_dim = channel_list[-1] * pooled_size * pooled_size
        if self.include_height_scalar:
            feature_dim += 1
        if self.include_species_features:
            feature_dim += self.species_feature_dim

        self.head = nn.Sequential(
            nn.Linear(feature_dim, int(hidden_dim)),
            nn.ReLU(),
            nn.Dropout(float(dropout)),
            nn.Linear(int(hidden_dim), 1),
        )

    def forward(
        self,
        x: torch.Tensor,
        height_scalar: torch.Tensor | None = None,
        species_features: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = self.features(x)
        x = torch.flatten(x, 1)
        if self.include_height_scalar:
            if height_scalar is None:
                raise ValueError("height_scalar is required for this checkpoint.")
            if height_scalar.ndim == 1:
                height_scalar = height_scalar.unsqueeze(1)
            elif height_scalar.ndim != 2 or height_scalar.shape[1] != 1:
                height_scalar = height_scalar.reshape(height_scalar.shape[0], 1)
            x = torch.cat([x, height_scalar.to(device=x.device, dtype=x.dtype)], dim=1)
        if self.include_species_features:
            if species_features is None:
                species_features = torch.zeros((x.shape[0], self.species_feature_dim), device=x.device, dtype=x.dtype)
            elif species_features.ndim == 1:
                species_features = species_features.unsqueeze(0)
            elif species_features.ndim != 2:
                species_features = species_features.reshape(species_features.shape[0], self.species_feature_dim)
            x = torch.cat([x, species_features.to(device=x.device, dtype=x.dtype)], dim=1)
        x = self.head(x)
        return x.squeeze(1)


class SmallDBHCNN(DBHCNN):
    def __init__(self, patch_size: int) -> None:
        spec = resolve_cnn_variant_spec("small")
        super().__init__(
            patch_size=patch_size,
            channels=spec["channels"],
            hidden_dim=int(spec["hidden_dim"]),
            dropout=float(spec["dropout"]),
        )


@dataclass(slots=True)
class TrainingConfig:
    processed_name: str | None = None
    processed_names: list[str] | None = None
    use_all_processed: bool = False
    index_csv: str = DEFAULT_REFINED_INDEX_CSV
    patch_size: int = DEFAULT_PATCH_SIZE
    batch_size: int = DEFAULT_BATCH_SIZE
    epochs: int = DEFAULT_EPOCHS
    lr: float = DEFAULT_LEARNING_RATE
    optimizer_name: str = "adam"
    cnn_variant: str = "small"
    seed: int = DEFAULT_SEED
    num_workers: int = DEFAULT_NUM_WORKERS
    position_mode: str = DEFAULT_POSITION_MODE
    patch_cache_mode: str = DEFAULT_PATCH_CACHE_MODE
    include_height_scalar: bool = False
    include_species_features: bool = True
    split_mode: str = SPLIT_MODE_PLOT_RANDOM
    holdout_stand_ids: list[str] = field(default_factory=list)
    run_name: str | None = None
    model_output_dir: str | Path | None = None


@dataclass(slots=True)
class TrainingResult:
    run_name: str
    model_path: Path
    metrics_path: Path
    metrics: dict


@dataclass(slots=True)
class SweepConfig:
    processed_name: str | None = None
    processed_names: list[str] | None = None
    use_all_processed: bool = False
    patch_sizes: list[int] = field(default_factory=lambda: [DEFAULT_PATCH_SIZE])
    batch_sizes: list[int] = field(default_factory=lambda: [DEFAULT_BATCH_SIZE])
    epoch_options: list[int] = field(default_factory=lambda: [DEFAULT_EPOCHS])
    learning_rates: list[float] = field(default_factory=lambda: [DEFAULT_LEARNING_RATE])
    optimizer_names: list[str] = field(default_factory=lambda: ["adam"])
    cnn_variants: list[str] = field(default_factory=lambda: ["small"])
    seeds: list[int] = field(default_factory=lambda: [DEFAULT_SEED])
    position_modes: list[str] = field(default_factory=lambda: [DEFAULT_POSITION_MODE])
    index_csv: str = DEFAULT_REFINED_INDEX_CSV
    num_workers: int = DEFAULT_NUM_WORKERS
    patch_cache_mode: str = DEFAULT_PATCH_CACHE_MODE
    include_height_scalar: bool = False
    include_species_features: bool = True
    split_mode: str = SPLIT_MODE_PLOT_RANDOM
    holdout_stand_ids: list[str] = field(default_factory=list)
    strategy: str = "grid"
    max_runs: int | None = None
    sweep_name: str | None = None


@dataclass(slots=True)
class SweepResult:
    sweep_name: str
    summary_csv: Path
    summary_json: Path
    records: list[dict]
    promoted_run_name: str | None = None
    promoted_model_path: Path | None = None


@dataclass(slots=True)
class DeleteHistoryResult:
    deleted_runs: list[str]
    deleted_models: list[str]
    deleted_sweeps: list[str]
    deleted_sweep_csvs: list[str]
    missing_runs: list[str]
    missing_sweeps: list[str]


def _emit(progress: ProgressCallback | None, message: str) -> None:
    if progress is not None:
        progress(message)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def list_processed_datasets() -> list[str]:
    if not PROCESSED_DIR.exists():
        return []
    return sorted(path.name for path in PROCESSED_DIR.iterdir() if path.is_dir())


def list_run_metrics_files() -> list[Path]:
    return list_run_metrics_paths()


def list_sweep_summary_files(include_partial: bool = False) -> list[Path]:
    return list_sweep_summary_paths(include_partial=include_partial)


def _coerce_run_metrics_path(value: str | Path) -> Path:
    return resolve_run_metrics_path(value)


def _coerce_model_path(value: str | Path) -> Path:
    return resolve_model_path(value)


def _load_json(path: Path) -> dict | list:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def _summary_name_to_sweep_name(summary_name: str | Path) -> str:
    raw = Path(summary_name).name
    if raw.endswith("_summary.json"):
        return raw[: -len("_summary.json")]
    if raw.endswith("_summary"):
        return raw[: -len("_summary")]
    return Path(raw).stem


def _ensure_unique_stem(stem: str, existing_paths: Iterable[Path]) -> str:
    cleaned = str(stem or "").strip()
    if not cleaned:
        return cleaned
    if not any(path.exists() for path in existing_paths):
        return cleaned
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    return f"{cleaned}_{timestamp}"


def _normalize_processed_names(values: Iterable[str] | None) -> list[str]:
    if values is None:
        return []
    normalized = []
    seen = set()
    for value in values:
        name = str(value or "").strip()
        if not name or name in seen:
            continue
        seen.add(name)
        normalized.append(name)
    return normalized


def resolve_processed_names(
    processed_name: str | None = None,
    processed_names: Iterable[str] | None = None,
    use_all_processed: bool = False,
) -> list[str]:
    if use_all_processed:
        resolved = list_processed_datasets()
        if not resolved:
            raise FileNotFoundError("No processed datasets are available.")
        return resolved

    resolved = _normalize_processed_names(processed_names)
    if processed_name:
        single_name = str(processed_name).strip()
        if single_name and single_name not in resolved:
            resolved.insert(0, single_name)
    if not resolved:
        raise ValueError("At least one processed dataset must be selected.")
    return resolved


def describe_processed_scope(processed_names: list[str], use_all_processed: bool = False) -> str:
    if len(processed_names) == 1:
        return processed_names[0]
    prefix = "all" if use_all_processed else "multi"
    return f"{prefix}_{len(processed_names)}sets"


def normalize_patch_cache_mode(value: str | None) -> str:
    mode = str(value or DEFAULT_PATCH_CACHE_MODE).strip().lower()
    if mode not in {"reuse", "regenerate"}:
        raise ValueError("patch_cache_mode must be 'reuse' or 'regenerate'.")
    return mode


def normalize_optimizer_name(value: str | None) -> str:
    name = str(value or "adam").strip().lower()
    if name not in OPTIMIZER_NAMES:
        raise ValueError(f"optimizer_name must be one of: {', '.join(OPTIMIZER_NAMES)}.")
    return name


def list_optimizer_names() -> list[str]:
    return list(OPTIMIZER_NAMES)


def normalize_cnn_variant(value: str | None) -> str:
    variant = str(value or "small").strip().lower()
    if variant not in CNN_VARIANT_SPECS:
        raise ValueError(f"cnn_variant must be one of: {', '.join(CNN_VARIANT_SPECS)}.")
    return variant


def list_cnn_variants() -> list[str]:
    return list(CNN_VARIANT_SPECS)


def resolve_cnn_variant_spec(value: str | None) -> dict[str, object]:
    variant = normalize_cnn_variant(value)
    spec = CNN_VARIANT_SPECS[variant]
    return {
        "variant": variant,
        "channels": list(spec["channels"]),
        "hidden_dim": int(spec["hidden_dim"]),
        "dropout": float(spec["dropout"]),
    }


def list_dbh_input_feature_options() -> list[dict[str, str]]:
    return [dict(item) for item in DBH_INPUT_FEATURE_OPTIONS]


def build_dbh_model(
    patch_size: int,
    cnn_variant: str | None = None,
    include_height_scalar: bool = False,
    species_feature_dim: int = 0,
) -> DBHCNN:
    spec = resolve_cnn_variant_spec(cnn_variant)
    return DBHCNN(
        patch_size=patch_size,
        channels=spec["channels"],
        hidden_dim=int(spec["hidden_dim"]),
        dropout=float(spec["dropout"]),
        include_height_scalar=include_height_scalar,
        species_feature_dim=species_feature_dim,
    )


def build_optimizer(model: nn.Module, optimizer_name: str, lr: float) -> torch.optim.Optimizer:
    normalized_name = normalize_optimizer_name(optimizer_name)
    if normalized_name == "adam":
        return torch.optim.Adam(model.parameters(), lr=lr)
    if normalized_name == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=lr)
    if normalized_name == "nag":
        return torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, nesterov=True)
    if normalized_name == "sgd":
        return torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, nesterov=False)
    return torch.optim.RMSprop(model.parameters(), lr=lr, momentum=0.9)


def build_model_from_checkpoint(checkpoint: dict, patch_size: int | None = None) -> DBHCNN:
    resolved_patch_size = int(patch_size if patch_size is not None else checkpoint.get("patch_size", DEFAULT_PATCH_SIZE))
    return build_dbh_model(
        patch_size=resolved_patch_size,
        cnn_variant=str(checkpoint.get("cnn_variant", "small")),
        include_height_scalar=bool(checkpoint.get("include_height_scalar", False)),
        species_feature_dim=int(checkpoint.get("species_feature_dim", 0)),
    )


def prepare_training_patch_caches(
    index_paths: Iterable[str | Path],
    patch_size: int,
    position_mode: str,
    patch_cache_mode: str,
    include_height: bool = False,
    data_representation: str = DBH_DATA_REPRESENTATION_KEY,
    progress: ProgressCallback | None = None,
) -> list[PatchCacheInfo]:
    force = normalize_patch_cache_mode(patch_cache_mode) == "regenerate"
    cache_infos = [
        prepare_patch_cache(
            index_path=index_path,
            patch_size=patch_size,
            position_mode=position_mode,
            include_height=include_height,
            data_representation=data_representation,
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
        _emit(progress, f"Patch cache summary: {', '.join(summary_bits)}")
    return cache_infos


def split_by_plot(df: pd.DataFrame, seed: int) -> tuple[list[int], list[int], list[int]]:
    split = build_dataset_split(df, seed=seed, split_mode=SPLIT_MODE_PLOT_RANDOM)
    return split.train_idx, split.val_idx, split.test_idx


def make_loader(
    dataset: DBHPatchDataset,
    indices: list[int],
    batch_size: int,
    shuffle: bool,
    num_workers: int,
) -> DataLoader:
    subset = Subset(dataset, indices)
    loader_kwargs = {
        "batch_size": batch_size,
        "shuffle": shuffle,
        "num_workers": num_workers,
        "pin_memory": torch.cuda.is_available(),
    }
    if num_workers > 0:
        loader_kwargs["persistent_workers"] = True
        loader_kwargs["prefetch_factor"] = 2
    return DataLoader(subset, **loader_kwargs)


def resolve_training_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def extract_height_scalar_tensor(
    batch: dict,
    device: torch.device,
    required: bool = False,
) -> torch.Tensor | None:
    raw_height = batch.get("height_m") if isinstance(batch, dict) else None
    if raw_height is None:
        if required:
            raise ValueError("Dataset batch is missing height_m, but the checkpoint expects center_height_m.")
        return None
    if not isinstance(raw_height, torch.Tensor):
        raw_height = torch.tensor(raw_height, dtype=torch.float32)
    return raw_height.to(device, non_blocking=device.type == "cuda").reshape(-1, 1)


def extract_species_feature_tensor(
    batch: dict,
    device: torch.device,
    feature_dim: int = MODEL_SPECIES_FEATURE_DIM,
    required: bool = False,
) -> torch.Tensor | None:
    raw_species = batch.get("species_feature") if isinstance(batch, dict) else None
    if raw_species is None:
        if not required:
            return None
        batch_size = len(batch.get("image", [])) if isinstance(batch, dict) and "image" in batch else 1
        return torch.zeros((batch_size, int(feature_dim)), device=device, dtype=torch.float32)
    if not isinstance(raw_species, torch.Tensor):
        raw_species = torch.tensor(raw_species, dtype=torch.float32)
    if raw_species.ndim == 1:
        raw_species = raw_species.unsqueeze(0)
    return raw_species.to(device, non_blocking=device.type == "cuda").reshape(raw_species.shape[0], int(feature_dim))


def run_dbh_model_forward(
    model: nn.Module,
    image_tensor: torch.Tensor,
    height_scalar: torch.Tensor | None = None,
    species_features: torch.Tensor | None = None,
) -> torch.Tensor:
    if getattr(model, "include_height_scalar", False) or getattr(model, "include_species_features", False):
        return model(image_tensor, height_scalar=height_scalar, species_features=species_features)
    return model(image_tensor)


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> dict[str, float]:
    model.eval()
    requires_height_scalar = bool(getattr(model, "include_height_scalar", False))
    requires_species_features = bool(getattr(model, "include_species_features", False))

    preds = []
    targets = []

    with torch.no_grad():
        for batch in loader:
            x = batch["image"].to(device, non_blocking=device.type == "cuda")
            y = batch["dbh_cm"].to(device, non_blocking=device.type == "cuda")
            height_scalar = extract_height_scalar_tensor(batch, device, required=requires_height_scalar)
            species_features = extract_species_feature_tensor(batch, device, required=requires_species_features)
            y_hat = run_dbh_model_forward(model, x, height_scalar, species_features)
            preds.append(y_hat.cpu().numpy())
            targets.append(y.cpu().numpy())

    preds_arr = np.concatenate(preds) if preds else np.array([], dtype=np.float32)
    targets_arr = np.concatenate(targets) if targets else np.array([], dtype=np.float32)

    if len(preds_arr) == 0:
        return {"mae": float("nan"), "rmse": float("nan"), "bias": float("nan"), "r2": float("nan")}

    err = preds_arr - targets_arr
    ss_res = float(np.sum(err**2))
    centered = targets_arr - float(np.mean(targets_arr))
    ss_tot = float(np.sum(centered**2))
    return {
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err**2))),
        "bias": float(np.mean(err)),
        "r2": float(1 - (ss_res / ss_tot)) if ss_tot > 0 else float("nan"),
    }


def generate_run_name(
    processed_name: str,
    run_name: str | None = None,
    prefix: str = "dbh_cnn",
    methodology_key: str = DBH_METHODOLOGY_KEY,
) -> str:
    models_dir = get_models_dir(methodology_key)
    runs_dir = get_runs_dir(methodology_key)
    if run_name:
        return _ensure_unique_stem(
            run_name,
            [
                models_dir / f"{run_name}.pt",
                runs_dir / f"{run_name}_metrics.json",
            ],
        )
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    return f"{prefix}_{processed_name}_{timestamp}"


def load_checkpoint(model_path: Path) -> dict:
    if not model_path.exists():
        raise FileNotFoundError(f"Model checkpoint not found: {model_path}")

    checkpoint = torch.load(model_path, map_location="cpu")
    if "model_state_dict" not in checkpoint:
        raise ValueError("Checkpoint is missing 'model_state_dict'.")
    return checkpoint


def predict_dbh_patches(
    model_path: Path,
    patches: np.ndarray | list,
    center_heights: np.ndarray | list | None = None,
    species_ids: np.ndarray | list | None = None,
    batch_size: int = 128,
) -> dict[str, object]:
    checkpoint = load_checkpoint(model_path)
    patch_size = int(checkpoint.get("patch_size", DEFAULT_PATCH_SIZE))
    normalized_batch_size = max(1, int(batch_size))
    include_height_scalar = bool(checkpoint.get("include_height_scalar", False))
    species_feature_dim = int(checkpoint.get("species_feature_dim", 0))
    include_species_features = species_feature_dim > 0

    patch_array = np.asarray(patches, dtype=np.float32)
    if patch_array.size == 0:
        patch_array = patch_array.reshape(0, patch_size, patch_size)
    if patch_array.ndim != 3:
        raise ValueError("patches must have shape [n, patch_size, patch_size].")
    if patch_array.shape[1:] != (patch_size, patch_size):
        raise ValueError(
            f"patches must match checkpoint patch_size={patch_size}; "
            f"received shape {tuple(patch_array.shape)}."
        )

    normalized_patches = np.empty_like(patch_array, dtype=np.float32)
    for idx in range(patch_array.shape[0]):
        normalized_patches[idx] = normalize_patch(patch_array[idx], "per_patch")

    height_array: np.ndarray | None = None
    if include_height_scalar:
        if center_heights is None:
            raise ValueError("center_heights are required for this checkpoint.")
        height_array = np.asarray(center_heights, dtype=np.float32).reshape(-1)
        if height_array.shape[0] != patch_array.shape[0]:
            raise ValueError(
                f"center_heights must have length {patch_array.shape[0]}; "
                f"received {height_array.shape[0]}."
            )

    species_feature_array: np.ndarray | None = None
    if include_species_features:
        if species_ids is None or (hasattr(species_ids, "__len__") and len(species_ids) == 0):
            species_feature_array = np.zeros((patch_array.shape[0], species_feature_dim), dtype=np.float32)
        else:
            species_id_array = np.asarray(species_ids, dtype=object).reshape(-1)
            if species_id_array.shape[0] != patch_array.shape[0]:
                raise ValueError(
                    f"species_ids must have length {patch_array.shape[0]}; "
                    f"received {species_id_array.shape[0]}."
                )
            species_feature_array = np.asarray(
                [encode_species_one_hot(value) for value in species_id_array.tolist()],
                dtype=np.float32,
            )

    device = resolve_training_device()
    model = build_model_from_checkpoint(checkpoint, patch_size=patch_size).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    predictions: list[float] = []
    with torch.no_grad():
        for start in range(0, normalized_patches.shape[0], normalized_batch_size):
            batch = normalized_patches[start:start + normalized_batch_size]
            batch_tensor = torch.from_numpy(batch).unsqueeze(1).to(device, non_blocking=device.type == "cuda")
            height_tensor = None
            if height_array is not None:
                batch_heights = height_array[start:start + normalized_batch_size]
                height_tensor = torch.from_numpy(batch_heights).to(device, non_blocking=device.type == "cuda").reshape(-1, 1)
            species_tensor = None
            if species_feature_array is not None:
                batch_species = species_feature_array[start:start + normalized_batch_size]
                species_tensor = torch.from_numpy(batch_species).to(device, non_blocking=device.type == "cuda")
            batch_predictions = run_dbh_model_forward(model, batch_tensor, height_tensor, species_tensor).detach().cpu().numpy().astype(np.float32, copy=False)
            predictions.extend(float(value) for value in batch_predictions.tolist())

    return {
        "model_name": model_path.name,
        "patch_size": patch_size,
        "position_mode": str(checkpoint.get("position_mode", DEFAULT_POSITION_MODE)),
        "cnn_variant": str(checkpoint.get("cnn_variant", "small")),
        "include_height_scalar": include_height_scalar,
        "include_species_features": include_species_features,
        "processed_name": checkpoint.get("processed_name"),
        "processed_names": checkpoint.get("processed_names", []),
        "run_name": checkpoint.get("run_name"),
        "device": str(device),
        "predictions": predictions,
    }


def train_dbh_cnn(config: TrainingConfig, progress: ProgressCallback | None = None) -> TrainingResult:
    set_seed(config.seed)
    optimizer_name = normalize_optimizer_name(config.optimizer_name)
    cnn_variant = normalize_cnn_variant(config.cnn_variant)
    cnn_spec = resolve_cnn_variant_spec(cnn_variant)

    processed_names = resolve_processed_names(
        processed_name=config.processed_name,
        processed_names=config.processed_names,
        use_all_processed=config.use_all_processed,
    )
    processed_scope = describe_processed_scope(processed_names, use_all_processed=config.use_all_processed)
    index_paths = []
    for processed_name in processed_names:
        index_path = PROCESSED_DIR / processed_name / config.index_csv
        if not index_path.exists():
            raise FileNotFoundError(f"Missing index CSV: {index_path}")
        index_paths.append(index_path)

    models_dir = _resolve_model_output_dir(config.model_output_dir, DBH_METHODOLOGY_KEY)
    runs_dir = get_runs_dir(DBH_METHODOLOGY_KEY)
    models_dir.mkdir(parents=True, exist_ok=True)
    runs_dir.mkdir(parents=True, exist_ok=True)

    patch_cache_mode = normalize_patch_cache_mode(config.patch_cache_mode)
    cache_infos = prepare_training_patch_caches(
        index_paths=index_paths,
        patch_size=config.patch_size,
        position_mode=config.position_mode,
        patch_cache_mode=patch_cache_mode,
        include_height=config.include_height_scalar,
        data_representation=DBH_DATA_REPRESENTATION_KEY,
        progress=progress,
    )
    dataset = DBHPatchDataset(
        patch_cache_dirs=[info.cache_dir for info in cache_infos],
        patch_size=config.patch_size,
        include_height=config.include_height_scalar,
        normalize_mode="per_patch",
        position_mode=config.position_mode,
    )
    effective_species_features = bool(config.include_species_features) and bool(getattr(dataset, "has_species_context", False))
    if bool(config.include_species_features) and not effective_species_features:
        _emit(progress, "Focal-tree species context: unavailable in the selected datasets; running without it.")
    species_summary = None
    if effective_species_features and "species" in dataset.df.columns:
        species_counts = (
            dataset.df["species"]
            .dropna()
            .map(get_species_name)
            .value_counts()
            .sort_index()
            .to_dict()
        )
        if species_counts:
            species_summary = species_counts

    df = dataset.df.copy()
    split = build_dataset_split(
        df,
        seed=config.seed,
        split_mode=config.split_mode,
        holdout_stand_ids=config.holdout_stand_ids,
    )
    train_idx, val_idx, test_idx = split.train_idx, split.val_idx, split.test_idx

    train_loader = make_loader(dataset, train_idx, config.batch_size, shuffle=True, num_workers=config.num_workers)
    val_loader = make_loader(dataset, val_idx, config.batch_size, shuffle=False, num_workers=config.num_workers)
    test_loader = make_loader(dataset, test_idx, config.batch_size, shuffle=False, num_workers=config.num_workers)

    device = resolve_training_device()
    model = build_dbh_model(
        patch_size=config.patch_size,
        cnn_variant=cnn_variant,
        include_height_scalar=config.include_height_scalar,
        species_feature_dim=MODEL_SPECIES_FEATURE_DIM if effective_species_features else 0,
    ).to(device)

    optimizer = build_optimizer(model, optimizer_name=optimizer_name, lr=config.lr)
    loss_fn = nn.SmoothL1Loss()

    best_val_rmse = float("inf")
    best_state = None
    best_epoch = 0
    history = []

    run_name = generate_run_name(processed_scope, config.run_name)
    _emit(progress, f"Run name: {run_name}")
    _emit(progress, f"Processed datasets: {', '.join(processed_names)}")
    _emit(progress, f"Patch cache mode: {patch_cache_mode}")
    _emit(progress, f"Optimizer: {optimizer_name}")
    _emit(progress, f"CNN: {cnn_variant} {cnn_spec['channels']} hidden={cnn_spec['hidden_dim']} dropout={cnn_spec['dropout']:.2f}")
    _emit(progress, f"Center height scalar: {'on' if config.include_height_scalar else 'off'}")
    _emit(progress, f"Focal-tree species context: {'on' if effective_species_features else 'off'}")
    if species_summary:
        _emit(progress, "Species mix: " + ", ".join(f"{label}={count}" for label, count in species_summary.items()))
    _emit(progress, f"Split mode: {normalize_split_mode(config.split_mode)}")
    if split.holdout_stand_ids:
        _emit(progress, f"Holdout stands: {', '.join(split.holdout_stand_ids)}")
    _emit(progress, f"Dataset rows: {len(dataset)} | train={len(train_idx)} val={len(val_idx)} test={len(test_idx)}")
    if device.type == "cuda":
        _emit(progress, f"Device: {device} ({torch.cuda.get_device_name(device)}, CUDA {torch.version.cuda})")
    else:
        _emit(progress, f"Device: {device}")

    for epoch in range(1, config.epochs + 1):
        model.train()
        train_losses = []

        for batch in train_loader:
            x = batch["image"].to(device, non_blocking=device.type == "cuda")
            y = batch["dbh_cm"].to(device, non_blocking=device.type == "cuda")
            height_scalar = extract_height_scalar_tensor(batch, device, required=config.include_height_scalar)
            species_features = extract_species_feature_tensor(batch, device, required=effective_species_features)

            optimizer.zero_grad()
            y_hat = run_dbh_model_forward(model, x, height_scalar, species_features)
            loss = loss_fn(y_hat, y)
            loss.backward()
            optimizer.step()
            train_losses.append(float(loss.item()))

        train_loss = float(np.mean(train_losses)) if train_losses else float("nan")
        val_metrics = evaluate(model, val_loader, device)
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_mae": val_metrics["mae"],
                "val_rmse": val_metrics["rmse"],
                "val_bias": val_metrics["bias"],
            }
        )

        _emit(
            progress,
            "Epoch "
            f"{epoch:03d} | "
            f"train_loss={train_loss:.4f} | "
            f"val_mae={val_metrics['mae']:.3f} | "
            f"val_rmse={val_metrics['rmse']:.3f} | "
            f"val_bias={val_metrics['bias']:.3f}",
        )

        if val_metrics["rmse"] < best_val_rmse:
            best_val_rmse = val_metrics["rmse"]
            best_epoch = epoch
            best_state = {key: value.cpu().clone() for key, value in model.state_dict().items()}

    if best_state is None:
        raise RuntimeError("Training did not produce a valid best model state.")

    model.load_state_dict(best_state)
    test_metrics = evaluate(model, test_loader, device)
    holdout_summary = split.build_holdout_summary(test_metrics)

    model_path = models_dir / f"{run_name}.pt"
    metrics_path = runs_dir / f"{run_name}_metrics.json"

    model_storage_scope = "sweep" if models_dir.parent.name == "sweeps" else "primary"

    torch.save(
        {
            "model_family": "global_dbh",
            "model_type": "global_dbh",
            "model_state_dict": model.state_dict(),
            "patch_size": config.patch_size,
            "position_mode": config.position_mode,
            "include_height_scalar": config.include_height_scalar,
            "include_species_features": effective_species_features,
            "species_feature_dim": MODEL_SPECIES_FEATURE_DIM if effective_species_features else 0,
            "species_context_mode": "focal_tree_one_hot" if effective_species_features else "none",
            "index_csvs": [str(path) for path in index_paths],
            "processed_name": processed_scope,
            "processed_names": processed_names,
            "use_all_processed": config.use_all_processed,
            "seed": config.seed,
            "optimizer_name": optimizer_name,
            "cnn_variant": cnn_variant,
            "cnn_config": cnn_spec,
            "run_name": run_name,
            "patch_cache_mode": patch_cache_mode,
            "patch_cache_dirs": [str(info.cache_dir) for info in cache_infos],
            "data_representation": DBH_DATA_REPRESENTATION_KEY,
            "species_summary": species_summary or {},
            "split_mode": split.split_mode,
            "holdout_stand_ids": split.holdout_stand_ids,
            "holdout_summary": holdout_summary,
            "model_storage_scope": model_storage_scope,
        },
        model_path,
    )

    output = {
        "model_family": "global_dbh",
        "model_type": "global_dbh",
        "run_name": run_name,
        "processed_name": processed_scope,
        "processed_names": processed_names,
        "use_all_processed": config.use_all_processed,
        "index_csv": config.index_csv,
        "index_csvs": [str(path) for path in index_paths],
        "patch_size": config.patch_size,
        "position_mode": config.position_mode,
        "include_height_scalar": config.include_height_scalar,
        "include_species_features": effective_species_features,
        "species_feature_dim": MODEL_SPECIES_FEATURE_DIM if effective_species_features else 0,
        "species_context_mode": "focal_tree_one_hot" if effective_species_features else "none",
        "seed": config.seed,
        "epochs": config.epochs,
        "batch_size": config.batch_size,
        "learning_rate": config.lr,
        "optimizer_name": optimizer_name,
        "cnn_variant": cnn_variant,
        "cnn_config": cnn_spec,
        "device": str(device),
        "patch_cache_mode": patch_cache_mode,
        "patch_cache_dirs": [str(info.cache_dir) for info in cache_infos],
        "data_representation": DBH_DATA_REPRESENTATION_KEY,
        "species_summary": species_summary or {},
        "split_mode": split.split_mode,
        "holdout_stand_ids": split.holdout_stand_ids,
        "model_storage_scope": model_storage_scope,
        "patch_cache": [
            {
                "processed_name": info.processed_name,
                "cache_dir": str(info.cache_dir),
                "row_count": info.row_count,
                "reused": info.reused,
            }
            for info in cache_infos
        ],
        "n_total": len(dataset),
        "n_train": len(train_idx),
        "n_val": len(val_idx),
        "n_test": len(test_idx),
        "best_epoch": best_epoch,
        "best_val_rmse": best_val_rmse,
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
    _emit(progress, f"  test_mae: {test_metrics['mae']:.3f}")
    _emit(progress, f"  test_rmse: {test_metrics['rmse']:.3f}")
    _emit(progress, f"  test_bias: {test_metrics['bias']:.3f}")
    _emit(progress, f"  test_r2: {test_metrics['r2']:.3f}")

    return TrainingResult(run_name=run_name, model_path=model_path, metrics_path=metrics_path, metrics=output)


def build_sweep_name(processed_name: str, explicit_name: str | None = None) -> str:
    if explicit_name:
        sweeps_dir = get_sweeps_dir(DBH_METHODOLOGY_KEY)
        return _ensure_unique_stem(
            explicit_name,
            [
                sweeps_dir / f"{explicit_name}_summary.json",
                sweeps_dir / f"{explicit_name}_summary.csv",
            ],
        )
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    return f"dbh_sweep_{processed_name}_{timestamp}"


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


def _dbh_sweep_sort_key(record: dict) -> tuple[float, str]:
    ranking_metric = record.get("ranking_metric")
    try:
        ranking_value = float(ranking_metric)
    except (TypeError, ValueError):
        ranking_value = float("inf")
    if not np.isfinite(ranking_value):
        ranking_value = float("inf")
    return (ranking_value, str(record.get("run_name", "")))


def _update_metrics_with_promotion_info(metrics_path_value: str | Path | None, promoted_model_path: Path | None) -> None:
    if not metrics_path_value or promoted_model_path is None:
        return
    metrics_path = Path(metrics_path_value)
    if not metrics_path.exists():
        return
    try:
        payload = _load_json(metrics_path)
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
        payload = _load_json(metrics_path)
    except Exception:
        return
    if not isinstance(payload, dict):
        return
    payload["sweep_name"] = sweep_name
    with metrics_path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2)


def expand_sweep_configs(config: SweepConfig, sweep_name: str | None = None) -> list[TrainingConfig]:
    strategy = str(config.strategy or "grid").strip().lower()
    patch_cache_mode = normalize_patch_cache_mode(config.patch_cache_mode)
    processed_names = resolve_processed_names(
        processed_name=config.processed_name,
        processed_names=config.processed_names,
        use_all_processed=config.use_all_processed,
    )
    processed_scope = describe_processed_scope(processed_names, use_all_processed=config.use_all_processed)
    combos = list(
        itertools.product(
            config.patch_sizes,
            config.batch_sizes,
            config.epoch_options,
            config.learning_rates,
            [normalize_optimizer_name(value) for value in config.optimizer_names],
            [normalize_cnn_variant(value) for value in config.cnn_variants],
            config.seeds,
            config.position_modes,
        )
    )

    if not combos:
        raise ValueError("Sweep configuration did not produce any combinations.")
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

    if not combos:
        raise ValueError("Sweep configuration produced zero runs. Check the selected search space and max_runs.")

    resolved_sweep_name = sweep_name or build_sweep_name(processed_scope, config.sweep_name)
    return [
        TrainingConfig(
            processed_name=processed_names[0] if len(processed_names) == 1 else None,
            processed_names=processed_names,
            use_all_processed=config.use_all_processed,
            index_csv=config.index_csv,
            patch_size=patch_size,
            batch_size=batch_size,
            epochs=epochs,
            lr=lr,
            optimizer_name=optimizer_name,
            cnn_variant=cnn_variant,
            seed=seed,
            num_workers=config.num_workers,
            position_mode=position_mode,
            patch_cache_mode=patch_cache_mode,
            include_height_scalar=config.include_height_scalar,
            include_species_features=config.include_species_features,
            split_mode=config.split_mode,
            holdout_stand_ids=normalize_group_ids(config.holdout_stand_ids),
            run_name=f"{resolved_sweep_name}_{idx:03d}",
        )
        for idx, (patch_size, batch_size, epochs, lr, optimizer_name, cnn_variant, seed, position_mode) in enumerate(combos, start=1)
    ]


def run_dbh_sweep(config: SweepConfig, progress: ProgressCallback | None = None) -> SweepResult:
    runs_dir = get_runs_dir(DBH_METHODOLOGY_KEY)
    sweeps_dir = get_sweeps_dir(DBH_METHODOLOGY_KEY)
    runs_dir.mkdir(parents=True, exist_ok=True)
    sweeps_dir.mkdir(parents=True, exist_ok=True)

    processed_names = resolve_processed_names(
        processed_name=config.processed_name,
        processed_names=config.processed_names,
        use_all_processed=config.use_all_processed,
    )
    processed_scope = describe_processed_scope(processed_names, use_all_processed=config.use_all_processed)
    sweep_name = build_sweep_name(processed_scope, config.sweep_name)
    sweep_models_dir = get_sweep_model_dir(DBH_METHODOLOGY_KEY, sweep_name)
    sweep_models_dir.mkdir(parents=True, exist_ok=True)
    training_configs = expand_sweep_configs(config, sweep_name=sweep_name)
    total = len(training_configs)

    records = []
    regenerated_cache_keys: set[tuple[tuple[str, ...], str, int, str]] = set()
    for idx, training_config in enumerate(training_configs, start=1):
        _emit(progress, f"[{idx}/{total}] Starting {training_config.run_name}")
        cache_key = (
            tuple(training_config.processed_names or []),
            training_config.index_csv,
            int(training_config.patch_size),
            str(training_config.position_mode),
        )
        normalized_patch_cache_mode = normalize_patch_cache_mode(training_config.patch_cache_mode)
        effective_training_config = training_config
        if normalized_patch_cache_mode == "regenerate":
            if cache_key in regenerated_cache_keys:
                effective_training_config = replace(training_config, patch_cache_mode="reuse")
                _emit(progress, f"[{idx}/{total}] Patch cache already refreshed for this patch setting; reusing it.")
            else:
                regenerated_cache_keys.add(cache_key)
        effective_training_config = replace(effective_training_config, model_output_dir=sweep_models_dir)
        result = train_dbh_cnn(
            effective_training_config,
            progress=lambda message, idx=idx, total=total: _emit(progress, f"[{idx}/{total}] {message}"),
        )
        metrics = result.metrics
        _update_metrics_with_sweep_info(result.metrics_path, sweep_name)
        holdout_summary = metrics.get("holdout_summary") if isinstance(metrics, dict) else None
        ranking_metric = holdout_summary.get("rmse") if isinstance(holdout_summary, dict) else None
        if ranking_metric is not None and np.isfinite(ranking_metric):
            ranking_label = "Holdout RMSE"
        else:
            ranking_metric = metrics["best_val_rmse"]
            ranking_label = "Val RMSE"
        records.append(
            {
                "sweep_name": sweep_name,
                "run_name": metrics["run_name"],
                "processed_name": metrics["processed_name"],
                "processed_names": metrics.get("processed_names", processed_names),
                "patch_size": metrics["patch_size"],
                "batch_size": metrics["batch_size"],
                "epochs": metrics["epochs"],
                "learning_rate": metrics["learning_rate"],
                "optimizer_name": metrics.get("optimizer_name"),
                "cnn_variant": metrics.get("cnn_variant"),
                "seed": metrics["seed"],
                "position_mode": metrics["position_mode"],
                "best_epoch": metrics["best_epoch"],
                "best_val_rmse": metrics["best_val_rmse"],
                "test_mae": metrics["test_metrics"]["mae"],
                "test_rmse": metrics["test_metrics"]["rmse"],
                "test_bias": metrics["test_metrics"]["bias"],
                "test_r2": metrics["test_metrics"].get("r2"),
                "split_mode": metrics.get("split_mode"),
                "holdout_stand_ids": metrics.get("holdout_stand_ids", []),
                "holdout_summary": holdout_summary,
                "include_species_features": metrics.get("include_species_features", False),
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
        raise RuntimeError("Sweep finished without any completed runs.")

    best_record = min(records, key=_dbh_sweep_sort_key)
    promoted_model_path = _promote_sweep_model(best_record.get("model_path"), DBH_METHODOLOGY_KEY)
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

    return SweepResult(
        sweep_name=sweep_name,
        summary_csv=summary_csv,
        summary_json=summary_json,
        records=records,
        promoted_run_name=str(best_record.get("run_name")) if best_record else None,
        promoted_model_path=promoted_model_path,
    )


def delete_history(
    run_names: Iterable[str] | None = None,
    sweep_names: Iterable[str] | None = None,
    delete_all_runs: bool = False,
    delete_all_sweeps: bool = False,
    delete_models: bool = True,
    delete_linked_runs: bool = True,
) -> DeleteHistoryResult:
    run_paths: dict[str, Path] = {}
    missing_runs: list[str] = []
    deleted_models: list[str] = []
    deleted_sweep_csvs: list[str] = []
    deleted_model_paths: set[Path] = set()

    if delete_all_runs:
        for path in list_run_metrics_files():
            run_paths[path.name] = path

    for name in _normalize_processed_names(run_names):
        path = _coerce_run_metrics_path(name)
        if path.exists():
            run_paths[path.name] = path
        else:
            missing_runs.append(name)

    sweep_paths: dict[str, Path] = {}
    missing_sweeps: list[str] = []
    linked_model_paths: set[Path] = set()

    if delete_all_sweeps:
        for path in list_sweep_summary_files(include_partial=True):
            sweep_paths[path.name] = path

    for name in _normalize_processed_names(sweep_names):
        path = resolve_sweep_summary_path(name)
        if path.exists():
            sweep_paths[path.name] = path
            continue
        methodology_key = path.parent.parent.name if len(path.parents) >= 3 else DBH_METHODOLOGY_KEY
        if list_run_metrics_paths_for_sweep(methodology_key, _summary_name_to_sweep_name(path.name)):
            sweep_paths[path.name] = path
        else:
            missing_sweeps.append(name)

    for path in sweep_paths.values():
        if not delete_linked_runs and not delete_models:
            continue
        if path.exists():
            payload = _load_json(path)
            if not isinstance(payload, list):
                continue
            records = payload
        else:
            methodology_key = path.parent.parent.name if len(path.parents) >= 3 else DBH_METHODOLOGY_KEY
            records = []
            for metrics_path in list_run_metrics_paths_for_sweep(methodology_key, _summary_name_to_sweep_name(path.name)):
                payload = _load_json(metrics_path)
                if isinstance(payload, dict):
                    records.append(payload)
            if not records:
                continue
        for record in records:
            if not isinstance(record, dict):
                continue
            metrics_value = record.get("metrics_path")
            if delete_linked_runs and metrics_value:
                metrics_path = _coerce_run_metrics_path(metrics_value)
                if metrics_path.exists():
                    run_paths[metrics_path.name] = metrics_path
            if delete_models:
                model_value = record.get("model_path")
                if model_value:
                    linked_model_paths.add(_coerce_model_path(model_value))
                promoted_model_value = record.get("promoted_model_path")
                if promoted_model_value:
                    linked_model_paths.add(_coerce_model_path(promoted_model_value))

    deleted_runs: list[str] = []
    for path in sorted(run_paths.values(), key=lambda item: item.name):
        model_path = None
        if delete_models and path.exists():
            payload = _load_json(path)
            if isinstance(payload, dict) and payload.get("model_path"):
                model_path = _coerce_model_path(payload["model_path"])
        if path.exists():
            path.unlink()
            deleted_runs.append(path.name)
        if delete_models and model_path is not None and model_path.exists() and model_path not in deleted_model_paths:
            model_path.unlink()
            deleted_model_paths.add(model_path)
            deleted_models.append(model_path.name)

    if delete_models:
        for model_path in sorted(linked_model_paths, key=lambda item: item.name):
            if model_path.exists() and model_path not in deleted_model_paths:
                model_path.unlink()
                deleted_model_paths.add(model_path)
                deleted_models.append(model_path.name)

    deleted_sweeps: list[str] = []
    for path in sorted(sweep_paths.values(), key=lambda item: item.name):
        csv_path = path.with_suffix(".csv")
        sweep_methodology = path.parent.parent.name if len(path.parents) >= 3 else DBH_METHODOLOGY_KEY
        sweep_name = _summary_name_to_sweep_name(path.name)
        has_summary_file = path.exists()
        has_reconstructed_runs = False
        if not has_summary_file:
            has_reconstructed_runs = bool(list_run_metrics_paths_for_sweep(sweep_methodology, sweep_name))
        if has_summary_file:
            path.unlink()
            deleted_sweeps.append(path.name)
        elif has_reconstructed_runs:
            deleted_sweeps.append(path.name)
        else:
            continue
        if csv_path.exists():
            csv_path.unlink()
            deleted_sweep_csvs.append(csv_path.name)

    explicit_selection = bool(_normalize_processed_names(run_names) or _normalize_processed_names(sweep_names))
    deleted_anything = bool(deleted_runs or deleted_models or deleted_sweeps or deleted_sweep_csvs)
    if explicit_selection and not deleted_anything:
        raise FileNotFoundError("Selected history artifacts were not found. Refresh the page and try again.")

    return DeleteHistoryResult(
        deleted_runs=deleted_runs,
        deleted_models=deleted_models,
        deleted_sweeps=deleted_sweeps,
        deleted_sweep_csvs=deleted_sweep_csvs,
        missing_runs=sorted(set(missing_runs)),
        missing_sweeps=sorted(set(missing_sweeps)),
    )
