from __future__ import annotations

import importlib
import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import torch
from torch import nn

from arboretum_ml.artifacts import resolve_run_metrics_path
from arboretum_ml.paths import get_arboretum_models_dir, get_arboretum_repo_dir
from arboretum_ml.training.dbh import load_checkpoint
from arboretum_ml.training.tree_center_heatmap import (
    build_tree_center_model,
    resolve_tree_center_input_feature_keys,
    resolve_tree_center_output_species_ids,
    resolve_tree_center_output_species_labels,
)


BROWSER_EXPORT_SUBDIR = "tree_center_browser"
BROWSER_EXPORT_FORMAT = "arboretum.tree_center.browser.onnx.v2"
DEFAULT_ONNX_OPSET = 17


@dataclass(slots=True)
class TreeCenterBrowserExportResult:
    run_name: str
    export_name: str
    output_dir: Path
    model_path: Path
    metadata_path: Path
    metadata_url: str
    model_url: str
    metadata: dict


class _TreeCenterBrowserExportWrapper(nn.Module):
    def __init__(
        self,
        model: nn.Module,
        *,
        image_channels: int,
        input_feature_keys: list[str],
        species_feature_dim: int,
    ) -> None:
        super().__init__()
        self.model = model
        self.image_channels = int(image_channels)
        self.input_feature_keys = list(input_feature_keys)
        self.species_feature_dim = max(0, int(species_feature_dim))

    def forward(
        self,
        input_features: torch.Tensor,
        valid_mask: torch.Tensor,
        species_features: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.species_feature_dim > 0:
            if species_features is None:
                species_features = torch.zeros(
                    (input_features.shape[0], self.species_feature_dim),
                    device=input_features.device,
                    dtype=input_features.dtype,
                )
            else:
                species_features = species_features.to(device=input_features.device, dtype=input_features.dtype)
        logits = self.model(input_features, valid_mask=valid_mask, species_features=species_features)
        return torch.sigmoid(logits)


def export_tree_center_run_for_browser(
    run_metrics_name: str | Path,
    *,
    export_name: str | None = None,
) -> TreeCenterBrowserExportResult:
    _require_onnx_dependency()
    arboretum_repo = get_arboretum_repo_dir()
    if not arboretum_repo.exists() or not (arboretum_repo / "package.json").exists():
        raise FileNotFoundError(f"Sibling arboretum repo not found at {arboretum_repo}")

    metrics_path = resolve_run_metrics_path(run_metrics_name)
    if not metrics_path.exists():
        raise FileNotFoundError(f"Run metrics not found: {metrics_path}")

    payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Run metrics payload must be a JSON object.")

    model_family = str(payload.get("model_family", payload.get("model_type", ""))).strip().lower()
    if model_family != "tree_center_heatmap":
        raise ValueError("Browser export is currently supported only for tree-center runs.")

    model_path_value = payload.get("promoted_model_path") or payload.get("model_path")
    if not model_path_value:
        raise ValueError("Run metrics do not include a model_path to export.")
    model_path = Path(str(model_path_value))
    if not model_path.is_absolute():
        model_path = (metrics_path.parent / model_path).resolve(strict=False)
    if not model_path.exists():
        raise FileNotFoundError(f"Model checkpoint not found: {model_path}")

    checkpoint = load_checkpoint(model_path)
    tile_size = int(checkpoint.get("tile_size", checkpoint.get("patch_size", 0)))
    if tile_size <= 0:
        raise ValueError("Checkpoint is missing a valid tile_size.")

    image_channels = int(checkpoint.get("image_channels", 1))
    input_feature_keys = resolve_tree_center_input_feature_keys(
        checkpoint.get("input_feature_keys"),
        image_channels=image_channels,
        available_stack=checkpoint.get("raster_feature_stack"),
    )
    species_feature_dim = int(checkpoint.get("species_feature_dim", 0))
    output_species_ids = resolve_tree_center_output_species_ids(checkpoint.get("output_species_ids"))
    output_species_labels = resolve_tree_center_output_species_labels(output_species_ids)
    output_channels = int(checkpoint.get("output_channels", max(1, len(output_species_ids))))
    model_architecture = str(checkpoint.get("model_architecture", "cnn")).strip().lower()
    cnn_variant = str(checkpoint.get("cnn_variant", "small")).strip().lower()

    model, cnn_spec = build_tree_center_model(
        cnn_variant,
        model_architecture=model_architecture,
        image_channels=image_channels,
        species_feature_dim=species_feature_dim,
        include_valid_mask=bool(checkpoint.get("include_valid_mask", True)),
        output_channels=output_channels,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    wrapper = _TreeCenterBrowserExportWrapper(
        model,
        image_channels=image_channels,
        input_feature_keys=input_feature_keys,
        species_feature_dim=species_feature_dim,
    )
    wrapper.eval()

    run_name = str(payload.get("run_name") or checkpoint.get("run_name") or metrics_path.stem.replace("_metrics", "")).strip()
    resolved_export_name = _sanitize_export_name(export_name or run_name)
    output_dir = get_arboretum_models_dir(BROWSER_EXPORT_SUBDIR) / resolved_export_name
    output_dir.mkdir(parents=True, exist_ok=True)

    onnx_model_path = output_dir / "model.onnx"
    metadata_path = output_dir / "metadata.json"

    example_features = torch.zeros((1, image_channels, tile_size, tile_size), dtype=torch.float32)
    example_mask = torch.ones((1, 1, tile_size, tile_size), dtype=torch.float32)
    example_species = torch.zeros((1, species_feature_dim), dtype=torch.float32) if species_feature_dim > 0 else None

    with torch.inference_mode():
        export_inputs = (example_features, example_mask, example_species) if example_species is not None else (example_features, example_mask)
        input_names = ["input_features", "valid_mask"] + (["species_features"] if example_species is not None else [])
        dynamic_axes = {
            "input_features": {0: "batch"},
            "valid_mask": {0: "batch"},
            "species_probabilities": {0: "batch"},
        }
        if example_species is not None:
            dynamic_axes["species_features"] = {0: "batch"}
        torch.onnx.export(
            wrapper,
            export_inputs,
            onnx_model_path,
            export_params=True,
            do_constant_folding=True,
            opset_version=DEFAULT_ONNX_OPSET,
            input_names=input_names,
            output_names=["species_probabilities"],
            dynamic_axes=dynamic_axes,
            dynamo=False,
        )

    onnx_module = importlib.import_module("onnx")
    exported_onnx = onnx_module.load(str(onnx_model_path))
    onnx_module.checker.check_model(exported_onnx)

    metadata = {
        "format": BROWSER_EXPORT_FORMAT,
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "export_name": resolved_export_name,
        "run_name": run_name,
        "source": {
            "run_metrics_path": str(metrics_path),
            "model_path": str(model_path),
            "arboretum_ml_root": str(metrics_path.parents[2]),
        },
        "model": {
            "family": "tree_center_heatmap",
            "architecture": model_architecture,
            "architecture_label": "U-Net" if model_architecture == "unet" else "CNN",
            "backbone_variant": cnn_variant,
            "cnn_config": cnn_spec,
            "onnx_opset": DEFAULT_ONNX_OPSET,
        },
        "input": {
            "expects_raw_chm": False,
            "expects_precomputed_features": True,
            "input_names": {
                "input_features": "input_features",
                "valid_mask": "valid_mask",
                "species_features": "species_features" if species_feature_dim > 0 else None,
            },
            "input_features_shape": [1, image_channels, tile_size, tile_size],
            "valid_mask_shape": [1, 1, tile_size, tile_size],
            "species_features_shape": [1, species_feature_dim] if species_feature_dim > 0 else None,
            "tile_size": tile_size,
            "image_channels": image_channels,
            "feature_stack": list(checkpoint.get("raster_feature_stack", [])),
            "selected_feature_keys": input_feature_keys,
            "include_species_features": bool(species_feature_dim > 0),
            "species_context_mode": checkpoint.get("species_context_mode", "none"),
            "species_context_ids": output_species_ids if species_feature_dim > 0 else [],
            "species_context_labels": output_species_labels if species_feature_dim > 0 else [],
            "species_feature_dim": species_feature_dim,
        },
        "output": {
            "output_name": "species_probabilities",
            "shape": [1, output_channels, tile_size, tile_size],
            "prediction_mode": str(checkpoint.get("output_prediction_mode", "species_heatmap_softmax")),
            "species_ids": output_species_ids,
            "species_labels": output_species_labels,
        },
        "decode": {
            "peak_threshold": float(checkpoint.get("peak_threshold", 0.2)),
            "min_peak_distance_px": int(checkpoint.get("min_peak_distance_px", 3)),
            "species_probability_mode": "normalize_positive_probabilities",
        },
        "files": {
            "model": "model.onnx",
            "metadata": "metadata.json",
            "public_base_url": f"/browser-models/{BROWSER_EXPORT_SUBDIR}/{resolved_export_name}",
            "model_url": f"/browser-models/{BROWSER_EXPORT_SUBDIR}/{resolved_export_name}/model.onnx",
            "metadata_url": f"/browser-models/{BROWSER_EXPORT_SUBDIR}/{resolved_export_name}/metadata.json",
        },
        "target": {
            "arboretum_repo_root": str(arboretum_repo),
            "output_dir": str(output_dir),
        },
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    return TreeCenterBrowserExportResult(
        run_name=run_name,
        export_name=resolved_export_name,
        output_dir=output_dir,
        model_path=onnx_model_path,
        metadata_path=metadata_path,
        metadata_url=metadata["files"]["metadata_url"],
        model_url=metadata["files"]["model_url"],
        metadata=metadata,
    )


def _sanitize_export_name(value: str) -> str:
    raw = str(value or "").strip()
    if not raw:
        return "tree_center_browser_model"
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", raw).strip("._")
    return cleaned or "tree_center_browser_model"


def _require_onnx_dependency() -> None:
    try:
        importlib.import_module("onnx")
    except ModuleNotFoundError as exc:
        raise RuntimeError("ONNX export requires the 'onnx' package in arboretum-ml. Install it before exporting browser models.") from exc
