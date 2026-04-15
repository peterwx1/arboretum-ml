from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class RasterRepresentationSpec:
    key: str
    title: str
    cmap: str


RASTER_REPRESENTATION_SPECS: tuple[RasterRepresentationSpec, ...] = (
    RasterRepresentationSpec(key="raw", title="Raw CHM", cmap="viridis"),
    RasterRepresentationSpec(key="normalized", title="Z-score", cmap="coolwarm"),
    RasterRepresentationSpec(key="gradient", title="Gradient", cmap="magma"),
)


def sanitize_raster(tile: np.ndarray | list) -> np.ndarray:
    array = np.asarray(tile, dtype=np.float32)
    if array.ndim != 2:
        raise ValueError(f"Expected a 2D raster tile, received shape {tuple(array.shape)}.")
    return np.where(np.isfinite(array), array, 0.0).astype(np.float32, copy=False)


def normalize_raster(tile: np.ndarray | list, valid_mask: np.ndarray | list | None = None) -> np.ndarray:
    array = sanitize_raster(tile)
    if valid_mask is not None:
        mask = np.asarray(valid_mask, dtype=np.float32)
        if mask.shape != array.shape:
            raise ValueError(f"valid_mask shape {tuple(mask.shape)} must match raster shape {tuple(array.shape)}.")
        valid = mask > 0.5
        if np.any(valid):
            valid_values = array[valid]
            mean = float(np.mean(valid_values))
            std = float(np.std(valid_values))
        else:
            mean = float(np.mean(array))
            std = float(np.std(array))
    else:
        valid = None
        mean = float(np.mean(array))
        std = float(np.std(array))

    centered = array - mean
    if std < 1e-6:
        normalized = centered.astype(np.float32, copy=False)
    else:
        normalized = (centered / std).astype(np.float32, copy=False)
    if valid is not None:
        normalized = normalized.copy()
        normalized[~valid] = 0.0
    return normalized


def gradient_magnitude(tile: np.ndarray | list) -> np.ndarray:
    array = sanitize_raster(tile)
    grad_y, grad_x = np.gradient(array.astype(np.float32, copy=False))
    magnitude = np.sqrt((grad_x**2) + (grad_y**2)).astype(np.float32, copy=False)
    scale = float(np.percentile(magnitude, 99))
    if scale < 1e-6:
        scale = float(np.max(magnitude))
    if scale < 1e-6:
        return magnitude
    return np.clip(magnitude / scale, 0.0, 1.0).astype(np.float32, copy=False)


def build_raster_representations(
    tile: np.ndarray | list,
    valid_mask: np.ndarray | list | None = None,
) -> dict[str, np.ndarray]:
    raw = sanitize_raster(tile)
    return {
        "raw": raw,
        "normalized": normalize_raster(raw, valid_mask=valid_mask),
        "gradient": gradient_magnitude(raw),
    }


def list_raster_representation_specs() -> list[RasterRepresentationSpec]:
    return list(RASTER_REPRESENTATION_SPECS)
