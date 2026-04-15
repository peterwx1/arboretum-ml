from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from arboretum_ml.artifacts import resolve_model_path
from arboretum_ml.config.defaults import (
    DEFAULT_TREE_CENTER_MIN_PEAK_DISTANCE_PX,
    DEFAULT_TREE_CENTER_PEAK_THRESHOLD,
    DEFAULT_TREE_CENTER_TILE_SIZE,
)
from arboretum_ml.config.species import encode_species_one_hot
from arboretum_ml.training.dbh import load_checkpoint, resolve_training_device
from arboretum_ml.training.tree_center_heatmap import (
    build_tree_center_input_tensor,
    build_tree_center_model,
    collapse_tree_center_heatmap_channels,
    decode_tree_center_species_peaks,
    resolve_tree_center_input_feature_keys,
    resolve_tree_center_output_species_ids,
    resolve_tree_center_output_species_labels,
)


@dataclass(slots=True)
class TreeCenterRasterPredictionConfig:
    model_name: str
    width: int
    height: int
    raster_values: list[float] | np.ndarray
    valid_mask: list[float] | np.ndarray | None = None
    peak_mask: list[float] | np.ndarray | None = None
    origin: tuple[float, float] | list[float] | None = None
    pixel_size: float | None = None
    species_id: int | None = None
    species_features: list[float] | np.ndarray | None = None
    tile_size: int | None = None
    stride_px: int | None = None
    peak_threshold: float | None = None
    min_peak_distance_px: int | None = None
    batch_size: int = 16
    return_heatmap: bool = False


@dataclass(slots=True)
class TreeCenterRasterPredictionResult:
    model_name: str
    tile_size: int
    stride_px: int
    peak_threshold: float
    min_peak_distance_px: int
    width: int
    height: int
    pixel_size: float | None
    origin: tuple[float, float] | None
    output_species_ids: list[int | None]
    output_species_labels: list[str]
    peaks: list[dict[str, object]]
    window_count: int
    heatmap: np.ndarray | None = None


@dataclass(slots=True)
class _InferenceWindow:
    src_x0: int
    src_y0: int
    src_x1: int
    src_y1: int
    dst_x0: int
    dst_y0: int
    tile: np.ndarray
    valid_mask: np.ndarray


def _window_starts(length: int, tile_size: int, stride_px: int) -> list[int]:
    if length <= tile_size:
        return [0]
    starts = list(range(0, max(1, int(length) - int(tile_size) + 1), max(1, int(stride_px))))
    last = int(length) - int(tile_size)
    if not starts or starts[-1] != last:
        starts.append(last)
    return starts


def _reshape_flat_array(values, width: int, height: int, name: str, dtype=np.float32) -> np.ndarray:
    total = int(width) * int(height)
    array = np.asarray(values, dtype=dtype).reshape(-1)
    if int(array.size) != total:
        raise ValueError(f"{name} must have length {total}; received {array.size}.")
    return array.reshape(int(height), int(width))


def _extract_window(
    raster: np.ndarray,
    valid_mask: np.ndarray,
    *,
    x0: int,
    y0: int,
    tile_size: int,
) -> _InferenceWindow:
    height, width = raster.shape
    src_x0 = min(max(int(x0), 0), max(0, width - int(tile_size)))
    src_y0 = min(max(int(y0), 0), max(0, height - int(tile_size)))
    src_x1 = min(width, src_x0 + int(tile_size))
    src_y1 = min(height, src_y0 + int(tile_size))

    src_width = max(0, src_x1 - src_x0)
    src_height = max(0, src_y1 - src_y0)
    dst_x0 = max(0, (int(tile_size) - src_width) // 2)
    dst_y0 = max(0, (int(tile_size) - src_height) // 2)

    tile = np.zeros((int(tile_size), int(tile_size)), dtype=np.float32)
    tile_mask = np.zeros_like(tile, dtype=np.float32)
    if src_width > 0 and src_height > 0:
        dst_x1 = dst_x0 + src_width
        dst_y1 = dst_y0 + src_height
        tile[dst_y0:dst_y1, dst_x0:dst_x1] = raster[src_y0:src_y1, src_x0:src_x1]
        tile_mask[dst_y0:dst_y1, dst_x0:dst_x1] = valid_mask[src_y0:src_y1, src_x0:src_x1]

    return _InferenceWindow(
        src_x0=src_x0,
        src_y0=src_y0,
        src_x1=src_x1,
        src_y1=src_y1,
        dst_x0=dst_x0,
        dst_y0=dst_y0,
        tile=tile,
        valid_mask=tile_mask,
    )


def _encode_species_feature(
    species_id: int | None,
    feature_dim: int,
    species_features: list[float] | np.ndarray | None = None,
) -> np.ndarray:
    if int(feature_dim) <= 0:
        return np.zeros((0,), dtype=np.float32)
    provided = np.asarray(species_features, dtype=np.float32).reshape(-1) if species_features is not None else np.zeros((0,), dtype=np.float32)
    if int(provided.size) > 0:
        encoded = np.zeros((int(feature_dim),), dtype=np.float32)
        length = min(int(feature_dim), int(provided.shape[0]))
        if length > 0:
            encoded[:length] = provided[:length]
        total = float(encoded.sum())
        if total > 0.0:
            encoded /= total
        return encoded
    if species_id is None:
        return np.zeros((int(feature_dim),), dtype=np.float32)
    encoded = np.asarray(encode_species_one_hot(species_id), dtype=np.float32)
    if encoded.shape[0] == int(feature_dim):
        return encoded
    output = np.zeros((int(feature_dim),), dtype=np.float32)
    length = min(int(feature_dim), int(encoded.shape[0]))
    if length > 0:
        output[:length] = encoded[:length]
    return output


def predict_tree_center_raster(config: TreeCenterRasterPredictionConfig) -> TreeCenterRasterPredictionResult:
    model_path = resolve_model_path(config.model_name)
    checkpoint = load_checkpoint(model_path)

    width = max(1, int(config.width))
    height = max(1, int(config.height))
    tile_size = int(config.tile_size if config.tile_size is not None else checkpoint.get("tile_size", checkpoint.get("patch_size", DEFAULT_TREE_CENTER_TILE_SIZE)))
    if tile_size % 2 == 0:
        raise ValueError("tile_size must be odd.")
    stride_px = max(1, int(config.stride_px if config.stride_px is not None else max(8, tile_size // 4)))
    peak_threshold = float(config.peak_threshold if config.peak_threshold is not None else checkpoint.get("peak_threshold", DEFAULT_TREE_CENTER_PEAK_THRESHOLD))
    min_peak_distance_px = max(1, int(config.min_peak_distance_px if config.min_peak_distance_px is not None else checkpoint.get("min_peak_distance_px", DEFAULT_TREE_CENTER_MIN_PEAK_DISTANCE_PX)))
    batch_size = max(1, int(config.batch_size))

    raster = _reshape_flat_array(config.raster_values, width, height, "raster_values", dtype=np.float32)
    finite_mask = np.isfinite(raster).astype(np.float32)
    raster = np.nan_to_num(raster, nan=0.0, posinf=0.0, neginf=0.0)

    if config.valid_mask is not None and len(config.valid_mask):
        valid_mask = _reshape_flat_array(config.valid_mask, width, height, "valid_mask", dtype=np.float32)
        valid_mask = (valid_mask > 0).astype(np.float32) * finite_mask
    else:
        valid_mask = finite_mask

    if not np.any(valid_mask > 0):
        raise ValueError("valid_mask contains no usable cells.")

    if config.peak_mask is not None and len(config.peak_mask):
        peak_mask = _reshape_flat_array(config.peak_mask, width, height, "peak_mask", dtype=np.float32)
        peak_mask = (peak_mask > 0).astype(np.float32) * valid_mask
    else:
        peak_mask = valid_mask.copy()

    x_starts = _window_starts(width, tile_size, stride_px)
    y_starts = _window_starts(height, tile_size, stride_px)
    windows = []
    for y0 in y_starts:
        for x0 in x_starts:
            window = _extract_window(raster, valid_mask, x0=x0, y0=y0, tile_size=tile_size)
            if np.any(window.valid_mask > 0):
                windows.append(window)

    if not windows:
        raise ValueError("No valid inference windows could be built from the provided raster.")

    image_channels = int(checkpoint.get("image_channels", 1))
    species_feature_dim = int(checkpoint.get("species_feature_dim", 0))
    include_valid_mask = bool(checkpoint.get("include_valid_mask", False))
    output_channels = int(checkpoint.get("output_channels", 1))

    model, _ = build_tree_center_model(
        checkpoint.get("cnn_variant", "small"),
        model_architecture=checkpoint.get("model_architecture", "cnn"),
        image_channels=image_channels,
        species_feature_dim=species_feature_dim,
        include_valid_mask=include_valid_mask,
        output_channels=output_channels,
    )
    model.input_feature_keys = resolve_tree_center_input_feature_keys(
        checkpoint.get("input_feature_keys"),
        image_channels=image_channels,
        available_stack=checkpoint.get("raster_feature_stack"),
    )
    if checkpoint.get("output_species_ids") is not None or output_channels > 1:
        model.output_species_ids = resolve_tree_center_output_species_ids(checkpoint.get("output_species_ids"))
        model.output_species_labels = resolve_tree_center_output_species_labels(model.output_species_ids)
    else:
        model.output_species_ids = []
        model.output_species_labels = []
    model.load_state_dict(checkpoint["model_state_dict"])
    device = resolve_training_device()
    model = model.to(device)
    model.eval()

    species_feature = _encode_species_feature(
        config.species_id,
        species_feature_dim,
        species_features=config.species_features,
    )
    output_channels = int(getattr(model, "output_channels", output_channels))
    global_sum = np.zeros((output_channels, height, width), dtype=np.float32)
    global_weight = np.zeros((height, width), dtype=np.float32)

    with torch.no_grad():
        for start in range(0, len(windows), batch_size):
            batch_windows = windows[start:start + batch_size]
            tile_batch = np.stack([window.tile for window in batch_windows], axis=0).astype(np.float32, copy=False)
            valid_batch = np.stack([window.valid_mask for window in batch_windows], axis=0).astype(np.float32, copy=False)

            raw_tensor = torch.from_numpy(tile_batch).unsqueeze(1).to(device, non_blocking=device.type == "cuda")
            valid_tensor = torch.from_numpy(valid_batch).unsqueeze(1).to(device, non_blocking=device.type == "cuda")
            input_tensor = build_tree_center_input_tensor(
                raw_tensor,
                valid_tensor,
                image_channels=image_channels,
                feature_keys=getattr(model, "input_feature_keys", None),
            )

            species_tensor = None
            if species_feature_dim > 0:
                repeated_species = np.repeat(species_feature.reshape(1, -1), len(batch_windows), axis=0)
                species_tensor = torch.from_numpy(repeated_species).to(device, non_blocking=device.type == "cuda")

            logits = model(input_tensor, valid_mask=valid_tensor, species_features=species_tensor)
            probs = torch.sigmoid(logits).detach().cpu().numpy()
            probs = probs * valid_batch[:, None, :, :]

            for window, pred_map in zip(batch_windows, probs, strict=False):
                src_height = window.src_y1 - window.src_y0
                src_width = window.src_x1 - window.src_x0
                dst_y1 = window.dst_y0 + src_height
                dst_x1 = window.dst_x0 + src_width
                pred_crop = pred_map[:, window.dst_y0:dst_y1, window.dst_x0:dst_x1]
                mask_crop = window.valid_mask[window.dst_y0:dst_y1, window.dst_x0:dst_x1]
                global_sum[:, window.src_y0:window.src_y1, window.src_x0:window.src_x1] += pred_crop * mask_crop[None, :, :]
                global_weight[window.src_y0:window.src_y1, window.src_x0:window.src_x1] += mask_crop

    species_heatmap = np.divide(
        global_sum,
        global_weight,
        out=np.zeros_like(global_sum),
        where=global_weight[None, :, :] > 0,
    ).astype(np.float32, copy=False)
    species_heatmap *= valid_mask[None, :, :]
    heatmap = collapse_tree_center_heatmap_channels(species_heatmap)
    decode_mask = peak_mask if peak_mask is not None else valid_mask
    decode_input = heatmap * decode_mask

    origin = None
    if config.origin is not None and len(config.origin) >= 2:
        origin = (float(config.origin[0]), float(config.origin[1]))
    pixel_size = float(config.pixel_size) if config.pixel_size is not None else None

    peaks: list[dict[str, object]] = []
    decode_species_input = species_heatmap if output_channels > 1 else decode_input
    if output_channels > 1:
        decode_species_input = decode_species_input * decode_mask[None, :, :]
    for point in decode_tree_center_species_peaks(
        decode_species_input,
        peak_threshold=peak_threshold,
        min_peak_distance_px=min_peak_distance_px,
        output_species_ids=model.output_species_ids,
    ):
        x_px = float(point["x"])
        y_px = float(point["y"])
        score = float(point["score"])
        xi = int(round(x_px))
        yi = int(round(y_px))
        if xi < 0 or yi < 0 or xi >= width or yi >= height:
            continue
        if decode_mask[yi, xi] <= 0:
            continue
        payload = {
            "x_px": float(x_px),
            "y_px": float(y_px),
            "score": float(score),
            "species_id": point.get("species_id"),
            "species_label": point.get("species_label"),
            "species_probability": point.get("species_probability"),
            "species_probabilities": point.get("species_probabilities", []),
        }
        if origin is not None and pixel_size is not None:
            payload["x_map"] = float(origin[0] + ((x_px + 0.5) * pixel_size))
            payload["y_map"] = float(origin[1] - ((y_px + 0.5) * pixel_size))
        peaks.append(payload)

    return TreeCenterRasterPredictionResult(
        model_name=model_path.name,
        tile_size=tile_size,
        stride_px=stride_px,
        peak_threshold=peak_threshold,
        min_peak_distance_px=min_peak_distance_px,
        width=width,
        height=height,
        pixel_size=pixel_size,
        origin=origin,
        output_species_ids=list(getattr(model, "output_species_ids", []) or []),
        output_species_labels=list(getattr(model, "output_species_labels", []) or []),
        peaks=peaks,
        window_count=len(windows),
        heatmap=heatmap if config.return_heatmap else None,
    )
