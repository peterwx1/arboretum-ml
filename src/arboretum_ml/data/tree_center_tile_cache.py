from __future__ import annotations

import gc
import json
import os
import shutil
import stat
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import rasterio

from arboretum_ml.config.species import (
    count_species_contexts,
    encode_species_distribution,
    list_model_output_species_ids,
    normalize_species_id,
    species_to_model_output_index,
)
from arboretum_ml.data.dbh_dataset import read_index_frames, resolve_position_columns
from arboretum_ml.data.raster_representations import normalize_raster
from arboretum_ml.paths import PROCESSED_DIR


ProgressCallback = Callable[[str], None]
TREE_CENTER_TILE_CACHE_VERSION = 6
TREE_CENTER_DATA_REPRESENTATION_KEY = "multi_tree_tile_heatmap_v1"
TREE_CENTER_SIGMA_MODES = ("fixed", "dynamic")


@dataclass(slots=True)
class TreeCenterTileCacheInfo:
    processed_name: str
    data_representation: str
    index_csv: Path
    cache_dir: Path
    manifest_path: Path
    samples_path: Path
    tiles_path: Path
    normalized_tiles_path: Path
    masks_path: Path
    heatmaps_path: Path
    species_heatmaps_path: Path
    tile_size: int
    position_mode: str
    heatmap_sigma_px: float
    heatmap_sigma_mode: str
    heatmap_sigma_min_px: float
    heatmap_sigma_distance_scale: float
    row_count: int
    reused: bool


def _emit(progress: ProgressCallback | None, message: str) -> None:
    if progress is not None:
        progress(message)


def _on_rmtree_error(func, path, exc_info) -> None:
    try:
        os.chmod(path, stat.S_IWRITE)
    except OSError:
        pass
    func(path)


def _remove_tree_with_retries(path: Path, attempts: int = 6, delay_seconds: float = 0.25) -> None:
    if not path.exists():
        return
    last_error: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            shutil.rmtree(path, onerror=_on_rmtree_error)
            return
        except FileNotFoundError:
            return
        except OSError as exc:
            last_error = exc
            if attempt == attempts:
                break
            gc.collect()
            time.sleep(delay_seconds * attempt)
    if last_error is not None:
        raise last_error


def _ensure_clean_cache_dir(cache_dir: Path) -> None:
    if cache_dir.exists():
        _remove_tree_with_retries(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)


def _save_array(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_name(f"~{os.getpid():x}{path.suffix}")
    if temp_path.exists():
        temp_path.unlink()
    with temp_path.open("wb") as handle:
        np.save(handle, np.asarray(array, dtype=np.float32))
    temp_path.replace(path)


def _format_float_token(value: float) -> str:
    token = f"{float(value):.2f}".rstrip("0").rstrip(".")
    return token.replace(".", "p") or "0"


def normalize_tree_center_sigma_mode(value: str | None) -> str:
    normalized = str(value or "fixed").strip().lower()
    if normalized not in TREE_CENTER_SIGMA_MODES:
        raise ValueError(f"heatmap_sigma_mode must be one of: {', '.join(TREE_CENTER_SIGMA_MODES)}.")
    return normalized


def build_tree_center_tile_cache_dir(
    index_path: str | Path,
    tile_size: int,
    position_mode: str,
    heatmap_sigma_px: float,
    heatmap_sigma_mode: str = "fixed",
    heatmap_sigma_min_px: float = 0.8,
    heatmap_sigma_distance_scale: float = 0.35,
) -> Path:
    resolved_index_path = Path(index_path)
    cache_root = resolved_index_path.parent / "patch_cache" / TREE_CENTER_DATA_REPRESENTATION_KEY
    sigma_mode = normalize_tree_center_sigma_mode(heatmap_sigma_mode)
    sigma_token = f"__sigma{sigma_mode}{_format_float_token(heatmap_sigma_px)}"
    if sigma_mode == "dynamic":
        sigma_token += (
            f"__sigmamin{_format_float_token(heatmap_sigma_min_px)}"
            f"__sigmascale{_format_float_token(heatmap_sigma_distance_scale)}"
        )
    cache_name = (
        f"{resolved_index_path.stem}__ts{int(tile_size)}__{position_mode}"
        f"{sigma_token}__tile_heatmap"
    )
    return cache_root / cache_name


def _load_tree_center_frame(
    index_csv: str | Path,
    position_mode: str,
) -> tuple[pd.DataFrame, str, str]:
    df = read_index_frames([index_csv])
    x_col, y_col = resolve_position_columns(df, position_mode)
    required_columns = ["tree_id", "plot_id", "stand_id", "chm_path", x_col, y_col]
    missing = [column for column in required_columns if column not in df.columns]
    if missing:
        raise ValueError(f"Index CSV is missing required columns: {missing}")

    prepared = df.copy()
    prepared[x_col] = pd.to_numeric(prepared[x_col], errors="coerce")
    prepared[y_col] = pd.to_numeric(prepared[y_col], errors="coerce")
    prepared = prepared.dropna(subset=[x_col, y_col, "chm_path"]).reset_index(drop=True)
    if prepared.empty:
        raise ValueError("Index CSV is empty after filtering invalid tree-center coordinates.")
    return prepared, x_col, y_col


def _resolve_point_sigmas(
    points: list[tuple[float, float]],
    *,
    heatmap_sigma_px: float,
    heatmap_sigma_mode: str,
    heatmap_sigma_min_px: float,
    heatmap_sigma_distance_scale: float,
) -> list[float]:
    if not points:
        return []
    base_sigma = max(float(heatmap_sigma_px), 1e-3)
    sigma_mode = normalize_tree_center_sigma_mode(heatmap_sigma_mode)
    if sigma_mode == "fixed" or len(points) <= 1:
        return [base_sigma] * len(points)

    minimum_sigma = min(base_sigma, max(float(heatmap_sigma_min_px), 1e-3))
    distance_scale = max(float(heatmap_sigma_distance_scale), 1e-3)
    coords = np.asarray(points, dtype=np.float32)
    delta = coords[:, None, :] - coords[None, :, :]
    distance_matrix = np.sqrt(np.sum(delta * delta, axis=2, dtype=np.float32), dtype=np.float32)
    np.fill_diagonal(distance_matrix, np.inf)
    nearest_distances = np.min(distance_matrix, axis=1)

    sigmas: list[float] = []
    for nearest_distance in nearest_distances.tolist():
        if not np.isfinite(nearest_distance):
            sigmas.append(base_sigma)
            continue
        adaptive_sigma = max(minimum_sigma, float(nearest_distance) * distance_scale)
        sigmas.append(min(base_sigma, adaptive_sigma))
    return sigmas


def _build_heatmap(
    points: list[tuple[float, float]],
    tile_size: int,
    heatmap_sigma_px: float,
    *,
    point_sigmas: list[float] | None = None,
) -> np.ndarray:
    heatmap = np.zeros((tile_size, tile_size), dtype=np.float32)
    if not points:
        return heatmap

    yy, xx = np.mgrid[0:tile_size, 0:tile_size]
    sigma_values = point_sigmas or [float(heatmap_sigma_px)] * len(points)
    for (x_px, y_px), sigma_value in zip(points, sigma_values, strict=False):
        sigma_sq = max(float(sigma_value), 1e-3) ** 2
        distance_sq = ((xx - float(x_px)) ** 2) + ((yy - float(y_px)) ** 2)
        heatmap = np.maximum(heatmap, np.exp(-distance_sq / (2.0 * sigma_sq)).astype(np.float32))
    return np.clip(heatmap, 0.0, 1.0).astype(np.float32, copy=False)


def build_tree_center_species_heatmaps(
    target_records: list[dict[str, object]],
    tile_size: int,
    heatmap_sigma_px: float,
    *,
    include_other: bool = True,
) -> np.ndarray:
    output_species_ids = list_model_output_species_ids(include_other=include_other)
    channel_points: list[list[tuple[float, float]]] = [[] for _ in output_species_ids]
    channel_sigmas: list[list[float]] = [[] for _ in output_species_ids]
    for record in target_records:
        channel_index = species_to_model_output_index(record.get("species"), include_other=include_other)
        if channel_index is None:
            continue
        try:
            x_px = float(record.get("x"))
            y_px = float(record.get("y"))
        except (TypeError, ValueError):
            continue
        channel_points[channel_index].append((x_px, y_px))
        try:
            sigma_px = float(record.get("sigma_px", heatmap_sigma_px))
        except (TypeError, ValueError):
            sigma_px = float(heatmap_sigma_px)
        channel_sigmas[channel_index].append(sigma_px)

    return np.stack(
        [
            _build_heatmap(
                points,
                tile_size=int(tile_size),
                heatmap_sigma_px=float(heatmap_sigma_px),
                point_sigmas=channel_sigmas[channel_index],
            )
            for channel_index, points in enumerate(channel_points)
        ],
        axis=0,
    ).astype(np.float32, copy=False)


def _extract_bounded_tile(
    arr: np.ndarray,
    x_px: float,
    y_px: float,
    tile_size: int,
) -> tuple[np.ndarray, np.ndarray, int, int, int, int, int, int]:
    if int(tile_size) % 2 == 0:
        raise ValueError("tile_size must be odd.")

    height, width = arr.shape[:2]
    cx = int(round(float(x_px)))
    cy = int(round(float(y_px)))
    half = int(tile_size) // 2

    if width <= int(tile_size):
        src_x0 = 0
        src_x1 = width
        dst_x0 = max(0, (int(tile_size) - width) // 2)
    else:
        src_x0 = min(max(cx - half, 0), width - int(tile_size))
        src_x1 = src_x0 + int(tile_size)
        dst_x0 = 0

    if height <= int(tile_size):
        src_y0 = 0
        src_y1 = height
        dst_y0 = max(0, (int(tile_size) - height) // 2)
    else:
        src_y0 = min(max(cy - half, 0), height - int(tile_size))
        src_y1 = src_y0 + int(tile_size)
        dst_y0 = 0

    tile = np.zeros((int(tile_size), int(tile_size)), dtype=np.float32)
    valid_mask = np.zeros_like(tile, dtype=np.float32)
    src_height = max(0, int(src_y1 - src_y0))
    src_width = max(0, int(src_x1 - src_x0))
    dst_y1 = dst_y0 + src_height
    dst_x1 = dst_x0 + src_width
    if src_height > 0 and src_width > 0:
        tile[dst_y0:dst_y1, dst_x0:dst_x1] = arr[src_y0:src_y1, src_x0:src_x1]
        valid_mask[dst_y0:dst_y1, dst_x0:dst_x1] = 1.0

    anchor_x_local = int(cx - src_x0 + dst_x0)
    anchor_y_local = int(cy - src_y0 + dst_y0)
    return tile, valid_mask, src_x0, src_y0, dst_x0, dst_y0, anchor_x_local, anchor_y_local


def _select_tile_rows(
    group: pd.DataFrame,
    x_col: str,
    y_col: str,
    src_x0: int,
    src_y0: int,
    dst_x0: int,
    dst_y0: int,
    tile_size: int,
) -> pd.DataFrame:
    x_values = group[x_col].to_numpy(dtype=np.float32, copy=False)
    y_values = group[y_col].to_numpy(dtype=np.float32, copy=False)
    mask = (
        (x_values >= float(src_x0))
        & (x_values < float(src_x0 + int(tile_size)))
        & (y_values >= float(src_y0))
        & (y_values < float(src_y0 + int(tile_size)))
    )
    selected = group.loc[mask].copy()
    if selected.empty:
        return selected
    selected["tile_x"] = selected[x_col].astype(np.float32) - float(src_x0) + float(dst_x0)
    selected["tile_y"] = selected[y_col].astype(np.float32) - float(src_y0) + float(dst_y0)
    selected = selected[
        selected["tile_x"].between(0.0, float(tile_size) - 1e-6)
        & selected["tile_y"].between(0.0, float(tile_size) - 1e-6)
    ].reset_index(drop=True)
    return selected


def _choose_representative_tile_row(selected: pd.DataFrame, tile_size: int) -> pd.Series:
    if selected.empty:
        raise ValueError("Cannot choose a representative row from an empty tile selection.")
    if {"tile_x", "tile_y"}.issubset(selected.columns):
        center = float(int(tile_size) // 2)
        distances = ((selected["tile_x"].astype(float) - center) ** 2) + ((selected["tile_y"].astype(float) - center) ** 2)
        return selected.loc[int(distances.idxmin())]
    return selected.iloc[0]


def _write_normalized_tiles(tiles: np.ndarray, masks: np.ndarray) -> np.ndarray:
    normalized_tiles = np.empty_like(tiles, dtype=np.float32)
    for idx in range(tiles.shape[0]):
        normalized_tiles[idx] = normalize_raster(tiles[idx], valid_mask=masks[idx])
    return normalized_tiles


def _manifest_matches(
    manifest: dict,
    index_path: Path,
    cache_dir: Path,
    tile_size: int,
    position_mode: str,
    heatmap_sigma_px: float,
    heatmap_sigma_mode: str,
    heatmap_sigma_min_px: float,
    heatmap_sigma_distance_scale: float,
) -> bool:
    required_files = [
        cache_dir / "manifest.json",
        cache_dir / "samples.csv",
        cache_dir / "tiles.npy",
        cache_dir / "tiles_per_tile_norm.npy",
        cache_dir / "masks.npy",
        cache_dir / "heatmaps.npy",
        cache_dir / "species_heatmaps.npy",
    ]
    if not all(path.exists() for path in required_files):
        return False
    if int(manifest.get("version", -1)) != TREE_CENTER_TILE_CACHE_VERSION:
        return False
    if Path(str(manifest.get("index_csv", ""))) != index_path:
        return False
    if int(manifest.get("tile_size", -1)) != int(tile_size):
        return False
    if str(manifest.get("position_mode", "")).strip() != str(position_mode).strip():
        return False
    if abs(float(manifest.get("heatmap_sigma_px", -1.0)) - float(heatmap_sigma_px)) > 1e-6:
        return False
    if str(manifest.get("heatmap_sigma_mode", "")).strip().lower() != normalize_tree_center_sigma_mode(heatmap_sigma_mode):
        return False
    if abs(float(manifest.get("heatmap_sigma_min_px", -1.0)) - float(heatmap_sigma_min_px)) > 1e-6:
        return False
    if abs(float(manifest.get("heatmap_sigma_distance_scale", -1.0)) - float(heatmap_sigma_distance_scale)) > 1e-6:
        return False
    if str(manifest.get("data_representation", "")).strip() != TREE_CENTER_DATA_REPRESENTATION_KEY:
        return False

    index_stats = index_path.stat()
    if int(manifest.get("index_csv_size", -1)) != int(index_stats.st_size):
        return False
    if int(manifest.get("index_csv_mtime_ns", -1)) != int(index_stats.st_mtime_ns):
        return False
    return True


def prepare_tree_center_tile_cache(
    index_path: str | Path,
    tile_size: int,
    position_mode: str,
    heatmap_sigma_px: float,
    heatmap_sigma_mode: str = "fixed",
    heatmap_sigma_min_px: float = 0.8,
    heatmap_sigma_distance_scale: float = 0.35,
    force: bool = False,
    progress: ProgressCallback | None = None,
) -> TreeCenterTileCacheInfo:
    resolved_index_path = Path(index_path)
    if not resolved_index_path.exists():
        raise FileNotFoundError(f"Missing index CSV: {resolved_index_path}")
    if int(tile_size) % 2 == 0:
        raise ValueError("tile_size must be odd.")
    sigma_mode = normalize_tree_center_sigma_mode(heatmap_sigma_mode)
    sigma_min_px = min(max(float(heatmap_sigma_min_px), 1e-3), max(float(heatmap_sigma_px), 1e-3))
    sigma_distance_scale = max(float(heatmap_sigma_distance_scale), 1e-3)

    cache_dir = build_tree_center_tile_cache_dir(
        index_path=resolved_index_path,
        tile_size=tile_size,
        position_mode=position_mode,
        heatmap_sigma_px=heatmap_sigma_px,
        heatmap_sigma_mode=sigma_mode,
        heatmap_sigma_min_px=sigma_min_px,
        heatmap_sigma_distance_scale=sigma_distance_scale,
    )
    manifest_path = cache_dir / "manifest.json"
    samples_path = cache_dir / "samples.csv"
    tiles_path = cache_dir / "tiles.npy"
    normalized_tiles_path = cache_dir / "tiles_per_tile_norm.npy"
    masks_path = cache_dir / "masks.npy"
    heatmaps_path = cache_dir / "heatmaps.npy"
    species_heatmaps_path = cache_dir / "species_heatmaps.npy"

    if not force and manifest_path.exists():
        with manifest_path.open("r", encoding="utf-8") as file:
            manifest = json.load(file)
        if _manifest_matches(
            manifest=manifest,
            index_path=resolved_index_path,
            cache_dir=cache_dir,
            tile_size=tile_size,
            position_mode=position_mode,
            heatmap_sigma_px=heatmap_sigma_px,
            heatmap_sigma_mode=sigma_mode,
            heatmap_sigma_min_px=sigma_min_px,
            heatmap_sigma_distance_scale=sigma_distance_scale,
        ):
            row_count = int(manifest.get("row_count", 0))
            _emit(progress, f"Tile cache: reusing {cache_dir.name} ({row_count} rows)")
            return TreeCenterTileCacheInfo(
                processed_name=resolved_index_path.parent.name,
                data_representation=TREE_CENTER_DATA_REPRESENTATION_KEY,
                index_csv=resolved_index_path,
                cache_dir=cache_dir,
                manifest_path=manifest_path,
                samples_path=samples_path,
                tiles_path=tiles_path,
                normalized_tiles_path=normalized_tiles_path,
                masks_path=masks_path,
                heatmaps_path=heatmaps_path,
                species_heatmaps_path=species_heatmaps_path,
                tile_size=int(tile_size),
                position_mode=position_mode,
                heatmap_sigma_px=float(heatmap_sigma_px),
                heatmap_sigma_mode=sigma_mode,
                heatmap_sigma_min_px=sigma_min_px,
                heatmap_sigma_distance_scale=sigma_distance_scale,
                row_count=row_count,
                reused=True,
            )

    df, x_col, y_col = _load_tree_center_frame(resolved_index_path, position_mode)
    if cache_dir.exists():
        _emit(progress, f"Tile cache: clearing stale cache directory {cache_dir.name}")
    _ensure_clean_cache_dir(cache_dir)

    _emit(progress, f"Tile cache: building {cache_dir.name} ({len(df)} anchors)")

    grouped = {key: frame.reset_index(drop=True) for key, frame in df.groupby("chm_path", sort=False)}
    raster_cache: dict[str, np.ndarray] = {}
    tile_records: list[np.ndarray] = []
    mask_records: list[np.ndarray] = []
    heatmap_records: list[np.ndarray] = []
    species_heatmap_records: list[np.ndarray] = []
    sample_rows: list[dict[str, object]] = []
    seen_windows: set[tuple[str, int, int, int, int]] = set()

    for _, row in df.iterrows():
        chm_path = str(row["chm_path"])
        if chm_path not in raster_cache:
            with rasterio.open(chm_path) as ds:
                raster_cache[chm_path] = ds.read(1).astype(np.float32)
        center_x = float(row[x_col])
        center_y = float(row[y_col])
        tile, valid_mask, src_x0, src_y0, dst_x0, dst_y0, anchor_x_local, anchor_y_local = _extract_bounded_tile(
            arr=raster_cache[chm_path],
            x_px=center_x,
            y_px=center_y,
            tile_size=int(tile_size),
        )
        source_width = int(np.count_nonzero(valid_mask.sum(axis=0)))
        source_height = int(np.count_nonzero(valid_mask.sum(axis=1)))
        window_key = (chm_path, int(src_x0), int(src_y0), source_width, source_height)
        if window_key in seen_windows:
            continue
        seen_windows.add(window_key)
        selected_rows = _select_tile_rows(
            group=grouped[chm_path],
            x_col=x_col,
            y_col=y_col,
            src_x0=src_x0,
            src_y0=src_y0,
            dst_x0=dst_x0,
            dst_y0=dst_y0,
            tile_size=int(tile_size),
        )
        target_points = list(
            zip(
                selected_rows["tile_x"].astype(float).tolist(),
                selected_rows["tile_y"].astype(float).tolist(),
                strict=False,
            )
        )
        target_sigmas = _resolve_point_sigmas(
            target_points,
            heatmap_sigma_px=float(heatmap_sigma_px),
            heatmap_sigma_mode=sigma_mode,
            heatmap_sigma_min_px=sigma_min_px,
            heatmap_sigma_distance_scale=sigma_distance_scale,
        )
        target_records = [
            {
                "x": float(tile_x),
                "y": float(tile_y),
                "species": normalize_species_id(species_value),
                "sigma_px": float(target_sigma),
            }
            for tile_x, tile_y, species_value, target_sigma in zip(
                selected_rows["tile_x"].astype(float).tolist(),
                selected_rows["tile_y"].astype(float).tolist(),
                selected_rows["species"].tolist() if "species" in selected_rows.columns else [None] * len(selected_rows),
                target_sigmas,
                strict=False,
            )
        ]
        heatmap = _build_heatmap(
            target_points,
            tile_size=int(tile_size),
            heatmap_sigma_px=float(heatmap_sigma_px),
            point_sigmas=target_sigmas,
        )
        species_heatmap = build_tree_center_species_heatmaps(
            target_records,
            tile_size=int(tile_size),
            heatmap_sigma_px=float(heatmap_sigma_px),
        )
        representative_row = _choose_representative_tile_row(selected_rows, int(tile_size))

        tile_records.append(tile)
        mask_records.append(valid_mask)
        heatmap_records.append(heatmap)
        species_heatmap_records.append(species_heatmap)

        row_payload = representative_row.to_dict()
        row_payload["anchor_tree_id"] = str(representative_row.get("tree_id", row["tree_id"]))
        row_payload["anchor_tree_ids_json"] = json.dumps(selected_rows["tree_id"].astype(str).tolist())
        row_payload["anchor_tree_count"] = int(len(selected_rows))
        row_payload["anchor_x_local"] = float(representative_row.get("tile_x", anchor_x_local))
        row_payload["anchor_y_local"] = float(representative_row.get("tile_y", anchor_y_local))
        row_payload["valid_fraction"] = float(np.mean(valid_mask))
        row_payload["target_points_json"] = json.dumps(target_points)
        row_payload["target_records_json"] = json.dumps(target_records)
        row_payload["target_sigma_px_json"] = json.dumps([float(value) for value in target_sigmas])
        row_payload["target_count"] = len(target_points)
        if "species" in row_payload:
            row_payload["anchor_species"] = normalize_species_id(row_payload.get("species"))
        if "species" in selected_rows.columns:
            tile_species = selected_rows["species"].tolist()
            species_counts = count_species_contexts(tile_species)
            nonzero_counts = [f"{label}={count}" for label, count in species_counts.items() if int(count) > 0]
            row_payload["tile_species_counts_json"] = json.dumps(species_counts)
            row_payload["tile_species_feature_json"] = json.dumps(encode_species_distribution(tile_species))
            row_payload["tile_species_summary"] = ", ".join(nonzero_counts) if nonzero_counts else "Unknown"
        sample_rows.append(row_payload)

    if not tile_records:
        raise ValueError("Tree-center tile cache finished without any unique tile windows.")

    tiles = np.stack(tile_records, axis=0).astype(np.float32, copy=False)
    masks = np.stack(mask_records, axis=0).astype(np.float32, copy=False)
    heatmaps = np.stack(heatmap_records, axis=0).astype(np.float32, copy=False)
    species_heatmaps = np.stack(species_heatmap_records, axis=0).astype(np.float32, copy=False)
    normalized_tiles = _write_normalized_tiles(tiles, masks)
    sample_frame = pd.DataFrame(sample_rows)

    if len(sample_frame) != len(df):
        _emit(progress, f"Tile cache: collapsed {len(df)} anchors into {len(sample_frame)} unique windows")

    _save_array(tiles_path, tiles)
    _save_array(normalized_tiles_path, normalized_tiles)
    _save_array(masks_path, masks)
    _save_array(heatmaps_path, heatmaps)
    _save_array(species_heatmaps_path, species_heatmaps)
    sample_frame.to_csv(samples_path, index=False)

    index_stats = resolved_index_path.stat()
    manifest = {
        "version": TREE_CENTER_TILE_CACHE_VERSION,
        "cache_kind": "tree_center_tile_heatmap",
        "processed_name": resolved_index_path.parent.name,
        "data_representation": TREE_CENTER_DATA_REPRESENTATION_KEY,
        "index_csv": str(resolved_index_path),
        "index_csv_name": resolved_index_path.name,
        "index_csv_size": index_stats.st_size,
        "index_csv_mtime_ns": index_stats.st_mtime_ns,
        "tile_size": int(tile_size),
        "position_mode": str(position_mode),
        "heatmap_sigma_px": float(heatmap_sigma_px),
        "heatmap_sigma_mode": sigma_mode,
        "heatmap_sigma_min_px": sigma_min_px,
        "heatmap_sigma_distance_scale": sigma_distance_scale,
        "output_species_ids": list_model_output_species_ids(include_other=True),
        "row_count": int(len(sample_frame)),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    with manifest_path.open("w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=2)

    _emit(progress, f"Tile cache: saved {tiles_path}")

    return TreeCenterTileCacheInfo(
        processed_name=resolved_index_path.parent.name,
        data_representation=TREE_CENTER_DATA_REPRESENTATION_KEY,
        index_csv=resolved_index_path,
        cache_dir=cache_dir,
        manifest_path=manifest_path,
        samples_path=samples_path,
        tiles_path=tiles_path,
        normalized_tiles_path=normalized_tiles_path,
        masks_path=masks_path,
        heatmaps_path=heatmaps_path,
        species_heatmaps_path=species_heatmaps_path,
        tile_size=int(tile_size),
        position_mode=position_mode,
        heatmap_sigma_px=float(heatmap_sigma_px),
        heatmap_sigma_mode=sigma_mode,
        heatmap_sigma_min_px=sigma_min_px,
        heatmap_sigma_distance_scale=sigma_distance_scale,
        row_count=len(sample_frame),
        reused=False,
    )


def list_tree_center_tile_cache_names() -> list[str]:
    names: list[str] = []
    if not PROCESSED_DIR.exists():
        return names
    for processed_dir in sorted(path for path in PROCESSED_DIR.iterdir() if path.is_dir()):
        cache_root = processed_dir / "patch_cache" / TREE_CENTER_DATA_REPRESENTATION_KEY
        if not cache_root.exists():
            continue
        for cache_dir in sorted(path for path in cache_root.iterdir() if path.is_dir()):
            if (cache_dir / "manifest.json").exists():
                names.append(f"{processed_dir.name}/{TREE_CENTER_DATA_REPRESENTATION_KEY}/{cache_dir.name}")
    return names
