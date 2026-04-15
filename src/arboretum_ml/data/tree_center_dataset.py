from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from arboretum_ml.config.species import encode_species_distribution, encode_species_one_hot, normalize_species_id
from arboretum_ml.data.tree_center_tile_cache import normalize_tree_center_sigma_mode


def _memmap_row_count(path: Path) -> int:
    array = np.load(path, mmap_mode="r")
    try:
        return int(array.shape[0])
    finally:
        mmap_handle = getattr(array, "_mmap", None)
        if mmap_handle is not None:
            mmap_handle.close()


class TreeCenterTileDataset(Dataset):
    def __init__(
        self,
        tile_cache_dirs: str | Path | Iterable[str | Path],
        tile_size: int,
        normalize_mode: str = "per_tile",
        position_mode: str = "refined",
        heatmap_sigma_px: float | None = None,
        heatmap_sigma_mode: str | None = None,
        heatmap_sigma_min_px: float | None = None,
        heatmap_sigma_distance_scale: float | None = None,
    ) -> None:
        if int(tile_size) % 2 == 0:
            raise ValueError("tile_size must be odd.")
        self.tile_size = int(tile_size)
        self.normalize_mode = str(normalize_mode or "per_tile").strip().lower()
        self.position_mode = str(position_mode or "refined").strip()
        self.heatmap_sigma_px = float(heatmap_sigma_px) if heatmap_sigma_px is not None else None
        self.heatmap_sigma_mode = normalize_tree_center_sigma_mode(heatmap_sigma_mode) if heatmap_sigma_mode is not None else None
        self.heatmap_sigma_min_px = float(heatmap_sigma_min_px) if heatmap_sigma_min_px is not None else None
        self.heatmap_sigma_distance_scale = float(heatmap_sigma_distance_scale) if heatmap_sigma_distance_scale is not None else None

        self.tile_cache_dirs = self._normalize_cache_dirs(tile_cache_dirs)
        self._tile_array_paths: dict[str, Path] = {}
        self._mask_array_paths: dict[str, Path] = {}
        self._heatmap_array_paths: dict[str, Path] = {}
        self._species_heatmap_array_paths: dict[str, Path] = {}
        self._tile_arrays: dict[str, np.ndarray] = {}
        self._mask_arrays: dict[str, np.ndarray] = {}
        self._heatmap_arrays: dict[str, np.ndarray] = {}
        self._species_heatmap_arrays: dict[str, np.ndarray] = {}
        self._normalized_cache_keys: set[str] = set()

        self.df = self._load_cached_samples()
        self._build_sample_views()

    def _normalize_cache_dirs(
        self,
        tile_cache_dirs: str | Path | Iterable[str | Path],
    ) -> list[Path]:
        raw_dirs = tile_cache_dirs if isinstance(tile_cache_dirs, Iterable) and not isinstance(tile_cache_dirs, (str, Path)) else [tile_cache_dirs]
        cache_dirs = [Path(path) for path in raw_dirs]
        if not cache_dirs:
            raise ValueError("At least one tile cache directory must be provided.")
        for cache_dir in cache_dirs:
            if not cache_dir.exists():
                raise FileNotFoundError(f"Tile cache directory not found: {cache_dir}")
        return cache_dirs

    def _load_cached_samples(self) -> pd.DataFrame:
        frames = []
        for cache_dir in self.tile_cache_dirs:
            manifest_path = cache_dir / "manifest.json"
            samples_path = cache_dir / "samples.csv"
            tiles_path = cache_dir / "tiles.npy"
            normalized_tiles_path = cache_dir / "tiles_per_tile_norm.npy"
            masks_path = cache_dir / "masks.npy"
            heatmaps_path = cache_dir / "heatmaps.npy"
            species_heatmaps_path = cache_dir / "species_heatmaps.npy"
            if not all(path.exists() for path in [manifest_path, samples_path, tiles_path, masks_path, heatmaps_path, species_heatmaps_path]):
                raise FileNotFoundError(f"Tile cache is incomplete: {cache_dir}")

            with manifest_path.open("r", encoding="utf-8") as file:
                manifest = json.load(file)

            manifest_tile_size = int(manifest.get("tile_size", -1))
            manifest_position_mode = str(manifest.get("position_mode", "")).strip()
            manifest_sigma = float(manifest.get("heatmap_sigma_px", -1.0))
            manifest_sigma_mode = normalize_tree_center_sigma_mode(manifest.get("heatmap_sigma_mode", "fixed"))
            manifest_sigma_min_px = float(manifest.get("heatmap_sigma_min_px", manifest_sigma))
            manifest_sigma_distance_scale = float(manifest.get("heatmap_sigma_distance_scale", 0.35))
            if manifest_tile_size != self.tile_size:
                raise ValueError(f"Tile cache {cache_dir} was built for tile_size={manifest_tile_size}, expected {self.tile_size}.")
            if manifest_position_mode != self.position_mode:
                raise ValueError(f"Tile cache {cache_dir} was built for position_mode={manifest_position_mode}, expected {self.position_mode}.")
            if self.heatmap_sigma_px is not None and abs(manifest_sigma - self.heatmap_sigma_px) > 1e-6:
                raise ValueError(f"Tile cache {cache_dir} was built for heatmap_sigma_px={manifest_sigma}, expected {self.heatmap_sigma_px}.")
            if self.heatmap_sigma_mode is not None and manifest_sigma_mode != self.heatmap_sigma_mode:
                raise ValueError(f"Tile cache {cache_dir} was built for heatmap_sigma_mode={manifest_sigma_mode}, expected {self.heatmap_sigma_mode}.")
            if self.heatmap_sigma_min_px is not None and abs(manifest_sigma_min_px - self.heatmap_sigma_min_px) > 1e-6:
                raise ValueError(f"Tile cache {cache_dir} was built for heatmap_sigma_min_px={manifest_sigma_min_px}, expected {self.heatmap_sigma_min_px}.")
            if self.heatmap_sigma_distance_scale is not None and abs(manifest_sigma_distance_scale - self.heatmap_sigma_distance_scale) > 1e-6:
                raise ValueError(f"Tile cache {cache_dir} was built for heatmap_sigma_distance_scale={manifest_sigma_distance_scale}, expected {self.heatmap_sigma_distance_scale}.")

            samples = pd.read_csv(samples_path)
            tile_rows = _memmap_row_count(tiles_path)
            heatmap_rows = _memmap_row_count(heatmaps_path)
            species_heatmap_rows = _memmap_row_count(species_heatmaps_path)
            mask_rows = _memmap_row_count(masks_path)
            if (
                len(samples) != tile_rows
                or tile_rows != heatmap_rows
                or tile_rows != mask_rows
                or tile_rows != species_heatmap_rows
            ):
                raise ValueError(f"Tile cache row mismatch for {cache_dir}.")

            cache_key = str(cache_dir.resolve())
            samples["__cache_key"] = cache_key
            samples["__cache_row"] = np.arange(len(samples), dtype=np.int64)
            frames.append(samples)
            use_normalized_tiles = self.normalize_mode == "per_tile" and normalized_tiles_path.exists()
            self._tile_array_paths[cache_key] = normalized_tiles_path if use_normalized_tiles else tiles_path
            self._mask_array_paths[cache_key] = masks_path
            self._heatmap_array_paths[cache_key] = heatmaps_path
            self._species_heatmap_array_paths[cache_key] = species_heatmaps_path
            if use_normalized_tiles:
                self._normalized_cache_keys.add(cache_key)

        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

    def _build_sample_views(self) -> None:
        self._tree_ids = self.df["tree_id"].astype(str).tolist()
        self._anchor_tree_ids = self.df.get("anchor_tree_id", self.df["tree_id"]).astype(str).tolist()
        self._anchor_x_local = self.df["anchor_x_local"].to_numpy(dtype=np.float32, copy=True) if "anchor_x_local" in self.df.columns else None
        self._anchor_y_local = self.df["anchor_y_local"].to_numpy(dtype=np.float32, copy=True) if "anchor_y_local" in self.df.columns else None
        self._plot_ids = self.df["plot_id"].astype(str).tolist()
        self._stand_ids = self.df["stand_id"].astype(str).tolist()
        self._target_points_json = self.df["target_points_json"].astype(str).tolist()
        self._target_records_json = self.df["target_records_json"].astype(str).tolist() if "target_records_json" in self.df.columns else None
        self._target_counts = self.df["target_count"].to_numpy(dtype=np.int64, copy=True) if "target_count" in self.df.columns else None
        self._valid_fractions = self.df["valid_fraction"].to_numpy(dtype=np.float32, copy=True) if "valid_fraction" in self.df.columns else None
        self._species_values = self.df["species"].tolist() if "species" in self.df.columns else None
        self._anchor_species_values = self.df["anchor_species"].tolist() if "anchor_species" in self.df.columns else None
        self._tile_species_feature_json = self.df["tile_species_feature_json"].astype(str).tolist() if "tile_species_feature_json" in self.df.columns else None
        self._tile_species_summary = self.df["tile_species_summary"].astype(str).tolist() if "tile_species_summary" in self.df.columns else None
        self.has_species_context = self._tile_species_feature_json is not None or self._species_values is not None
        self._cache_keys = self.df["__cache_key"].astype(str).tolist()
        self._cache_rows = self.df["__cache_row"].to_numpy(dtype=np.int64, copy=True)
        self._processed_names = self.df["source_processed_name"].astype(str).tolist() if "source_processed_name" in self.df.columns else None

    def __len__(self) -> int:
        return len(self.df)

    def close(self) -> None:
        for tile_array in self._tile_arrays.values():
            mmap_handle = getattr(tile_array, "_mmap", None)
            if mmap_handle is not None:
                mmap_handle.close()
        for mask_array in self._mask_arrays.values():
            mmap_handle = getattr(mask_array, "_mmap", None)
            if mmap_handle is not None:
                mmap_handle.close()
        for heatmap_array in self._heatmap_arrays.values():
            mmap_handle = getattr(heatmap_array, "_mmap", None)
            if mmap_handle is not None:
                mmap_handle.close()
        for species_heatmap_array in self._species_heatmap_arrays.values():
            mmap_handle = getattr(species_heatmap_array, "_mmap", None)
            if mmap_handle is not None:
                mmap_handle.close()
        self._tile_arrays.clear()
        self._mask_arrays.clear()
        self._heatmap_arrays.clear()
        self._species_heatmap_arrays.clear()

    def _load_tile(self, cache_key: str, row_idx: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if cache_key not in self._tile_arrays:
            self._tile_arrays[cache_key] = np.load(self._tile_array_paths[cache_key], mmap_mode="r")
        if cache_key not in self._mask_arrays:
            self._mask_arrays[cache_key] = np.load(self._mask_array_paths[cache_key], mmap_mode="r")
        if cache_key not in self._heatmap_arrays:
            self._heatmap_arrays[cache_key] = np.load(self._heatmap_array_paths[cache_key], mmap_mode="r")
        if cache_key not in self._species_heatmap_arrays:
            self._species_heatmap_arrays[cache_key] = np.load(self._species_heatmap_array_paths[cache_key], mmap_mode="r")
        tile = np.asarray(self._tile_arrays[cache_key][row_idx], dtype=np.float32).copy()
        valid_mask = np.asarray(self._mask_arrays[cache_key][row_idx], dtype=np.float32).copy()
        heatmap = np.asarray(self._heatmap_arrays[cache_key][row_idx], dtype=np.float32).copy()
        species_heatmap = np.asarray(self._species_heatmap_arrays[cache_key][row_idx], dtype=np.float32).copy()
        return tile, valid_mask, heatmap, species_heatmap

    def get_target_points(self, idx: int) -> list[tuple[float, float]]:
        raw_value = self._target_points_json[idx]
        try:
            payload = json.loads(raw_value)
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

    def get_target_records(self, idx: int) -> list[dict[str, object]]:
        if self._target_records_json is None:
            return [
                {"x": float(x_value), "y": float(y_value), "species": None}
                for x_value, y_value in self.get_target_points(idx)
            ]
        raw_value = self._target_records_json[idx]
        try:
            payload = json.loads(raw_value)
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

    def __getitem__(self, idx: int) -> dict[str, object]:
        cache_key = self._cache_keys[idx]
        row_idx = int(self._cache_rows[idx])
        tile, valid_mask, heatmap, species_heatmap = self._load_tile(cache_key, row_idx)

        sample: dict[str, object] = {
            "image": torch.from_numpy(tile).unsqueeze(0).float(),
            "valid_mask": torch.from_numpy(valid_mask).unsqueeze(0).float(),
            "heatmap": torch.from_numpy(heatmap).unsqueeze(0).float(),
            "species_heatmap": torch.from_numpy(species_heatmap).float(),
            "tree_id": self._tree_ids[idx],
            "anchor_tree_id": self._anchor_tree_ids[idx],
            "plot_id": self._plot_ids[idx],
            "stand_id": self._stand_ids[idx],
            "target_points_json": self._target_points_json[idx],
            "target_count": int(self._target_counts[idx]) if self._target_counts is not None else len(self.get_target_points(idx)),
        }
        if self._target_records_json is not None:
            sample["target_records_json"] = self._target_records_json[idx]
        if self._anchor_x_local is not None:
            sample["anchor_x_local"] = float(self._anchor_x_local[idx])
        if self._anchor_y_local is not None:
            sample["anchor_y_local"] = float(self._anchor_y_local[idx])
        if self._valid_fractions is not None:
            sample["valid_fraction"] = float(self._valid_fractions[idx])
        if self._processed_names is not None:
            sample["processed_name"] = self._processed_names[idx]
        if self._tile_species_feature_json is not None:
            try:
                species_feature = np.asarray(json.loads(self._tile_species_feature_json[idx]), dtype=np.float32)
            except (TypeError, ValueError, json.JSONDecodeError):
                species_feature = np.asarray(encode_species_distribution([]), dtype=np.float32)
            sample["species_feature"] = torch.from_numpy(species_feature).float()
        elif self._species_values is not None:
            species_id = normalize_species_id(self._species_values[idx])
            sample["species_feature"] = torch.tensor(encode_species_one_hot(species_id), dtype=torch.float32)
            sample["species"] = species_id if species_id is not None else self._species_values[idx]
        if self._anchor_species_values is not None:
            anchor_species = normalize_species_id(self._anchor_species_values[idx])
            sample["anchor_species"] = anchor_species
        if self._tile_species_summary is not None:
            sample["species_summary"] = self._tile_species_summary[idx]
        return sample

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
