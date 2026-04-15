from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import rasterio
import torch
from torch.utils.data import Dataset

from arboretum_ml.config.species import encode_species_one_hot, normalize_species_id


def _memmap_row_count(path: Path) -> int:
    array = np.load(path, mmap_mode="r")
    try:
        return int(array.shape[0])
    finally:
        mmap_handle = getattr(array, "_mmap", None)
        if mmap_handle is not None:
            mmap_handle.close()
from arboretum_ml.data.raster_representations import normalize_raster


def normalize_index_paths(
    index_csv: str | Path | Iterable[str | Path],
) -> list[Path]:
    raw_index_paths = index_csv if isinstance(index_csv, Iterable) and not isinstance(index_csv, (str, Path)) else [index_csv]
    index_paths = [Path(path) for path in raw_index_paths]
    if not index_paths:
        raise ValueError("At least one index CSV must be provided.")
    for path in index_paths:
        if not path.exists():
            raise FileNotFoundError(f"Index CSV not found: {path}")
    return index_paths


def read_index_frames(index_paths: Iterable[str | Path]) -> pd.DataFrame:
    frames = []
    for raw_path in normalize_index_paths(index_paths):
        path = Path(raw_path)
        frame = pd.read_csv(path)
        processed_name = path.parent.name
        frame["source_processed_name"] = processed_name
        if "plot_id" in frame.columns:
            frame["dataset_plot_key"] = frame["source_processed_name"].astype(str) + "::" + frame["plot_id"].astype(str)
        else:
            frame["dataset_plot_key"] = frame["source_processed_name"].astype(str)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def resolve_position_columns(df: pd.DataFrame, position_mode: str) -> tuple[str, str]:
    if position_mode == "original":
        return "x_px", "y_px"
    if position_mode == "refined":
        if "x_px_refined" in df.columns and "y_px_refined" in df.columns:
            return "x_px_refined", "y_px_refined"
        return "x_px", "y_px"
    raise ValueError("position_mode must be 'original' or 'refined'.")


def prepare_sample_frame(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    target_column: str = "dbh_cm",
    include_height: bool = False,
) -> pd.DataFrame:
    required_columns = [
        "tree_id",
        "plot_id",
        "stand_id",
        x_col,
        y_col,
        "chm_path",
        target_column,
    ]
    missing = [column for column in required_columns if column not in df.columns]
    if missing:
        raise ValueError(f"Index CSV is missing required columns: {missing}")

    prepared = df.copy()
    prepared[x_col] = pd.to_numeric(prepared[x_col], errors="coerce")
    prepared[y_col] = pd.to_numeric(prepared[y_col], errors="coerce")
    prepared[target_column] = pd.to_numeric(prepared[target_column], errors="coerce")

    drop_columns = [x_col, y_col, target_column, "chm_path"]
    if include_height:
        if "height_m" not in prepared.columns:
            raise ValueError("Index CSV is missing required column: height_m")
        prepared["height_m"] = pd.to_numeric(prepared["height_m"], errors="coerce")
        drop_columns.append("height_m")

    return prepared.dropna(subset=drop_columns).reset_index(drop=True)


def load_dbh_index_frame(
    index_csv: str | Path | Iterable[str | Path],
    target_column: str = "dbh_cm",
    include_height: bool = False,
    position_mode: str = "refined",
) -> tuple[pd.DataFrame, str, str]:
    df = read_index_frames(index_csv)
    x_col, y_col = resolve_position_columns(df, position_mode)
    prepared = prepare_sample_frame(
        df=df,
        x_col=x_col,
        y_col=y_col,
        target_column=target_column,
        include_height=include_height,
    )
    return prepared, x_col, y_col


def extract_patch(arr: np.ndarray, x_px: float, y_px: float, patch_size: int) -> np.ndarray:
    if patch_size % 2 == 0:
        raise ValueError("patch_size must be odd.")

    half = patch_size // 2
    cx = int(round(x_px))
    cy = int(round(y_px))

    y0 = cy - half
    y1 = cy + half + 1
    x0 = cx - half
    x1 = cx + half + 1

    patch = np.zeros((patch_size, patch_size), dtype=np.float32)

    src_y0 = max(y0, 0)
    src_y1 = min(y1, arr.shape[0])
    src_x0 = max(x0, 0)
    src_x1 = min(x1, arr.shape[1])

    dst_y0 = src_y0 - y0
    dst_y1 = dst_y0 + (src_y1 - src_y0)
    dst_x0 = src_x0 - x0
    dst_x1 = dst_x0 + (src_x1 - src_x0)

    patch[dst_y0:dst_y1, dst_x0:dst_x1] = arr[src_y0:src_y1, src_x0:src_x1]
    return patch


def normalize_patch(patch: np.ndarray, normalize_mode: str) -> np.ndarray:
    if normalize_mode == "none":
        return patch

    if normalize_mode == "per_patch":
        return normalize_raster(patch)

    raise ValueError(f"Unknown normalize_mode: {normalize_mode}")


class DBHPatchDataset(Dataset):
    def __init__(
        self,
        index_csv: str | Path | list[str | Path] | tuple[str | Path, ...] | None = None,
        patch_size: int = 33,
        target_column: str = "dbh_cm",
        include_height: bool = False,
        normalize_mode: str = "per_patch",
        position_mode: str = "refined",
        patch_cache_dirs: str | Path | list[str | Path] | tuple[str | Path, ...] | None = None,
    ) -> None:
        if patch_size % 2 == 0:
            raise ValueError("patch_size must be odd.")

        self.patch_size = patch_size
        self.half = patch_size // 2
        self.target_column = target_column
        self.include_height = include_height
        self.normalize_mode = normalize_mode
        self.position_mode = position_mode

        self.index_csvs: list[Path] = []
        self._raster_cache: dict[str, np.ndarray] = {}
        self._patch_array_paths: dict[str, Path] = {}
        self._patch_arrays: dict[str, np.ndarray] = {}
        self._normalized_cache_keys: set[str] = set()

        if patch_cache_dirs is not None:
            self.patch_cache_dirs = self._normalize_cache_dirs(patch_cache_dirs)
            self.df = self._load_cached_samples()
        elif index_csv is not None:
            self.patch_cache_dirs = []
            self.index_csvs = normalize_index_paths(index_csv)
            self.df, _, _ = load_dbh_index_frame(
                index_csv=self.index_csvs,
                target_column=self.target_column,
                include_height=self.include_height,
                position_mode=self.position_mode,
            )
        else:
            raise ValueError("Either index_csv or patch_cache_dirs must be provided.")

        self.x_col, self.y_col = resolve_position_columns(self.df, self.position_mode)
        self._build_sample_views()

    def _normalize_cache_dirs(
        self,
        patch_cache_dirs: str | Path | Iterable[str | Path],
    ) -> list[Path]:
        raw_dirs = patch_cache_dirs if isinstance(patch_cache_dirs, Iterable) and not isinstance(patch_cache_dirs, (str, Path)) else [patch_cache_dirs]
        cache_dirs = [Path(path) for path in raw_dirs]
        if not cache_dirs:
            raise ValueError("At least one patch cache directory must be provided.")
        for cache_dir in cache_dirs:
            if not cache_dir.exists():
                raise FileNotFoundError(f"Patch cache directory not found: {cache_dir}")
        return cache_dirs

    def _load_cached_samples(self) -> pd.DataFrame:
        frames = []
        for cache_dir in self.patch_cache_dirs:
            manifest_path = cache_dir / "manifest.json"
            samples_path = cache_dir / "samples.csv"
            patches_path = cache_dir / "patches.npy"
            normalized_patches_path = cache_dir / "patches_per_patch_norm.npy"
            if not manifest_path.exists() or not samples_path.exists() or not patches_path.exists():
                raise FileNotFoundError(f"Patch cache is incomplete: {cache_dir}")

            with manifest_path.open("r", encoding="utf-8") as file:
                manifest = json.load(file)
            manifest_patch_size = int(manifest.get("patch_size", -1))
            manifest_position_mode = str(manifest.get("position_mode", "")).strip()
            manifest_target_column = str(manifest.get("target_column", self.target_column)).strip()
            manifest_include_height = bool(manifest.get("include_height", False))

            if manifest_patch_size != self.patch_size:
                raise ValueError(f"Patch cache {cache_dir} was built for patch_size={manifest_patch_size}, expected {self.patch_size}.")
            if manifest_position_mode != self.position_mode:
                raise ValueError(f"Patch cache {cache_dir} was built for position_mode={manifest_position_mode}, expected {self.position_mode}.")
            if manifest_target_column != self.target_column:
                raise ValueError(f"Patch cache {cache_dir} targets {manifest_target_column}, expected {self.target_column}.")
            if manifest_include_height != self.include_height:
                raise ValueError(f"Patch cache {cache_dir} include_height={manifest_include_height}, expected {self.include_height}.")

            samples = pd.read_csv(samples_path)
            patch_rows = _memmap_row_count(patches_path)
            if len(samples) != patch_rows:
                raise ValueError(
                    f"Patch cache row mismatch for {cache_dir}: samples={len(samples)} patches={patch_rows}"
                )

            cache_key = str(cache_dir.resolve())
            samples["__cache_key"] = cache_key
            samples["__cache_row"] = np.arange(len(samples), dtype=np.int64)
            frames.append(samples)
            use_normalized_cache = self.normalize_mode == "per_patch" and normalized_patches_path.exists()
            self._patch_array_paths[cache_key] = normalized_patches_path if use_normalized_cache else patches_path
            if use_normalized_cache:
                self._normalized_cache_keys.add(cache_key)

        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

    def _build_sample_views(self) -> None:
        self._tree_ids = self.df["tree_id"].astype(str).tolist()
        self._plot_ids = self.df["plot_id"].astype(str).tolist()
        self._stand_ids = self.df["stand_id"].astype(str).tolist()
        self._x_values = self.df[self.x_col].to_numpy(dtype=np.float32, copy=True)
        self._y_values = self.df[self.y_col].to_numpy(dtype=np.float32, copy=True)
        self._dbh_values = self.df[self.target_column].to_numpy(dtype=np.float32, copy=True)
        self._chm_paths = self.df["chm_path"].astype(str).tolist()
        self._height_values = self.df["height_m"].to_numpy(dtype=np.float32, copy=True) if self.include_height and "height_m" in self.df.columns else None
        self._species_values = self.df["species"].tolist() if "species" in self.df.columns else None
        self.has_species_context = self._species_values is not None
        self._processed_names = self.df["source_processed_name"].astype(str).tolist() if "source_processed_name" in self.df.columns else None
        self._cache_keys = self.df["__cache_key"].astype(str).tolist() if "__cache_key" in self.df.columns else None
        self._cache_rows = self.df["__cache_row"].to_numpy(dtype=np.int64, copy=True) if "__cache_row" in self.df.columns else None

    def __len__(self) -> int:
        return len(self.df)

    def close(self) -> None:
        for patch_array in self._patch_arrays.values():
            mmap_handle = getattr(patch_array, "_mmap", None)
            if mmap_handle is not None:
                mmap_handle.close()
        self._patch_arrays.clear()
        self._raster_cache.clear()

    def _load_raster(self, chm_path: str) -> np.ndarray:
        if chm_path not in self._raster_cache:
            with rasterio.open(chm_path) as ds:
                arr = ds.read(1).astype(np.float32)
            self._raster_cache[chm_path] = arr
        return self._raster_cache[chm_path]

    def _load_cached_patch(self, cache_key: str, row_idx: int) -> np.ndarray:
        if cache_key not in self._patch_arrays:
            self._patch_arrays[cache_key] = np.load(self._patch_array_paths[cache_key], mmap_mode="r")
        patch = self._patch_arrays[cache_key][row_idx]
        return np.asarray(patch, dtype=np.float32).copy()

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor | float | str]:
        if self._cache_keys is not None and self._cache_rows is not None:
            cache_key = self._cache_keys[idx]
            patch = self._load_cached_patch(cache_key, int(self._cache_rows[idx]))
            patch_is_normalized = cache_key in self._normalized_cache_keys
        else:
            chm_path = self._chm_paths[idx]
            arr = self._load_raster(chm_path)
            patch = extract_patch(
                arr=arr,
                x_px=float(self._x_values[idx]),
                y_px=float(self._y_values[idx]),
                patch_size=self.patch_size,
            )
            patch_is_normalized = False

        if not patch_is_normalized:
            patch = normalize_patch(patch, self.normalize_mode)

        x_px = float(self._x_values[idx])
        y_px = float(self._y_values[idx])
        chm_path = self._chm_paths[idx]

        patch_tensor = torch.from_numpy(patch).unsqueeze(0).float()
        dbh_tensor = torch.tensor(float(self._dbh_values[idx]), dtype=torch.float32)

        sample: dict[str, torch.Tensor | float | str] = {
            "image": patch_tensor,
            "dbh_cm": dbh_tensor,
            "tree_id": self._tree_ids[idx],
            "plot_id": self._plot_ids[idx],
            "stand_id": self._stand_ids[idx],
            "x_px": x_px,
            "y_px": y_px,
            "chm_path": chm_path,
        }

        if self._height_values is not None and np.isfinite(self._height_values[idx]):
            sample["height_m"] = torch.tensor(float(self._height_values[idx]), dtype=torch.float32)

        if self._species_values is not None:
            species_id = normalize_species_id(self._species_values[idx])
            sample["species"] = species_id if species_id is not None else self._species_values[idx]
            sample["species_feature"] = torch.tensor(encode_species_one_hot(species_id), dtype=torch.float32)
        if self._processed_names is not None:
            sample["processed_name"] = self._processed_names[idx]

        return sample

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
