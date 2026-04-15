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
import rasterio

from arboretum_ml.config.methodologies import DEFAULT_DATA_REPRESENTATION_KEY
from arboretum_ml.data.dbh_dataset import extract_patch, load_dbh_index_frame
from arboretum_ml.paths import PROCESSED_DIR


ProgressCallback = Callable[[str], None]
PATCH_CACHE_VERSION = 1


@dataclass(slots=True)
class PatchCacheInfo:
    processed_name: str
    data_representation: str
    index_csv: Path
    cache_dir: Path
    manifest_path: Path
    samples_path: Path
    patches_path: Path
    normalized_patches_path: Path
    patch_size: int
    position_mode: str
    row_count: int
    reused: bool


@dataclass(slots=True)
class DeletePatchCacheResult:
    deleted_patch_caches: list[str]
    missing_patch_caches: list[str]


def _emit(progress: ProgressCallback | None, message: str) -> None:
    if progress is not None:
        progress(message)


def _patch_cache_variant_suffix(include_height: bool) -> str:
    return "height" if include_height else "image_only"


def _normalize_data_representation(value: str | None) -> str:
    raw = str(value or "").strip()
    return raw or DEFAULT_DATA_REPRESENTATION_KEY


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


def _cleanup_empty_cache_roots(cache_dir: Path) -> None:
    for candidate in [cache_dir.parent, cache_dir.parent.parent]:
        try:
            if candidate.exists() and not any(candidate.iterdir()):
                candidate.rmdir()
        except OSError:
            continue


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


def _build_legacy_patch_cache_dir(
    index_path: str | Path,
    patch_size: int,
    position_mode: str,
    include_height: bool = False,
) -> Path:
    resolved_index_path = Path(index_path)
    cache_root = resolved_index_path.parent / "patch_cache"
    cache_name = (
        f"{resolved_index_path.stem}__ps{patch_size}__{position_mode}"
        f"__{_patch_cache_variant_suffix(include_height)}"
    )
    return cache_root / cache_name


def build_patch_cache_dir(
    index_path: str | Path,
    patch_size: int,
    position_mode: str,
    include_height: bool = False,
    data_representation: str = DEFAULT_DATA_REPRESENTATION_KEY,
) -> Path:
    resolved_index_path = Path(index_path)
    cache_root = resolved_index_path.parent / "patch_cache" / _normalize_data_representation(data_representation)
    cache_name = _build_legacy_patch_cache_dir(
        index_path=resolved_index_path,
        patch_size=patch_size,
        position_mode=position_mode,
        include_height=include_height,
    ).name
    return cache_root / cache_name


def build_normalized_patches_path(cache_dir: str | Path) -> Path:
    return Path(cache_dir) / "patches_per_patch_norm.npy"


def list_patch_cache_dirs(data_representation: str | None = None) -> list[Path]:
    if not PROCESSED_DIR.exists():
        return []
    normalized_representation = _normalize_data_representation(data_representation) if data_representation is not None else None
    cache_dirs: list[Path] = []
    for processed_dir in sorted(path for path in PROCESSED_DIR.iterdir() if path.is_dir()):
        cache_root = processed_dir / "patch_cache"
        if not cache_root.exists():
            continue
        for child in sorted(path for path in cache_root.iterdir() if path.is_dir()):
            if (child / "manifest.json").exists():
                if normalized_representation in {None, DEFAULT_DATA_REPRESENTATION_KEY}:
                    cache_dirs.append(child)
                continue
            if normalized_representation is not None and child.name != normalized_representation:
                continue
            cache_dirs.extend(sorted(path for path in child.iterdir() if path.is_dir()))
    return cache_dirs


def list_patch_cache_names(data_representation: str | None = None) -> list[str]:
    names: list[str] = []
    for cache_dir in list_patch_cache_dirs(data_representation=data_representation):
        processed_name, representation_key, cache_name = _resolve_patch_cache_identity(cache_dir)
        names.append(f"{processed_name}/{representation_key}/{cache_name}")
    return names


def load_patch_cache_manifest(cache_dir: str | Path) -> dict | None:
    manifest_path = Path(cache_dir) / "manifest.json"
    if not manifest_path.exists():
        return None
    with manifest_path.open("r", encoding="utf-8") as file:
        return json.load(file)


def patch_cache_exists(
    index_path: str | Path,
    patch_size: int,
    position_mode: str,
    target_column: str = "dbh_cm",
    include_height: bool = False,
    data_representation: str = DEFAULT_DATA_REPRESENTATION_KEY,
) -> bool:
    for cache_dir in _build_patch_cache_dir_candidates(
        index_path=index_path,
        patch_size=patch_size,
        position_mode=position_mode,
        include_height=include_height,
        data_representation=data_representation,
    ):
        manifest = load_patch_cache_manifest(cache_dir)
        if manifest is None:
            continue
        if _cache_manifest_matches(
            manifest=manifest,
            index_path=index_path,
            cache_dir=cache_dir,
            patch_size=patch_size,
            position_mode=position_mode,
            target_column=target_column,
            include_height=include_height,
            data_representation=data_representation,
        ):
            return True
    return False


def delete_patch_caches(
    patch_caches: list[str] | tuple[str, ...] | None = None,
    delete_all_patch_caches: bool = False,
) -> DeletePatchCacheResult:
    available = {name: path for name, path in _map_patch_cache_names_to_dirs().items()}
    selected_names: list[str] = []
    if delete_all_patch_caches:
        selected_names.extend(sorted(available))
    if patch_caches:
        for raw_name in patch_caches:
            name = str(raw_name or "").strip()
            if name and name not in selected_names:
                selected_names.append(name)

    missing_patch_caches: list[str] = []
    deleted_patch_caches: list[str] = []
    for name in selected_names:
        cache_dir = available.get(name)
        if cache_dir is None or not cache_dir.exists():
            missing_patch_caches.append(name)
            continue
        _remove_tree_with_retries(cache_dir)
        _cleanup_empty_cache_roots(cache_dir)
        deleted_patch_caches.append(name)

    explicit_selection = bool(delete_all_patch_caches or patch_caches)
    if explicit_selection and not deleted_patch_caches:
        raise FileNotFoundError("Selected patch caches were not found. Refresh the page and try again.")

    return DeletePatchCacheResult(
        deleted_patch_caches=sorted(deleted_patch_caches),
        missing_patch_caches=sorted(set(missing_patch_caches)),
    )


def prepare_patch_cache(
    index_path: str | Path,
    patch_size: int,
    position_mode: str,
    target_column: str = "dbh_cm",
    include_height: bool = False,
    data_representation: str = DEFAULT_DATA_REPRESENTATION_KEY,
    force: bool = False,
    progress: ProgressCallback | None = None,
) -> PatchCacheInfo:
    resolved_index_path = Path(index_path)
    if not resolved_index_path.exists():
        raise FileNotFoundError(f"Missing index CSV: {resolved_index_path}")

    normalized_representation = _normalize_data_representation(data_representation)
    cache_dir = build_patch_cache_dir(
        index_path=resolved_index_path,
        patch_size=patch_size,
        position_mode=position_mode,
        include_height=include_height,
        data_representation=normalized_representation,
    )
    manifest_path = cache_dir / "manifest.json"
    samples_path = cache_dir / "samples.csv"
    patches_path = cache_dir / "patches.npy"
    normalized_patches_path = build_normalized_patches_path(cache_dir)

    if not force:
        for candidate_dir in _build_patch_cache_dir_candidates(
            index_path=resolved_index_path,
            patch_size=patch_size,
            position_mode=position_mode,
            include_height=include_height,
            data_representation=normalized_representation,
        ):
            manifest = load_patch_cache_manifest(candidate_dir)
            if manifest is None or not _cache_manifest_matches(
                manifest=manifest,
                index_path=resolved_index_path,
                cache_dir=candidate_dir,
                patch_size=patch_size,
                position_mode=position_mode,
                target_column=target_column,
                include_height=include_height,
                data_representation=normalized_representation,
            ):
                continue
            candidate_manifest_path = candidate_dir / "manifest.json"
            candidate_samples_path = candidate_dir / "samples.csv"
            candidate_patches_path = candidate_dir / "patches.npy"
            candidate_normalized_path = build_normalized_patches_path(candidate_dir)
            row_count = int(manifest.get("row_count", 0))
            if not candidate_normalized_path.exists():
                _emit(progress, f"Patch cache: adding normalized training cache for {candidate_dir.name}")
                _write_normalized_patches_file(
                    patches_path=candidate_patches_path,
                    normalized_patches_path=candidate_normalized_path,
                )
            _, representation_key, _ = _resolve_patch_cache_identity(candidate_dir)
            _emit(progress, f"Patch cache: reusing {candidate_dir.name} ({row_count} rows)")
            return PatchCacheInfo(
                processed_name=resolved_index_path.parent.name,
                data_representation=representation_key,
                index_csv=resolved_index_path,
                cache_dir=candidate_dir,
                manifest_path=candidate_manifest_path,
                samples_path=candidate_samples_path,
                patches_path=candidate_patches_path,
                normalized_patches_path=candidate_normalized_path,
                patch_size=patch_size,
                position_mode=position_mode,
                row_count=row_count,
                reused=True,
            )

    df, x_col, y_col = load_dbh_index_frame(
        index_csv=resolved_index_path,
        target_column=target_column,
        include_height=include_height,
        position_mode=position_mode,
    )
    if cache_dir.exists():
        _emit(progress, f"Patch cache: clearing stale cache directory {cache_dir.name}")
    _ensure_clean_cache_dir(cache_dir)

    _emit(progress, f"Patch cache: building {cache_dir.name} ({len(df)} rows)")

    raster_cache: dict[str, np.ndarray] = {}
    patches = np.zeros((len(df), patch_size, patch_size), dtype=np.float32)
    for idx, row in df.iterrows():
        chm_path = str(row["chm_path"])
        if chm_path not in raster_cache:
            with rasterio.open(chm_path) as ds:
                raster_cache[chm_path] = ds.read(1).astype(np.float32)
        patches[idx] = extract_patch(
            arr=raster_cache[chm_path],
            x_px=float(row[x_col]),
            y_px=float(row[y_col]),
            patch_size=patch_size,
        )

    _save_array(patches_path, patches)
    _write_normalized_patches_file(patches_path=patches_path, normalized_patches_path=normalized_patches_path, patches=patches)
    df.to_csv(samples_path, index=False)

    index_stats = resolved_index_path.stat()
    manifest = {
        "version": PATCH_CACHE_VERSION,
        "processed_name": resolved_index_path.parent.name,
        "data_representation": normalized_representation,
        "index_csv": str(resolved_index_path),
        "index_csv_name": resolved_index_path.name,
        "index_csv_size": index_stats.st_size,
        "index_csv_mtime_ns": index_stats.st_mtime_ns,
        "patch_size": patch_size,
        "position_mode": position_mode,
        "target_column": target_column,
        "include_height": include_height,
        "normalized_patches_name": normalized_patches_path.name,
        "row_count": int(len(df)),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    with manifest_path.open("w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=2)

    _emit(progress, f"Patch cache: saved {patches_path}")

    return PatchCacheInfo(
        processed_name=resolved_index_path.parent.name,
        data_representation=normalized_representation,
        index_csv=resolved_index_path,
        cache_dir=cache_dir,
        manifest_path=manifest_path,
        samples_path=samples_path,
        patches_path=patches_path,
        normalized_patches_path=normalized_patches_path,
        patch_size=patch_size,
        position_mode=position_mode,
        row_count=len(df),
        reused=False,
    )


def _cache_manifest_matches(
    manifest: dict,
    index_path: str | Path,
    cache_dir: str | Path,
    patch_size: int,
    position_mode: str,
    target_column: str,
    include_height: bool,
    data_representation: str,
) -> bool:
    cache_dir_path = Path(cache_dir)
    manifest_path = cache_dir_path / "manifest.json"
    samples_path = cache_dir_path / "samples.csv"
    patches_path = cache_dir_path / "patches.npy"
    resolved_index_path = Path(index_path)

    if not manifest_path.exists() or not samples_path.exists() or not patches_path.exists():
        return False
    if int(manifest.get("version", -1)) != PATCH_CACHE_VERSION:
        return False
    if Path(str(manifest.get("index_csv", ""))) != resolved_index_path:
        return False
    if str(manifest.get("index_csv_name", "")) != resolved_index_path.name:
        return False
    if int(manifest.get("patch_size", -1)) != patch_size:
        return False
    if str(manifest.get("position_mode", "")).strip() != position_mode:
        return False
    if str(manifest.get("target_column", "")).strip() != target_column:
        return False
    if bool(manifest.get("include_height", False)) != include_height:
        return False
    manifest_data_representation = _normalize_data_representation(manifest.get("data_representation"))
    if manifest_data_representation != _normalize_data_representation(data_representation):
        return False

    index_stats = resolved_index_path.stat()
    if int(manifest.get("index_csv_size", -1)) != int(index_stats.st_size):
        return False
    if int(manifest.get("index_csv_mtime_ns", -1)) != int(index_stats.st_mtime_ns):
        return False

    return True


def _map_patch_cache_names_to_dirs() -> dict[str, Path]:
    mapping: dict[str, Path] = {}
    for cache_dir in list_patch_cache_dirs():
        processed_name, representation_key, cache_name = _resolve_patch_cache_identity(cache_dir)
        canonical_name = f"{processed_name}/{representation_key}/{cache_name}"
        mapping[canonical_name] = cache_dir
        if representation_key == DEFAULT_DATA_REPRESENTATION_KEY:
            mapping[f"{processed_name}/{cache_name}"] = cache_dir
    return mapping


def _build_patch_cache_dir_candidates(
    index_path: str | Path,
    patch_size: int,
    position_mode: str,
    include_height: bool,
    data_representation: str,
) -> list[Path]:
    candidates = [
        build_patch_cache_dir(
            index_path=index_path,
            patch_size=patch_size,
            position_mode=position_mode,
            include_height=include_height,
            data_representation=data_representation,
        ),
        _build_legacy_patch_cache_dir(
            index_path=index_path,
            patch_size=patch_size,
            position_mode=position_mode,
            include_height=include_height,
        ),
    ]
    unique_candidates: list[Path] = []
    seen: set[Path] = set()
    for candidate in candidates:
        resolved = candidate.resolve(strict=False)
        if resolved in seen:
            continue
        seen.add(resolved)
        unique_candidates.append(candidate)
    return unique_candidates


def _resolve_patch_cache_identity(cache_dir: Path) -> tuple[str, str, str]:
    if cache_dir.parent.name == "patch_cache":
        return cache_dir.parent.parent.name, DEFAULT_DATA_REPRESENTATION_KEY, cache_dir.name
    return cache_dir.parent.parent.parent.name, cache_dir.parent.name, cache_dir.name


def _write_normalized_patches_file(
    patches_path: Path,
    normalized_patches_path: Path,
    patches: np.ndarray | None = None,
) -> None:
    if patches is not None:
        raw_patches = np.asarray(patches, dtype=np.float32)
    else:
        mmap_array = np.load(patches_path, mmap_mode="r")
        try:
            raw_patches = np.asarray(mmap_array, dtype=np.float32).copy()
        finally:
            mmap_handle = getattr(mmap_array, "_mmap", None)
            if mmap_handle is not None:
                mmap_handle.close()
    flattened = raw_patches.reshape(raw_patches.shape[0], -1)
    means = flattened.mean(axis=1, keepdims=True)
    stds = flattened.std(axis=1, keepdims=True)
    normalized = flattened - means
    valid = stds >= 1e-6
    normalized[valid[:, 0]] = normalized[valid[:, 0]] / stds[valid[:, 0]]
    _save_array(normalized_patches_path, normalized.reshape(raw_patches.shape).astype(np.float32, copy=False))
