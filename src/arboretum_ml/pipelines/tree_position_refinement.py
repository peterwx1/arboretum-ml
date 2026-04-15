from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio

from arboretum_ml.config.defaults import DEFAULT_INDEX_CSV, DEFAULT_NUM_SAMPLES, DEFAULT_PATCH_SIZE, DEFAULT_REFINED_INDEX_CSV, DEFAULT_SPECIES_ID
from arboretum_ml.paths import PROCESSED_DIR


ProgressCallback = Callable[[str], None]


@dataclass(slots=True)
class RefinementConfig:
    processed_name: str
    input_csv: str = DEFAULT_INDEX_CSV
    output_csv: str = DEFAULT_REFINED_INDEX_CSV
    search_radius_px: int = 4
    max_move_px: float = 3.0
    distance_penalty: float = 0.35
    min_height_gain: float = 0.0
    min_score_gain: float = 0.0
    comparison_patch_size: int = DEFAULT_PATCH_SIZE
    num_samples: int = DEFAULT_NUM_SAMPLES
    species_id: int | None = DEFAULT_SPECIES_ID


@dataclass(slots=True)
class RefinementResult:
    output_csv: Path
    refined_df: pd.DataFrame
    figure: plt.Figure | None
    moved: int
    unchanged: int


def _emit(progress: ProgressCallback | None, message: str) -> None:
    if progress is not None:
        progress(message)


def load_raster(chm_path: str, cache: dict[str, np.ndarray]) -> np.ndarray:
    if chm_path not in cache:
        with rasterio.open(chm_path) as ds:
            cache[chm_path] = ds.read(1).astype(np.float32)
    return cache[chm_path]


def safe_round_pixel(x: float, y: float, width: int, height: int) -> tuple[int, int]:
    col = min(max(int(round(x)), 0), width - 1)
    row = min(max(int(round(y)), 0), height - 1)
    return col, row


def generate_candidates(arr: np.ndarray, x_px: float, y_px: float, search_radius_px: int) -> list[dict]:
    height, width = arr.shape
    orig_col, orig_row = safe_round_pixel(x_px, y_px, width, height)

    candidates: list[dict] = []
    for drow in range(-search_radius_px, search_radius_px + 1):
        for dcol in range(-search_radius_px, search_radius_px + 1):
            dist = float((drow**2 + dcol**2) ** 0.5)
            if dist > search_radius_px:
                continue

            row = orig_row + drow
            col = orig_col + dcol
            if row < 0 or row >= height or col < 0 or col >= width:
                continue

            candidates.append({"row": row, "col": col, "dist": dist, "value": float(arr[row, col])})

    return candidates


def refine_plot_group(
    plot_df: pd.DataFrame,
    raster_cache: dict[str, np.ndarray],
    search_radius_px: int,
    max_move_px: float,
    distance_penalty: float,
    min_height_gain: float,
    min_score_gain: float,
) -> pd.DataFrame:
    plot_df = plot_df.copy().reset_index(drop=True)
    chm_path = str(plot_df.iloc[0]["chm_path"])
    arr = load_raster(chm_path, raster_cache)
    height, width = arr.shape

    orig_strengths = []
    for _, row in plot_df.iterrows():
        col, r = safe_round_pixel(float(row["x_px"]), float(row["y_px"]), width, height)
        orig_strengths.append(float(arr[r, col]))

    plot_df["_orig_strength"] = orig_strengths
    plot_df = plot_df.sort_values("_orig_strength", ascending=False).reset_index(drop=True)

    claimed_pixels: set[tuple[int, int]] = set()
    refined_rows: list[dict] = []

    for _, row in plot_df.iterrows():
        x_orig = float(row["x_px"])
        y_orig = float(row["y_px"])

        orig_col, orig_row = safe_round_pixel(x_orig, y_orig, width, height)
        orig_value = float(arr[orig_row, orig_col])
        orig_score = orig_value

        candidates = generate_candidates(arr=arr, x_px=x_orig, y_px=y_orig, search_radius_px=search_radius_px)
        scored_candidates = [{**cand, "score": cand["value"] - distance_penalty * cand["dist"]} for cand in candidates]
        scored_candidates.sort(key=lambda cand: (cand["score"], cand["value"], -cand["dist"]), reverse=True)

        best_candidate = None
        for cand in scored_candidates:
            move_dist = float(cand["dist"])
            pixel = (cand["col"], cand["row"])

            if move_dist > max_move_px:
                continue
            if pixel in claimed_pixels and pixel != (orig_col, orig_row):
                continue

            height_gain = cand["value"] - orig_value
            score_gain = cand["score"] - orig_score

            if pixel == (orig_col, orig_row):
                best_candidate = cand
                break

            if height_gain >= min_height_gain and score_gain >= min_score_gain:
                best_candidate = cand
                break

        if best_candidate is None:
            best_candidate = {"col": orig_col, "row": orig_row, "dist": 0.0, "value": orig_value, "score": orig_score}

        refined_col = int(best_candidate["col"])
        refined_row = int(best_candidate["row"])
        refined_value = float(best_candidate["value"])
        refined_score = float(best_candidate["score"])
        refined_dist = float(best_candidate["dist"])
        height_gain = refined_value - orig_value
        score_gain = refined_score - orig_score
        refine_status = "unchanged" if refined_col == orig_col and refined_row == orig_row else "refined"

        claimed_pixels.add((refined_col, refined_row))

        refined_row_dict = row.to_dict()
        refined_row_dict["x_px_orig"] = x_orig
        refined_row_dict["y_px_orig"] = y_orig
        refined_row_dict["x_px_refined"] = float(refined_col)
        refined_row_dict["y_px_refined"] = float(refined_row)
        refined_row_dict["orig_chm_m"] = orig_value
        refined_row_dict["refined_chm_m"] = refined_value
        refined_row_dict["refined_distance_px"] = refined_dist
        refined_row_dict["refined_height_gain_m"] = height_gain
        refined_row_dict["refined_score_gain"] = score_gain
        refined_row_dict["refine_status"] = refine_status
        refined_rows.append(refined_row_dict)

    refined_df = pd.DataFrame(refined_rows).sort_values(["stand_id", "plot_id", "tree_id"]).reset_index(drop=True)
    if "_orig_strength" in refined_df.columns:
        refined_df = refined_df.drop(columns=["_orig_strength"])
    return refined_df


def extract_patch(arr: np.ndarray, center_x: float, center_y: float, patch_size: int) -> tuple[np.ndarray, int, int]:
    if patch_size % 2 == 0:
        raise ValueError("comparison_patch_size must be odd.")

    half = patch_size // 2
    cx = int(round(center_x))
    cy = int(round(center_y))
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
    return patch, x0, y0


def build_refinement_figure(
    refined_df: pd.DataFrame,
    raster_cache: dict[str, np.ndarray],
    patch_size: int,
    num_samples: int,
) -> plt.Figure | None:
    if len(refined_df) == 0:
        return None

    n = min(num_samples, len(refined_df))
    chosen_indices = random.sample(range(len(refined_df)), k=n)
    cols = 3
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4.5 * cols, 4.5 * rows))
    axes = axes.flatten() if hasattr(axes, "flatten") else [axes]

    for ax in axes[n:]:
        ax.axis("off")

    for ax, idx in zip(axes, chosen_indices):
        row = refined_df.iloc[idx]
        arr = load_raster(str(row["chm_path"]), raster_cache)

        x_orig = float(row["x_px_orig"])
        y_orig = float(row["y_px_orig"])
        x_ref = float(row["x_px_refined"])
        y_ref = float(row["y_px_refined"])

        center_x = 0.5 * (x_orig + x_ref)
        center_y = 0.5 * (y_orig + y_ref)
        patch, x0, y0 = extract_patch(arr, center_x=center_x, center_y=center_y, patch_size=patch_size)

        ax.imshow(patch, cmap="gray")
        ax.scatter([x_orig - x0], [y_orig - y0], s=35, facecolors="none", edgecolors="red", linewidths=1.4, label="Original")
        ax.scatter([x_ref - x0], [y_ref - y0], s=40, marker="x", c="cyan", linewidths=1.4, label="Refined")

        title = (
            f"tree_id={row['tree_id']}\n"
            f"plot={row['plot_id']} | DBH={float(row['dbh_cm']):.1f}\n"
            f"shift={float(row['refined_distance_px']):.2f}px | gain={float(row['refined_height_gain_m']):.2f}m"
        )
        if "species" in row.index and pd.notna(row["species"]):
            title += f"\nspecies={int(float(row['species']))}"

        ax.set_title(title, fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])

    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper center", ncol=2)

    fig.tight_layout()
    return fig


def refine_tree_positions(config: RefinementConfig, progress: ProgressCallback | None = None) -> RefinementResult:
    processed_root = PROCESSED_DIR / config.processed_name
    input_csv = processed_root / config.input_csv
    output_csv = processed_root / config.output_csv

    if not input_csv.exists():
        raise FileNotFoundError(f"Missing input CSV: {input_csv}")

    df = pd.read_csv(input_csv)
    required_columns = ["tree_id", "plot_id", "stand_id", "x_px", "y_px", "dbh_cm", "chm_path"]
    missing = [column for column in required_columns if column not in df.columns]
    if missing:
        raise ValueError(f"Input CSV is missing required columns: {missing}")

    df["plot_id"] = df["plot_id"].astype(str)
    df["stand_id"] = df["stand_id"].astype(str)
    df["tree_id"] = df["tree_id"].astype(str)
    df["x_px"] = pd.to_numeric(df["x_px"], errors="coerce")
    df["y_px"] = pd.to_numeric(df["y_px"], errors="coerce")
    df["dbh_cm"] = pd.to_numeric(df["dbh_cm"], errors="coerce")

    if "species" in df.columns:
        df["species"] = pd.to_numeric(df["species"], errors="coerce")

    df = df.dropna(subset=["x_px", "y_px", "dbh_cm", "chm_path"]).reset_index(drop=True)

    if config.species_id is not None:
        if "species" not in df.columns:
            raise ValueError("Input CSV does not contain a 'species' column, but species_id was provided.")
        df = df[df["species"] == float(config.species_id)].copy().reset_index(drop=True)

    if len(df) == 0:
        raise ValueError("No rows left after filtering.")

    raster_cache: dict[str, np.ndarray] = {}
    refined_parts = []
    for _, plot_df in df.groupby("plot_id", sort=False):
        refined_parts.append(
            refine_plot_group(
                plot_df=plot_df,
                raster_cache=raster_cache,
                search_radius_px=config.search_radius_px,
                max_move_px=config.max_move_px,
                distance_penalty=config.distance_penalty,
                min_height_gain=config.min_height_gain,
                min_score_gain=config.min_score_gain,
            )
        )

    refined_df = pd.concat(refined_parts, ignore_index=True)
    refined_df.to_csv(output_csv, index=False)

    moved = int((refined_df["refine_status"] == "refined").sum())
    unchanged = int((refined_df["refine_status"] == "unchanged").sum())

    _emit(progress, "")
    _emit(progress, "Refinement complete")
    _emit(progress, f"  input:   {input_csv}")
    _emit(progress, f"  output:  {output_csv}")
    _emit(progress, f"  rows:    {len(refined_df)}")
    _emit(progress, f"  refined: {moved}")
    _emit(progress, f"  same:    {unchanged}")
    if config.species_id is not None:
        _emit(progress, f"  species filter: {config.species_id}")
    _emit(progress, f"  mean shift (all): {refined_df['refined_distance_px'].mean():.3f}px")
    moved_mean = refined_df.loc[refined_df["refine_status"] == "refined", "refined_distance_px"].mean() if moved > 0 else 0.0
    _emit(progress, f"  mean shift (moved only): {moved_mean:.3f}px")

    figure = build_refinement_figure(
        refined_df=refined_df,
        raster_cache=raster_cache,
        patch_size=config.comparison_patch_size,
        num_samples=config.num_samples,
    )
    return RefinementResult(output_csv=output_csv, refined_df=refined_df, figure=figure, moved=moved, unchanged=unchanged)
