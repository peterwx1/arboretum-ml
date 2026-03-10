from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import rasterio
from rasterio.transform import rowcol


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPORTS_DIR = PROJECT_ROOT / "data" / "exports"


REQUIRED_EXPORT_ITEMS = [
    "config.json",
    "metadata/plots.csv",
    "metadata/trees.csv",
    "rasters",
    "splits",
]

REQUIRED_PLOTS_COLUMNS = [
    "plot_id",
    "stand_id",
    "plot_center_x",
    "plot_center_y",
    "plot_radius_m",
    "bbox_min_x",
    "bbox_min_y",
    "bbox_max_x",
    "bbox_max_y",
    "width_px",
    "height_px",
    "pixel_size_x",
    "pixel_size_y",
    "chm_path",
    "mask_path",
    "survey_year",
]

REQUIRED_TREES_COLUMNS = [
    "tree_id",
    "plot_id",
    "stand_id",
    "x_map",
    "y_map",
    "x_px",
    "y_px",
    "dbh_cm",
    "height_m",
    "species",
    "distance_to_plot_edge_m",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate one ML export folder.")
    parser.add_argument(
        "--export-name",
        type=str,
        required=True,
        help="Name of the export folder inside data/exports",
    )
    parser.add_argument(
        "--coord-tol-px",
        type=float,
        default=1.0,
        help="Allowed difference in pixels between stored x_px/y_px and transform-derived coordinates.",
    )
    return parser.parse_args()


def add_error(errors: list[str], message: str) -> None:
    errors.append(message)


def validate_required_files(export_root: Path, errors: list[str]) -> None:
    for rel_path in REQUIRED_EXPORT_ITEMS:
        path = export_root / rel_path
        if not path.exists():
            add_error(errors, f"Missing required export item: {rel_path}")


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def validate_columns(df: pd.DataFrame, required_columns: list[str], name: str, errors: list[str]) -> None:
    missing = [col for col in required_columns if col not in df.columns]
    if missing:
        add_error(errors, f"{name} is missing required columns: {missing}")


def read_split_file(path: Path) -> list[str]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as f:
        return [line.strip() for line in f.readlines() if line.strip()]


def validate_splits(export_root: Path, plots_df: pd.DataFrame, errors: list[str]) -> None:
    splits_dir = export_root / "splits"
    train_ids = read_split_file(splits_dir / "train_plots.txt")
    val_ids = read_split_file(splits_dir / "val_plots.txt")
    test_ids = read_split_file(splits_dir / "test_plots.txt")

    split_map: dict[str, list[str]] = {}
    for split_name, ids in {
        "train": train_ids,
        "val": val_ids,
        "test": test_ids,
    }.items():
        for plot_id in ids:
            split_map.setdefault(plot_id, []).append(split_name)

    expected_plot_ids = set(plots_df["plot_id"].astype(str))
    seen_plot_ids = set(split_map.keys())

    missing = expected_plot_ids - seen_plot_ids
    extra = seen_plot_ids - expected_plot_ids

    if missing:
        add_error(errors, f"Plot IDs missing from split files: {sorted(missing)}")

    if extra:
        add_error(errors, f"Unknown plot IDs present in split files: {sorted(extra)}")

    duplicates = {plot_id: splits for plot_id, splits in split_map.items() if len(splits) != 1}
    if duplicates:
        add_error(errors, f"Plot IDs appearing in multiple split files: {duplicates}")


def validate_raster_pair(
    plot_row: pd.Series,
    export_root: Path,
    errors: list[str],
) -> tuple[dict, dict] | tuple[None, None]:
    plot_id = str(plot_row["plot_id"])
    chm_path = export_root / str(plot_row["chm_path"])
    mask_path = export_root / str(plot_row["mask_path"])

    if not chm_path.exists():
        add_error(errors, f"[plot {plot_id}] Missing CHM raster: {plot_row['chm_path']}")
        return None, None

    if not mask_path.exists():
        add_error(errors, f"[plot {plot_id}] Missing mask raster: {plot_row['mask_path']}")
        return None, None

    with rasterio.open(chm_path) as chm_ds, rasterio.open(mask_path) as mask_ds:
        chm_meta = {
            "width": chm_ds.width,
            "height": chm_ds.height,
            "transform": chm_ds.transform,
            "crs": chm_ds.crs,
            "bounds": chm_ds.bounds,
            "data": chm_ds.read(1),
        }
        mask_meta = {
            "width": mask_ds.width,
            "height": mask_ds.height,
            "transform": mask_ds.transform,
            "crs": mask_ds.crs,
            "bounds": mask_ds.bounds,
            "data": mask_ds.read(1),
        }

    if chm_meta["width"] != mask_meta["width"] or chm_meta["height"] != mask_meta["height"]:
        add_error(errors, f"[plot {plot_id}] CHM and mask dimensions do not match.")

    if chm_meta["transform"] != mask_meta["transform"]:
        add_error(errors, f"[plot {plot_id}] CHM and mask transforms do not match.")

    if chm_meta["crs"] != mask_meta["crs"]:
        add_error(errors, f"[plot {plot_id}] CHM and mask CRS do not match.")

    expected_width = int(plot_row["width_px"])
    expected_height = int(plot_row["height_px"])
    if chm_meta["width"] != expected_width or chm_meta["height"] != expected_height:
        add_error(
            errors,
            f"[plot {plot_id}] Raster dimensions ({chm_meta['width']}, {chm_meta['height']}) "
            f"do not match plots.csv ({expected_width}, {expected_height}).",
        )

    return chm_meta, mask_meta


def validate_tree_rows(
    plot_row: pd.Series,
    plot_trees_df: pd.DataFrame,
    chm_meta: dict,
    mask_meta: dict,
    coord_tol_px: float,
    errors: list[str],
) -> None:
    plot_id = str(plot_row["plot_id"])
    plot_center_x = float(plot_row["plot_center_x"])
    plot_center_y = float(plot_row["plot_center_y"])
    plot_radius_m = float(plot_row["plot_radius_m"])
    width = int(chm_meta["width"])
    height = int(chm_meta["height"])
    transform = chm_meta["transform"]
    mask_data = mask_meta["data"]

    for _, tree in plot_trees_df.iterrows():
        tree_id = str(tree["tree_id"])
        x_map = float(tree["x_map"])
        y_map = float(tree["y_map"])
        x_px = float(tree["x_px"])
        y_px = float(tree["y_px"])

        if not (0 <= x_px < width and 0 <= y_px < height):
            add_error(
                errors,
                f"[plot {plot_id} tree {tree_id}] Pixel coordinates out of raster bounds: "
                f"x_px={x_px}, y_px={y_px}, width={width}, height={height}",
            )
            continue

        row_idx, col_idx = rowcol(transform, x_map, y_map)
        derived_x_px = float(col_idx)
        derived_y_px = float(row_idx)

        if abs(derived_x_px - x_px) > coord_tol_px or abs(derived_y_px - y_px) > coord_tol_px:
            add_error(
                errors,
                f"[plot {plot_id} tree {tree_id}] Pixel/map coordinate mismatch. "
                f"stored=({x_px:.3f}, {y_px:.3f}), derived=({derived_x_px:.3f}, {derived_y_px:.3f})",
            )

        row_round = int(round(y_px))
        col_round = int(round(x_px))
        row_round = min(max(row_round, 0), height - 1)
        col_round = min(max(col_round, 0), width - 1)

        if mask_data[row_round, col_round] != 1:
            add_error(
                errors,
                f"[plot {plot_id} tree {tree_id}] Tree is outside plot mask at rounded pixel "
                f"({col_round}, {row_round}).",
            )

        distance_to_center = ((x_map - plot_center_x) ** 2 + (y_map - plot_center_y) ** 2) ** 0.5
        if distance_to_center > plot_radius_m:
            add_error(
                errors,
                f"[plot {plot_id} tree {tree_id}] Tree is outside circular plot boundary. "
                f"distance={distance_to_center:.3f}, radius={plot_radius_m:.3f}",
            )


def main() -> None:
    args = parse_args()
    export_root = EXPORTS_DIR / args.export_name
    errors: list[str] = []

    if not export_root.exists():
        print(f"Export folder does not exist: {export_root}")
        return

    print(f"Validating export: {export_root}")
    validate_required_files(export_root, errors)

    if errors:
        print("\nValidation failed immediately:")
        for err in errors:
            print(f"  - {err}")
        return

    config_path = export_root / "config.json"
    plots_csv = export_root / "metadata" / "plots.csv"
    trees_csv = export_root / "metadata" / "trees.csv"

    config = load_json(config_path)
    plots_df = load_csv(plots_csv)
    trees_df = load_csv(trees_csv)

    validate_columns(plots_df, REQUIRED_PLOTS_COLUMNS, "plots.csv", errors)
    validate_columns(trees_df, REQUIRED_TREES_COLUMNS, "trees.csv", errors)

    if errors:
        print("\nValidation failed on schema:")
        for err in errors:
            print(f"  - {err}")
        return

    if "crs" not in config:
        add_error(errors, "config.json is missing 'crs'.")

    plot_ids = set(plots_df["plot_id"].astype(str))
    tree_plot_ids = set(trees_df["plot_id"].astype(str))
    unknown_plot_ids = tree_plot_ids - plot_ids
    if unknown_plot_ids:
        add_error(errors, f"trees.csv references unknown plot_id values: {sorted(unknown_plot_ids)}")

    validate_splits(export_root, plots_df, errors)

    for _, plot_row in plots_df.iterrows():
        plot_id = str(plot_row["plot_id"])
        chm_meta, mask_meta = validate_raster_pair(plot_row, export_root, errors)
        if chm_meta is None or mask_meta is None:
            continue

        plot_trees_df = trees_df[trees_df["plot_id"].astype(str) == plot_id].copy()
        validate_tree_rows(plot_row, plot_trees_df, chm_meta, mask_meta, args.coord_tol_px, errors)

    print("\nSummary")
    print(f"  plots: {len(plots_df)}")
    print(f"  trees: {len(trees_df)}")
    print(f"  config CRS: {config.get('crs', '<missing>')}")

    if errors:
        print(f"\nValidation failed with {len(errors)} error(s):")
        for err in errors:
            print(f"  - {err}")
    else:
        print("\nValidation passed with no errors.")


if __name__ == "__main__":
    main()