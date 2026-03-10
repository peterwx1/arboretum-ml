from __future__ import annotations

import argparse
import random
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPORTS_DIR = PROJECT_ROOT / "data" / "exports"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create a processed tree-level dataset index from one export folder."
    )
    parser.add_argument(
        "--export-name",
        type=str,
        default=None,
        help="Optional export folder name inside data/exports. If omitted, a random export is chosen.",
    )
    parser.add_argument(
        "--output-name",
        type=str,
        default=None,
        help="Optional output folder name inside data/processed. If omitted, uses the export name.",
    )
    parser.add_argument(
        "--exclude-edge-trees",
        action="store_true",
        help="Exclude trees too close to the circular plot edge.",
    )
    parser.add_argument(
        "--edge-buffer-m",
        type=float,
        default=1.0,
        help="Minimum required distance to plot edge in meters when --exclude-edge-trees is used.",
    )
    parser.add_argument(
        "--alive-only",
        action="store_true",
        help="Keep only trees with tree_status == 'alive'.",
    )
    return parser.parse_args()


def choose_export(export_name: str | None) -> Path:
    if export_name is not None:
        export_root = EXPORTS_DIR / export_name
        if not export_root.exists():
            raise FileNotFoundError(f"Export folder does not exist: {export_root}")
        return export_root

    export_folders = [p for p in EXPORTS_DIR.iterdir() if p.is_dir()]
    if not export_folders:
        raise FileNotFoundError(f"No export folders found in: {EXPORTS_DIR}")

    chosen = random.choice(export_folders)
    print(f"No export specified. Randomly selected export: {chosen.name}")
    return chosen


def main() -> None:
    args = parse_args()
    export_root = choose_export(args.export_name)
    output_name = args.output_name or export_root.name
    output_dir = PROCESSED_DIR / output_name
    output_dir.mkdir(parents=True, exist_ok=True)

    plots_csv = export_root / "metadata" / "plots.csv"
    trees_csv = export_root / "metadata" / "trees.csv"

    if not plots_csv.exists():
        raise FileNotFoundError(f"Missing plots.csv: {plots_csv}")
    if not trees_csv.exists():
        raise FileNotFoundError(f"Missing trees.csv: {trees_csv}")

    plots_df = pd.read_csv(plots_csv)
    trees_df = pd.read_csv(trees_csv)

    plots_df["plot_id"] = plots_df["plot_id"].astype(str)
    plots_df["stand_id"] = plots_df["stand_id"].astype(str)
    trees_df["plot_id"] = trees_df["plot_id"].astype(str)
    trees_df["stand_id"] = trees_df["stand_id"].astype(str)

    merged = trees_df.merge(
        plots_df[
            [
                "plot_id",
                "stand_id",
                "plot_radius_m",
                "width_px",
                "height_px",
                "pixel_size_x",
                "pixel_size_y",
                "chm_path",
                "mask_path",
                "survey_year",
            ]
        ],
        on=["plot_id", "stand_id"],
        how="left",
        validate="many_to_one",
    )

    if merged["chm_path"].isna().any():
        missing_plot_ids = merged.loc[merged["chm_path"].isna(), "plot_id"].unique().tolist()
        raise ValueError(f"Some tree rows could not be matched to plots.csv. Missing plot_id values: {missing_plot_ids}")

    merged["export_name"] = export_root.name
    merged["chm_path"] = merged["chm_path"].astype(str).map(lambda p: str(export_root / p))
    merged["mask_path"] = merged["mask_path"].astype(str).map(lambda p: str(export_root / p))

    if args.alive_only:
        merged = merged[merged["tree_status"].astype(str).str.lower() == "alive"].copy()

    if args.exclude_edge_trees:
        merged["distance_to_plot_edge_m"] = pd.to_numeric(merged["distance_to_plot_edge_m"], errors="coerce")
        merged = merged[merged["distance_to_plot_edge_m"] >= args.edge_buffer_m].copy()

    merged["dbh_cm"] = pd.to_numeric(merged["dbh_cm"], errors="coerce")
    merged["height_m"] = pd.to_numeric(merged["height_m"], errors="coerce")
    merged["x_px"] = pd.to_numeric(merged["x_px"], errors="coerce")
    merged["y_px"] = pd.to_numeric(merged["y_px"], errors="coerce")
    merged["species"] = merged["species"]

    merged = merged.sort_values(["stand_id", "plot_id", "tree_id"]).reset_index(drop=True)

    output_columns = [
        "export_name",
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
        "plot_radius_m",
        "width_px",
        "height_px",
        "pixel_size_x",
        "pixel_size_y",
        "survey_year",
        "chm_path",
        "mask_path",
    ]

    tree_index = merged[output_columns].copy()
    output_csv = output_dir / "tree_index.csv"
    tree_index.to_csv(output_csv, index=False)

    print("\nCreated processed dataset index")
    print(f"  export: {export_root.name}")
    print(f"  output: {output_csv}")
    print(f"  rows:   {len(tree_index)}")
    print(f"  plots:  {tree_index['plot_id'].nunique()}")
    print(f"  stands: {tree_index['stand_id'].nunique()}")


if __name__ == "__main__":
    main()