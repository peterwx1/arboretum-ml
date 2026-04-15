from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import pandas as pd

from arboretum_ml.config.defaults import DEFAULT_SPECIES_ID
from arboretum_ml.paths import EXPORTS_DIR, PROCESSED_DIR


ProgressCallback = Callable[[str], None]


@dataclass(slots=True)
class DatasetIndexConfig:
    export_name: str | None = None
    output_name: str | None = None
    exclude_edge_trees: bool = False
    edge_buffer_m: float = 1.0
    species_id: int | None = DEFAULT_SPECIES_ID


@dataclass(slots=True)
class DatasetIndexResult:
    export_root: Path
    output_dir: Path
    output_csv: Path
    tree_index: pd.DataFrame


def _emit(progress: ProgressCallback | None, message: str) -> None:
    if progress is not None:
        progress(message)


def list_export_dirs() -> list[Path]:
    if not EXPORTS_DIR.exists():
        return []
    return sorted([path for path in EXPORTS_DIR.iterdir() if path.is_dir()], key=lambda path: path.name)


def choose_export(export_name: str | None) -> Path:
    if export_name is not None:
        export_root = EXPORTS_DIR / export_name
        if not export_root.exists():
            raise FileNotFoundError(f"Export folder does not exist: {export_root}")
        return export_root

    export_folders = list_export_dirs()
    if not export_folders:
        raise FileNotFoundError(f"No export folders found in: {EXPORTS_DIR}")

    chosen = random.choice(export_folders)
    return chosen


def create_dataset_index(config: DatasetIndexConfig, progress: ProgressCallback | None = None) -> DatasetIndexResult:
    export_root = choose_export(config.export_name)
    if config.export_name is None:
        _emit(progress, f"No export specified. Randomly selected export: {export_root.name}")

    output_name = config.output_name or export_root.name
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
    merged["chm_path"] = merged["chm_path"].astype(str).map(lambda path: str(export_root / path))
    merged["mask_path"] = merged["mask_path"].astype(str).map(lambda path: str(export_root / path))

    merged["dbh_cm"] = pd.to_numeric(merged["dbh_cm"], errors="coerce")
    merged["height_m"] = pd.to_numeric(merged["height_m"], errors="coerce")
    if "measurement_year" in merged.columns:
        merged["measurement_year"] = pd.to_numeric(merged["measurement_year"], errors="coerce")
    merged["x_px"] = pd.to_numeric(merged["x_px"], errors="coerce")
    merged["y_px"] = pd.to_numeric(merged["y_px"], errors="coerce")
    merged["species"] = pd.to_numeric(merged["species"], errors="coerce")

    merged = merged.dropna(subset=["x_px", "y_px", "dbh_cm", "chm_path"]).copy()

    if config.exclude_edge_trees:
        merged["distance_to_plot_edge_m"] = pd.to_numeric(merged["distance_to_plot_edge_m"], errors="coerce")
        merged = merged[merged["distance_to_plot_edge_m"] >= config.edge_buffer_m].copy()

    if config.species_id is not None:
        merged = merged[merged["species"] == float(config.species_id)].copy()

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
        "measurement_year",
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

    available_output_columns = [column for column in output_columns if column in merged.columns]
    tree_index = merged[available_output_columns].copy()
    output_csv = output_dir / "tree_index.csv"
    tree_index.to_csv(output_csv, index=False)

    _emit(progress, "")
    _emit(progress, "Created processed dataset index")
    _emit(progress, f"  export: {export_root.name}")
    _emit(progress, f"  output: {output_csv}")
    _emit(progress, f"  rows:   {len(tree_index)}")
    _emit(progress, f"  plots:  {tree_index['plot_id'].nunique()}")
    _emit(progress, f"  stands: {tree_index['stand_id'].nunique()}")
    if config.species_id is not None:
        _emit(progress, f"  species filter: {config.species_id}")

    return DatasetIndexResult(
        export_root=export_root,
        output_dir=output_dir,
        output_csv=output_csv,
        tree_index=tree_index,
    )
