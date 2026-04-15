from __future__ import annotations

import random
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import rasterio

from arboretum_ml.config.species import get_species_name


def choose_plot_id(plots_df: pd.DataFrame, plot_id: str | None) -> str:
    if plot_id is not None:
        plot_match = plots_df[plots_df["plot_id"].astype(str) == str(plot_id)]
        if plot_match.empty:
            raise ValueError(f"Plot ID not found: {plot_id}")
        return str(plot_id)

    available_plot_ids = plots_df["plot_id"].astype(str).tolist()
    if not available_plot_ids:
        raise ValueError("No plot IDs found in plots.csv")

    return random.choice(available_plot_ids)


def build_export_figure(export_root: Path, plot_id: str) -> plt.Figure:
    plots_csv = export_root / "metadata" / "plots.csv"
    trees_csv = export_root / "metadata" / "trees.csv"

    if not plots_csv.exists():
        raise FileNotFoundError(f"Missing plots.csv: {plots_csv}")
    if not trees_csv.exists():
        raise FileNotFoundError(f"Missing trees.csv: {trees_csv}")

    plots_df = pd.read_csv(plots_csv)
    trees_df = pd.read_csv(trees_csv)

    plot_match = plots_df[plots_df["plot_id"].astype(str) == plot_id]
    if plot_match.empty:
        raise ValueError(f"Plot ID not found: {plot_id}")
    plot_row = plot_match.iloc[0]

    chm_path = export_root / str(plot_row["chm_path"])
    mask_path = export_root / str(plot_row["mask_path"])
    if not chm_path.exists():
        raise FileNotFoundError(f"Missing CHM raster: {chm_path}")
    if not mask_path.exists():
        raise FileNotFoundError(f"Missing mask raster: {mask_path}")

    plot_trees = trees_df[trees_df["plot_id"].astype(str) == plot_id].copy()

    with rasterio.open(chm_path) as chm_ds:
        chm = chm_ds.read(1)
    with rasterio.open(mask_path) as mask_ds:
        mask = mask_ds.read(1)

    fig, ax = plt.subplots(figsize=(10, 10))
    ax.imshow(chm, cmap="gray")
    ax.imshow(mask, cmap="Greens", alpha=0.15)

    scatter = ax.scatter(
        plot_trees["x_px"],
        plot_trees["y_px"],
        c=plot_trees["dbh_cm"],
        s=28,
        edgecolors="black",
        linewidths=0.5,
    )

    for _, tree in plot_trees.iterrows():
        species_label = get_species_name(tree.get("species", None))
        ax.text(
            tree["x_px"] + 1.5,
            tree["y_px"] - 1.5,
            f"{tree['tree_id']} | {species_label}",
            fontsize=7,
            color="white",
        )

    radius = float(plot_row["plot_radius_m"])
    ax.set_title(f"Export: {export_root.name}\nPlot: {plot_id} | Trees: {len(plot_trees)} | Radius: {radius} m")
    ax.set_xlabel("x_px")
    ax.set_ylabel("y_px")
    ax.set_aspect("equal")

    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label("DBH (cm)")

    fig.tight_layout()
    return fig
