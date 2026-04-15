from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.lines import Line2D

from arboretum_ml.config.species import get_species_name
from arboretum_ml.data.dbh_dataset import DBHPatchDataset
from arboretum_ml.data.raster_representations import build_raster_representations, list_raster_representation_specs, normalize_raster
from arboretum_ml.visualization.inspection_layout import axis_for_sample_panel, create_sample_panel_canvas, hide_unused_sample_axes


def plot_training_history(history: list[dict], run_name: str) -> plt.Figure:
    history_df = pd.DataFrame(history)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    if history_df.empty:
        for ax in axes:
            ax.text(0.5, 0.5, "No training history available", ha="center", va="center")
            ax.axis("off")
        fig.suptitle(f"Training history | {run_name}")
        fig.tight_layout()
        return fig

    axes[0].plot(history_df["epoch"], history_df["train_loss"], color="#275D38", linewidth=2.0)
    axes[0].set_title("Train Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("SmoothL1 loss")
    axes[0].grid(alpha=0.2)

    axes[1].plot(history_df["epoch"], history_df["val_rmse"], color="#8D5B2C", linewidth=2.0, label="Val RMSE")
    axes[1].plot(history_df["epoch"], history_df["val_mae"], color="#4C7F6C", linewidth=1.6, label="Val MAE")
    axes[1].set_title("Validation Metrics")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Centimeters")
    axes[1].grid(alpha=0.2)
    axes[1].legend()

    fig.suptitle(f"DBH training history | {run_name}")
    fig.tight_layout()
    return fig


def plot_sweep_summary(summary_df: pd.DataFrame, sweep_name: str) -> plt.Figure:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    if summary_df.empty:
        for ax in axes:
            ax.text(0.5, 0.5, "No sweep results available", ha="center", va="center")
            ax.axis("off")
        fig.suptitle(f"Sweep summary | {sweep_name}")
        fig.tight_layout()
        return fig

    ranked = summary_df.sort_values("best_val_rmse", ascending=True).reset_index(drop=True)
    top = ranked.head(min(10, len(ranked))).copy()

    axes[0].barh(top["run_name"], top["best_val_rmse"], color="#3F7A59")
    axes[0].invert_yaxis()
    axes[0].set_title("Top runs by validation RMSE")
    axes[0].set_xlabel("Best val RMSE")

    scatter = axes[1].scatter(
        ranked["learning_rate"],
        ranked["best_val_rmse"],
        c=ranked["patch_size"],
        s=80,
        cmap="viridis",
        alpha=0.85,
    )
    axes[1].set_xscale("log")
    axes[1].set_title("Validation RMSE vs learning rate")
    axes[1].set_xlabel("Learning rate")
    axes[1].set_ylabel("Best val RMSE")
    axes[1].grid(alpha=0.2)
    cbar = plt.colorbar(scatter, ax=axes[1])
    cbar.set_label("Patch size")

    fig.suptitle(f"DBH sweep summary | {sweep_name}")
    fig.tight_layout()
    return fig


def _dbh_center_legend_handle() -> Line2D:
    return Line2D(
        [0],
        [0],
        marker="o",
        linestyle="None",
        markerfacecolor="none",
        markeredgecolor="#0f172a",
        markeredgewidth=1.2,
        markersize=7,
        label="Focal tree center",
    )


def build_patch_figure(
    dataset: DBHPatchDataset,
    patch_size: int,
    chosen_indices: list[int],
    figure_columns: int = 1,
) -> plt.Figure:
    representation_specs = list_raster_representation_specs()
    fig, axes, columns, rows_per_sample = create_sample_panel_canvas(
        sample_count=max(len(chosen_indices), 1),
        panels_per_sample=len(representation_specs),
        max_columns=figure_columns,
    )

    for row_idx, idx in enumerate(chosen_indices):
        sample = dataset[idx]
        raw_patch = sample["image"].squeeze(0).numpy()
        representations = build_raster_representations(raw_patch)
        species_label = get_species_name(sample.get("species"))
        title = (
            f"tree={sample['tree_id']} | plot={sample['plot_id']} | stand={sample['stand_id']}\n"
            f"DBH={float(sample['dbh_cm']):.1f} cm | species={species_label}"
        )
        for col_idx, spec in enumerate(representation_specs):
            ax = axis_for_sample_panel(axes, row_idx, col_idx, columns, rows_per_sample)
            ax.imshow(representations[spec.key], cmap=spec.cmap)
            ax.scatter(
                [patch_size // 2],
                [patch_size // 2],
                s=20,
                edgecolors="white",
                facecolors="none",
                linewidths=1.1,
            )
            ax.set_title(f"{spec.title}\n{title}", fontsize=9)
            ax.set_xticks([])
            ax.set_yticks([])

    hide_unused_sample_axes(axes, max(len(chosen_indices), 1), len(representation_specs), columns, rows_per_sample)
    fig.suptitle(f"DBH patch inspection | patch={patch_size}", fontsize=12)
    fig.legend(handles=[_dbh_center_legend_handle()], loc="lower center", ncol=1, frameon=False, bbox_to_anchor=(0.5, 0.01))
    fig.tight_layout(rect=[0, 0.04, 1, 0.95])
    return fig


def build_prediction_figure(
    dataset: DBHPatchDataset,
    model: torch.nn.Module,
    patch_size: int,
    chosen_indices: list[int],
    processed_name: str,
    split: str,
    figure_columns: int = 1,
    summary_only: bool = False,
) -> plt.Figure:
    representation_specs = list_raster_representation_specs()
    if summary_only and representation_specs:
        representation_specs = [representation_specs[-1]]
    fig, axes, columns, rows_per_sample = create_sample_panel_canvas(
        sample_count=max(len(chosen_indices), 1),
        panels_per_sample=len(representation_specs),
        max_columns=figure_columns,
    )

    abs_errors = []
    with torch.no_grad():
        for row_idx, idx in enumerate(chosen_indices):
            sample = dataset[idx]
            raw_patch = sample["image"].squeeze(0).numpy()
            image = torch.from_numpy(normalize_raster(raw_patch)).unsqueeze(0).unsqueeze(0).float()
            height_scalar = sample.get("height_m")
            if isinstance(height_scalar, torch.Tensor):
                height_scalar = height_scalar.reshape(1, 1)
            species_features = sample.get("species_feature")
            if isinstance(species_features, torch.Tensor):
                species_features = species_features.reshape(1, -1)
            pred = float(
                model(image, height_scalar=height_scalar, species_features=species_features).item()
                if getattr(model, "include_height_scalar", False) or getattr(model, "include_species_features", False)
                else model(image).item()
            )
            true = float(sample["dbh_cm"].item())
            err = pred - true
            abs_errors.append(abs(err))

            representations = build_raster_representations(raw_patch)
            species_label = get_species_name(sample.get("species"))
            title = (
                f"tree={sample['tree_id']} | plot={sample['plot_id']} | split={split}\n"
                f"true={true:.1f} | pred={pred:.1f} | err={err:+.1f} cm\n"
                f"species={species_label}"
            )
            for col_idx, spec in enumerate(representation_specs):
                ax = axis_for_sample_panel(axes, row_idx, col_idx, columns, rows_per_sample)
                ax.imshow(representations[spec.key], cmap=spec.cmap)
                ax.scatter(
                    [patch_size // 2],
                    [patch_size // 2],
                    s=24,
                    facecolors="none",
                    edgecolors="white",
                    linewidths=1.0,
                )
                ax.set_title(f"{spec.title}\n{title}", fontsize=9)
                ax.set_xticks([])
                ax.set_yticks([])

    mean_abs_error = float(np.mean(abs_errors)) if abs_errors else float("nan")
    hide_unused_sample_axes(axes, max(len(chosen_indices), 1), len(representation_specs), columns, rows_per_sample)
    fig.suptitle(
        f"DBH prediction inspection | processed={processed_name} | split={split} | mean abs err={mean_abs_error:.2f}",
        fontsize=12,
    )
    fig.legend(handles=[_dbh_center_legend_handle()], loc="lower center", ncol=1, frameon=False, bbox_to_anchor=(0.5, 0.01))
    fig.tight_layout(rect=[0, 0.04, 1, 0.95])
    return fig
