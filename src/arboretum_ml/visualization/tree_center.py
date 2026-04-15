from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

from arboretum_ml.config.species import get_species_name, normalize_species_id
from arboretum_ml.data.raster_representations import build_raster_representations, list_raster_representation_specs
from arboretum_ml.data.tree_center_dataset import TreeCenterTileDataset
from arboretum_ml.training.tree_center_heatmap import (
    build_tree_center_input_tensor,
    collapse_tree_center_heatmap_channels,
    decode_tree_center_species_peaks,
)
from arboretum_ml.visualization.inspection_layout import axis_for_sample_panel, create_sample_panel_canvas, hide_unused_sample_axes


def plot_tree_center_training_history(history: list[dict], run_name: str) -> plt.Figure:
    history_df = pd.DataFrame(history)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    if history_df.empty:
        for ax in axes:
            ax.text(0.5, 0.5, "No training history available", ha="center", va="center")
            ax.axis("off")
        fig.suptitle(f"Tree-center training history | {run_name}")
        fig.tight_layout()
        return fig

    axes[0].plot(history_df["epoch"], history_df["train_loss"], color="#0f766e", linewidth=2.0, label="Train loss")
    axes[0].plot(history_df["epoch"], history_df["val_loss"], color="#334155", linewidth=1.8, label="Val loss")
    axes[0].set_title("Heatmap Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("BCE loss")
    axes[0].grid(alpha=0.2)
    axes[0].legend()

    axes[1].plot(history_df["epoch"], history_df["val_center_distance_px"], color="#b45309", linewidth=2.0, label="Val center distance")
    if "val_recall_3px" in history_df:
        axes[1].plot(history_df["epoch"], history_df["val_recall_3px"], color="#2563eb", linewidth=1.6, label="Val recall@3px")
    axes[1].set_title("Localization Metrics")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Pixels / ratio")
    axes[1].grid(alpha=0.2)
    axes[1].legend()

    fig.suptitle(f"Tree-center training history | {run_name}")
    fig.tight_layout()
    return fig


def _scatter_points(ax, points: list[tuple[float, float]], color: str, marker: str, label: str | None = None) -> None:
    if not points:
        return
    x_values = [point[0] for point in points]
    y_values = [point[1] for point in points]
    scatter_kwargs = {
        "s": 28,
        "c": color,
        "marker": marker,
        "linewidths": 0.8,
        "label": label,
    }
    if marker not in {"+", "x", "|", "_"}:
        scatter_kwargs["edgecolors"] = "white"
    ax.scatter(x_values, y_values, **scatter_kwargs)


def _scatter_outlined_markers(
    ax,
    x_values: list[float],
    y_values: list[float],
    *,
    colors,
    marker: str,
    size: float,
    inner_linewidth: float,
    outline_linewidth: float,
) -> None:
    if not x_values:
        return
    if marker in {"+", "x", "|", "_"}:
        ax.scatter(
            x_values,
            y_values,
            s=float(size) * 1.25,
            c="white",
            marker=marker,
            linewidths=float(outline_linewidth),
            zorder=5,
        )
        ax.scatter(
            x_values,
            y_values,
            s=size,
            c=colors,
            marker=marker,
            linewidths=float(inner_linewidth),
            zorder=6,
        )
        return

    ax.scatter(
        x_values,
        y_values,
        s=size,
        c=colors,
        marker=marker,
        linewidths=float(inner_linewidth),
        edgecolors="white",
        zorder=6,
    )


def _scatter_anchor(ax, tile_size: int, label: str | None = None) -> None:
    center = tile_size // 2
    ax.scatter(
        [center],
        [center],
        s=64,
        c="#fbbf24",
        marker="*",
        linewidths=0.8,
        edgecolors="#111827",
        label=label,
    )


def _scatter_target_records(ax, target_records: list[dict[str, object]], marker: str = "o") -> None:
    x_values = [float(record.get("x", 0.0)) for record in target_records]
    y_values = [float(record.get("y", 0.0)) for record in target_records]
    colors = [_species_color(get_species_name(record.get("species"))) for record in target_records]
    _scatter_outlined_markers(
        ax,
        x_values,
        y_values,
        colors=colors,
        marker=marker,
        size=42 if marker in {"+", "x"} else 34,
        inner_linewidth=1.3 if marker in {"+", "x"} else 0.9,
        outline_linewidth=2.8 if marker in {"+", "x"} else 0.0,
    )


def _scatter_predicted_species_points(ax, pred_points: list[dict[str, object]]) -> None:
    x_values = [float(point.get("x", 0.0)) for point in pred_points]
    y_values = [float(point.get("y", 0.0)) for point in pred_points]
    colors = [_species_color(str(point.get("species_label", ""))) for point in pred_points]
    _scatter_outlined_markers(
        ax,
        x_values,
        y_values,
        colors=colors,
        marker="x",
        size=44,
        inner_linewidth=1.5,
        outline_linewidth=3.0,
    )


def _build_tree_center_legend(prediction_mode: bool) -> list[Line2D]:
    handles = [
        Line2D([0], [0], marker="*", linestyle="None", markersize=10, markerfacecolor="#fbbf24", markeredgecolor="#111827", label="Sampling anchor"),
        Line2D([0], [0], marker="o", linestyle="None", markersize=7, markerfacecolor="white", markeredgecolor="#111827", label="Labeled center"),
        Line2D([0], [0], marker="+", linestyle="None", markersize=9, color="#4ade80", label="Ground-truth center"),
    ]
    if prediction_mode:
        handles.append(Line2D([0], [0], marker="x", linestyle="None", markersize=8, color="#60a5fa", label="Predicted center"))
    return handles


def _species_color(species_label: str) -> str:
    normalized = str(species_label or "").strip().lower()
    if normalized == "norway spruce":
        return "#0f766e"
    if normalized == "birch":
        return "#2563eb"
    if normalized == "beech":
        return "#b45309"
    if normalized == "other / unknown":
        return "#7c3aed"
    return "#475569"


def _species_legend_handles(species_labels: list[str]) -> list[Patch]:
    labels = [label for label in species_labels if str(label or "").strip()]
    return [Patch(facecolor=_species_color(label), edgecolor="none", label=label) for label in labels]


def _anchor_xy(sample: dict[str, object], tile_size: int) -> tuple[float, float]:
    x_value = sample.get("anchor_x_local", tile_size // 2)
    y_value = sample.get("anchor_y_local", tile_size // 2)
    try:
        return float(x_value), float(y_value)
    except (TypeError, ValueError):
        return float(tile_size // 2), float(tile_size // 2)


def _scatter_anchor_point(ax, sample: dict[str, object], tile_size: int, label: str | None = None) -> None:
    anchor_x, anchor_y = _anchor_xy(sample, tile_size)
    ax.scatter(
        [anchor_x],
        [anchor_y],
        s=64,
        c="#fbbf24",
        marker="*",
        linewidths=0.8,
        edgecolors="#111827",
        label=label,
    )


def _mask_for_display(array: np.ndarray, valid_mask: np.ndarray | None) -> np.ndarray:
    display = np.asarray(array, dtype=np.float32).copy()
    if valid_mask is None:
        return display
    mask = np.asarray(valid_mask, dtype=np.float32)
    if mask.shape != display.shape:
        return display
    display[mask <= 0.5] = np.nan
    return display


def _species_summary_label(sample: dict[str, object]) -> str:
    summary = str(sample.get("species_summary", "") or "").strip()
    if summary:
        return summary
    anchor_species = sample.get("anchor_species", sample.get("species"))
    return get_species_name(anchor_species)


def _point_distance(point_a: tuple[float, float], point_b: tuple[float, float]) -> float:
    return float(np.sqrt(((point_a[0] - point_b[0]) ** 2) + ((point_a[1] - point_b[1]) ** 2)))


def _species_match_summary(
    target_records: list[dict[str, object]],
    pred_points: list[dict[str, object]],
    tolerance_px: float = 3.0,
) -> tuple[dict[str, object], int]:
    if not target_records:
        return {
            "matched_total": 0,
            "missed_total": 0,
            "species_correct_total": 0,
            "species_wrong_total": 0,
            "false_positives": max(len(pred_points), 0),
            "target_total": 0,
            "species_stats": {},
        }, max(len(pred_points), 0)

    pred_xy = [(float(point.get("x", 0.0)), float(point.get("y", 0.0))) for point in pred_points]
    pred_species_labels = [str(point.get("species_label", "") or get_species_name(point.get("species_id"))) for point in pred_points]
    candidates: list[tuple[float, int, int]] = []
    for gt_idx, record in enumerate(target_records):
        gt_point = (float(record["x"]), float(record["y"]))
        for pred_idx, pred_point in enumerate(pred_xy):
            distance = _point_distance(gt_point, pred_point)
            if distance <= tolerance_px:
                candidates.append((distance, gt_idx, pred_idx))
    candidates.sort(key=lambda item: item[0])

    matched_gt: set[int] = set()
    matched_pred: set[int] = set()
    species_stats: dict[str, dict[str, int]] = {}
    matched_total = 0
    species_correct = 0

    for record in target_records:
        species_label = get_species_name(record.get("species"))
        bucket = species_stats.setdefault(
            species_label,
            {"matched": 0, "missed": 0, "correct": 0, "wrong": 0, "total": 0, "predicted_total": 0, "instance_fp": 0, "species_fp": 0},
        )
        bucket["total"] += 1

    for species_label in pred_species_labels:
        bucket = species_stats.setdefault(
            species_label,
            {"matched": 0, "missed": 0, "correct": 0, "wrong": 0, "total": 0, "predicted_total": 0, "instance_fp": 0, "species_fp": 0},
        )
        bucket["predicted_total"] += 1

    for _distance, gt_idx, pred_idx in candidates:
        if gt_idx in matched_gt or pred_idx in matched_pred:
            continue
        matched_gt.add(gt_idx)
        matched_pred.add(pred_idx)
        matched_total += 1
        record = target_records[gt_idx]
        species_label = get_species_name(record.get("species"))
        predicted_species_label = pred_species_labels[pred_idx]
        bucket = species_stats.setdefault(
            species_label,
            {"matched": 0, "missed": 0, "correct": 0, "wrong": 0, "total": 0, "predicted_total": 0, "instance_fp": 0, "species_fp": 0},
        )
        bucket["matched"] += 1
        if normalize_species_id(record.get("species")) == normalize_species_id(pred_points[pred_idx].get("species_id")):
            bucket["correct"] += 1
            species_correct += 1
        else:
            bucket["wrong"] += 1
            predicted_bucket = species_stats.setdefault(
                predicted_species_label,
                {"matched": 0, "missed": 0, "correct": 0, "wrong": 0, "total": 0, "predicted_total": 0, "instance_fp": 0, "species_fp": 0},
            )
            predicted_bucket["species_fp"] += 1

    for gt_idx, record in enumerate(target_records):
        if gt_idx in matched_gt:
            continue
        species_label = get_species_name(record.get("species"))
        bucket = species_stats.setdefault(
            species_label,
            {"matched": 0, "missed": 0, "correct": 0, "wrong": 0, "total": 0, "predicted_total": 0, "instance_fp": 0, "species_fp": 0},
        )
        bucket["missed"] += 1

    false_positives = max(len(pred_points) - matched_total, 0)
    for pred_idx, species_label in enumerate(pred_species_labels):
        if pred_idx in matched_pred:
            continue
        bucket = species_stats.setdefault(
            species_label,
            {"matched": 0, "missed": 0, "correct": 0, "wrong": 0, "total": 0, "predicted_total": 0, "instance_fp": 0, "species_fp": 0},
        )
        bucket["instance_fp"] += 1
        bucket["species_fp"] += 1

    return {
        "matched_total": matched_total,
        "missed_total": max(len(target_records) - matched_total, 0),
        "species_correct_total": species_correct,
        "species_wrong_total": max(matched_total - species_correct, 0),
        "false_positives": false_positives,
        "target_total": len(target_records),
        "predicted_total": len(pred_points),
        "species_stats": species_stats,
    }, false_positives


def _format_species_match_summary(summary: dict[str, object]) -> str:
    target_total = int(summary.get("target_total", 0))
    matched_total = int(summary.get("matched_total", 0))
    false_positives = int(summary.get("false_positives", 0))
    parts = [
        f"All trees: TP({matched_total}/{target_total}) - FP({false_positives})",
    ]
    species_stats = summary.get("species_stats", {})
    if isinstance(species_stats, dict):
        for species_label, counts in species_stats.items():
            if not isinstance(counts, dict):
                continue
            total = int(counts.get("total", 0))
            parts.append(
                f"{species_label} instance: TP({int(counts.get('matched', 0))}/{total}) - FP({int(counts.get('instance_fp', 0))}) "
                f"Species: TP({int(counts.get('correct', 0))}/{total}) - FP({int(counts.get('species_fp', 0))})"
            )
    return "\n".join(parts)


def _tile_context_label(sample: dict[str, object]) -> str:
    bits = [f"targets={sample['target_count']}", f"mix={_species_summary_label(sample)}"]
    valid_fraction = sample.get("valid_fraction")
    try:
        valid_fraction_value = float(valid_fraction)
    except (TypeError, ValueError):
        valid_fraction_value = None
    if valid_fraction_value is not None and valid_fraction_value < 0.995:
        bits.append(f"valid={valid_fraction_value * 100.0:.0f}%")
    return " | ".join(bits)


def build_tree_center_tile_figure(
    dataset: TreeCenterTileDataset,
    tile_size: int,
    chosen_indices: list[int],
    processed_name: str,
    figure_columns: int = 5,
) -> plt.Figure:
    representation_specs = list_raster_representation_specs()
    panel_count = len(representation_specs) + 1
    fig, axes, columns, rows_per_sample = create_sample_panel_canvas(
        sample_count=max(len(chosen_indices), 1),
        panels_per_sample=panel_count,
        max_columns=figure_columns,
    )

    for row_idx, idx in enumerate(chosen_indices):
        sample = dataset[idx]
        raw_tile = sample["image"].squeeze(0).numpy()
        valid_mask = sample.get("valid_mask")
        if isinstance(valid_mask, torch.Tensor):
            valid_mask = valid_mask.squeeze(0).numpy()
        target_heatmap = sample["heatmap"].squeeze(0).numpy()
        gt_points = dataset.get_target_points(idx)
        target_records = dataset.get_target_records(idx)
        representations = build_raster_representations(raw_tile, valid_mask=valid_mask)
        title = (
            f"seed={sample['anchor_tree_id']} | plot={sample['plot_id']} | stand={sample['stand_id']}\n"
            f"{_tile_context_label(sample)}"
        )

        for col_idx, spec in enumerate(representation_specs):
            ax = axis_for_sample_panel(axes, row_idx, col_idx, columns, rows_per_sample)
            ax.imshow(_mask_for_display(representations[spec.key], valid_mask), cmap=spec.cmap)
            _scatter_anchor_point(ax, sample, tile_size)
            _scatter_target_records(ax, target_records, marker="o")
            ax.set_title(f"{spec.title}\n{title}", fontsize=9)
            ax.set_xticks([])
            ax.set_yticks([])

        heatmap_ax = axis_for_sample_panel(axes, row_idx, len(representation_specs), columns, rows_per_sample)
        heatmap_ax.imshow(_mask_for_display(target_heatmap, valid_mask), cmap="inferno", vmin=0.0, vmax=1.0)
        _scatter_anchor_point(heatmap_ax, sample, tile_size)
        _scatter_target_records(heatmap_ax, target_records, marker="+")
        heatmap_ax.set_title(f"Target heatmap\n{title}", fontsize=9)
        heatmap_ax.set_xticks([])
        heatmap_ax.set_yticks([])

    hide_unused_sample_axes(axes, max(len(chosen_indices), 1), panel_count, columns, rows_per_sample)
    fig.suptitle(f"Tree-center tile inspection | processed={processed_name} | tile={tile_size}", fontsize=12)
    legend_handles = _build_tree_center_legend(prediction_mode=False)
    species_handles = _species_legend_handles(
        sorted({get_species_name(record.get("species")) for idx in chosen_indices for record in dataset.get_target_records(idx)})
    )
    fig.legend(
        handles=legend_handles + species_handles,
        loc="center left",
        ncol=1,
        frameon=False,
        bbox_to_anchor=(0.995, 0.5),
        borderaxespad=0.0,
    )
    fig.tight_layout(rect=[0, 0.02, 0.84, 0.95])
    return fig


def build_tree_center_prediction_figure(
    dataset: TreeCenterTileDataset,
    model: torch.nn.Module,
    tile_size: int,
    chosen_indices: list[int],
    processed_name: str,
    split: str,
    peak_threshold: float,
    min_peak_distance_px: int,
    figure_columns: int = 5,
    summary_only: bool = False,
) -> plt.Figure:
    representation_specs = [] if summary_only else list_raster_representation_specs()
    panel_count = 1 if summary_only else len(representation_specs) + 2
    fig, axes, columns, rows_per_sample = create_sample_panel_canvas(
        sample_count=max(len(chosen_indices), 1),
        panels_per_sample=panel_count,
        max_columns=figure_columns,
    )

    try:
        device = next(model.parameters()).device
    except StopIteration:
        device = torch.device("cpu")
    center_distances = []
    species_labels_in_view: set[str] = set()
    with torch.no_grad():
        for row_idx, idx in enumerate(chosen_indices):
            sample = dataset[idx]
            raw_tile = sample["image"].squeeze(0).numpy()
            valid_mask = sample.get("valid_mask")
            valid_mask_array = None
            if isinstance(valid_mask, torch.Tensor):
                valid_mask_array = valid_mask.squeeze(0).numpy()
                valid_mask_tensor = valid_mask.reshape(1, 1, *valid_mask.shape[-2:]).float().to(device)
            else:
                valid_mask_tensor = None
            raw_input_tensor = torch.from_numpy(raw_tile).unsqueeze(0).unsqueeze(0).float().to(device)
            input_tensor = build_tree_center_input_tensor(
                raw_input_tensor,
                valid_mask_tensor,
                image_channels=int(getattr(model, "image_channels", 1)),
                feature_keys=getattr(model, "input_feature_keys", None),
            )
            species_features = sample.get("species_feature")
            if isinstance(species_features, torch.Tensor):
                species_features = species_features.reshape(1, -1).to(device)
            pred_logits = model(input_tensor, valid_mask=valid_mask_tensor, species_features=species_features).detach().cpu().numpy()[0]
            pred_species_heatmap = torch.sigmoid(torch.from_numpy(pred_logits)).numpy()
            pred_heatmap = collapse_tree_center_heatmap_channels(pred_species_heatmap)
            if valid_mask_array is not None:
                pred_heatmap = pred_heatmap * valid_mask_array
                pred_species_heatmap = pred_species_heatmap * valid_mask_array[None, :, :]
            gt_heatmap = sample["heatmap"].squeeze(0).numpy()
            gt_points = dataset.get_target_points(idx)
            target_records = dataset.get_target_records(idx)
            pred_points = decode_tree_center_species_peaks(
                pred_species_heatmap if pred_species_heatmap.ndim == 3 and pred_species_heatmap.shape[0] > 1 else pred_heatmap,
                logits=pred_logits if pred_logits.ndim == 3 and pred_logits.shape[0] > 1 else None,
                peak_threshold=peak_threshold,
                min_peak_distance_px=min_peak_distance_px,
                output_species_ids=getattr(model, "output_species_ids", None),
            )
            pred_xy = [(float(point["x"]), float(point["y"])) for point in pred_points]
            if gt_points and pred_xy:
                center_distances.append(float(np.mean([min(np.sqrt(((gt_x - px) ** 2) + ((gt_y - py) ** 2)) for px, py in pred_xy) for gt_x, gt_y in gt_points])))
            summary_payload, _false_positives = _species_match_summary(target_records, pred_points, tolerance_px=3.0)
            match_summary = _format_species_match_summary(summary_payload)
            for record in target_records:
                species_labels_in_view.add(get_species_name(record.get("species")))
            for point in pred_points:
                species_labels_in_view.add(str(point.get("species_label", "")))
            detected_total = int(summary_payload.get("matched_total", 0))

            title = (
                f"seed={sample['anchor_tree_id']} | plot={sample['plot_id']} | split={split}\n"
                f"detected={detected_total}/{len(gt_points)} | {_tile_context_label(sample)}"
            )

            if not summary_only:
                representations = build_raster_representations(raw_tile, valid_mask=valid_mask_array)
                for col_idx, spec in enumerate(representation_specs):
                    ax = axis_for_sample_panel(axes, row_idx, col_idx, columns, rows_per_sample)
                    ax.imshow(_mask_for_display(representations[spec.key], valid_mask_array), cmap=spec.cmap)
                    _scatter_anchor_point(ax, sample, tile_size)
                    _scatter_target_records(ax, target_records, marker="o")
                    ax.set_title(f"{spec.title}\n{title}", fontsize=9)
                    ax.set_xticks([])
                    ax.set_yticks([])

                gt_ax = axis_for_sample_panel(axes, row_idx, len(representation_specs), columns, rows_per_sample)
                gt_ax.imshow(_mask_for_display(gt_heatmap, valid_mask_array), cmap="inferno", vmin=0.0, vmax=1.0)
                _scatter_anchor_point(gt_ax, sample, tile_size)
                _scatter_target_records(gt_ax, target_records, marker="+")
                gt_ax.set_title(f"Target heatmap\n{title}", fontsize=9)
                gt_ax.set_xticks([])
                gt_ax.set_yticks([])

            pred_panel_index = 0 if summary_only else len(representation_specs) + 1
            pred_ax = axis_for_sample_panel(axes, row_idx, pred_panel_index, columns, rows_per_sample)
            pred_ax.imshow(_mask_for_display(pred_heatmap, valid_mask_array), cmap="inferno", vmin=0.0, vmax=1.0)
            _scatter_anchor_point(pred_ax, sample, tile_size)
            _scatter_target_records(pred_ax, target_records, marker="+")
            _scatter_predicted_species_points(pred_ax, pred_points)
            pred_ax.set_title(f"Predicted heatmap\n{title}", fontsize=9)
            summary_label = pred_ax.set_xlabel(match_summary, fontsize=7.5, labelpad=10, color="#334155")
            summary_label.set_multialignment("left")
            summary_label.set_bbox(
                {
                    "boxstyle": "round,pad=0.34",
                    "facecolor": (0.97, 0.98, 0.99, 0.96),
                    "edgecolor": (0.2, 0.26, 0.34, 0.18),
                    "linewidth": 0.8,
                }
            )
            pred_ax.set_xticks([])
            pred_ax.set_yticks([])

    mean_center_distance = float(np.mean(center_distances)) if center_distances else float("nan")
    hide_unused_sample_axes(axes, max(len(chosen_indices), 1), panel_count, columns, rows_per_sample)
    fig.suptitle(
        f"Tree-center prediction inspection | processed={processed_name} | split={split} | mean center dist={mean_center_distance:.2f}px",
        fontsize=12,
    )
    legend_handles = _build_tree_center_legend(prediction_mode=True)
    species_handles = _species_legend_handles(sorted(label for label in species_labels_in_view if label))
    fig.legend(
        handles=legend_handles + species_handles,
        loc="center left",
        ncol=1,
        frameon=False,
        bbox_to_anchor=(0.995, 0.5),
        borderaxespad=0.0,
    )
    fig.tight_layout(rect=[0, 0.04, 0.84, 0.95], h_pad=2.2)
    return fig
