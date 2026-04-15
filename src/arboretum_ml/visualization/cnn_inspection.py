from __future__ import annotations

from dataclasses import dataclass, field

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from arboretum_ml.visualization.inspection_layout import axis_for_sample_panel, create_sample_panel_canvas, hide_unused_sample_axes


@dataclass(slots=True)
class KernelOverlay:
    points: list[tuple[float, float]]
    marker: str
    color: str
    label: str | None = None
    size: float = 30.0
    edgecolor: str | None = None
    linewidth: float = 0.9


@dataclass(slots=True)
class KernelInspectionSample:
    input_image: np.ndarray
    activation_map: np.ndarray
    title: str
    input_cmap: str = "viridis"
    activation_cmap: str | None = None
    input_valid_mask: np.ndarray | None = None
    activation_valid_mask: np.ndarray | None = None
    input_overlays: list[KernelOverlay] = field(default_factory=list)


def _mask_for_display(array: np.ndarray, valid_mask: np.ndarray | None) -> np.ndarray:
    display = np.asarray(array, dtype=np.float32).copy()
    if valid_mask is None:
        return display
    mask = np.asarray(valid_mask, dtype=np.float32)
    if mask.shape != display.shape:
        return display
    display[mask <= 0.5] = np.nan
    return display


def _activation_limits(array: np.ndarray) -> tuple[float | None, float | None]:
    finite = np.asarray(array, dtype=np.float32)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return None, None
    min_value = float(np.min(finite))
    max_value = float(np.max(finite))
    if min_value < 0.0 < max_value:
        bound = max(abs(min_value), abs(max_value))
        return -bound, bound
    return None, None


def _choose_activation_cmap(array: np.ndarray, preferred: str | None = None) -> str:
    if preferred:
        return preferred
    finite = np.asarray(array, dtype=np.float32)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return "magma"
    return "coolwarm" if float(np.min(finite)) < 0.0 < float(np.max(finite)) else "magma"


def _scatter_overlays(ax: plt.Axes, overlays: list[KernelOverlay]) -> list[Line2D]:
    handles: list[Line2D] = []
    for overlay in overlays:
        if not overlay.points:
            continue
        x_values = [point[0] for point in overlay.points]
        y_values = [point[1] for point in overlay.points]
        scatter_kwargs = {
            "s": float(overlay.size),
            "c": overlay.color,
            "marker": overlay.marker,
            "linewidths": float(overlay.linewidth),
        }
        if overlay.marker not in {"+", "x", "|", "_"}:
            scatter_kwargs["edgecolors"] = overlay.edgecolor or "white"
        ax.scatter(x_values, y_values, **scatter_kwargs)
        if overlay.label:
            handles.append(
                Line2D(
                    [0],
                    [0],
                    marker=overlay.marker,
                    linestyle="None",
                    markersize=max(6.0, np.sqrt(float(overlay.size))),
                    markerfacecolor=overlay.color if overlay.marker not in {"+", "x", "|", "_"} else "none",
                    markeredgecolor=overlay.edgecolor or overlay.color,
                    color=overlay.color,
                    label=overlay.label,
                )
            )
    return handles


def build_kernel_inspection_figure(
    *,
    samples: list[KernelInspectionSample],
    kernel_label: str,
    figure_columns: int = 1,
    suptitle: str,
) -> plt.Figure:
    fig, axes, columns, rows_per_sample = create_sample_panel_canvas(
        sample_count=max(len(samples), 1),
        panels_per_sample=2,
        max_columns=figure_columns,
    )

    legend_handles: dict[str, Line2D] = {}
    for sample_index, sample in enumerate(samples):
        input_ax = axis_for_sample_panel(axes, sample_index, 0, columns, rows_per_sample)
        input_ax.imshow(_mask_for_display(sample.input_image, sample.input_valid_mask), cmap=sample.input_cmap)
        for handle in _scatter_overlays(input_ax, sample.input_overlays):
            legend_handles.setdefault(handle.get_label(), handle)
        input_ax.set_title(f"Input view\n{sample.title}", fontsize=9)
        input_ax.set_xticks([])
        input_ax.set_yticks([])

        activation_ax = axis_for_sample_panel(axes, sample_index, 1, columns, rows_per_sample)
        activation_display = _mask_for_display(sample.activation_map, sample.activation_valid_mask)
        vmin, vmax = _activation_limits(activation_display)
        activation_ax.imshow(
            activation_display,
            cmap=_choose_activation_cmap(activation_display, sample.activation_cmap),
            vmin=vmin,
            vmax=vmax,
        )
        activation_ax.set_title(f"Selected input channel\n{sample.title}", fontsize=9)
        activation_ax.set_xticks([])
        activation_ax.set_yticks([])

    hide_unused_sample_axes(axes, max(len(samples), 1), 2, columns, rows_per_sample)
    fig.suptitle(f"{suptitle} | {kernel_label}", fontsize=12)
    if legend_handles:
        fig.legend(
            handles=list(legend_handles.values()),
            loc="lower center",
            ncol=min(4, max(1, len(legend_handles))),
            frameon=False,
            bbox_to_anchor=(0.5, 0.01),
        )
        fig.tight_layout(rect=[0, 0.04, 1, 0.95])
    else:
        fig.tight_layout(rect=[0, 0.02, 1, 0.95])
    return fig
