from __future__ import annotations

from dataclasses import dataclass, field

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from arboretum_ml.visualization.inspection_layout import axis_for_sample_panel, create_sample_panel_canvas, hide_unused_sample_axes


@dataclass(slots=True)
class TransitionOverlay:
    points: list[tuple[float, float]]
    marker: str
    color: str
    label: str | None = None
    size: float = 30.0
    edgecolor: str | None = None
    linewidth: float = 0.9


@dataclass(slots=True)
class UnetTransitionPanel:
    label: str
    image: np.ndarray
    cmap: str = "magma"
    valid_mask: np.ndarray | None = None
    overlays: list[TransitionOverlay] = field(default_factory=list)
    channel_count: int | None = None
    spatial_shape: tuple[int, int] | None = None
    signed: bool = False


@dataclass(slots=True)
class UnetTransitionSample:
    title: str
    panels: list[UnetTransitionPanel]


def _mask_for_display(array: np.ndarray, valid_mask: np.ndarray | None) -> np.ndarray:
    display = np.asarray(array, dtype=np.float32).copy()
    if valid_mask is None:
        return display
    mask = np.asarray(valid_mask, dtype=np.float32)
    if mask.shape != display.shape:
        return display
    display[mask <= 0.5] = np.nan
    return display


def _activation_limits(array: np.ndarray, signed: bool = False) -> tuple[float | None, float | None]:
    finite = np.asarray(array, dtype=np.float32)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return None, None
    if signed or (float(np.min(finite)) < 0.0 < float(np.max(finite))):
        bound = max(abs(float(np.min(finite))), abs(float(np.max(finite))))
        return -bound, bound
    return None, None


def _scatter_overlays(ax: plt.Axes, overlays: list[TransitionOverlay]) -> list[Line2D]:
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


def _panel_title(panel: UnetTransitionPanel) -> str:
    details: list[str] = []
    if panel.channel_count is not None:
        details.append(f"{int(panel.channel_count)}ch")
    if panel.spatial_shape is not None:
        height, width = panel.spatial_shape
        details.append(f"{int(height)}x{int(width)}")
    if not details:
        return panel.label
    return f"{panel.label}\n{' | '.join(details)}"


def build_unet_transition_figure(
    *,
    samples: list[UnetTransitionSample],
    suptitle: str,
    figure_columns: int = 3,
) -> plt.Figure:
    panels_per_sample = max((len(sample.panels) for sample in samples), default=1)
    fig, axes, columns, rows_per_sample = create_sample_panel_canvas(
        sample_count=max(len(samples), 1),
        panels_per_sample=panels_per_sample,
        max_columns=figure_columns,
        panel_width=4.1,
        panel_height=3.65,
    )

    legend_handles: dict[str, Line2D] = {}
    for sample_index, sample in enumerate(samples):
        for panel_index, panel in enumerate(sample.panels):
            axis = axis_for_sample_panel(axes, sample_index, panel_index, columns, rows_per_sample)
            display = _mask_for_display(panel.image, panel.valid_mask)
            vmin, vmax = _activation_limits(display, signed=panel.signed)
            axis.imshow(display, cmap=panel.cmap, vmin=vmin, vmax=vmax)
            for handle in _scatter_overlays(axis, panel.overlays):
                legend_handles.setdefault(handle.get_label(), handle)
            title = _panel_title(panel)
            if sample.title:
                title = f"{title}\n{sample.title}"
            axis.set_title(title, fontsize=8.5)
            axis.set_xticks([])
            axis.set_yticks([])

    hide_unused_sample_axes(axes, max(len(samples), 1), panels_per_sample, columns, rows_per_sample)
    fig.suptitle(suptitle, fontsize=12)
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
