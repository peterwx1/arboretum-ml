from __future__ import annotations

import math

import matplotlib.pyplot as plt


def create_sample_panel_canvas(
    sample_count: int,
    panels_per_sample: int,
    max_columns: int = 1,
    panel_width: float = 4.35,
    panel_height: float = 3.85,
) -> tuple[plt.Figure, list[list[plt.Axes]], int, int]:
    resolved_sample_count = max(1, int(sample_count))
    resolved_panels_per_sample = max(1, int(panels_per_sample))
    resolved_columns = max(1, min(int(max_columns or 1), resolved_panels_per_sample))
    rows_per_sample = max(1, int(math.ceil(resolved_panels_per_sample / resolved_columns)))
    total_rows = resolved_sample_count * rows_per_sample
    fig, axes = plt.subplots(
        total_rows,
        resolved_columns,
        figsize=(panel_width * resolved_columns, panel_height * total_rows),
        squeeze=False,
    )
    return fig, axes.tolist(), resolved_columns, rows_per_sample


def axis_for_sample_panel(
    axes: list[list[plt.Axes]],
    sample_index: int,
    panel_index: int,
    columns: int,
    rows_per_sample: int,
) -> plt.Axes:
    row_index = (sample_index * rows_per_sample) + (panel_index // columns)
    column_index = panel_index % columns
    return axes[row_index][column_index]


def hide_unused_sample_axes(
    axes: list[list[plt.Axes]],
    sample_count: int,
    panels_per_sample: int,
    columns: int,
    rows_per_sample: int,
) -> None:
    reserved_slots = rows_per_sample * columns
    for sample_index in range(max(1, int(sample_count))):
        for slot_index in range(int(panels_per_sample), reserved_slots):
            axis_for_sample_panel(axes, sample_index, slot_index, columns, rows_per_sample).axis("off")
