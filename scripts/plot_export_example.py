from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from _bootstrap import ensure_src_path

ensure_src_path()

from arboretum_ml.data.export_index import choose_export
from arboretum_ml.visualization.exports import build_export_figure, choose_plot_id


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot one export example with tree overlays.")
    parser.add_argument(
        "--export-name",
        type=str,
        default=None,
        help="Optional export folder name inside data/exports. If omitted, a random export is chosen.",
    )
    parser.add_argument(
        "--plot-id",
        type=str,
        default=None,
        help="Optional plot ID to visualize. If omitted, a random plot from the chosen export is selected.",
    )
    parser.add_argument("--figure-path", type=str, default=None, help="Optional PNG path for saving the figure.")
    parser.add_argument("--no-show", action="store_true", help="Do not open a matplotlib window.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    export_root = choose_export(args.export_name)
    if args.export_name is None:
        print(f"No export specified. Randomly selected export: {export_root.name}")

    plots_csv = export_root / "metadata" / "plots.csv"
    if not plots_csv.exists():
        raise FileNotFoundError(f"Missing plots.csv: {plots_csv}")

    plots_df = pd.read_csv(plots_csv)
    plot_id = choose_plot_id(plots_df, args.plot_id)
    if args.plot_id is None:
        print(f"No plot specified. Randomly selected plot: {plot_id}")

    fig = build_export_figure(export_root=export_root, plot_id=plot_id)

    if args.figure_path:
        figure_path = Path(args.figure_path)
        figure_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(figure_path, dpi=180, bbox_inches="tight")
        print(f"Saved figure: {figure_path}")

    if args.no_show:
        plt.close(fig)
    else:
        plt.show()


if __name__ == "__main__":
    main()
