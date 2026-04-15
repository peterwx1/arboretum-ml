from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt

from _bootstrap import ensure_src_path

ensure_src_path()

from arboretum_ml.pipelines.tree_center_inspection import TreeCenterPredictionInspectionConfig, inspect_tree_center_predictions


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect tree-center model predictions against cached tiles.")
    parser.add_argument("--processed-name", type=str, required=True)
    parser.add_argument("--model-name", type=str, required=True)
    parser.add_argument("--index-csv", type=str, default="tree_index_refined.csv")
    parser.add_argument("--tile-size", type=int, default=None)
    parser.add_argument("--position-mode", type=str, default=None)
    parser.add_argument("--heatmap-sigma-px", type=float, default=None)
    parser.add_argument("--peak-threshold", type=float, default=None)
    parser.add_argument("--min-peak-distance-px", type=int, default=None)
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--num-samples", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--figure", type=str, default=None, help="Optional PNG path for saving the inspection figure.")
    parser.add_argument("--show", action="store_true", help="Display the figure after generation.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = inspect_tree_center_predictions(
        TreeCenterPredictionInspectionConfig(
            processed_name=args.processed_name,
            model_name=args.model_name,
            index_csv=args.index_csv,
            tile_size=args.tile_size,
            position_mode=args.position_mode,
            heatmap_sigma_px=args.heatmap_sigma_px,
            peak_threshold=args.peak_threshold,
            min_peak_distance_px=args.min_peak_distance_px,
            num_samples=args.num_samples,
            seed=args.seed,
            split=args.split,
        )
    )

    if args.figure:
        figure_path = Path(args.figure)
        figure_path.parent.mkdir(parents=True, exist_ok=True)
        result.figure.savefig(figure_path, dpi=180, bbox_inches="tight")
        print(f"  figure: {figure_path}")

    if args.show:
        plt.show()
    else:
        plt.close(result.figure)


if __name__ == "__main__":
    main()
