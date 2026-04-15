from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt

from _bootstrap import ensure_src_path

ensure_src_path()

from arboretum_ml.config.defaults import DEFAULT_INDEX_CSV, DEFAULT_REFINED_INDEX_CSV, DEFAULT_SPECIES_ID
from arboretum_ml.pipelines.tree_position_refinement import RefinementConfig, refine_tree_positions


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Refine tree positions by snapping labels to nearby CHM apex candidates.")
    parser.add_argument("--processed-name", type=str, required=True, help="Folder name inside data/processed containing tree_index.csv")
    parser.add_argument("--input-csv", type=str, default=DEFAULT_INDEX_CSV, help="Input CSV filename inside the processed folder.")
    parser.add_argument("--output-csv", type=str, default=DEFAULT_REFINED_INDEX_CSV, help="Output CSV filename inside the processed folder.")
    parser.add_argument("--search-radius-px", type=int, default=4, help="Search radius in pixels around the original point.")
    parser.add_argument("--max-move-px", type=float, default=3.0, help="Maximum allowed move distance in pixels.")
    parser.add_argument("--distance-penalty", type=float, default=0.35, help="Penalty weight subtracted per pixel of movement when scoring candidates.")
    parser.add_argument("--min-height-gain", type=float, default=0.0, help="Minimum CHM height gain required before accepting a refined point.")
    parser.add_argument("--min-score-gain", type=float, default=0.0, help="Minimum score gain required before accepting a refined point.")
    parser.add_argument("--comparison-patch-size", type=int, default=33, help="Odd patch size in pixels for before/after comparison plots.")
    parser.add_argument("--num-samples", type=int, default=9, help="Number of random comparison samples to display.")
    parser.add_argument("--species-id", type=int, default=DEFAULT_SPECIES_ID, help="Species ID filter. Defaults to 2 for the current DBH modeling workflow.")
    parser.add_argument("--figure-path", type=str, default=None, help="Optional PNG path for saving the comparison figure.")
    parser.add_argument("--no-show", action="store_true", help="Do not open a matplotlib window.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = refine_tree_positions(
        RefinementConfig(
            processed_name=args.processed_name,
            input_csv=args.input_csv,
            output_csv=args.output_csv,
            search_radius_px=args.search_radius_px,
            max_move_px=args.max_move_px,
            distance_penalty=args.distance_penalty,
            min_height_gain=args.min_height_gain,
            min_score_gain=args.min_score_gain,
            comparison_patch_size=args.comparison_patch_size,
            num_samples=args.num_samples,
            species_id=args.species_id,
        ),
        progress=print,
    )

    if result.figure is None:
        return

    if args.figure_path:
        figure_path = Path(args.figure_path)
        figure_path.parent.mkdir(parents=True, exist_ok=True)
        result.figure.savefig(figure_path, dpi=180, bbox_inches="tight")
        print(f"  figure:  {figure_path}")

    if args.no_show:
        plt.close(result.figure)
    else:
        plt.show()


if __name__ == "__main__":
    main()
