from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt

from _bootstrap import ensure_src_path

ensure_src_path()

from arboretum_ml.config.defaults import DEFAULT_NUM_SAMPLES, DEFAULT_PATCH_SIZE
from arboretum_ml.pipelines.dbh_inspection import PatchInspectionConfig, inspect_dbh_patches


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect extracted DBH training patches.")
    parser.add_argument("--processed-name", type=str, required=True, help="Folder name inside data/processed containing tree_index.csv")
    parser.add_argument("--index-csv", type=str, default="tree_index.csv", help="CSV filename inside the processed folder.")
    parser.add_argument("--patch-size", type=int, default=DEFAULT_PATCH_SIZE, help="Odd patch size in pixels.")
    parser.add_argument("--num-samples", type=int, default=DEFAULT_NUM_SAMPLES, help="Number of random samples to show.")
    parser.add_argument("--figure-path", type=str, default=None, help="Optional PNG path for saving the patch grid.")
    parser.add_argument("--no-show", action="store_true", help="Do not open a matplotlib window.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = inspect_dbh_patches(
        PatchInspectionConfig(
            processed_name=args.processed_name,
            index_csv=args.index_csv,
            patch_size=args.patch_size,
            num_samples=args.num_samples,
        )
    )

    if args.figure_path:
        figure_path = Path(args.figure_path)
        figure_path.parent.mkdir(parents=True, exist_ok=True)
        result.figure.savefig(figure_path, dpi=180, bbox_inches="tight")
        print(f"Saved figure: {figure_path}")

    if args.no_show:
        plt.close(result.figure)
    else:
        plt.show()


if __name__ == "__main__":
    main()
