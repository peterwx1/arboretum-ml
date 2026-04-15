from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt

from _bootstrap import ensure_src_path

ensure_src_path()

from arboretum_ml.config.defaults import DEFAULT_NUM_SAMPLES, DEFAULT_REFINED_INDEX_CSV, DEFAULT_SEED
from arboretum_ml.pipelines.dbh_inspection import PredictionInspectionConfig, inspect_dbh_predictions


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect DBH predictions on random samples.")
    parser.add_argument("--processed-name", type=str, required=True)
    parser.add_argument("--model-name", type=str, required=True, help="Filename inside models/.")
    parser.add_argument("--index-csv", type=str, default=DEFAULT_REFINED_INDEX_CSV)
    parser.add_argument("--patch-size", type=int, default=None, help="If omitted, use patch size stored in the model checkpoint.")
    parser.add_argument("--position-mode", type=str, default=None, help="If omitted, use position mode stored in the model checkpoint.")
    parser.add_argument("--num-samples", type=int, default=DEFAULT_NUM_SAMPLES)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        choices=["all", "train", "val", "test"],
        help="Which split to inspect. Uses the same plot-level split logic as training.",
    )
    parser.add_argument("--figure-path", type=str, default=None, help="Optional PNG path for saving the inspection figure.")
    parser.add_argument("--no-show", action="store_true", help="Do not open a matplotlib window.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = inspect_dbh_predictions(
        PredictionInspectionConfig(
            processed_name=args.processed_name,
            model_name=args.model_name,
            index_csv=args.index_csv,
            patch_size=args.patch_size,
            position_mode=args.position_mode,
            num_samples=args.num_samples,
            seed=args.seed,
            split=args.split,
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
