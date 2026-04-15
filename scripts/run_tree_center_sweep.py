from __future__ import annotations

import argparse

from _bootstrap import ensure_src_path

ensure_src_path()

from arboretum_ml.training.tree_center_heatmap import TreeCenterSweepConfig, run_tree_center_sweep


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a tree-center hyperparameter sweep.")
    parser.add_argument("--processed-name", type=str, required=True)
    parser.add_argument("--index-csv", type=str, default="tree_index_refined.csv")
    parser.add_argument("--input-features", type=str, nargs="+", default=[], help="Optional subset of input feature keys to use or sweep.")
    parser.add_argument("--tile-sizes", type=int, nargs="+", default=[129])
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[16])
    parser.add_argument("--epochs-list", type=int, nargs="+", default=[300])
    parser.add_argument("--learning-rates", type=float, nargs="+", default=[1e-3])
    parser.add_argument("--optimizers", type=str, nargs="+", default=["adam"])
    parser.add_argument("--model-architecture", type=str, choices=["cnn", "unet"], default="cnn")
    parser.add_argument("--cnn-variants", type=str, nargs="+", default=["xl"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--position-modes", type=str, nargs="+", default=["refined"])
    parser.add_argument("--heatmap-sigmas", type=float, nargs="+", default=[2.5])
    parser.add_argument("--heatmap-sigma-mode", type=str, choices=["fixed", "dynamic"], default="dynamic")
    parser.add_argument("--heatmap-sigma-min-px", type=float, default=0.8)
    parser.add_argument("--heatmap-sigma-distance-scale", type=float, default=0.35)
    parser.add_argument("--peak-thresholds", type=float, nargs="+", default=[0.35])
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument(
        "--patch-cache-mode",
        type=str,
        choices=["reuse", "regenerate"],
        default="reuse",
        help="Reuse matching tile caches when available, or regenerate them before sweep runs.",
    )
    parser.add_argument("--strategy", type=str, choices=["grid", "random"], default="grid")
    parser.add_argument("--max-runs", type=int, default=None)
    parser.add_argument(
        "--sweep-input-feature-combinations",
        action="store_true",
        help="Expand the selected input features into all non-empty feature combinations during the sweep.",
    )
    parser.add_argument("--sweep-name", type=str, default=None, help="Optional output stem shared by sweep runs.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        result = run_tree_center_sweep(
            TreeCenterSweepConfig(
                processed_name=args.processed_name,
                index_csv=args.index_csv,
                tile_sizes=args.tile_sizes,
                batch_sizes=args.batch_sizes,
                epoch_options=args.epochs_list,
                learning_rates=args.learning_rates,
                optimizer_names=args.optimizers,
                model_architecture=args.model_architecture,
                cnn_variants=args.cnn_variants,
                seeds=args.seeds,
                position_modes=args.position_modes,
                heatmap_sigmas=args.heatmap_sigmas,
                heatmap_sigma_mode=args.heatmap_sigma_mode,
                heatmap_sigma_min_px=args.heatmap_sigma_min_px,
                heatmap_sigma_distance_scale=args.heatmap_sigma_distance_scale,
                peak_thresholds=args.peak_thresholds,
                num_workers=args.num_workers,
                patch_cache_mode=args.patch_cache_mode,
                input_feature_keys=args.input_features,
                sweep_input_feature_combinations=args.sweep_input_feature_combinations,
                strategy=args.strategy,
                max_runs=args.max_runs,
                sweep_name=args.sweep_name,
            ),
            progress=print,
        )
    except Exception as exc:
        print(f"Sweep failed: {exc}")
        raise SystemExit(1) from None

    print(f"  sweep_name: {result.sweep_name}")
    print(f"  summary_csv: {result.summary_csv}")
    print(f"  summary_json: {result.summary_json}")


if __name__ == "__main__":
    main()
