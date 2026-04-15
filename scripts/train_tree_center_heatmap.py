from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt

from _bootstrap import ensure_src_path

ensure_src_path()

from arboretum_ml.training.tree_center_heatmap import TreeCenterTrainingConfig, train_tree_center_heatmap
from arboretum_ml.visualization.tree_center import plot_tree_center_training_history


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a tree-center heatmap model.")
    parser.add_argument("--processed-name", type=str, required=True)
    parser.add_argument("--index-csv", type=str, default="tree_index_refined.csv")
    parser.add_argument("--input-features", type=str, nargs="+", default=[], help="Optional subset of input feature keys to use.")
    parser.add_argument("--tile-size", type=int, default=129)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--optimizer", type=str, choices=["adam", "adamw", "sgd", "rmsprop", "nag"], default="adam")
    parser.add_argument("--model-architecture", type=str, choices=["cnn", "unet"], default="cnn")
    parser.add_argument("--cnn-variant", type=str, choices=["small", "medium", "large", "xl", "xxl", "xxxl"], default="xl")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--position-mode", type=str, default="refined")
    parser.add_argument("--heatmap-sigma-px", type=float, default=2.5)
    parser.add_argument("--heatmap-sigma-mode", type=str, choices=["fixed", "dynamic"], default="dynamic")
    parser.add_argument("--heatmap-sigma-min-px", type=float, default=0.8)
    parser.add_argument("--heatmap-sigma-distance-scale", type=float, default=0.35)
    parser.add_argument("--peak-threshold", type=float, default=0.35)
    parser.add_argument("--min-peak-distance-px", type=int, default=4)
    parser.add_argument(
        "--patch-cache-mode",
        type=str,
        choices=["reuse", "regenerate"],
        default="reuse",
        help="Reuse matching tile caches when available, or regenerate them before training.",
    )
    parser.add_argument("--run-name", type=str, default=None, help="Optional explicit output stem.")
    parser.add_argument(
        "--history-figure",
        type=str,
        default=None,
        help="Optional PNG path for saving the training history figure.",
    )
    parser.add_argument(
        "--show-history",
        action="store_true",
        help="Display the training history figure after training completes.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = train_tree_center_heatmap(
        TreeCenterTrainingConfig(
            processed_name=args.processed_name,
            index_csv=args.index_csv,
            tile_size=args.tile_size,
            batch_size=args.batch_size,
            epochs=args.epochs,
            lr=args.lr,
            optimizer_name=args.optimizer,
            model_architecture=args.model_architecture,
            cnn_variant=args.cnn_variant,
            seed=args.seed,
            num_workers=args.num_workers,
            position_mode=args.position_mode,
            patch_cache_mode=args.patch_cache_mode,
            input_feature_keys=args.input_features,
            heatmap_sigma_px=args.heatmap_sigma_px,
            heatmap_sigma_mode=args.heatmap_sigma_mode,
            heatmap_sigma_min_px=args.heatmap_sigma_min_px,
            heatmap_sigma_distance_scale=args.heatmap_sigma_distance_scale,
            peak_threshold=args.peak_threshold,
            min_peak_distance_px=args.min_peak_distance_px,
            run_name=args.run_name,
        ),
        progress=print,
    )

    if args.history_figure or args.show_history:
        fig = plot_tree_center_training_history(result.metrics["history"], result.run_name)

        if args.history_figure:
            figure_path = Path(args.history_figure)
            figure_path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(figure_path, dpi=180, bbox_inches="tight")
            print(f"  history_figure: {figure_path}")

        if args.show_history:
            plt.show()
        else:
            plt.close(fig)


if __name__ == "__main__":
    main()
