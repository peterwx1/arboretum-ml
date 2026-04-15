from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt

from _bootstrap import ensure_src_path

ensure_src_path()

from arboretum_ml.training.dbh import TrainingConfig, train_dbh_cnn
from arboretum_ml.visualization.dbh import plot_training_history


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a simple CNN for DBH regression.")
    parser.add_argument("--processed-name", type=str, required=True)
    parser.add_argument("--index-csv", type=str, default="tree_index_refined.csv")
    parser.add_argument("--patch-size", type=int, default=33)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--optimizer", type=str, choices=["adam", "adamw", "sgd", "rmsprop"], default="adam")
    parser.add_argument("--cnn-variant", type=str, choices=["small", "medium", "large"], default="small")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--position-mode", type=str, default="refined")
    parser.add_argument(
        "--patch-cache-mode",
        type=str,
        choices=["reuse", "regenerate"],
        default="reuse",
        help="Reuse matching patch caches when available, or regenerate them before training.",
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
    result = train_dbh_cnn(
        TrainingConfig(
            processed_name=args.processed_name,
            index_csv=args.index_csv,
            patch_size=args.patch_size,
            batch_size=args.batch_size,
            epochs=args.epochs,
            lr=args.lr,
            optimizer_name=args.optimizer,
            cnn_variant=args.cnn_variant,
            seed=args.seed,
            num_workers=args.num_workers,
            position_mode=args.position_mode,
            patch_cache_mode=args.patch_cache_mode,
            run_name=args.run_name,
        ),
        progress=print,
    )

    if args.history_figure or args.show_history:
        fig = plot_training_history(result.metrics["history"], result.run_name)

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
