from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from _bootstrap import ensure_src_path

ensure_src_path()

from arboretum_ml.training.dbh import SweepConfig, run_dbh_sweep
from arboretum_ml.visualization.dbh import plot_sweep_summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a DBH hyperparameter sweep.")
    parser.add_argument("--processed-name", type=str, required=True)
    parser.add_argument("--index-csv", type=str, default="tree_index_refined.csv")
    parser.add_argument("--patch-sizes", type=int, nargs="+", default=[33])
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[32])
    parser.add_argument("--epochs-list", type=int, nargs="+", default=[25])
    parser.add_argument("--learning-rates", type=float, nargs="+", default=[1e-3])
    parser.add_argument("--optimizers", type=str, nargs="+", default=["adam"])
    parser.add_argument("--cnn-variants", type=str, nargs="+", default=["small"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--position-modes", type=str, nargs="+", default=["refined"])
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument(
        "--patch-cache-mode",
        type=str,
        choices=["reuse", "regenerate"],
        default="reuse",
        help="Reuse matching patch caches when available, or regenerate them before each sweep run.",
    )
    parser.add_argument("--strategy", type=str, choices=["grid", "random"], default="grid")
    parser.add_argument("--max-runs", type=int, default=None)
    parser.add_argument("--sweep-name", type=str, default=None, help="Optional output stem shared by sweep runs.")
    parser.add_argument("--summary-figure", type=str, default=None, help="Optional PNG path for saving the sweep summary figure.")
    parser.add_argument("--show-summary", action="store_true", help="Display the sweep summary figure after completion.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        result = run_dbh_sweep(
            SweepConfig(
                processed_name=args.processed_name,
                index_csv=args.index_csv,
                patch_sizes=args.patch_sizes,
                batch_sizes=args.batch_sizes,
                epoch_options=args.epochs_list,
                learning_rates=args.learning_rates,
                optimizer_names=args.optimizers,
                cnn_variants=args.cnn_variants,
                seeds=args.seeds,
                position_modes=args.position_modes,
                num_workers=args.num_workers,
                patch_cache_mode=args.patch_cache_mode,
                strategy=args.strategy,
                max_runs=args.max_runs,
                sweep_name=args.sweep_name,
            ),
            progress=print,
        )
    except Exception as exc:
        print(f"Sweep failed: {exc}")
        raise SystemExit(1) from None

    if args.summary_figure or args.show_summary:
        summary_df = pd.read_csv(result.summary_csv)
        fig = plot_sweep_summary(summary_df, result.sweep_name)

        if args.summary_figure:
            output_path = Path(args.summary_figure)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(output_path, dpi=180, bbox_inches="tight")
            print(f"  summary_figure: {output_path}")

        if args.show_summary:
            plt.show()
        else:
            plt.close(fig)


if __name__ == "__main__":
    main()
