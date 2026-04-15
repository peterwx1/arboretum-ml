from __future__ import annotations

import argparse

from _bootstrap import ensure_src_path

ensure_src_path()

from arboretum_ml.config.defaults import DEFAULT_SPECIES_ID
from arboretum_ml.data.export_index import DatasetIndexConfig, create_dataset_index


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create a processed tree-level dataset index from one export folder.")
    parser.add_argument(
        "--export-name",
        type=str,
        default=None,
        help="Optional export folder name inside data/exports. If omitted, a random export is chosen.",
    )
    parser.add_argument(
        "--output-name",
        type=str,
        default=None,
        help="Optional output folder name inside data/processed. If omitted, uses the export name.",
    )
    parser.add_argument("--exclude-edge-trees", action="store_true", help="Exclude trees too close to the circular plot edge.")
    parser.add_argument(
        "--edge-buffer-m",
        type=float,
        default=1.0,
        help="Minimum required distance to plot edge in meters when --exclude-edge-trees is used.",
    )
    parser.add_argument(
        "--species-id",
        type=int,
        default=DEFAULT_SPECIES_ID,
        help="Species ID filter. Defaults to 2 for the current DBH modeling workflow.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    create_dataset_index(
        DatasetIndexConfig(
            export_name=args.export_name,
            output_name=args.output_name,
            exclude_edge_trees=args.exclude_edge_trees,
            edge_buffer_m=args.edge_buffer_m,
            species_id=args.species_id,
        ),
        progress=print,
    )


if __name__ == "__main__":
    main()
