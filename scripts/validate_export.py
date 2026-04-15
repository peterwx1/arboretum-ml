from __future__ import annotations

import argparse

from _bootstrap import ensure_src_path

ensure_src_path()

from arboretum_ml.data.export_validation import validate_export


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate one ML export folder.")
    parser.add_argument("--export-name", type=str, required=True, help="Name of the export folder inside data/exports")
    parser.add_argument(
        "--coord-tol-px",
        type=float,
        default=1.0,
        help="Allowed difference in pixels between stored x_px/y_px and transform-derived coordinates.",
    )
    parser.add_argument(
        "--allow-outside-mask-tree-id",
        dest="allowed_outside_mask_tree_ids",
        action="append",
        default=[],
        help="Tree ID that is allowed to bypass the rounded-pixel plot-mask validation check. Repeat for multiple trees.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = validate_export(
        args.export_name,
        coord_tol_px=args.coord_tol_px,
        allowed_outside_mask_tree_ids=args.allowed_outside_mask_tree_ids,
        progress=print,
    )

    print("\nSummary")
    print(f"  plots: {len(result.plots_df)}")
    print(f"  trees: {len(result.trees_df)}")
    print(f"  config CRS: {result.config.get('crs', '<missing>')}")

    if result.errors:
        print(f"\nValidation failed with {len(result.errors)} error(s):")
        for err in result.errors:
            print(f"  - {err}")
    else:
        print("\nValidation passed with no errors.")

    if result.warnings:
        print(f"\nValidation produced {len(result.warnings)} warning(s):")
        for warning in result.warnings:
            print(f"  - {warning}")


if __name__ == "__main__":
    main()
