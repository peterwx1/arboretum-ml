from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import from_origin


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from arboretum_ml.data.export_validation import validate_export


class ExportValidationTests(unittest.TestCase):
    def _create_export(self, exports_dir: Path, export_name: str, mask_data: np.ndarray) -> None:
        export_root = exports_dir / export_name
        metadata_dir = export_root / "metadata"
        rasters_dir = export_root / "rasters"
        splits_dir = export_root / "splits"

        metadata_dir.mkdir(parents=True)
        rasters_dir.mkdir()
        splits_dir.mkdir()

        (splits_dir / "train_plots.txt").write_text("5347\n", encoding="utf-8")
        (splits_dir / "val_plots.txt").write_text("", encoding="utf-8")
        (splits_dir / "test_plots.txt").write_text("", encoding="utf-8")

        with (export_root / "config.json").open("w", encoding="utf-8") as file:
            json.dump({"crs": "EPSG:25832"}, file)

        plots_df = pd.DataFrame(
            [
                {
                    "plot_id": "5347",
                    "stand_id": "100",
                    "plot_center_x": 1.5,
                    "plot_center_y": 1.5,
                    "plot_radius_m": 5.0,
                    "bbox_min_x": 0.0,
                    "bbox_min_y": 0.0,
                    "bbox_max_x": 3.0,
                    "bbox_max_y": 3.0,
                    "width_px": 3,
                    "height_px": 3,
                    "pixel_size_x": 1.0,
                    "pixel_size_y": 1.0,
                    "chm_path": "rasters/plot_5347_chm.tif",
                    "mask_path": "rasters/plot_5347_mask.tif",
                    "survey_year": 2024,
                }
            ]
        )
        trees_df = pd.DataFrame(
            [
                {
                    "tree_id": "58909",
                    "plot_id": "5347",
                    "stand_id": "100",
                    "x_map": 1.5,
                    "y_map": 1.5,
                    "x_px": 1.0,
                    "y_px": 1.0,
                    "dbh_cm": 32.0,
                    "height_m": 18.0,
                    "species": 2,
                    "distance_to_plot_edge_m": 2.5,
                }
            ]
        )
        plots_df.to_csv(metadata_dir / "plots.csv", index=False)
        trees_df.to_csv(metadata_dir / "trees.csv", index=False)

        transform = from_origin(0.0, 3.0, 1.0, 1.0)
        chm_path = rasters_dir / "plot_5347_chm.tif"
        mask_path = rasters_dir / "plot_5347_mask.tif"

        with rasterio.open(
            chm_path,
            "w",
            driver="GTiff",
            width=3,
            height=3,
            count=1,
            dtype="float32",
            crs="EPSG:25832",
            transform=transform,
        ) as dataset:
            dataset.write(np.ones((1, 3, 3), dtype=np.float32))

        with rasterio.open(
            mask_path,
            "w",
            driver="GTiff",
            width=3,
            height=3,
            count=1,
            dtype="uint8",
            crs="EPSG:25832",
            transform=transform,
        ) as dataset:
            dataset.write(mask_data[np.newaxis, ...].astype(np.uint8))

    def test_positive_mask_values_are_treated_as_inside(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            exports_dir = Path(tmpdir)
            self._create_export(exports_dir, "mask_255", np.full((3, 3), 255, dtype=np.uint8))

            with patch("arboretum_ml.data.export_validation.EXPORTS_DIR", exports_dir):
                result = validate_export("mask_255")

        self.assertTrue(result.is_valid)
        self.assertEqual(result.errors, [])
        self.assertEqual(result.warnings, [])

    def test_allowed_tree_id_can_bypass_mask_check(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            exports_dir = Path(tmpdir)
            mask = np.ones((3, 3), dtype=np.uint8)
            mask[1, 1] = 0
            self._create_export(exports_dir, "override_tree", mask)

            with patch("arboretum_ml.data.export_validation.EXPORTS_DIR", exports_dir):
                result = validate_export("override_tree", allowed_outside_mask_tree_ids=["58909"])

        self.assertTrue(result.is_valid)
        self.assertEqual(result.errors, [])
        self.assertEqual(len(result.warnings), 1)
        self.assertIn("Override applied for this tree ID", result.warnings[0])

    def test_mask_error_is_reported_without_override(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            exports_dir = Path(tmpdir)
            mask = np.ones((3, 3), dtype=np.uint8)
            mask[1, 1] = 0
            self._create_export(exports_dir, "mask_error", mask)

            with patch("arboretum_ml.data.export_validation.EXPORTS_DIR", exports_dir):
                result = validate_export("mask_error", allowed_outside_mask_tree_ids=[])

        self.assertFalse(result.is_valid)
        self.assertEqual(result.warnings, [])
        self.assertEqual(len(result.errors), 1)
        self.assertIn("Tree is outside plot mask", result.errors[0])


if __name__ == "__main__":
    unittest.main()
