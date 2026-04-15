from __future__ import annotations

import gc
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import from_origin


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from arboretum_ml.data.dbh_dataset import DBHPatchDataset
from arboretum_ml.data.dbh_patch_cache import delete_patch_caches, patch_cache_exists, prepare_patch_cache


class DBHPatchCacheTests(unittest.TestCase):
    def test_prepare_patch_cache_reuses_matching_cache(self) -> None:
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            processed_dir = root / "processed" / "demo_processed"
            processed_dir.mkdir(parents=True, exist_ok=True)

            raster_path = processed_dir / "demo_chm.tif"
            raster_values = np.arange(121, dtype=np.float32).reshape(11, 11)
            with rasterio.open(
                raster_path,
                "w",
                driver="GTiff",
                height=raster_values.shape[0],
                width=raster_values.shape[1],
                count=1,
                dtype="float32",
                transform=from_origin(100, 200, 1, 1),
            ) as dataset:
                dataset.write(raster_values, 1)

            index_path = processed_dir / "tree_index_refined.csv"
            pd.DataFrame(
                [
                    {
                        "tree_id": "1001",
                        "plot_id": "5347",
                        "stand_id": "1201a",
                        "x_px": 5,
                        "y_px": 5,
                        "x_px_refined": 5,
                        "y_px_refined": 5,
                        "chm_path": str(raster_path),
                        "dbh_cm": 22.5,
                    },
                    {
                        "tree_id": "1002",
                        "plot_id": "5347",
                        "stand_id": "1201a",
                        "x_px": 7,
                        "y_px": 6,
                        "x_px_refined": 7,
                        "y_px_refined": 6,
                        "chm_path": str(raster_path),
                        "dbh_cm": 27.0,
                    },
                ]
            ).to_csv(index_path, index=False)

            first_result = prepare_patch_cache(index_path=index_path, patch_size=3, position_mode="refined")
            self.assertFalse(first_result.reused)
            self.assertTrue(first_result.cache_dir.exists())
            self.assertEqual(first_result.row_count, 2)
            self.assertEqual(first_result.data_representation, "focal_tree_patch_v1")
            self.assertIn("focal_tree_patch_v1", first_result.cache_dir.parts)
            self.assertTrue(first_result.normalized_patches_path.exists())
            self.assertTrue(patch_cache_exists(index_path=index_path, patch_size=3, position_mode="refined"))

            second_result = prepare_patch_cache(index_path=index_path, patch_size=3, position_mode="refined")
            self.assertTrue(second_result.reused)
            self.assertEqual(second_result.cache_dir, first_result.cache_dir)

            dataset = DBHPatchDataset(
                patch_cache_dirs=[first_result.cache_dir],
                patch_size=3,
                normalize_mode="none",
                position_mode="refined",
            )
            self.assertEqual(len(dataset), 2)

            sample = dataset[0]
            self.assertEqual(tuple(sample["image"].shape), (1, 3, 3))
            self.assertEqual(sample["processed_name"], "demo_processed")
            self.assertAlmostEqual(float(sample["image"][0, 1, 1].item()), 60.0)
            dataset.close()
            del sample
            del dataset
            gc.collect()

    def test_delete_patch_caches_removes_selected_cache_dir(self) -> None:
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            processed_dir = root / "processed" / "demo_processed"
            processed_dir.mkdir(parents=True, exist_ok=True)

            raster_path = processed_dir / "demo_chm.tif"
            raster_values = np.arange(121, dtype=np.float32).reshape(11, 11)
            with rasterio.open(
                raster_path,
                "w",
                driver="GTiff",
                height=raster_values.shape[0],
                width=raster_values.shape[1],
                count=1,
                dtype="float32",
                transform=from_origin(100, 200, 1, 1),
            ) as dataset:
                dataset.write(raster_values, 1)

            index_path = processed_dir / "tree_index_refined.csv"
            pd.DataFrame(
                [
                    {
                        "tree_id": "1001",
                        "plot_id": "5347",
                        "stand_id": "1201a",
                        "x_px": 5,
                        "y_px": 5,
                        "x_px_refined": 5,
                        "y_px_refined": 5,
                        "chm_path": str(raster_path),
                        "dbh_cm": 22.5,
                    },
                ]
            ).to_csv(index_path, index=False)

            from arboretum_ml.data import dbh_patch_cache as patch_cache_module

            original_processed_dir = patch_cache_module.PROCESSED_DIR
            patch_cache_module.PROCESSED_DIR = root / "processed"
            try:
                result = prepare_patch_cache(index_path=index_path, patch_size=3, position_mode="refined")
                deleted = delete_patch_caches(patch_caches=[f"demo_processed/focal_tree_patch_v1/{result.cache_dir.name}"])
            finally:
                patch_cache_module.PROCESSED_DIR = original_processed_dir

            self.assertEqual(deleted.deleted_patch_caches, [f"demo_processed/focal_tree_patch_v1/{result.cache_dir.name}"])
            self.assertFalse(result.cache_dir.exists())


if __name__ == "__main__":
    unittest.main()
