from __future__ import annotations

import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import from_origin
import json


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from arboretum_ml.data.tree_center_dataset import TreeCenterTileDataset
from arboretum_ml.data.tree_center_tile_cache import prepare_tree_center_tile_cache
from arboretum_ml.config.species import (
    list_model_output_species_ids,
    model_species_feature_dim,
    species_to_model_feature_index,
    species_to_model_output_index,
)


class TreeCenterTileCacheTests(unittest.TestCase):
    def test_tree_center_cache_saves_valid_masks_and_tile_species_mix(self) -> None:
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            processed_dir = root / "processed" / "demo_processed"
            processed_dir.mkdir(parents=True, exist_ok=True)

            raster_path = processed_dir / "demo_chm.tif"
            raster_values = np.arange(35, dtype=np.float32).reshape(5, 7)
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
                        "x_px": 1,
                        "y_px": 1,
                        "x_px_refined": 1,
                        "y_px_refined": 1,
                        "species": 2,
                        "chm_path": str(raster_path),
                    },
                    {
                        "tree_id": "1002",
                        "plot_id": "5347",
                        "stand_id": "1201a",
                        "x_px": 3,
                        "y_px": 2,
                        "x_px_refined": 3,
                        "y_px_refined": 2,
                        "species": 22,
                        "chm_path": str(raster_path),
                    },
                    {
                        "tree_id": "1003",
                        "plot_id": "5347",
                        "stand_id": "1201a",
                        "x_px": 5,
                        "y_px": 4,
                        "x_px_refined": 5,
                        "y_px_refined": 4,
                        "species": 2,
                        "chm_path": str(raster_path),
                    },
                ]
            ).to_csv(index_path, index=False)

            cache_info = prepare_tree_center_tile_cache(
                index_path=index_path,
                tile_size=9,
                position_mode="refined",
                heatmap_sigma_px=2.5,
            )

            self.assertTrue(cache_info.masks_path.exists())
            self.assertTrue(cache_info.species_heatmaps_path.exists())
            self.assertEqual(cache_info.row_count, 1)

            dataset = TreeCenterTileDataset(
                tile_cache_dirs=[cache_info.cache_dir],
                tile_size=9,
                normalize_mode="none",
                position_mode="refined",
                heatmap_sigma_px=2.5,
            )
            try:
                sample = dataset[0]
                output_species_ids = list_model_output_species_ids(include_other=True)
                spruce_output_idx = species_to_model_output_index(2, include_other=True)
                birch_output_idx = species_to_model_output_index(22, include_other=True)
                beech_output_idx = species_to_model_output_index(18, include_other=True)
                expected_feature = np.zeros((model_species_feature_dim(include_other=True),), dtype=np.float32)
                expected_feature[int(species_to_model_feature_index(2, include_other=True))] = 2.0 / 3.0
                expected_feature[int(species_to_model_feature_index(22, include_other=True))] = 1.0 / 3.0

                self.assertEqual(tuple(sample["image"].shape), (1, 9, 9))
                self.assertEqual(tuple(sample["valid_mask"].shape), (1, 9, 9))
                self.assertEqual(tuple(sample["species_heatmap"].shape), (len(output_species_ids), 9, 9))
                self.assertGreater(float(sample["species_heatmap"][int(spruce_output_idx)].max().item()), 0.1)
                self.assertGreater(float(sample["species_heatmap"][int(birch_output_idx)].max().item()), 0.1)
                self.assertAlmostEqual(float(sample["species_heatmap"][int(beech_output_idx)].max().item()), 0.0, places=6)
                self.assertAlmostEqual(float(sample["valid_fraction"]), 35.0 / 81.0, places=5)
                self.assertEqual(sample["species_summary"], "Norway spruce=2, Birch=1")
                self.assertEqual(sample["target_count"], 3)
                np.testing.assert_allclose(
                    sample["species_feature"].numpy(),
                    expected_feature,
                    atol=1e-6,
                )
            finally:
                dataset.close()

    def test_tree_center_cache_supports_dynamic_sigma_targets(self) -> None:
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            processed_dir = root / "processed" / "demo_dynamic"
            processed_dir.mkdir(parents=True, exist_ok=True)

            raster_path = processed_dir / "demo_chm.tif"
            raster_values = np.linspace(0.0, 1.0, 81, dtype=np.float32).reshape(9, 9)
            with rasterio.open(
                raster_path,
                "w",
                driver="GTiff",
                height=raster_values.shape[0],
                width=raster_values.shape[1],
                count=1,
                dtype="float32",
                transform=from_origin(0, 0, 1, 1),
            ) as dataset:
                dataset.write(raster_values, 1)

            index_path = processed_dir / "tree_index_refined.csv"
            pd.DataFrame(
                [
                    {"tree_id": "1", "plot_id": "1", "stand_id": "s1", "x_px": 3.0, "y_px": 4.0, "x_px_refined": 3.0, "y_px_refined": 4.0, "species": 2, "chm_path": str(raster_path)},
                    {"tree_id": "2", "plot_id": "1", "stand_id": "s1", "x_px": 4.2, "y_px": 4.0, "x_px_refined": 4.2, "y_px_refined": 4.0, "species": 22, "chm_path": str(raster_path)},
                    {"tree_id": "3", "plot_id": "1", "stand_id": "s1", "x_px": 7.0, "y_px": 7.0, "x_px_refined": 7.0, "y_px_refined": 7.0, "species": 2, "chm_path": str(raster_path)},
                ]
            ).to_csv(index_path, index=False)

            cache_info = prepare_tree_center_tile_cache(
                index_path=index_path,
                tile_size=9,
                position_mode="refined",
                heatmap_sigma_px=2.0,
                heatmap_sigma_mode="dynamic",
                heatmap_sigma_min_px=0.8,
                heatmap_sigma_distance_scale=0.35,
            )

            self.assertEqual(cache_info.heatmap_sigma_mode, "dynamic")
            self.assertAlmostEqual(cache_info.heatmap_sigma_min_px, 0.8, places=6)
            self.assertAlmostEqual(cache_info.heatmap_sigma_distance_scale, 0.35, places=6)

            sample_frame = pd.read_csv(cache_info.samples_path)
            sigmas = json.loads(str(sample_frame.loc[0, "target_sigma_px_json"]))
            self.assertEqual(len(sigmas), 3)
            self.assertLess(sigmas[0], 2.0)
            self.assertLess(sigmas[1], 2.0)
            self.assertGreaterEqual(sigmas[0], 0.8)
            self.assertGreaterEqual(sigmas[1], 0.8)
            self.assertGreater(sigmas[2], sigmas[0])
            self.assertGreater(sigmas[2], sigmas[1])
            self.assertLessEqual(sigmas[2], 2.0)


if __name__ == "__main__":
    unittest.main()
