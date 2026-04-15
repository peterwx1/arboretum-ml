from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from arboretum_ml.pipelines.tree_center_inference import (
    TreeCenterRasterPredictionConfig,
    predict_tree_center_raster,
)
from arboretum_ml.training.tree_center_heatmap import build_tree_center_model


class TreeCenterInferenceTests(unittest.TestCase):
    def test_predict_tree_center_raster_returns_empty_peaks_for_suppressed_checkpoint(self) -> None:
        model, _ = build_tree_center_model("small", image_channels=1, species_feature_dim=0, include_valid_mask=False)
        for parameter in model.parameters():
            parameter.data.zero_()
        model.head.bias.data.fill_(-20.0)

        checkpoint = {
            "model_state_dict": model.state_dict(),
            "cnn_variant": "small",
            "image_channels": 1,
            "species_feature_dim": 0,
            "include_valid_mask": False,
            "tile_size": 33,
            "peak_threshold": 0.35,
            "min_peak_distance_px": 4,
            "model_family": "tree_center_heatmap",
            "model_type": "tree_center_heatmap",
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = Path(tmpdir) / "tree_center_test.pt"
            torch.save(checkpoint, model_path)

            raster = np.linspace(0.0, 12.0, 21 * 19, dtype=np.float32)
            valid_mask = np.ones_like(raster, dtype=np.float32)
            result = predict_tree_center_raster(
                TreeCenterRasterPredictionConfig(
                    model_name=str(model_path),
                    width=21,
                    height=19,
                    raster_values=raster,
                    valid_mask=valid_mask,
                    origin=[500000.0, 6200000.0],
                    pixel_size=0.4,
                    batch_size=4,
                    return_heatmap=True,
                )
            )

        self.assertEqual(result.model_name, model_path.name)
        self.assertEqual(result.width, 21)
        self.assertEqual(result.height, 19)
        self.assertEqual(result.tile_size, 33)
        self.assertEqual(result.peaks, [])
        self.assertIsNotNone(result.heatmap)
        self.assertEqual(tuple(result.heatmap.shape), (19, 21))


if __name__ == "__main__":
    unittest.main()
