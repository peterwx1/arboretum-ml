from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from arboretum_ml.pipelines.cnn_inspection import list_model_kernel_options
from arboretum_ml.training.dbh import build_dbh_model
from arboretum_ml.training.tree_center_heatmap import TREE_CENTER_IMAGE_CHANNELS, build_tree_center_model


class CnnInspectionTests(unittest.TestCase):
    def test_list_model_kernel_options_for_dbh_checkpoint(self) -> None:
        model = build_dbh_model(patch_size=45, cnn_variant="small")
        checkpoint = {
            "model_family": "global_dbh",
            "patch_size": 45,
            "cnn_variant": "small",
            "include_height_scalar": False,
            "species_feature_dim": 0,
            "model_state_dict": model.state_dict(),
        }

        with tempfile.TemporaryDirectory() as tmp_dir:
            model_path = Path(tmp_dir) / "dbh_test.pt"
            torch.save(checkpoint, model_path)
            options = list_model_kernel_options(model_path)

        self.assertTrue(options)
        self.assertEqual(options[0]["key"], "normalized_patch")
        self.assertEqual(options[0]["label"], "Normalized patch")

    def test_list_model_kernel_options_for_tree_center_checkpoint(self) -> None:
        model, _ = build_tree_center_model(
            "small",
            image_channels=TREE_CENTER_IMAGE_CHANNELS,
            species_feature_dim=0,
            include_valid_mask=True,
        )
        checkpoint = {
            "model_family": "tree_center_heatmap",
            "cnn_variant": "small",
            "image_channels": TREE_CENTER_IMAGE_CHANNELS,
            "species_feature_dim": 0,
            "include_valid_mask": True,
            "model_state_dict": model.state_dict(),
        }

        with tempfile.TemporaryDirectory() as tmp_dir:
            model_path = Path(tmp_dir) / "tree_center_test.pt"
            torch.save(checkpoint, model_path)
            options = list_model_kernel_options(model_path)

        self.assertTrue(options)
        self.assertEqual(options[0]["key"], "zscore")
        self.assertTrue(any(option["key"] == "radial_symmetry" for option in options))


if __name__ == "__main__":
    unittest.main()
