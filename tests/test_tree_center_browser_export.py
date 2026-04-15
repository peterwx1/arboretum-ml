import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from arboretum_ml.training.tree_center_browser_export import export_tree_center_run_for_browser
from arboretum_ml.training.tree_center_heatmap import build_tree_center_model


class TreeCenterBrowserExportTests(unittest.TestCase):
    def test_exports_onnx_and_metadata_bundle(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            arboretum_repo = root / "arboretum"
            (arboretum_repo / "models").mkdir(parents=True, exist_ok=True)
            (arboretum_repo / "package.json").write_text("{}", encoding="utf-8")

            model, _ = build_tree_center_model(
                "small",
                model_architecture="cnn",
                image_channels=2,
                species_feature_dim=0,
                include_valid_mask=True,
                output_channels=2,
            )
            checkpoint_path = root / "tree_center_test.pt"
            torch.save(
                {
                    "model_family": "tree_center_heatmap",
                    "model_type": "tree_center_heatmap",
                    "model_state_dict": model.state_dict(),
                    "tile_size": 75,
                    "patch_size": 75,
                    "position_mode": "refined",
                    "model_architecture": "cnn",
                    "cnn_variant": "small",
                    "cnn_config": {"channels": (16, 32, 64), "hidden_dim": 128, "dropout": 0.2},
                    "image_channels": 2,
                    "output_channels": 2,
                    "raster_feature_stack": ["zscore", "gradient"],
                    "input_feature_keys": ["zscore", "gradient"],
                    "output_species_ids": [2, None],
                    "output_species_labels": ["Norway spruce", "Other / unknown"],
                    "species_feature_dim": 0,
                    "include_valid_mask": True,
                    "peak_threshold": 0.2,
                    "min_peak_distance_px": 3,
                    "run_name": "tree_center_export_test",
                },
                checkpoint_path,
            )

            metrics_path = root / "tree_center_export_test_metrics.json"
            metrics_path.write_text(
                json.dumps(
                    {
                        "run_name": "tree_center_export_test",
                        "model_family": "tree_center_heatmap",
                        "model_path": str(checkpoint_path),
                    }
                ),
                encoding="utf-8",
            )

            with patch("arboretum_ml.training.tree_center_browser_export.resolve_run_metrics_path", return_value=metrics_path), \
                 patch("arboretum_ml.training.tree_center_browser_export.get_arboretum_repo_dir", return_value=arboretum_repo), \
                 patch("arboretum_ml.training.tree_center_browser_export.get_arboretum_models_dir", return_value=arboretum_repo / "models"):
                result = export_tree_center_run_for_browser("tree_center_heatmap::tree_center_export_test_metrics.json")

            self.assertTrue(result.model_path.exists())
            self.assertTrue(result.metadata_path.exists())

            metadata = json.loads(result.metadata_path.read_text(encoding="utf-8"))
            self.assertEqual(metadata["format"], "arboretum.tree_center.browser.onnx.v1")
            self.assertEqual(metadata["run_name"], "tree_center_export_test")
            self.assertEqual(metadata["model"]["architecture"], "cnn")
            self.assertEqual(metadata["input"]["tile_size"], 75)
            self.assertEqual(metadata["output"]["species_labels"], ["Norway spruce", "Other / unknown"])


if __name__ == "__main__":
    unittest.main()
