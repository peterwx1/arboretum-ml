from __future__ import annotations

import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from arboretum_ml.training.tree_center_heatmap import (
    _match_localization_metrics,
    TreeCenterSweepResult,
    TreeCenterSweepConfig,
    TreeCenterTrainingConfig,
    TreeCenterTrainingResult,
    build_tree_center_model,
    build_tree_center_input_tensor,
    build_tree_center_feature_map_dict,
    decode_tree_center_species_peaks,
    decode_heatmap_peaks,
    expand_tree_center_sweep_configs,
    normalize_tree_center_model_architecture,
    run_tree_center_sweep,
    trace_tree_center_unet_transitions,
    tree_center_ranking_metric,
)


class TreeCenterHeatmapTests(unittest.TestCase):
    def test_decode_heatmap_peaks_returns_sorted_xy_peaks(self) -> None:
        heatmap = np.zeros((9, 9), dtype=np.float32)
        heatmap[2, 6] = 0.95
        heatmap[7, 1] = 0.75
        peaks = decode_heatmap_peaks(heatmap, peak_threshold=0.5, min_peak_distance_px=1)

        self.assertEqual(len(peaks), 2)
        self.assertEqual(peaks[0][:2], (6.0, 2.0))
        self.assertEqual(peaks[1][:2], (1.0, 7.0))
        self.assertGreaterEqual(peaks[0][2], peaks[1][2])

    def test_expand_tree_center_sweep_configs_preserves_multi_dataset_names(self) -> None:
        configs = expand_tree_center_sweep_configs(
            TreeCenterSweepConfig(
                processed_names=["demo_a", "demo_b"],
                index_csv="tree_index_refined.csv",
                tile_sizes=[97],
                batch_sizes=[8],
                epoch_options=[5],
                learning_rates=[1e-3],
                optimizer_names=["adamw"],
                cnn_variants=["medium"],
                seeds=[42],
                position_modes=["refined"],
                heatmap_sigmas=[2.0],
                heatmap_sigma_mode="dynamic",
                heatmap_sigma_min_px=0.8,
                heatmap_sigma_distance_scale=0.35,
                peak_thresholds=[0.35],
                max_runs=1,
                sweep_name="tree_center_multi",
            ),
            sweep_name="tree_center_multi",
        )

        self.assertEqual(len(configs), 1)
        self.assertIsNone(configs[0].processed_name)
        self.assertEqual(configs[0].processed_names, ["demo_a", "demo_b"])
        self.assertEqual(configs[0].tile_size, 97)
        self.assertEqual(configs[0].optimizer_name, "adamw")
        self.assertEqual(configs[0].cnn_variant, "medium")
        self.assertEqual(configs[0].heatmap_sigma_mode, "dynamic")
        self.assertAlmostEqual(configs[0].heatmap_sigma_min_px, 0.8, places=6)
        self.assertAlmostEqual(configs[0].heatmap_sigma_distance_scale, 0.35, places=6)

    def test_tree_center_sweep_strategy_is_normalized(self) -> None:
        configs = expand_tree_center_sweep_configs(
            TreeCenterSweepConfig(
                processed_name="demo",
                tile_sizes=[129],
                batch_sizes=[16],
                epoch_options=[5],
                learning_rates=[1e-3],
                optimizer_names=["Adam"],
                cnn_variants=["Large"],
                seeds=[42],
                position_modes=["refined"],
                heatmap_sigmas=[2.5],
                peak_thresholds=[0.4],
                strategy="Random",
                max_runs=1,
                sweep_name="tree_center_random",
            ),
            sweep_name="tree_center_random",
        )

        self.assertEqual(len(configs), 1)
        self.assertEqual(configs[0].run_name, "tree_center_random_001")
        self.assertEqual(configs[0].optimizer_name, "adam")
        self.assertEqual(configs[0].cnn_variant, "large")

    def test_tree_center_nag_optimizer_is_normalized(self) -> None:
        configs = expand_tree_center_sweep_configs(
            TreeCenterSweepConfig(
                processed_name="demo",
                tile_sizes=[75],
                batch_sizes=[16],
                epoch_options=[5],
                learning_rates=[1e-3],
                optimizer_names=["NAG"],
                cnn_variants=["small"],
                seeds=[42],
                position_modes=["refined"],
                heatmap_sigmas=[2.0],
                peak_thresholds=[0.2],
                max_runs=1,
                sweep_name="tree_center_nag",
            ),
            sweep_name="tree_center_nag",
        )

        self.assertEqual(len(configs), 1)
        self.assertEqual(configs[0].optimizer_name, "nag")

    def test_tree_center_sweep_can_expand_input_feature_combinations(self) -> None:
        configs = expand_tree_center_sweep_configs(
            TreeCenterSweepConfig(
                processed_name="demo",
                tile_sizes=[75],
                batch_sizes=[16],
                epoch_options=[5],
                learning_rates=[1e-3],
                optimizer_names=["adam"],
                cnn_variants=["small"],
                seeds=[42],
                position_modes=["refined"],
                heatmap_sigmas=[2.0],
                peak_thresholds=[0.2],
                input_feature_keys=["gradient", "convexity", "zscore"],
                sweep_input_feature_combinations=True,
                sweep_name="tree_center_feature_sweep",
            ),
            sweep_name="tree_center_feature_sweep",
        )

        self.assertEqual(len(configs), 7)
        self.assertEqual(configs[0].input_feature_keys, ["zscore", "gradient", "convexity"])
        self.assertIn(["zscore", "gradient"], [config.input_feature_keys for config in configs])
        self.assertIn(["zscore"], [config.input_feature_keys for config in configs])
        self.assertIn(["convexity"], [config.input_feature_keys for config in configs])

    def test_tree_center_model_architecture_is_normalized(self) -> None:
        self.assertEqual(normalize_tree_center_model_architecture("U-Net"), "unet")
        self.assertEqual(normalize_tree_center_model_architecture("cnn"), "cnn")

    def test_build_tree_center_model_supports_cnn_and_unet(self) -> None:
        import torch

        batch = torch.randn(2, 4, 33, 33)
        valid_mask = torch.ones((2, 1, 33, 33), dtype=torch.float32)
        species_features = torch.randn(2, 4)

        cnn_model, cnn_spec = build_tree_center_model(
            "small",
            model_architecture="cnn",
            image_channels=4,
            species_feature_dim=4,
            include_valid_mask=True,
            output_channels=3,
        )
        unet_model, unet_spec = build_tree_center_model(
            "small",
            model_architecture="unet",
            image_channels=4,
            species_feature_dim=4,
            include_valid_mask=True,
            output_channels=3,
        )

        cnn_out = cnn_model(batch, valid_mask=valid_mask, species_features=species_features)
        unet_out = unet_model(batch, valid_mask=valid_mask, species_features=species_features)

        self.assertEqual(tuple(cnn_out.shape), (2, 3, 33, 33))
        self.assertEqual(tuple(unet_out.shape), (2, 3, 33, 33))
        self.assertEqual(cnn_spec["model_architecture"], "cnn")
        self.assertEqual(unet_spec["model_architecture"], "unet")

    def test_trace_tree_center_unet_transitions_returns_skip_merge_stages(self) -> None:
        import torch

        model, _ = build_tree_center_model(
            "small",
            model_architecture="unet",
            image_channels=4,
            species_feature_dim=0,
            include_valid_mask=True,
            output_channels=2,
        )
        raw = torch.randn(1, 1, 33, 33)
        valid_mask = torch.ones((1, 1, 33, 33), dtype=torch.float32)
        features = build_tree_center_input_tensor(raw, valid_mask, image_channels=4, feature_keys=["zscore", "gradient", "convexity", "minmax"])

        stages = trace_tree_center_unet_transitions(model, features, valid_mask=valid_mask)
        labels = [str(stage["label"]) for stage in stages]

        self.assertIn("Stem output", labels)
        self.assertIn("Bottleneck", labels)
        self.assertTrue(any("before skip" in label for label in labels))
        self.assertTrue(any("merged" in label for label in labels))
        self.assertEqual(str(stages[-1]["label"]), "Output probability")

    def test_build_tree_center_input_tensor_returns_feature_stack(self) -> None:
        import torch

        raw = torch.arange(25, dtype=torch.float32).reshape(1, 1, 5, 5)
        valid_mask = torch.ones((1, 1, 5, 5), dtype=torch.float32)
        valid_mask[:, :, 0, :] = 0.0
        features = build_tree_center_input_tensor(raw, valid_mask)

        self.assertEqual(tuple(features.shape), (1, 9, 5, 5))
        self.assertTrue(torch.allclose(features[:, :, 0, :], torch.zeros_like(features[:, :, 0, :])))
        self.assertTrue(torch.isfinite(features).all())

    def test_build_tree_center_input_tensor_accepts_feature_subset(self) -> None:
        import torch

        raw = torch.arange(25, dtype=torch.float32).reshape(1, 1, 5, 5)
        valid_mask = torch.ones((1, 1, 5, 5), dtype=torch.float32)
        features = build_tree_center_input_tensor(raw, valid_mask, feature_keys=["zscore", "convexity"])

        self.assertEqual(tuple(features.shape), (1, 2, 5, 5))
        self.assertTrue(torch.isfinite(features).all())

    def test_radial_symmetry_feature_is_not_flat_for_a_blob(self) -> None:
        import torch

        yy, xx = torch.meshgrid(torch.arange(33), torch.arange(33), indexing="ij")
        raw = torch.exp(-(((xx - 16.0) ** 2) + ((yy - 16.0) ** 2)) / (2.0 * 4.0**2)).reshape(1, 1, 33, 33)
        valid_mask = torch.ones((1, 1, 33, 33), dtype=torch.float32)
        feature_maps = build_tree_center_feature_map_dict(raw, valid_mask)

        radial = feature_maps["radial_symmetry"]
        self.assertTrue(torch.isfinite(radial).all())
        self.assertGreater(float(radial.max().item()), 0.05)
        self.assertGreater(float(radial.std().item()), 0.01)

    def test_tree_center_ranking_metric_penalizes_missed_trees(self) -> None:
        high_recall = tree_center_ranking_metric({"center_distance_px": 4.0, "recall_3px": 0.9})
        low_recall = tree_center_ranking_metric({"center_distance_px": 4.0, "recall_3px": 0.4})

        self.assertLess(high_recall, low_recall)

    def test_run_tree_center_sweep_promotes_highest_ap_model(self) -> None:
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            models_dir = root / "models" / "tree_center_heatmap"
            runs_dir = root / "runs" / "tree_center_heatmap"
            sweeps_dir = runs_dir / "sweeps"
            sweep_models_dir = models_dir / "sweeps" / "tree_center_demo"
            models_dir.mkdir(parents=True, exist_ok=True)
            runs_dir.mkdir(parents=True, exist_ok=True)
            sweeps_dir.mkdir(parents=True, exist_ok=True)
            sweep_models_dir.mkdir(parents=True, exist_ok=True)

            training_configs = [
                TreeCenterTrainingConfig(processed_name="demo", run_name="tree_center_demo_001"),
                TreeCenterTrainingConfig(processed_name="demo", run_name="tree_center_demo_002"),
            ]

            def fake_train(config: TreeCenterTrainingConfig, progress=None) -> TreeCenterTrainingResult:
                model_dir = Path(config.model_output_dir)
                model_dir.mkdir(parents=True, exist_ok=True)
                model_path = model_dir / f"{config.run_name}.pt"
                model_path.write_text("checkpoint", encoding="utf-8")
                metrics_path = runs_dir / f"{config.run_name}_metrics.json"
                ap_value = 0.72 if config.run_name.endswith("001") else 0.84
                metrics = {
                    "run_name": config.run_name,
                    "processed_name": "demo",
                    "processed_names": ["demo"],
                    "tile_size": 75,
                    "batch_size": 8,
                    "epochs": 5,
                    "learning_rate": 1e-3,
                    "optimizer_name": "adam",
                    "model_architecture": "unet",
                    "cnn_variant": "small",
                    "seed": 42,
                    "position_mode": "refined",
                    "heatmap_sigma_px": 2.0,
                    "heatmap_sigma_mode": "dynamic",
                    "heatmap_sigma_min_px": 0.8,
                    "heatmap_sigma_distance_scale": 0.35,
                    "peak_threshold": 0.2,
                    "positive_loss_weight": 5.0,
                    "background_loss_weight": 1.0,
                    "dice_loss_weight": 1.0,
                    "focal_gamma": 0.0,
                    "recall_ranking_weight": 1.0,
                    "precision_ranking_weight": 1.0,
                    "species_ranking_weight": 1.0,
                    "best_epoch": 4,
                    "best_val_center_distance_px": 1.1,
                    "best_val_recall_3px": 0.90,
                    "best_val_precision_3px": 0.80,
                    "best_val_f1_3px": 0.85,
                    "best_val_ap_3px": ap_value,
                    "best_val_species_accuracy_3px": 0.70,
                    "best_val_species_precision_3px": 0.68,
                    "test_metrics": {
                        "loss": 0.0,
                        "center_distance_px": 1.2,
                        "recall_3px": 0.88,
                        "precision_3px": 0.79,
                        "f1_3px": 0.83,
                        "ap_3px": ap_value - 0.05,
                        "species_accuracy_3px": 0.66,
                        "species_precision_3px": 0.64,
                    },
                    "split_mode": "plot_random",
                    "holdout_stand_ids": [],
                    "holdout_summary": None,
                    "include_species_features": True,
                    "input_feature_keys": ["zscore", "gradient"],
                    "output_species_ids": [2, 22],
                    "output_species_labels": ["Norway spruce", "Birch"],
                    "best_val_ranking_metric": 1.5 if config.run_name.endswith("001") else 1.7,
                    "ranking_metric_label": "Val center distance + recall/precision/species penalty",
                    "model_path": str(model_path),
                    "patch_cache_mode": "reuse",
                    "patch_cache": [],
                }
                metrics_path.write_text("{}", encoding="utf-8")
                return TreeCenterTrainingResult(
                    run_name=config.run_name,
                    model_path=model_path,
                    metrics_path=metrics_path,
                    metrics=metrics,
                )

            with (
                patch("arboretum_ml.training.tree_center_heatmap.get_models_dir", side_effect=lambda methodology_key=None: root / "models" if methodology_key is None else root / "models" / methodology_key),
                patch("arboretum_ml.training.tree_center_heatmap.get_runs_dir", side_effect=lambda methodology_key=None: root / "runs" if methodology_key is None else root / "runs" / methodology_key),
                patch("arboretum_ml.training.tree_center_heatmap.get_sweeps_dir", side_effect=lambda methodology_key=None: (root / "runs" / methodology_key / "sweeps") if methodology_key else root / "runs" / "sweeps"),
                patch("arboretum_ml.training.tree_center_heatmap.get_sweep_model_dir", side_effect=lambda methodology_key, sweep_name: root / "models" / methodology_key / "sweeps" / sweep_name),
                patch("arboretum_ml.training.tree_center_heatmap.expand_tree_center_sweep_configs", return_value=training_configs),
                patch("arboretum_ml.training.tree_center_heatmap.train_tree_center_heatmap", side_effect=fake_train),
            ):
                result = run_tree_center_sweep(TreeCenterSweepConfig(processed_name="demo", sweep_name="tree_center_demo"))

            self.assertEqual(result.promoted_run_name, "tree_center_demo_002")
            self.assertIsNotNone(result.promoted_model_path)
            self.assertTrue((models_dir / "tree_center_demo_002.pt").exists())
            self.assertTrue((sweep_models_dir / "tree_center_demo_001.pt").exists())
            self.assertTrue((sweep_models_dir / "tree_center_demo_002.pt").exists())
            best_record = next(record for record in result.records if record["run_name"] == "tree_center_demo_002")
            self.assertTrue(best_record["is_promoted_best_model"])
            self.assertEqual(best_record["promoted_model_path"], str(models_dir / "tree_center_demo_002.pt"))

    def test_localization_metrics_include_f1_and_ap(self) -> None:
        metrics = _match_localization_metrics(
            gt_points=[(10.0, 10.0), (20.0, 20.0)],
            pred_points=[
                (10.2, 10.1, 0.95),
                (40.0, 40.0, 0.80),
                (20.1, 20.2, 0.60),
            ],
        )

        self.assertAlmostEqual(metrics["recall_3px"], 1.0, places=6)
        self.assertAlmostEqual(metrics["precision_3px"], 2.0 / 3.0, places=6)
        self.assertAlmostEqual(metrics["f1_3px"], 0.8, places=6)
        self.assertGreater(metrics["ap_3px"], 0.80)
        self.assertLessEqual(metrics["ap_3px"], 1.0)

    def test_decode_tree_center_species_peaks_returns_probabilities(self) -> None:
        heatmap = np.zeros((4, 9, 9), dtype=np.float32)
        heatmap[0, 2, 6] = 0.9
        heatmap[1, 7, 1] = 0.8

        peaks = decode_tree_center_species_peaks(
            heatmap,
            peak_threshold=0.5,
            min_peak_distance_px=1,
            output_species_ids=[2, 22, 18, None],
        )

        self.assertEqual(len(peaks), 2)
        self.assertEqual(peaks[0]["species_id"], 2)
        self.assertEqual(peaks[1]["species_id"], 22)
        self.assertAlmostEqual(sum(item["probability"] for item in peaks[0]["species_probabilities"]), 1.0, places=5)


if __name__ == "__main__":
    unittest.main()
