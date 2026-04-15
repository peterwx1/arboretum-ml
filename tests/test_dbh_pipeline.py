from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from arboretum_ml.dbh_pipeline import (
    TrainingConfig,
    TrainingResult,
    delete_history,
    expand_sweep_configs,
    generate_run_name,
    resolve_processed_names,
    run_dbh_sweep,
    SweepConfig,
)


class DBHPipelineTests(unittest.TestCase):
    def test_generate_run_name_respects_explicit_name(self) -> None:
        self.assertEqual(generate_run_name("demo", run_name="explicit_run"), "explicit_run")

    def test_expand_sweep_configs_uses_resolved_sweep_name(self) -> None:
        configs = expand_sweep_configs(
            SweepConfig(
                processed_name="demo",
                index_csv="tree_index_refined.csv",
                patch_sizes=[33, 45],
                batch_sizes=[16],
                epoch_options=[10],
                learning_rates=[1e-3],
                optimizer_names=["adam"],
                cnn_variants=["small"],
                seeds=[42],
                position_modes=["refined"],
                max_runs=2,
                sweep_name="test_sweep",
            ),
            sweep_name="test_sweep",
        )

        self.assertEqual(len(configs), 2)
        self.assertEqual(configs[0].run_name, "test_sweep_001")
        self.assertEqual(configs[1].run_name, "test_sweep_002")
        self.assertEqual(configs[1].patch_size, 45)
        self.assertEqual(configs[0].patch_cache_mode, "reuse")
        self.assertEqual(configs[0].optimizer_name, "adam")
        self.assertEqual(configs[0].cnn_variant, "small")

    def test_random_sweep_limits_number_of_runs(self) -> None:
        configs = expand_sweep_configs(
            SweepConfig(
                processed_name="demo",
                index_csv="tree_index_refined.csv",
                patch_sizes=[33, 45],
                batch_sizes=[16, 32],
                epoch_options=[10],
                learning_rates=[1e-3],
                optimizer_names=["adamw"],
                cnn_variants=["medium"],
                seeds=[42],
                position_modes=["refined"],
                strategy="random",
                max_runs=2,
                sweep_name="random_sweep",
            ),
            sweep_name="random_sweep",
        )

        self.assertEqual(len(configs), 2)
        self.assertEqual({config.run_name for config in configs}, {"random_sweep_001", "random_sweep_002"})

    def test_strategy_is_normalized_before_validation(self) -> None:
        configs = expand_sweep_configs(
            SweepConfig(
                processed_name="demo",
                index_csv="tree_index_refined.csv",
                patch_sizes=[33],
                batch_sizes=[16],
                epoch_options=[10],
                learning_rates=[1e-3],
                optimizer_names=["AdamW"],
                cnn_variants=["Large"],
                seeds=[42],
                position_modes=["refined"],
                strategy="Random",
                max_runs=1,
                sweep_name="normalized_sweep",
            ),
            sweep_name="normalized_sweep",
        )

        self.assertEqual(len(configs), 1)
        self.assertEqual(configs[0].run_name, "normalized_sweep_001")
        self.assertEqual(configs[0].optimizer_name, "adamw")
        self.assertEqual(configs[0].cnn_variant, "large")

    def test_nag_optimizer_is_normalized_before_validation(self) -> None:
        configs = expand_sweep_configs(
            SweepConfig(
                processed_name="demo",
                index_csv="tree_index_refined.csv",
                patch_sizes=[33],
                batch_sizes=[16],
                epoch_options=[10],
                learning_rates=[1e-3],
                optimizer_names=["NAG"],
                cnn_variants=["small"],
                seeds=[42],
                position_modes=["refined"],
                max_runs=1,
                sweep_name="nag_sweep",
            ),
            sweep_name="nag_sweep",
        )

        self.assertEqual(len(configs), 1)
        self.assertEqual(configs[0].optimizer_name, "nag")

    def test_patch_cache_mode_is_normalized_before_validation(self) -> None:
        configs = expand_sweep_configs(
            SweepConfig(
                processed_name="demo",
                index_csv="tree_index_refined.csv",
                patch_sizes=[33],
                batch_sizes=[16],
                epoch_options=[10],
                learning_rates=[1e-3],
                optimizer_names=["adam"],
                cnn_variants=["small"],
                seeds=[42],
                position_modes=["refined"],
                patch_cache_mode="Regenerate",
                max_runs=1,
                sweep_name="regenerate_sweep",
            ),
            sweep_name="regenerate_sweep",
        )

        self.assertEqual(len(configs), 1)
        self.assertEqual(configs[0].patch_cache_mode, "regenerate")

    def test_expand_sweep_configs_preserves_multi_dataset_names(self) -> None:
        configs = expand_sweep_configs(
            SweepConfig(
                processed_names=["demo_a", "demo_b", "demo_c"],
                index_csv="tree_index_refined.csv",
                patch_sizes=[33],
                batch_sizes=[16],
                epoch_options=[10],
                learning_rates=[1e-3],
                optimizer_names=["adam"],
                cnn_variants=["small"],
                seeds=[42],
                position_modes=["refined"],
                max_runs=1,
                sweep_name="multi_sweep",
            ),
            sweep_name="multi_sweep",
        )

        self.assertEqual(len(configs), 1)
        self.assertIsNone(configs[0].processed_name)
        self.assertEqual(configs[0].processed_names, ["demo_a", "demo_b", "demo_c"])

    def test_max_runs_must_be_positive(self) -> None:
        with self.assertRaisesRegex(ValueError, "max_runs must be at least 1"):
            expand_sweep_configs(
                SweepConfig(
                    processed_name="demo",
                    index_csv="tree_index_refined.csv",
                patch_sizes=[33],
                batch_sizes=[16],
                epoch_options=[10],
                learning_rates=[1e-3],
                optimizer_names=["adam"],
                cnn_variants=["small"],
                seeds=[42],
                position_modes=["refined"],
                max_runs=0,
                    sweep_name="invalid_sweep",
                ),
                sweep_name="invalid_sweep",
            )

    def test_expand_sweep_configs_crosses_optimizer_and_cnn_variants(self) -> None:
        configs = expand_sweep_configs(
            SweepConfig(
                processed_name="demo",
                index_csv="tree_index_refined.csv",
                patch_sizes=[33],
                batch_sizes=[16],
                epoch_options=[10],
                learning_rates=[1e-3],
                optimizer_names=["adam", "sgd"],
                cnn_variants=["small", "medium"],
                seeds=[42],
                position_modes=["refined"],
                sweep_name="model_sweep",
            ),
            sweep_name="model_sweep",
        )

        self.assertEqual(len(configs), 4)
        combos = {(config.optimizer_name, config.cnn_variant) for config in configs}
        self.assertEqual(combos, {("adam", "small"), ("adam", "medium"), ("sgd", "small"), ("sgd", "medium")})

    def test_resolve_processed_names_supports_all_processed(self) -> None:
        with patch("arboretum_ml.training.dbh.list_processed_datasets", return_value=["demo_a", "demo_b"]):
            self.assertEqual(resolve_processed_names(use_all_processed=True), ["demo_a", "demo_b"])

    def test_run_dbh_sweep_promotes_best_model_and_keeps_trial_models_in_sweep_folder(self) -> None:
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            models_dir = root / "models" / "dbh"
            runs_dir = root / "runs" / "dbh"
            sweeps_dir = runs_dir / "sweeps"
            sweep_models_dir = models_dir / "sweeps" / "demo_sweep"
            models_dir.mkdir(parents=True, exist_ok=True)
            runs_dir.mkdir(parents=True, exist_ok=True)
            sweeps_dir.mkdir(parents=True, exist_ok=True)
            sweep_models_dir.mkdir(parents=True, exist_ok=True)

            training_configs = [
                TrainingConfig(processed_name="demo", run_name="demo_sweep_001"),
                TrainingConfig(processed_name="demo", run_name="demo_sweep_002"),
            ]

            def fake_train(config: TrainingConfig, progress=None) -> TrainingResult:
                model_dir = Path(config.model_output_dir)
                model_dir.mkdir(parents=True, exist_ok=True)
                model_path = model_dir / f"{config.run_name}.pt"
                model_path.write_text("checkpoint", encoding="utf-8")
                metrics_path = runs_dir / f"{config.run_name}_metrics.json"
                metrics = {
                    "run_name": config.run_name,
                    "processed_name": "demo",
                    "processed_names": ["demo"],
                    "patch_size": 33,
                    "batch_size": 16,
                    "epochs": 5,
                    "learning_rate": 1e-3,
                    "optimizer_name": "adam",
                    "cnn_variant": "small",
                    "seed": 42,
                    "position_mode": "refined",
                    "best_epoch": 3,
                    "best_val_rmse": 4.0 if config.run_name.endswith("001") else 3.0,
                    "test_metrics": {"mae": 0.0, "rmse": 0.0, "bias": 0.0, "r2": 0.0},
                    "split_mode": "plot_random",
                    "holdout_stand_ids": [],
                    "holdout_summary": None,
                    "include_species_features": True,
                    "model_path": str(model_path),
                    "patch_cache_mode": "reuse",
                    "patch_cache": [],
                }
                metrics_path.write_text(json.dumps(metrics), encoding="utf-8")
                return TrainingResult(
                    run_name=config.run_name,
                    model_path=model_path,
                    metrics_path=metrics_path,
                    metrics=metrics,
                )

            with (
                patch("arboretum_ml.training.dbh.get_models_dir", side_effect=lambda methodology_key=None: root / "models" if methodology_key is None else root / "models" / methodology_key),
                patch("arboretum_ml.training.dbh.get_runs_dir", side_effect=lambda methodology_key=None: root / "runs" if methodology_key is None else root / "runs" / methodology_key),
                patch("arboretum_ml.training.dbh.get_sweeps_dir", side_effect=lambda methodology_key=None: (root / "runs" / methodology_key / "sweeps") if methodology_key else root / "runs" / "sweeps"),
                patch("arboretum_ml.training.dbh.get_sweep_model_dir", side_effect=lambda methodology_key, sweep_name: root / "models" / methodology_key / "sweeps" / sweep_name),
                patch("arboretum_ml.training.dbh.expand_sweep_configs", return_value=training_configs),
                patch("arboretum_ml.training.dbh.train_dbh_cnn", side_effect=fake_train),
            ):
                result = run_dbh_sweep(SweepConfig(processed_name="demo", sweep_name="demo_sweep"))

            self.assertEqual(result.promoted_run_name, "demo_sweep_002")
            self.assertIsNotNone(result.promoted_model_path)
            self.assertTrue((models_dir / "demo_sweep_002.pt").exists())
            self.assertTrue((sweep_models_dir / "demo_sweep_001.pt").exists())
            self.assertTrue((sweep_models_dir / "demo_sweep_002.pt").exists())
            best_record = next(record for record in result.records if record["run_name"] == "demo_sweep_002")
            self.assertTrue(best_record["is_promoted_best_model"])
            self.assertEqual(best_record["promoted_model_path"], str(models_dir / "demo_sweep_002.pt"))

    def test_delete_history_removes_sweep_and_linked_run_artifacts(self) -> None:
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            runs_dir = root / "runs"
            models_dir = root / "models"
            sweeps_dir = runs_dir / "sweeps"
            runs_dir.mkdir(parents=True, exist_ok=True)
            models_dir.mkdir(parents=True, exist_ok=True)
            sweeps_dir.mkdir(parents=True, exist_ok=True)

            metrics_path = runs_dir / "demo_run_metrics.json"
            model_path = models_dir / "demo_run.pt"
            summary_json = sweeps_dir / "demo_summary.json"
            summary_csv = sweeps_dir / "demo_summary.csv"

            model_path.write_text("checkpoint", encoding="utf-8")
            metrics_path.write_text(json.dumps({"model_path": str(model_path)}), encoding="utf-8")
            summary_json.write_text(
                json.dumps([{"metrics_path": str(metrics_path), "model_path": str(model_path)}]),
                encoding="utf-8",
            )
            summary_csv.write_text("run_name,best_val_rmse\n", encoding="utf-8")

            with (
                patch("arboretum_ml.training.dbh.list_run_metrics_files", return_value=[metrics_path]),
                patch("arboretum_ml.training.dbh.list_sweep_summary_files", return_value=[summary_json]),
                patch("arboretum_ml.training.dbh._coerce_run_metrics_path", side_effect=lambda value: runs_dir / Path(value).name),
                patch("arboretum_ml.training.dbh._coerce_model_path", side_effect=lambda value: models_dir / Path(value).name),
                patch("arboretum_ml.training.dbh.resolve_sweep_summary_path", side_effect=lambda value: sweeps_dir / Path(value).name),
            ):
                result = delete_history(
                    sweep_names=[summary_json.name],
                    delete_models=True,
                    delete_linked_runs=True,
                )

            self.assertEqual(result.deleted_sweeps, [summary_json.name])
            self.assertEqual(result.deleted_sweep_csvs, [summary_csv.name])
            self.assertEqual(result.deleted_runs, [metrics_path.name])
            self.assertEqual(result.deleted_models, [model_path.name])
            self.assertFalse(metrics_path.exists())
            self.assertFalse(model_path.exists())
            self.assertFalse(summary_json.exists())
            self.assertFalse(summary_csv.exists())


if __name__ == "__main__":
    unittest.main()
