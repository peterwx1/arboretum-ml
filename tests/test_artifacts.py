from __future__ import annotations

import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from arboretum_ml.artifacts import build_artifact_records, list_model_paths, list_run_metrics_paths_for_sweep, list_sweep_summary_paths, resolve_model_path


class ArtifactLayoutTests(unittest.TestCase):
    def test_list_model_paths_only_reads_methodology_subfolders(self) -> None:
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            models_dir = root / "models"
            (models_dir / "dbh").mkdir(parents=True, exist_ok=True)
            (models_dir / "tree_center_heatmap").mkdir(parents=True, exist_ok=True)

            flat_model = models_dir / "legacy_flat_model.pt"
            dbh_model = models_dir / "dbh" / "namespaced_model.pt"
            tree_center_model = models_dir / "tree_center_heatmap" / "center_model.pt"

            flat_model.write_text("legacy", encoding="utf-8")
            dbh_model.write_text("dbh", encoding="utf-8")
            tree_center_model.write_text("center", encoding="utf-8")

            with patch("arboretum_ml.paths.MODELS_DIR", models_dir):
                paths = list_model_paths()

            self.assertEqual({path.name for path in paths}, {"namespaced_model.pt", "center_model.pt"})

    def test_resolve_model_path_falls_back_from_missing_absolute_legacy_path(self) -> None:
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            models_dir = root / "models"
            (models_dir / "dbh").mkdir(parents=True, exist_ok=True)
            (models_dir / "tree_center_heatmap").mkdir(parents=True, exist_ok=True)

            moved_model = models_dir / "dbh" / "moved_model.pt"
            moved_model.write_text("dbh", encoding="utf-8")
            legacy_absolute_path = root / "legacy_models" / moved_model.name

            with patch("arboretum_ml.paths.MODELS_DIR", models_dir):
                resolved = resolve_model_path(legacy_absolute_path)

            self.assertEqual(resolved, moved_model)

    def test_resolve_model_path_finds_sweep_checkpoint_outside_main_picker(self) -> None:
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            models_dir = root / "models"
            sweep_model = models_dir / "tree_center_heatmap" / "sweeps" / "demo_sweep" / "trial_001.pt"
            sweep_model.parent.mkdir(parents=True, exist_ok=True)
            sweep_model.write_text("checkpoint", encoding="utf-8")

            with patch("arboretum_ml.paths.MODELS_DIR", models_dir):
                listed = list_model_paths()
                resolved = resolve_model_path("tree_center_heatmap::trial_001.pt")

            self.assertEqual(listed, [])
            self.assertEqual(resolved, sweep_model)

    def test_partial_sweep_discovery_includes_completed_runs_without_summary(self) -> None:
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            runs_dir = root / "runs"
            metrics_path = runs_dir / "tree_center_heatmap" / "input sweep_001_metrics.json"
            metrics_path.parent.mkdir(parents=True, exist_ok=True)
            metrics_path.write_text('{"sweep_name": "demo sweep", "run_name": "demo sweep_001", "ranking_metric": 1.23}', encoding="utf-8")

            with patch("arboretum_ml.paths.RUNS_DIR", runs_dir):
                paths = list_sweep_summary_paths(include_partial=True)
                records = build_artifact_records("sweeps")
                sweep_metrics = list_run_metrics_paths_for_sweep("tree_center_heatmap", "demo sweep")

            self.assertEqual([path.name for path in paths], ["demo sweep_summary.json"])
            self.assertEqual([record.name for record in records], ["demo sweep_summary.json"])
            self.assertEqual(sweep_metrics, [metrics_path])

    def test_partial_sweep_discovery_falls_back_to_run_name_prefix(self) -> None:
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            runs_dir = root / "runs"
            metrics_path = runs_dir / "tree_center_heatmap" / "input chanel test_20260413_131211_797_001_metrics.json"
            metrics_path.parent.mkdir(parents=True, exist_ok=True)
            metrics_path.write_text('{"run_name": "input chanel test_20260413_131211_797_001", "ranking_metric": 1.23}', encoding="utf-8")

            with patch("arboretum_ml.paths.RUNS_DIR", runs_dir):
                paths = list_sweep_summary_paths(include_partial=True)
                records = build_artifact_records("sweeps")
                sweep_metrics = list_run_metrics_paths_for_sweep("tree_center_heatmap", "input chanel test_20260413_131211_797")

            self.assertEqual([path.name for path in paths], ["input chanel test_20260413_131211_797_summary.json"])
            self.assertEqual([record.name for record in records], ["input chanel test_20260413_131211_797_summary.json"])
            self.assertEqual(sweep_metrics, [metrics_path])


if __name__ == "__main__":
    unittest.main()
