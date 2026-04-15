from __future__ import annotations

import sys
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from arboretum_ml.api.app import _coerce_partial_sweep_record


class ApiAppTests(unittest.TestCase):
    def test_partial_tree_center_sweep_record_derives_input_feature_signature(self) -> None:
        payload = _coerce_partial_sweep_record(
            {
                "run_name": "demo_sweep_001",
                "input_feature_keys": ["zscore", "minmax", "gradient"],
                "best_val_ap_3px": 0.91,
            },
            "tree_center_heatmap",
            "demo_sweep",
        )

        self.assertEqual(payload["sweep_name"], "demo_sweep")
        self.assertEqual(payload["input_feature_signature"], "zscore|minmax|gradient")
        self.assertEqual(payload["ranking_metric_label"], "Val AP")
        self.assertEqual(payload["ranking_metric"], -0.91)


if __name__ == "__main__":
    unittest.main()
