from __future__ import annotations

import sys
import unittest
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from arboretum_ml.training.splits import build_dataset_split


class SplitTests(unittest.TestCase):
    def test_single_stand_holdout_request_falls_back_to_plot_split(self) -> None:
        df = pd.DataFrame(
            {
                "stand_id": ["s1"] * 9,
                "plot_id": ["p1"] * 3 + ["p2"] * 3 + ["p3"] * 3,
                "tree_id": [f"t{i}" for i in range(9)],
            }
        )

        split = build_dataset_split(
            df,
            seed=42,
            split_mode="holdout_stand",
            holdout_stand_ids=["s1"],
        )

        self.assertEqual(split.split_mode, "plot_random")
        self.assertEqual(split.group_label, "plots")
        self.assertEqual(split.holdout_stand_ids, [])
        self.assertTrue(split.train_idx)
        self.assertTrue(split.test_idx)
        self.assertEqual(sorted(split.train_idx + split.val_idx + split.test_idx), list(range(len(df))))


if __name__ == "__main__":
    unittest.main()
