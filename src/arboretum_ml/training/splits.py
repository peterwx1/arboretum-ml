from __future__ import annotations

import random
from dataclasses import dataclass

import pandas as pd


SPLIT_MODE_PLOT_RANDOM = "plot_random"
SPLIT_MODE_HOLDOUT_STAND = "holdout_stand"


@dataclass(slots=True)
class DatasetSplit:
    train_idx: list[int]
    val_idx: list[int]
    test_idx: list[int]
    split_mode: str
    group_label: str
    train_groups: list[str]
    val_groups: list[str]
    test_groups: list[str]
    holdout_stand_ids: list[str]

    def build_holdout_summary(self, metrics: dict[str, float] | None = None) -> dict[str, object]:
        payload = {
            "splitMode": self.split_mode,
            "groupLabel": self.group_label,
            "trainGroupCount": len(self.train_groups),
            "innerValidationGroupCount": len(self.val_groups),
            "validationGroupCount": len(self.test_groups),
            "trainGroups": self.train_groups,
            "innerValidationGroups": self.val_groups,
            "validationGroups": self.test_groups,
            "holdoutStandIds": self.holdout_stand_ids,
            "trainSampleCount": len(self.train_idx),
            "innerValidationSampleCount": len(self.val_idx),
            "fitSampleCount": len(self.train_idx) + len(self.val_idx),
            "validationSampleCount": len(self.test_idx),
        }
        if metrics:
            payload.update(
                {
                    "mae": metrics.get("mae"),
                    "rmse": metrics.get("rmse"),
                    "bias": metrics.get("bias"),
                    "r2": metrics.get("r2"),
                }
            )
        return payload


def normalize_split_mode(value: str | None) -> str:
    mode = str(value or SPLIT_MODE_PLOT_RANDOM).strip().lower()
    if mode in {"plot", "plot_random", "random_plot"}:
        return SPLIT_MODE_PLOT_RANDOM
    if mode in {"stand", "holdout_stand", "stand_holdout"}:
        return SPLIT_MODE_HOLDOUT_STAND
    raise ValueError("split_mode must be 'plot_random' or 'holdout_stand'.")


def normalize_group_ids(values: list[str] | tuple[str, ...] | set[str] | None) -> list[str]:
    if values is None:
        return []
    normalized = []
    seen = set()
    for value in values:
        name = str(value or "").strip()
        if not name or name in seen:
            continue
        seen.add(name)
        normalized.append(name)
    return sorted(normalized)


def _split_groups(
    groups: list[str],
    seed: int,
    train_fraction: float = 0.7,
    val_fraction: float = 0.15,
) -> tuple[list[str], list[str], list[str]]:
    if not groups:
        raise ValueError("At least one group is required for splitting.")

    rng = random.Random(seed)
    ordered = sorted(groups)
    rng.shuffle(ordered)

    n = len(ordered)
    if n == 1:
        return ordered[:], [], []

    n_train = max(1, int(train_fraction * n))
    n_val = max(1, int(val_fraction * n))
    n_test = n - n_train - n_val

    if n_test < 1:
        n_test = 1
        if n_train > n_val:
            n_train -= 1
        else:
            n_val = max(0, n_val - 1)

    if n_train < 1:
        n_train = 1
    if n_train + n_val + n_test > n:
        overflow = (n_train + n_val + n_test) - n
        if n_val >= overflow:
            n_val -= overflow
        else:
            remainder = overflow - n_val
            n_val = 0
            n_train = max(1, n_train - remainder)

    train_groups = ordered[:n_train]
    val_groups = ordered[n_train:n_train + n_val]
    test_groups = ordered[n_train + n_val:]
    return train_groups, val_groups, test_groups


def _resolve_plot_group_column(df: pd.DataFrame) -> str:
    return "dataset_plot_key" if "dataset_plot_key" in df.columns else "plot_id"


def build_dataset_split(
    df: pd.DataFrame,
    seed: int,
    split_mode: str | None = None,
    holdout_stand_ids: list[str] | tuple[str, ...] | set[str] | None = None,
) -> DatasetSplit:
    if df.empty:
        raise ValueError("Cannot split an empty dataset.")

    normalized_split_mode = normalize_split_mode(split_mode)

    if normalized_split_mode == SPLIT_MODE_PLOT_RANDOM:
        group_column = _resolve_plot_group_column(df)
        plot_groups = normalize_group_ids(df[group_column].astype(str).unique().tolist())
        train_groups, val_groups, test_groups = _split_groups(plot_groups, seed=seed)
        group_values = df[group_column].astype(str)
        train_idx = df.index[group_values.isin(train_groups)].tolist()
        val_idx = df.index[group_values.isin(val_groups)].tolist()
        test_idx = df.index[group_values.isin(test_groups)].tolist()
        return DatasetSplit(
            train_idx=train_idx,
            val_idx=val_idx,
            test_idx=test_idx,
            split_mode=normalized_split_mode,
            group_label="plots",
            train_groups=train_groups,
            val_groups=val_groups,
            test_groups=test_groups,
            holdout_stand_ids=[],
        )

    if "stand_id" not in df.columns:
        raise ValueError("holdout_stand split requires a stand_id column in the dataset.")

    available_stands = normalize_group_ids(df["stand_id"].astype(str).unique().tolist())
    if not available_stands:
        raise ValueError("No stand_id values were available for holdout splitting.")
    if len(available_stands) <= 1:
        return build_dataset_split(
            df,
            seed=seed,
            split_mode=SPLIT_MODE_PLOT_RANDOM,
            holdout_stand_ids=[],
        )

    selected_holdouts = normalize_group_ids(holdout_stand_ids)
    if not selected_holdouts:
        rng = random.Random(seed)
        selected_holdouts = [rng.choice(available_stands)]

    missing = [stand_id for stand_id in selected_holdouts if stand_id not in available_stands]
    if missing:
        raise ValueError(f"Unknown holdout stand_id values: {missing}")

    stand_values = df["stand_id"].astype(str)
    test_mask = stand_values.isin(selected_holdouts)
    test_idx = df.index[test_mask].tolist()
    if not test_idx:
        raise ValueError("The selected holdout stands produced an empty validation split.")

    training_df = df.loc[~test_mask].copy()
    training_stands = normalize_group_ids(training_df["stand_id"].astype(str).unique().tolist())
    if not training_stands:
        raise ValueError("Holdout split left no training stands.")

    plot_group_column = _resolve_plot_group_column(training_df)
    training_plot_groups = normalize_group_ids(training_df[plot_group_column].astype(str).unique().tolist())
    train_plot_groups, val_plot_groups, _ = _split_groups(
        training_plot_groups,
        seed=seed,
        train_fraction=0.85,
        val_fraction=0.15,
    )

    training_plot_values = training_df[plot_group_column].astype(str)
    train_idx = training_df.index[training_plot_values.isin(train_plot_groups)].tolist()
    val_idx = training_df.index[training_plot_values.isin(val_plot_groups)].tolist()

    if not train_idx:
        raise ValueError("Holdout split left no train rows.")
    if not val_idx:
        val_idx = train_idx[-min(len(train_idx), max(1, len(train_idx) // 5)):]
        train_idx = train_idx[:-len(val_idx)] or train_idx

    return DatasetSplit(
        train_idx=train_idx,
        val_idx=val_idx,
        test_idx=test_idx,
        split_mode=normalized_split_mode,
        group_label="stands",
        train_groups=training_stands,
        val_groups=val_plot_groups,
        test_groups=selected_holdouts,
        holdout_stand_ids=selected_holdouts,
    )
