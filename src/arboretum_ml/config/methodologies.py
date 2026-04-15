from __future__ import annotations

from dataclasses import asdict, dataclass


DEFAULT_METHODOLOGY_KEY = "dbh"
DEFAULT_DATA_REPRESENTATION_KEY = "focal_tree_patch_v1"


@dataclass(frozen=True, slots=True)
class MethodologySpec:
    key: str
    title: str
    short_label: str
    description: str
    status: str
    data_representation: str
    model_family: str
    train_enabled: bool
    sweep_enabled: bool
    preview_enabled: bool

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


METHODOLOGY_SPECS: dict[str, MethodologySpec] = {
    "dbh": MethodologySpec(
        key="dbh",
        title="Global DBH",
        short_label="DBH",
        description="Single-tree CHM patch regression for diameter prediction.",
        status="active",
        data_representation="focal_tree_patch_v1",
        model_family="global_dbh",
        train_enabled=True,
        sweep_enabled=True,
        preview_enabled=True,
    ),
    "tree_center_heatmap": MethodologySpec(
        key="tree_center_heatmap",
        title="Tree Center",
        short_label="Center",
        description="Multi-tree raster tile heatmap model for crown-center localization.",
        status="active",
        data_representation="multi_tree_tile_heatmap_v1",
        model_family="tree_center_heatmap",
        train_enabled=True,
        sweep_enabled=True,
        preview_enabled=True,
    ),
}

MODEL_FAMILY_TO_METHODOLOGY_KEY = {
    spec.model_family: spec.key
    for spec in METHODOLOGY_SPECS.values()
}


def normalize_methodology_key(value: str | None, default: str = DEFAULT_METHODOLOGY_KEY) -> str:
    raw = str(value or "").strip().lower()
    if raw in METHODOLOGY_SPECS:
        return raw
    return default


def get_methodology_spec(value: str | None) -> MethodologySpec:
    return METHODOLOGY_SPECS[normalize_methodology_key(value)]


def list_methodology_specs() -> list[MethodologySpec]:
    return [METHODOLOGY_SPECS[key] for key in sorted(METHODOLOGY_SPECS)]


def infer_methodology_key(
    *,
    methodology_key: str | None = None,
    model_family: str | None = None,
    fallback: str = DEFAULT_METHODOLOGY_KEY,
) -> str:
    if methodology_key:
        return normalize_methodology_key(methodology_key, default=fallback)
    if model_family:
        raw_model_family = str(model_family or "").strip().lower()
        if raw_model_family in MODEL_FAMILY_TO_METHODOLOGY_KEY:
            return MODEL_FAMILY_TO_METHODOLOGY_KEY[raw_model_family]
    return normalize_methodology_key(fallback)
