from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from arboretum_ml.config.defaults import DEFAULT_REFINED_INDEX_CSV, DEFAULT_SPECIES_ID
from arboretum_ml.data.export_index import DatasetIndexConfig, DatasetIndexResult, create_dataset_index
from arboretum_ml.data.export_validation import ExportValidationResult, validate_export
from arboretum_ml.pipelines.tree_position_refinement import RefinementConfig, RefinementResult, refine_tree_positions


ProgressCallback = Callable[[str], None]


@dataclass(slots=True)
class FullPipelineConfig:
    export_name: str
    output_name: str | None = None
    coord_tol_px: float = 1.0
    allowed_outside_mask_tree_ids: list[str] | None = None
    exclude_edge_trees: bool = False
    edge_buffer_m: float = 1.0
    species_id: int | None = DEFAULT_SPECIES_ID
    refine_output_csv: str = DEFAULT_REFINED_INDEX_CSV
    search_radius_px: int = 4
    max_move_px: float = 3.0
    distance_penalty: float = 0.35
    min_height_gain: float = 0.0
    min_score_gain: float = 0.0
    comparison_patch_size: int = 33
    num_samples: int = 9


@dataclass(slots=True)
class FullPipelineResult:
    validation: ExportValidationResult
    dataset_index: DatasetIndexResult
    refinement: RefinementResult


def _emit(progress: ProgressCallback | None, message: str) -> None:
    if progress is not None:
        progress(message)


def run_full_pipeline(config: FullPipelineConfig, progress: ProgressCallback | None = None) -> FullPipelineResult:
    _emit(progress, f"Pipeline export: {config.export_name}")

    validation = validate_export(
        config.export_name,
        coord_tol_px=config.coord_tol_px,
        allowed_outside_mask_tree_ids=config.allowed_outside_mask_tree_ids,
        progress=progress,
    )
    if not validation.is_valid:
        raise ValueError(f"Export validation failed with {len(validation.errors)} error(s): {validation.errors[:3]}")

    dataset_index = create_dataset_index(
        DatasetIndexConfig(
            export_name=config.export_name,
            output_name=config.output_name,
            exclude_edge_trees=config.exclude_edge_trees,
            edge_buffer_m=config.edge_buffer_m,
            species_id=config.species_id,
        ),
        progress=progress,
    )

    refinement = refine_tree_positions(
        RefinementConfig(
            processed_name=dataset_index.output_dir.name,
            input_csv="tree_index.csv",
            output_csv=config.refine_output_csv,
            search_radius_px=config.search_radius_px,
            max_move_px=config.max_move_px,
            distance_penalty=config.distance_penalty,
            min_height_gain=config.min_height_gain,
            min_score_gain=config.min_score_gain,
            comparison_patch_size=config.comparison_patch_size,
            num_samples=config.num_samples,
            species_id=config.species_id,
        ),
        progress=progress,
    )

    _emit(progress, "")
    _emit(progress, f"Pipeline complete: {dataset_index.output_dir.name}")
    return FullPipelineResult(validation=validation, dataset_index=dataset_index, refinement=refinement)
