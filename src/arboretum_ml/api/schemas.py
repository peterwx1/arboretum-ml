from __future__ import annotations

from pydantic import BaseModel, Field

from arboretum_ml.config.defaults import (
    DEFAULT_ALLOWED_OUTSIDE_MASK_TREE_IDS,
    DEFAULT_EPOCHS,
    DEFAULT_INDEX_CSV,
    DEFAULT_LEARNING_RATE,
    DEFAULT_NUM_SAMPLES,
    DEFAULT_NUM_WORKERS,
    DEFAULT_PATCH_SIZE,
    DEFAULT_PATCH_CACHE_MODE,
    DEFAULT_POSITION_MODE,
    DEFAULT_REFINED_INDEX_CSV,
    DEFAULT_SEED,
    DEFAULT_SPECIES_ID,
    DEFAULT_TREE_CENTER_HEATMAP_SIGMA_DISTANCE_SCALE,
    DEFAULT_TREE_CENTER_HEATMAP_SIGMA_MIN_PX,
    DEFAULT_TREE_CENTER_HEATMAP_SIGMA_MODE,
    DEFAULT_TREE_CENTER_HEATMAP_SIGMA_PX,
    DEFAULT_TREE_CENTER_CNN_VARIANT,
    DEFAULT_TREE_CENTER_EPOCHS,
    DEFAULT_TREE_CENTER_BACKGROUND_LOSS_WEIGHT,
    DEFAULT_TREE_CENTER_DICE_LOSS_WEIGHT,
    DEFAULT_TREE_CENTER_FOCAL_GAMMA,
    DEFAULT_TREE_CENTER_MIN_PEAK_DISTANCE_PX,
    DEFAULT_TREE_CENTER_PEAK_THRESHOLD,
    DEFAULT_TREE_CENTER_POSITIVE_LOSS_WEIGHT,
    DEFAULT_TREE_CENTER_PRECISION_RANKING_WEIGHT,
    DEFAULT_TREE_CENTER_RECALL_RANKING_WEIGHT,
    DEFAULT_TREE_CENTER_SPECIES_RANKING_WEIGHT,
    DEFAULT_TREE_CENTER_TILE_SIZE,
)


class ValidateExportRequest(BaseModel):
    export_name: str
    coord_tol_px: float = 1.0
    allowed_outside_mask_tree_ids: list[str] = Field(default_factory=lambda: list(DEFAULT_ALLOWED_OUTSIDE_MASK_TREE_IDS))


class CreateDatasetIndexRequest(BaseModel):
    export_name: str | None = None
    output_name: str | None = None
    exclude_edge_trees: bool = False
    edge_buffer_m: float = 1.0
    species_id: int | None = DEFAULT_SPECIES_ID


class ProcessedDatasetSummaryRequest(BaseModel):
    processed_name: str
    index_csv: str = DEFAULT_REFINED_INDEX_CSV


class RefineTreePositionsRequest(BaseModel):
    processed_name: str
    input_csv: str = "tree_index.csv"
    output_csv: str = DEFAULT_REFINED_INDEX_CSV
    search_radius_px: int = 4
    max_move_px: float = 3.0
    distance_penalty: float = 0.35
    min_height_gain: float = 0.0
    min_score_gain: float = 0.0
    comparison_patch_size: int = DEFAULT_PATCH_SIZE
    num_samples: int = DEFAULT_NUM_SAMPLES
    species_id: int | None = DEFAULT_SPECIES_ID


class FullPipelineRequest(BaseModel):
    export_name: str
    output_name: str | None = None
    coord_tol_px: float = 1.0
    allowed_outside_mask_tree_ids: list[str] = Field(default_factory=lambda: list(DEFAULT_ALLOWED_OUTSIDE_MASK_TREE_IDS))
    exclude_edge_trees: bool = False
    edge_buffer_m: float = 1.0
    species_id: int | None = DEFAULT_SPECIES_ID
    refine_output_csv: str = DEFAULT_REFINED_INDEX_CSV
    search_radius_px: int = 4
    max_move_px: float = 3.0
    distance_penalty: float = 0.35
    min_height_gain: float = 0.0
    min_score_gain: float = 0.0
    comparison_patch_size: int = DEFAULT_PATCH_SIZE
    num_samples: int = DEFAULT_NUM_SAMPLES


class TrainDBHRequest(BaseModel):
    processed_name: str | None = None
    processed_names: list[str] = Field(default_factory=list)
    use_all_processed: bool = False
    index_csv: str = DEFAULT_REFINED_INDEX_CSV
    patch_size: int = DEFAULT_PATCH_SIZE
    batch_size: int = 32
    epochs: int = DEFAULT_EPOCHS
    lr: float = DEFAULT_LEARNING_RATE
    optimizer_name: str = "adam"
    cnn_variant: str = "small"
    seed: int = DEFAULT_SEED
    num_workers: int = DEFAULT_NUM_WORKERS
    position_mode: str = DEFAULT_POSITION_MODE
    patch_cache_mode: str = DEFAULT_PATCH_CACHE_MODE
    include_height_scalar: bool = True
    include_species_features: bool = True
    split_mode: str = "plot_random"
    holdout_stand_ids: list[str] = Field(default_factory=list)
    run_name: str | None = None


class TrainTreeCenterRequest(BaseModel):
    processed_name: str | None = None
    processed_names: list[str] = Field(default_factory=list)
    use_all_processed: bool = False
    index_csv: str = DEFAULT_REFINED_INDEX_CSV
    tile_size: int = DEFAULT_TREE_CENTER_TILE_SIZE
    batch_size: int = 16
    epochs: int = DEFAULT_TREE_CENTER_EPOCHS
    lr: float = DEFAULT_LEARNING_RATE
    optimizer_name: str = "adam"
    model_architecture: str = "cnn"
    cnn_variant: str = DEFAULT_TREE_CENTER_CNN_VARIANT
    seed: int = DEFAULT_SEED
    num_workers: int = DEFAULT_NUM_WORKERS
    position_mode: str = DEFAULT_POSITION_MODE
    patch_cache_mode: str = DEFAULT_PATCH_CACHE_MODE
    include_species_features: bool = True
    input_feature_keys: list[str] = Field(default_factory=list)
    split_mode: str = "plot_random"
    holdout_stand_ids: list[str] = Field(default_factory=list)
    heatmap_sigma_px: float = DEFAULT_TREE_CENTER_HEATMAP_SIGMA_PX
    heatmap_sigma_mode: str = DEFAULT_TREE_CENTER_HEATMAP_SIGMA_MODE
    heatmap_sigma_min_px: float = DEFAULT_TREE_CENTER_HEATMAP_SIGMA_MIN_PX
    heatmap_sigma_distance_scale: float = DEFAULT_TREE_CENTER_HEATMAP_SIGMA_DISTANCE_SCALE
    peak_threshold: float = DEFAULT_TREE_CENTER_PEAK_THRESHOLD
    min_peak_distance_px: int = DEFAULT_TREE_CENTER_MIN_PEAK_DISTANCE_PX
    positive_loss_weight: float = DEFAULT_TREE_CENTER_POSITIVE_LOSS_WEIGHT
    background_loss_weight: float = DEFAULT_TREE_CENTER_BACKGROUND_LOSS_WEIGHT
    dice_loss_weight: float = DEFAULT_TREE_CENTER_DICE_LOSS_WEIGHT
    focal_gamma: float = DEFAULT_TREE_CENTER_FOCAL_GAMMA
    recall_ranking_weight: float = DEFAULT_TREE_CENTER_RECALL_RANKING_WEIGHT
    precision_ranking_weight: float = DEFAULT_TREE_CENTER_PRECISION_RANKING_WEIGHT
    species_ranking_weight: float = DEFAULT_TREE_CENTER_SPECIES_RANKING_WEIGHT
    run_name: str | None = None


class SweepDBHRequest(BaseModel):
    processed_name: str | None = None
    processed_names: list[str] = Field(default_factory=list)
    use_all_processed: bool = False
    index_csv: str = DEFAULT_REFINED_INDEX_CSV
    patch_sizes: list[int] = Field(default_factory=lambda: [DEFAULT_PATCH_SIZE])
    batch_sizes: list[int] = Field(default_factory=lambda: [32])
    epoch_options: list[int] = Field(default_factory=lambda: [DEFAULT_EPOCHS])
    learning_rates: list[float] = Field(default_factory=lambda: [DEFAULT_LEARNING_RATE])
    optimizer_names: list[str] = Field(default_factory=lambda: ["adam"])
    cnn_variants: list[str] = Field(default_factory=lambda: ["small"])
    seeds: list[int] = Field(default_factory=lambda: [DEFAULT_SEED])
    position_modes: list[str] = Field(default_factory=lambda: [DEFAULT_POSITION_MODE])
    num_workers: int = DEFAULT_NUM_WORKERS
    patch_cache_mode: str = DEFAULT_PATCH_CACHE_MODE
    include_height_scalar: bool = True
    include_species_features: bool = True
    split_mode: str = "plot_random"
    holdout_stand_ids: list[str] = Field(default_factory=list)
    strategy: str = "grid"
    max_runs: int | None = None
    sweep_name: str | None = None


class SweepTreeCenterRequest(BaseModel):
    processed_name: str | None = None
    processed_names: list[str] = Field(default_factory=list)
    use_all_processed: bool = False
    index_csv: str = DEFAULT_REFINED_INDEX_CSV
    tile_sizes: list[int] = Field(default_factory=lambda: [DEFAULT_TREE_CENTER_TILE_SIZE])
    batch_sizes: list[int] = Field(default_factory=lambda: [16])
    epoch_options: list[int] = Field(default_factory=lambda: [DEFAULT_TREE_CENTER_EPOCHS])
    learning_rates: list[float] = Field(default_factory=lambda: [DEFAULT_LEARNING_RATE])
    optimizer_names: list[str] = Field(default_factory=lambda: ["adam"])
    model_architecture: str = "cnn"
    cnn_variants: list[str] = Field(default_factory=lambda: [DEFAULT_TREE_CENTER_CNN_VARIANT])
    seeds: list[int] = Field(default_factory=lambda: [DEFAULT_SEED])
    position_modes: list[str] = Field(default_factory=lambda: [DEFAULT_POSITION_MODE])
    heatmap_sigmas: list[float] = Field(default_factory=lambda: [DEFAULT_TREE_CENTER_HEATMAP_SIGMA_PX])
    heatmap_sigma_mode: str = DEFAULT_TREE_CENTER_HEATMAP_SIGMA_MODE
    heatmap_sigma_min_px: float = DEFAULT_TREE_CENTER_HEATMAP_SIGMA_MIN_PX
    heatmap_sigma_distance_scale: float = DEFAULT_TREE_CENTER_HEATMAP_SIGMA_DISTANCE_SCALE
    peak_thresholds: list[float] = Field(default_factory=lambda: [DEFAULT_TREE_CENTER_PEAK_THRESHOLD])
    min_peak_distance_px: int = DEFAULT_TREE_CENTER_MIN_PEAK_DISTANCE_PX
    positive_loss_weights: list[float] = Field(default_factory=lambda: [DEFAULT_TREE_CENTER_POSITIVE_LOSS_WEIGHT])
    background_loss_weights: list[float] = Field(default_factory=lambda: [DEFAULT_TREE_CENTER_BACKGROUND_LOSS_WEIGHT])
    dice_loss_weights: list[float] = Field(default_factory=lambda: [DEFAULT_TREE_CENTER_DICE_LOSS_WEIGHT])
    focal_gammas: list[float] = Field(default_factory=lambda: [DEFAULT_TREE_CENTER_FOCAL_GAMMA])
    recall_ranking_weights: list[float] = Field(default_factory=lambda: [DEFAULT_TREE_CENTER_RECALL_RANKING_WEIGHT])
    precision_ranking_weights: list[float] = Field(default_factory=lambda: [DEFAULT_TREE_CENTER_PRECISION_RANKING_WEIGHT])
    species_ranking_weights: list[float] = Field(default_factory=lambda: [DEFAULT_TREE_CENTER_SPECIES_RANKING_WEIGHT])
    num_workers: int = DEFAULT_NUM_WORKERS
    patch_cache_mode: str = DEFAULT_PATCH_CACHE_MODE
    include_species_features: bool = True
    input_feature_keys: list[str] = Field(default_factory=list)
    sweep_input_feature_combinations: bool = False
    split_mode: str = "plot_random"
    holdout_stand_ids: list[str] = Field(default_factory=list)
    strategy: str = "grid"
    max_runs: int | None = None
    sweep_name: str | None = None


class DeleteHistoryRequest(BaseModel):
    run_names: list[str] = Field(default_factory=list)
    sweep_names: list[str] = Field(default_factory=list)
    delete_all_runs: bool = False
    delete_all_sweeps: bool = False
    delete_models: bool = True
    delete_linked_runs: bool = True


class DeletePatchCachesRequest(BaseModel):
    patch_caches: list[str] = Field(default_factory=list)
    delete_all_patch_caches: bool = False


class ExportTreeCenterBrowserModelRequest(BaseModel):
    run_name: str
    export_name: str | None = None


class ExportPreviewRequest(BaseModel):
    export_name: str | None = None
    plot_id: str | None = None


class InspectPatchesRequest(BaseModel):
    processed_name: str
    index_csv: str = DEFAULT_INDEX_CSV
    patch_size: int = DEFAULT_PATCH_SIZE
    num_samples: int = DEFAULT_NUM_SAMPLES
    figure_columns: int = 1


class InspectPredictionsRequest(BaseModel):
    processed_name: str
    model_name: str
    index_csv: str = DEFAULT_REFINED_INDEX_CSV
    patch_size: int | None = None
    position_mode: str | None = None
    num_samples: int = DEFAULT_NUM_SAMPLES
    seed: int = DEFAULT_SEED
    split: str = "test"
    figure_columns: int = 1
    summary_only: bool = False


class InspectCnnKernelsRequest(BaseModel):
    processed_name: str
    model_name: str
    index_csv: str = DEFAULT_REFINED_INDEX_CSV
    patch_size: int | None = None
    tile_size: int | None = None
    position_mode: str | None = None
    heatmap_sigma_px: float | None = None
    heatmap_sigma_mode: str | None = None
    heatmap_sigma_min_px: float | None = None
    heatmap_sigma_distance_scale: float | None = None
    num_samples: int = DEFAULT_NUM_SAMPLES
    seed: int = DEFAULT_SEED
    split: str = "test"
    figure_columns: int = 1
    kernel_key: str | None = None


class InspectUnetTransitionsRequest(BaseModel):
    processed_name: str
    model_name: str
    index_csv: str = DEFAULT_REFINED_INDEX_CSV
    tile_size: int | None = None
    position_mode: str | None = None
    heatmap_sigma_px: float | None = None
    heatmap_sigma_mode: str | None = None
    heatmap_sigma_min_px: float | None = None
    heatmap_sigma_distance_scale: float | None = None
    num_samples: int = 1
    seed: int = DEFAULT_SEED
    split: str = "test"
    figure_columns: int = 3


class InspectTreeCenterTilesRequest(BaseModel):
    processed_name: str
    index_csv: str = DEFAULT_REFINED_INDEX_CSV
    tile_size: int = DEFAULT_TREE_CENTER_TILE_SIZE
    heatmap_sigma_px: float = DEFAULT_TREE_CENTER_HEATMAP_SIGMA_PX
    heatmap_sigma_mode: str = DEFAULT_TREE_CENTER_HEATMAP_SIGMA_MODE
    heatmap_sigma_min_px: float = DEFAULT_TREE_CENTER_HEATMAP_SIGMA_MIN_PX
    heatmap_sigma_distance_scale: float = DEFAULT_TREE_CENTER_HEATMAP_SIGMA_DISTANCE_SCALE
    num_samples: int = DEFAULT_NUM_SAMPLES
    position_mode: str = DEFAULT_POSITION_MODE
    figure_columns: int = 1


class InspectTreeCenterPredictionsRequest(BaseModel):
    processed_name: str
    model_name: str
    index_csv: str = DEFAULT_REFINED_INDEX_CSV
    tile_size: int | None = None
    position_mode: str | None = None
    heatmap_sigma_px: float | None = None
    heatmap_sigma_mode: str | None = None
    heatmap_sigma_min_px: float | None = None
    heatmap_sigma_distance_scale: float | None = None
    peak_threshold: float | None = None
    min_peak_distance_px: int | None = None
    num_samples: int = DEFAULT_NUM_SAMPLES
    seed: int = DEFAULT_SEED
    split: str = "test"
    figure_columns: int = 1
    summary_only: bool = False


class PredictDBHModelRequest(BaseModel):
    model_name: str
    patches: list[list[list[float]]] = Field(default_factory=list)
    center_heights: list[float] = Field(default_factory=list)
    species_ids: list[int | None] = Field(default_factory=list)
    batch_size: int = 128


class PredictTreeCenterModelRequest(BaseModel):
    model_name: str
    width: int
    height: int
    raster_values: list[float] = Field(default_factory=list)
    valid_mask: list[float] = Field(default_factory=list)
    peak_mask: list[float] = Field(default_factory=list)
    origin: list[float] | None = None
    pixel_size: float | None = None
    species_id: int | None = None
    species_features: list[float] = Field(default_factory=list)
    tile_size: int | None = None
    stride_px: int | None = None
    peak_threshold: float | None = None
    min_peak_distance_px: int | None = None
    batch_size: int = 16
    return_heatmap: bool = False
