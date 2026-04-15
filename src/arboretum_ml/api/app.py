from __future__ import annotations

import base64
import io
import json
import os
from pathlib import Path
import sys
import threading
import time

from fastapi import FastAPI, HTTPException
import joblib
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import torch

from arboretum_ml.artifacts import (
    build_artifact_records,
    group_artifact_records,
    list_run_metrics_paths_for_sweep,
    parse_artifact_id,
    resolve_model_path,
    resolve_run_metrics_path,
    resolve_sweep_summary_path,
)
from arboretum_ml.api.schemas import (
    CreateDatasetIndexRequest,
    DeleteHistoryRequest,
    DeletePatchCachesRequest,
    ExportTreeCenterBrowserModelRequest,
    ExportPreviewRequest,
    FullPipelineRequest,
    InspectCnnKernelsRequest,
    InspectPatchesRequest,
    InspectPredictionsRequest,
    InspectUnetTransitionsRequest,
    InspectTreeCenterPredictionsRequest,
    InspectTreeCenterTilesRequest,
    PredictDBHModelRequest,
    PredictTreeCenterModelRequest,
    ProcessedDatasetSummaryRequest,
    RefineTreePositionsRequest,
    SweepDBHRequest,
    SweepTreeCenterRequest,
    TrainDBHRequest,
    TrainTreeCenterRequest,
    ValidateExportRequest,
)
from arboretum_ml.config.methodologies import list_methodology_specs
from arboretum_ml.config.defaults import DEFAULT_PATCH_SIZE, DEFAULT_POSITION_MODE
from arboretum_ml.data.dbh_patch_cache import delete_patch_caches, list_patch_cache_names
from arboretum_ml.data.export_index import DatasetIndexConfig, create_dataset_index, list_export_dirs
from arboretum_ml.data.processed_summary import summarize_processed_dataset
from arboretum_ml.data.export_validation import validate_export
from arboretum_ml.paths import PROCESSED_DIR
from arboretum_ml.pipelines.dbh_inspection import (
    PatchInspectionConfig,
    PredictionInspectionConfig,
    inspect_dbh_patches,
    inspect_dbh_predictions,
)
from arboretum_ml.pipelines.cnn_inspection import (
    CNNKernelInspectionConfig,
    inspect_cnn_kernels,
)
from arboretum_ml.pipelines.unet_inspection import (
    UnetTransitionInspectionConfig,
    inspect_unet_transitions,
)
from arboretum_ml.pipelines.full_pipeline import FullPipelineConfig, run_full_pipeline
from arboretum_ml.pipelines.tree_center_inspection import (
    TreeCenterPredictionInspectionConfig,
    TreeCenterTileInspectionConfig,
    inspect_tree_center_predictions,
    inspect_tree_center_tiles,
)
from arboretum_ml.pipelines.tree_center_inference import (
    TreeCenterRasterPredictionConfig,
    predict_tree_center_raster,
)
from arboretum_ml.pipelines.tree_position_refinement import RefinementConfig, refine_tree_positions
from arboretum_ml.training.dbh import (
    SweepConfig,
    TrainingConfig,
    delete_history,
    list_dbh_input_feature_options,
    load_checkpoint,
    predict_dbh_patches,
    run_dbh_sweep,
    train_dbh_cnn,
)
from arboretum_ml.training.tree_center_heatmap import (
    TreeCenterSweepConfig,
    TreeCenterTrainingConfig,
    list_tree_center_input_feature_options,
    resolve_tree_center_input_feature_keys,
    resolve_tree_center_output_species_ids,
    resolve_tree_center_output_species_labels,
    run_tree_center_sweep,
    train_tree_center_heatmap,
)
from arboretum_ml.training.tree_center_browser_export import export_tree_center_run_for_browser
from arboretum_ml.visualization.exports import build_export_figure, choose_plot_id
from arboretum_ml.data.export_index import choose_export

import pandas as pd


app = FastAPI(title="Arboretum ML Local API", version="0.1.0")


def _handle_error(exc: Exception) -> None:
    raise HTTPException(status_code=400, detail=str(exc)) from exc


def _figure_to_data_url(figure) -> str:
    buffer = io.BytesIO()
    try:
        figure.savefig(buffer, format="png", dpi=180, bbox_inches="tight")
        encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
        return f"data:image/png;base64,{encoded}"
    finally:
        buffer.close()
        plt.close(figure)


def _load_json(path) -> dict | list:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def _summary_name_to_sweep_name(summary_name: str) -> tuple[str, str]:
    methodology_key, file_name = parse_artifact_id(summary_name)
    normalized_name = Path(file_name).name
    if normalized_name.endswith("_summary.json"):
        normalized_name = normalized_name[: -len("_summary.json")]
    elif normalized_name.endswith("_summary"):
        normalized_name = normalized_name[: -len("_summary")]
    else:
        normalized_name = Path(normalized_name).stem
    return methodology_key or "global_dbh", normalized_name


def _coerce_partial_sweep_record(record: dict, methodology_key: str, sweep_name: str) -> dict:
    payload = dict(record)
    payload["sweep_name"] = sweep_name
    payload.setdefault("model_storage_scope", "sweep")
    payload.setdefault("promoted_model_path", None)
    payload.setdefault("is_promoted_best_model", False)
    payload.setdefault("metrics_path", payload.get("metrics_path"))
    if not payload.get("input_feature_signature"):
        input_feature_keys = payload.get("input_feature_keys")
        if isinstance(input_feature_keys, list) and input_feature_keys:
            payload["input_feature_signature"] = "|".join(str(item).strip() for item in input_feature_keys if str(item).strip())
    ranking_metric = payload.get("ranking_metric")
    ranking_label = payload.get("ranking_metric_label")
    if ranking_metric is None:
        if methodology_key == "tree_center_heatmap":
            ranking_metric = payload.get("best_val_ranking_metric")
            if ranking_metric is None:
                ap_value = payload.get("best_val_ap_3px")
                ranking_metric = None if ap_value is None else -float(ap_value)
            if not ranking_label:
                ranking_label = "Val center distance + recall/precision/species penalty"
        else:
            ranking_metric = payload.get("best_val_rmse")
            if not ranking_label:
                ranking_label = "Val RMSE"
    payload["ranking_metric"] = ranking_metric
    payload["ranking_metric_label"] = ranking_label or ("Val AP" if methodology_key == "tree_center_heatmap" else "Val RMSE")
    return payload


def _partial_sweep_summary_payload(summary_name: str) -> dict:
    methodology_key, sweep_name = _summary_name_to_sweep_name(summary_name)
    metrics_paths = list_run_metrics_paths_for_sweep(methodology_key, sweep_name)
    if not metrics_paths:
        raise HTTPException(status_code=404, detail=f"Sweep summary not found: {summary_name}")

    records: list[dict] = []
    for metrics_path in metrics_paths:
        payload = _load_json(metrics_path)
        if not isinstance(payload, dict):
            continue
        records.append(_coerce_partial_sweep_record(payload, methodology_key, sweep_name))

    if not records:
        raise HTTPException(status_code=404, detail=f"Sweep summary not found: {summary_name}")

    summary_df = pd.DataFrame(records)
    if "ranking_metric" in summary_df.columns:
        summary_df = summary_df.sort_values("ranking_metric", ascending=True)
    records = summary_df.reset_index(drop=True).to_dict("records")

    promoted = [record for record in records if bool(record.get("is_promoted_best_model"))]
    if promoted:
        best_run = promoted[0]
    else:
        ranking_column = "ranking_metric" if "ranking_metric" in summary_df.columns else "best_val_rmse"
        best_run = summary_df.sort_values(ranking_column, ascending=True).head(1).to_dict("records")[0]

    return {
        "summary_name": summary_name,
        "records": records,
        "best_run": best_run,
        "is_partial": True,
        "completed_runs": len(records),
    }


def _workspace_summary_payload() -> dict:
    exports = [path.name for path in list_export_dirs()]
    processed = sorted([path.name for path in PROCESSED_DIR.iterdir() if path.is_dir()]) if PROCESSED_DIR.exists() else []
    model_records = [record.to_dict() for record in build_artifact_records("models")]
    run_records = [record.to_dict() for record in build_artifact_records("runs")]
    sweep_records = [record.to_dict() for record in build_artifact_records("sweeps")]
    patch_caches = list_patch_cache_names()
    return {
        "exports": exports,
        "processed": processed,
        "models": [record["id"] for record in model_records],
        "runs": [record["id"] for record in run_records],
        "sweeps": [record["id"] for record in sweep_records],
        "model_records": model_records,
        "run_records": run_records,
        "sweep_records": sweep_records,
        "artifact_groups": {
            "models": group_artifact_records("models"),
            "runs": group_artifact_records("runs"),
            "sweeps": group_artifact_records("sweeps"),
        },
        "patch_caches": patch_caches,
        "methodologies": [spec.to_dict() for spec in list_methodology_specs()],
    }


def _runtime_payload() -> dict:
    cuda_available = bool(torch.cuda.is_available())
    return {
        "python_executable": sys.executable,
        "torch_version": torch.__version__,
        "cuda_available": cuda_available,
        "cuda_version": torch.version.cuda,
        "cuda_device_count": torch.cuda.device_count() if cuda_available else 0,
        "cuda_device_name": torch.cuda.get_device_name(0) if cuda_available else None,
    }


def _schedule_shutdown(delay_seconds: float = 0.25) -> None:
    def _shutdown() -> None:
        time.sleep(delay_seconds)
        os._exit(0)

    threading.Thread(target=_shutdown, daemon=True).start()


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "runtime": _runtime_payload()}


@app.post("/shutdown")
def shutdown() -> dict[str, str]:
    _schedule_shutdown()
    return {"status": "shutting_down"}


@app.get("/workspace")
def workspace_summary() -> dict:
    return _workspace_summary_payload()


@app.post("/validate-export")
def validate_export_route(request: ValidateExportRequest) -> dict:
    try:
        result = validate_export(
            request.export_name,
            coord_tol_px=request.coord_tol_px,
            allowed_outside_mask_tree_ids=request.allowed_outside_mask_tree_ids,
            progress=print,
        )
    except Exception as exc:
        _handle_error(exc)
    return {
        "export_root": str(result.export_root),
        "is_valid": result.is_valid,
        "plots": len(result.plots_df),
        "trees": len(result.trees_df),
        "errors": result.errors,
        "warnings": result.warnings,
    }


@app.post("/create-dataset-index")
def create_dataset_index_route(request: CreateDatasetIndexRequest) -> dict:
    try:
        result = create_dataset_index(
            DatasetIndexConfig(
                export_name=request.export_name,
                output_name=request.output_name,
                exclude_edge_trees=request.exclude_edge_trees,
                edge_buffer_m=request.edge_buffer_m,
                species_id=request.species_id,
            ),
            progress=print,
        )
    except Exception as exc:
        _handle_error(exc)
    return {
        "export_root": str(result.export_root),
        "output_dir": str(result.output_dir),
        "output_csv": str(result.output_csv),
        "rows": len(result.tree_index),
    }


@app.post("/processed-dataset-summary")
def processed_dataset_summary_route(request: ProcessedDatasetSummaryRequest) -> dict:
    try:
        return summarize_processed_dataset(
            processed_name=request.processed_name,
            index_csv=request.index_csv,
        )
    except Exception as exc:
        _handle_error(exc)


@app.post("/refine-tree-positions")
def refine_tree_positions_route(request: RefineTreePositionsRequest) -> dict:
    try:
        result = refine_tree_positions(
            RefinementConfig(
                processed_name=request.processed_name,
                input_csv=request.input_csv,
                output_csv=request.output_csv,
                search_radius_px=request.search_radius_px,
                max_move_px=request.max_move_px,
                distance_penalty=request.distance_penalty,
                min_height_gain=request.min_height_gain,
                min_score_gain=request.min_score_gain,
                comparison_patch_size=request.comparison_patch_size,
                num_samples=request.num_samples,
                species_id=request.species_id,
            ),
            progress=print,
        )
    except Exception as exc:
        _handle_error(exc)
    return {
        "output_csv": str(result.output_csv),
        "rows": len(result.refined_df),
        "moved": result.moved,
        "unchanged": result.unchanged,
    }


@app.post("/full-pipeline")
def full_pipeline_route(request: FullPipelineRequest) -> dict:
    try:
        result = run_full_pipeline(
            FullPipelineConfig(
                export_name=request.export_name,
                output_name=request.output_name,
                coord_tol_px=request.coord_tol_px,
                allowed_outside_mask_tree_ids=request.allowed_outside_mask_tree_ids,
                exclude_edge_trees=request.exclude_edge_trees,
                edge_buffer_m=request.edge_buffer_m,
                species_id=request.species_id,
                refine_output_csv=request.refine_output_csv,
                search_radius_px=request.search_radius_px,
                max_move_px=request.max_move_px,
                distance_penalty=request.distance_penalty,
                min_height_gain=request.min_height_gain,
                min_score_gain=request.min_score_gain,
                comparison_patch_size=request.comparison_patch_size,
                num_samples=request.num_samples,
            ),
            progress=print,
        )
    except Exception as exc:
        _handle_error(exc)
    return {
        "output_dir": str(result.dataset_index.output_dir),
        "index_csv": str(result.dataset_index.output_csv),
        "refined_csv": str(result.refinement.output_csv),
        "validation_errors": result.validation.errors,
        "validation_warnings": result.validation.warnings,
        "rows": len(result.refinement.refined_df),
    }


@app.post("/train-dbh")
def train_dbh_route(request: TrainDBHRequest) -> dict:
    try:
        result = train_dbh_cnn(
            TrainingConfig(
                processed_name=request.processed_name,
                processed_names=request.processed_names,
                use_all_processed=request.use_all_processed,
                index_csv=request.index_csv,
                patch_size=request.patch_size,
                batch_size=request.batch_size,
                epochs=request.epochs,
                lr=request.lr,
                optimizer_name=request.optimizer_name,
                cnn_variant=request.cnn_variant,
                seed=request.seed,
                num_workers=request.num_workers,
                position_mode=request.position_mode,
                patch_cache_mode=request.patch_cache_mode,
                include_height_scalar=request.include_height_scalar,
                include_species_features=request.include_species_features,
                split_mode=request.split_mode,
                holdout_stand_ids=request.holdout_stand_ids,
                run_name=request.run_name,
            ),
            progress=print,
        )
    except Exception as exc:
        _handle_error(exc)
    return {
        "run_name": result.run_name,
        "model_path": str(result.model_path),
        "metrics_path": str(result.metrics_path),
        "metrics": result.metrics,
    }


@app.post("/train-tree-center")
def train_tree_center_route(request: TrainTreeCenterRequest) -> dict:
    try:
        result = train_tree_center_heatmap(
            TreeCenterTrainingConfig(
                processed_name=request.processed_name,
                processed_names=request.processed_names,
                use_all_processed=request.use_all_processed,
                index_csv=request.index_csv,
                tile_size=request.tile_size,
                batch_size=request.batch_size,
                epochs=request.epochs,
                lr=request.lr,
                optimizer_name=request.optimizer_name,
                model_architecture=request.model_architecture,
                cnn_variant=request.cnn_variant,
                seed=request.seed,
                num_workers=request.num_workers,
                position_mode=request.position_mode,
                patch_cache_mode=request.patch_cache_mode,
                include_species_features=request.include_species_features,
                input_feature_keys=request.input_feature_keys,
                split_mode=request.split_mode,
                holdout_stand_ids=request.holdout_stand_ids,
                heatmap_sigma_px=request.heatmap_sigma_px,
                heatmap_sigma_mode=request.heatmap_sigma_mode,
                heatmap_sigma_min_px=request.heatmap_sigma_min_px,
                heatmap_sigma_distance_scale=request.heatmap_sigma_distance_scale,
                peak_threshold=request.peak_threshold,
                min_peak_distance_px=request.min_peak_distance_px,
                positive_loss_weight=request.positive_loss_weight,
                background_loss_weight=request.background_loss_weight,
                dice_loss_weight=request.dice_loss_weight,
                focal_gamma=request.focal_gamma,
                recall_ranking_weight=request.recall_ranking_weight,
                precision_ranking_weight=request.precision_ranking_weight,
                species_ranking_weight=request.species_ranking_weight,
                run_name=request.run_name,
            ),
            progress=print,
        )
    except Exception as exc:
        _handle_error(exc)
    return {
        "run_name": result.run_name,
        "model_path": str(result.model_path),
        "metrics_path": str(result.metrics_path),
        "metrics": result.metrics,
    }


@app.post("/run-dbh-sweep")
def run_dbh_sweep_route(request: SweepDBHRequest) -> dict:
    try:
        result = run_dbh_sweep(
            SweepConfig(
                processed_name=request.processed_name,
                processed_names=request.processed_names,
                use_all_processed=request.use_all_processed,
                index_csv=request.index_csv,
                patch_sizes=request.patch_sizes,
                batch_sizes=request.batch_sizes,
                epoch_options=request.epoch_options,
                learning_rates=request.learning_rates,
                optimizer_names=request.optimizer_names,
                cnn_variants=request.cnn_variants,
                seeds=request.seeds,
                position_modes=request.position_modes,
                num_workers=request.num_workers,
                patch_cache_mode=request.patch_cache_mode,
                include_height_scalar=request.include_height_scalar,
                include_species_features=request.include_species_features,
                split_mode=request.split_mode,
                holdout_stand_ids=request.holdout_stand_ids,
                strategy=request.strategy,
                max_runs=request.max_runs,
                sweep_name=request.sweep_name,
            ),
            progress=print,
        )
    except Exception as exc:
        _handle_error(exc)
    return {
        "sweep_name": result.sweep_name,
        "summary_csv": str(result.summary_csv),
        "summary_json": str(result.summary_json),
        "records": result.records,
        "promoted_run_name": result.promoted_run_name,
        "promoted_model_path": None if result.promoted_model_path is None else str(result.promoted_model_path),
    }


@app.post("/run-tree-center-sweep")
def run_tree_center_sweep_route(request: SweepTreeCenterRequest) -> dict:
    try:
        result = run_tree_center_sweep(
            TreeCenterSweepConfig(
                processed_name=request.processed_name,
                processed_names=request.processed_names,
                use_all_processed=request.use_all_processed,
                index_csv=request.index_csv,
                tile_sizes=request.tile_sizes,
                batch_sizes=request.batch_sizes,
                epoch_options=request.epoch_options,
                learning_rates=request.learning_rates,
                optimizer_names=request.optimizer_names,
                model_architecture=request.model_architecture,
                cnn_variants=request.cnn_variants,
                seeds=request.seeds,
                position_modes=request.position_modes,
                heatmap_sigmas=request.heatmap_sigmas,
                heatmap_sigma_mode=request.heatmap_sigma_mode,
                heatmap_sigma_min_px=request.heatmap_sigma_min_px,
                heatmap_sigma_distance_scale=request.heatmap_sigma_distance_scale,
                peak_thresholds=request.peak_thresholds,
                min_peak_distance_px=request.min_peak_distance_px,
                positive_loss_weights=request.positive_loss_weights,
                background_loss_weights=request.background_loss_weights,
                dice_loss_weights=request.dice_loss_weights,
                focal_gammas=request.focal_gammas,
                recall_ranking_weights=request.recall_ranking_weights,
                precision_ranking_weights=request.precision_ranking_weights,
                species_ranking_weights=request.species_ranking_weights,
                num_workers=request.num_workers,
                patch_cache_mode=request.patch_cache_mode,
                include_species_features=request.include_species_features,
                input_feature_keys=request.input_feature_keys,
                sweep_input_feature_combinations=request.sweep_input_feature_combinations,
                split_mode=request.split_mode,
                holdout_stand_ids=request.holdout_stand_ids,
                strategy=request.strategy,
                max_runs=request.max_runs,
                sweep_name=request.sweep_name,
            ),
            progress=print,
        )
    except Exception as exc:
        _handle_error(exc)
    return {
        "sweep_name": result.sweep_name,
        "summary_csv": str(result.summary_csv),
        "summary_json": str(result.summary_json),
        "records": result.records,
        "promoted_run_name": result.promoted_run_name,
        "promoted_model_path": None if result.promoted_model_path is None else str(result.promoted_model_path),
    }


@app.post("/delete-history")
def delete_history_route(request: DeleteHistoryRequest) -> dict:
    try:
        result = delete_history(
            run_names=request.run_names,
            sweep_names=request.sweep_names,
            delete_all_runs=request.delete_all_runs,
            delete_all_sweeps=request.delete_all_sweeps,
            delete_models=request.delete_models,
            delete_linked_runs=request.delete_linked_runs,
        )
    except Exception as exc:
        _handle_error(exc)
    return {
        "deleted_runs": result.deleted_runs,
        "deleted_models": result.deleted_models,
        "deleted_sweeps": result.deleted_sweeps,
        "deleted_sweep_csvs": result.deleted_sweep_csvs,
        "missing_runs": result.missing_runs,
        "missing_sweeps": result.missing_sweeps,
        "workspace": _workspace_summary_payload(),
    }


@app.post("/delete-patch-caches")
def delete_patch_caches_route(request: DeletePatchCachesRequest) -> dict:
    try:
        result = delete_patch_caches(
            patch_caches=request.patch_caches,
            delete_all_patch_caches=request.delete_all_patch_caches,
        )
    except Exception as exc:
        _handle_error(exc)
    return {
        "deleted_patch_caches": result.deleted_patch_caches,
        "missing_patch_caches": result.missing_patch_caches,
        "workspace": _workspace_summary_payload(),
    }


@app.post("/export-tree-center-browser-model")
def export_tree_center_browser_model_route(request: ExportTreeCenterBrowserModelRequest) -> dict:
    try:
        result = export_tree_center_run_for_browser(
            request.run_name,
            export_name=request.export_name,
        )
    except Exception as exc:
        _handle_error(exc)
    return {
        "run_name": result.run_name,
        "export_name": result.export_name,
        "output_dir": str(result.output_dir),
        "model_path": str(result.model_path),
        "metadata_path": str(result.metadata_path),
        "model_url": result.model_url,
        "metadata_url": result.metadata_url,
        "metadata": result.metadata,
    }


@app.get("/run-metrics/{metrics_name}")
def run_metrics_route(metrics_name: str) -> dict:
    metrics_path = resolve_run_metrics_path(metrics_name)
    if not metrics_path.exists():
        raise HTTPException(status_code=404, detail=f"Run metrics not found: {metrics_name}")
    payload = _load_json(metrics_path)
    if not isinstance(payload, dict):
        raise HTTPException(status_code=400, detail=f"Unexpected metrics payload in {metrics_name}")
    return payload


@app.get("/sweep-summary/{summary_name}")
def sweep_summary_route(summary_name: str) -> dict:
    summary_path = resolve_sweep_summary_path(summary_name)
    if summary_path.exists():
        payload = _load_json(summary_path)
        if not isinstance(payload, list):
            raise HTTPException(status_code=400, detail=f"Unexpected sweep payload in {summary_name}")
        records = payload
        summary_df = pd.DataFrame(records)
        best_run = None
        if not summary_df.empty:
            promoted = [record for record in records if bool(record.get("is_promoted_best_model"))]
            if promoted:
                best_run = promoted[0]
            else:
                ranking_column = "ranking_metric" if "ranking_metric" in summary_df.columns else "best_val_rmse"
                best_run = summary_df.sort_values(ranking_column, ascending=True).head(1).to_dict("records")[0]
        return {"summary_name": summary_name, "records": records, "best_run": best_run, "is_partial": False, "completed_runs": len(records)}

    return _partial_sweep_summary_payload(summary_name)


@app.get("/model-metadata/{model_name}")
def model_metadata_route(model_name: str) -> dict:
    try:
        model_path = resolve_model_path(model_name)
        if model_path.suffix == ".joblib":
            checkpoint = joblib.load(model_path)
            input_feature_keys = []
            input_feature_options = []
            output_species_ids = []
            output_species_labels = []
        else:
            checkpoint = load_checkpoint(model_path)
            model_family = str(checkpoint.get("model_family", checkpoint.get("model_type", "global_dbh"))).strip().lower()
            if model_family == "tree_center_heatmap":
                input_feature_keys = resolve_tree_center_input_feature_keys(
                    checkpoint.get("input_feature_keys"),
                    image_channels=checkpoint.get("image_channels"),
                    available_stack=checkpoint.get("raster_feature_stack"),
                )
                input_feature_options = list_tree_center_input_feature_options(input_feature_keys)
                if checkpoint.get("output_species_ids") is not None or int(checkpoint.get("output_channels", 1)) > 1:
                    output_species_ids = resolve_tree_center_output_species_ids(checkpoint.get("output_species_ids"))
                    output_species_labels = resolve_tree_center_output_species_labels(output_species_ids)
                else:
                    output_species_ids = []
                    output_species_labels = []
            else:
                input_feature_options = list_dbh_input_feature_options()
                input_feature_keys = [item["key"] for item in input_feature_options]
                output_species_ids = []
                output_species_labels = []
    except Exception as exc:
        _handle_error(exc)
    return {
        "model_name": model_path.name,
        "patch_size": int(checkpoint.get("patch_size", DEFAULT_PATCH_SIZE)),
        "tile_size": int(checkpoint.get("tile_size", checkpoint.get("patch_size", DEFAULT_PATCH_SIZE))),
        "position_mode": str(checkpoint.get("position_mode", DEFAULT_POSITION_MODE)),
        "model_architecture": str(checkpoint.get("model_architecture", "cnn")),
        "cnn_variant": str(checkpoint.get("cnn_variant", "small")),
        "include_height_scalar": bool(checkpoint.get("include_height_scalar", False)),
        "include_valid_mask": bool(checkpoint.get("include_valid_mask", False)),
        "include_species_features": bool(checkpoint.get("include_species_features", False)),
        "species_context_mode": checkpoint.get("species_context_mode"),
        "image_channels": checkpoint.get("image_channels"),
        "raster_feature_stack": checkpoint.get("raster_feature_stack", []),
        "loss_name": checkpoint.get("loss_name"),
        "model_family": checkpoint.get("model_family", "global_dbh"),
        "model_type": checkpoint.get("model_type", "global_dbh"),
        "processed_name": checkpoint.get("processed_name"),
        "processed_names": checkpoint.get("processed_names", []),
        "run_name": checkpoint.get("run_name"),
        "split_mode": checkpoint.get("split_mode"),
        "holdout_stand_ids": checkpoint.get("holdout_stand_ids", []),
        "holdout_summary": checkpoint.get("holdout_summary"),
        "heatmap_sigma_px": checkpoint.get("heatmap_sigma_px"),
        "heatmap_sigma_mode": checkpoint.get("heatmap_sigma_mode"),
        "heatmap_sigma_min_px": checkpoint.get("heatmap_sigma_min_px"),
        "heatmap_sigma_distance_scale": checkpoint.get("heatmap_sigma_distance_scale"),
        "peak_threshold": checkpoint.get("peak_threshold"),
        "min_peak_distance_px": checkpoint.get("min_peak_distance_px"),
        "positive_loss_weight": checkpoint.get("positive_loss_weight"),
        "background_loss_weight": checkpoint.get("background_loss_weight"),
        "dice_loss_weight": checkpoint.get("dice_loss_weight"),
        "focal_gamma": checkpoint.get("focal_gamma"),
        "recall_ranking_weight": checkpoint.get("recall_ranking_weight"),
        "precision_ranking_weight": checkpoint.get("precision_ranking_weight"),
        "species_ranking_weight": checkpoint.get("species_ranking_weight"),
        "input_feature_keys": input_feature_keys,
        "input_feature_options": input_feature_options,
        "kernel_options": input_feature_options,
        "output_species_ids": output_species_ids,
        "output_species_labels": output_species_labels,
    }


@app.post("/plot-export-example")
def plot_export_example_route(request: ExportPreviewRequest) -> dict:
    try:
        export_root = choose_export(request.export_name)
        plots_csv = export_root / "metadata" / "plots.csv"
        if not plots_csv.exists():
            raise FileNotFoundError(f"Missing plots.csv: {plots_csv}")
        plots_df = pd.read_csv(plots_csv)
        plot_id = choose_plot_id(plots_df, request.plot_id)
        figure = build_export_figure(export_root=export_root, plot_id=plot_id)
    except Exception as exc:
        _handle_error(exc)
    return {
        "export_name": export_root.name,
        "plot_id": plot_id,
        "figure_data_url": _figure_to_data_url(figure),
    }


@app.post("/inspect-dbh-patches")
def inspect_dbh_patches_route(request: InspectPatchesRequest) -> dict:
    result = None
    try:
        result = inspect_dbh_patches(
            PatchInspectionConfig(
                processed_name=request.processed_name,
                index_csv=request.index_csv,
                patch_size=request.patch_size,
                num_samples=request.num_samples,
                figure_columns=request.figure_columns,
            )
        )
    except Exception as exc:
        _handle_error(exc)
    try:
        return {
            "processed_name": request.processed_name,
            "index_csv": request.index_csv,
            "patch_size": request.patch_size,
            "num_samples": request.num_samples,
            "figure_columns": request.figure_columns,
            "chosen_indices": result.chosen_indices,
            "dataset_rows": len(result.dataset),
            "figure_data_url": _figure_to_data_url(result.figure),
        }
    finally:
        close_fn = getattr(getattr(result, "dataset", None), "close", None)
        if callable(close_fn):
            close_fn()


@app.post("/inspect-dbh-predictions")
def inspect_dbh_predictions_route(request: InspectPredictionsRequest) -> dict:
    result = None
    try:
        result = inspect_dbh_predictions(
            PredictionInspectionConfig(
                processed_name=request.processed_name,
                model_name=request.model_name,
                index_csv=request.index_csv,
                patch_size=request.patch_size,
                position_mode=request.position_mode,
                num_samples=request.num_samples,
                seed=request.seed,
                split=request.split,
                figure_columns=request.figure_columns,
                summary_only=request.summary_only,
            )
        )
    except Exception as exc:
        _handle_error(exc)
    try:
        return {
            "processed_name": request.processed_name,
            "model_name": request.model_name,
            "index_csv": request.index_csv,
            "patch_size": result.patch_size,
            "position_mode": result.position_mode,
            "num_samples": request.num_samples,
            "split": request.split,
            "figure_columns": request.figure_columns,
            "summary_only": request.summary_only,
            "chosen_indices": result.chosen_indices,
            "dataset_rows": len(result.dataset),
            "figure_data_url": _figure_to_data_url(result.figure),
        }
    finally:
        close_fn = getattr(getattr(result, "dataset", None), "close", None)
        if callable(close_fn):
            close_fn()


@app.post("/inspect-cnn-kernels")
def inspect_cnn_kernels_route(request: InspectCnnKernelsRequest) -> dict:
    try:
        result = inspect_cnn_kernels(
            CNNKernelInspectionConfig(
                processed_name=request.processed_name,
                model_name=request.model_name,
                index_csv=request.index_csv,
                patch_size=request.patch_size,
                tile_size=request.tile_size,
                position_mode=request.position_mode,
                heatmap_sigma_px=request.heatmap_sigma_px,
                heatmap_sigma_mode=request.heatmap_sigma_mode,
                heatmap_sigma_min_px=request.heatmap_sigma_min_px,
                heatmap_sigma_distance_scale=request.heatmap_sigma_distance_scale,
                num_samples=request.num_samples,
                seed=request.seed,
                split=request.split,
                figure_columns=request.figure_columns,
                kernel_key=request.kernel_key,
            )
        )
    except Exception as exc:
        _handle_error(exc)
    return {
        "processed_name": result.processed_name,
        "model_name": request.model_name,
        "index_csv": request.index_csv,
        "num_samples": request.num_samples,
        "split": result.split,
        "figure_columns": request.figure_columns,
        "chosen_indices": result.chosen_indices,
        "dataset_rows": result.dataset_rows,
        "model_family": result.model_family,
        "selected_kernel_key": result.selected_kernel_key,
        "selected_kernel_label": result.selected_kernel_label,
        "kernel_options": result.kernel_options,
        "selected_input_feature_key": result.selected_kernel_key,
        "selected_input_feature_label": result.selected_kernel_label,
        "input_feature_options": result.kernel_options,
        "figure_data_url": _figure_to_data_url(result.figure),
    }


@app.post("/inspect-unet-transitions")
def inspect_unet_transitions_route(request: InspectUnetTransitionsRequest) -> dict:
    result = None
    try:
        result = inspect_unet_transitions(
            UnetTransitionInspectionConfig(
                processed_name=request.processed_name,
                model_name=request.model_name,
                index_csv=request.index_csv,
                tile_size=request.tile_size,
                position_mode=request.position_mode,
                heatmap_sigma_px=request.heatmap_sigma_px,
                heatmap_sigma_mode=request.heatmap_sigma_mode,
                heatmap_sigma_min_px=request.heatmap_sigma_min_px,
                heatmap_sigma_distance_scale=request.heatmap_sigma_distance_scale,
                num_samples=request.num_samples,
                seed=request.seed,
                split=request.split,
                figure_columns=request.figure_columns,
            )
        )
    except Exception as exc:
        _handle_error(exc)
    try:
        return {
            "processed_name": request.processed_name,
            "model_name": request.model_name,
            "index_csv": request.index_csv,
            "tile_size": result.tile_size,
            "position_mode": result.position_mode,
            "num_samples": request.num_samples,
            "split": request.split,
            "figure_columns": request.figure_columns,
            "chosen_indices": result.chosen_indices,
            "dataset_rows": len(result.dataset),
            "model_architecture": result.model_architecture,
            "panel_labels": result.panel_labels,
            "figure_data_url": _figure_to_data_url(result.figure),
        }
    finally:
        close_fn = getattr(getattr(result, "dataset", None), "close", None)
        if callable(close_fn):
            close_fn()


@app.post("/inspect-tree-center-tiles")
def inspect_tree_center_tiles_route(request: InspectTreeCenterTilesRequest) -> dict:
    result = None
    try:
        result = inspect_tree_center_tiles(
            TreeCenterTileInspectionConfig(
                processed_name=request.processed_name,
                index_csv=request.index_csv,
                tile_size=request.tile_size,
                heatmap_sigma_px=request.heatmap_sigma_px,
                heatmap_sigma_mode=request.heatmap_sigma_mode,
                heatmap_sigma_min_px=request.heatmap_sigma_min_px,
                heatmap_sigma_distance_scale=request.heatmap_sigma_distance_scale,
                num_samples=request.num_samples,
                position_mode=request.position_mode,
                figure_columns=request.figure_columns,
            )
        )
    except Exception as exc:
        _handle_error(exc)
    try:
        return {
            "processed_name": request.processed_name,
            "index_csv": request.index_csv,
            "tile_size": request.tile_size,
            "heatmap_sigma_px": request.heatmap_sigma_px,
            "heatmap_sigma_mode": request.heatmap_sigma_mode,
            "heatmap_sigma_min_px": request.heatmap_sigma_min_px,
            "heatmap_sigma_distance_scale": request.heatmap_sigma_distance_scale,
            "num_samples": request.num_samples,
            "figure_columns": request.figure_columns,
            "chosen_indices": result.chosen_indices,
            "dataset_rows": len(result.dataset),
            "figure_data_url": _figure_to_data_url(result.figure),
        }
    finally:
        close_fn = getattr(getattr(result, "dataset", None), "close", None)
        if callable(close_fn):
            close_fn()


@app.post("/inspect-tree-center-predictions")
def inspect_tree_center_predictions_route(request: InspectTreeCenterPredictionsRequest) -> dict:
    result = None
    try:
        result = inspect_tree_center_predictions(
            TreeCenterPredictionInspectionConfig(
                processed_name=request.processed_name,
                model_name=request.model_name,
                index_csv=request.index_csv,
                tile_size=request.tile_size,
                position_mode=request.position_mode,
                heatmap_sigma_px=request.heatmap_sigma_px,
                heatmap_sigma_mode=request.heatmap_sigma_mode,
                heatmap_sigma_min_px=request.heatmap_sigma_min_px,
                heatmap_sigma_distance_scale=request.heatmap_sigma_distance_scale,
                peak_threshold=request.peak_threshold,
                min_peak_distance_px=request.min_peak_distance_px,
                num_samples=request.num_samples,
                seed=request.seed,
                split=request.split,
                figure_columns=request.figure_columns,
                summary_only=request.summary_only,
            )
        )
    except Exception as exc:
        _handle_error(exc)
    try:
        return {
            "processed_name": request.processed_name,
            "model_name": request.model_name,
            "index_csv": request.index_csv,
            "tile_size": result.tile_size,
            "position_mode": result.position_mode,
            "num_samples": request.num_samples,
            "split": request.split,
            "figure_columns": request.figure_columns,
            "summary_only": request.summary_only,
            "chosen_indices": result.chosen_indices,
            "dataset_rows": len(result.dataset),
            "figure_data_url": _figure_to_data_url(result.figure),
        }
    finally:
        close_fn = getattr(getattr(result, "dataset", None), "close", None)
        if callable(close_fn):
            close_fn()


@app.post("/predict-dbh-model")
def predict_dbh_model_route(request: PredictDBHModelRequest) -> dict:
    try:
        model_path = resolve_model_path(request.model_name)
        result = predict_dbh_patches(
            model_path=model_path,
            patches=request.patches,
            center_heights=request.center_heights,
            species_ids=request.species_ids,
            batch_size=request.batch_size,
        )
    except Exception as exc:
        _handle_error(exc)
    return result


@app.post("/predict-tree-center-model")
def predict_tree_center_model_route(request: PredictTreeCenterModelRequest) -> dict:
    try:
        result = predict_tree_center_raster(
            TreeCenterRasterPredictionConfig(
                model_name=request.model_name,
                width=request.width,
                height=request.height,
                raster_values=request.raster_values,
                valid_mask=request.valid_mask,
                peak_mask=request.peak_mask,
                origin=request.origin,
                pixel_size=request.pixel_size,
                species_id=request.species_id,
                species_features=request.species_features,
                tile_size=request.tile_size,
                stride_px=request.stride_px,
                peak_threshold=request.peak_threshold,
                min_peak_distance_px=request.min_peak_distance_px,
                batch_size=request.batch_size,
                return_heatmap=request.return_heatmap,
            )
        )
    except Exception as exc:
        _handle_error(exc)
    payload = {
        "model_name": result.model_name,
        "model_family": "tree_center_heatmap",
        "tile_size": result.tile_size,
        "stride_px": result.stride_px,
        "peak_threshold": result.peak_threshold,
        "min_peak_distance_px": result.min_peak_distance_px,
        "width": result.width,
        "height": result.height,
        "pixel_size": result.pixel_size,
        "origin": list(result.origin) if result.origin is not None else None,
        "model_output_species_ids": result.output_species_ids,
        "model_output_species_labels": result.output_species_labels,
        "species_id_used": request.species_id,
        "species_features_used": request.species_features,
        "peaks": result.peaks,
        "peak_count": len(result.peaks),
        "window_count": result.window_count,
    }
    if result.peaks:
        labels = []
        for point in result.peaks:
            label = str(point.get("species_label", "") or "").strip()
            if label and label not in labels:
                labels.append(label)
        payload["predicted_species_labels"] = labels
        payload["output_species_labels"] = labels
    if result.heatmap is not None:
        payload["heatmap_values"] = result.heatmap.reshape(-1).astype(float).tolist()
    return payload
