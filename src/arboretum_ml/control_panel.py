from __future__ import annotations

import html
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Iterator

import gradio as gr
import pandas as pd

from arboretum_ml.artifacts import build_artifact_records, list_model_paths, list_run_metrics_paths
from arboretum_ml.config.methodologies import infer_methodology_key
from arboretum_ml.paths import EXPORTS_DIR, PROJECT_ROOT, PROCESSED_DIR, RUNS_DIR, SCRIPTS_DIR, get_runs_dir, get_sweeps_dir


CSS = """
:root {
  --page-bg: linear-gradient(180deg, #f4efe1 0%, #edf2ea 100%);
  --card-bg: rgba(255, 255, 255, 0.84);
  --card-border: rgba(33, 74, 50, 0.14);
  --ink: #1f3425;
  --muted: #5c705f;
  --accent: #2f6d46;
  --danger: #8c3535;
}

body, .gradio-container {
  background: var(--page-bg);
  color: var(--ink);
}

.shell {
  max-width: 1500px;
  margin: 0 auto;
}

.hero {
  background:
    radial-gradient(circle at top right, rgba(103, 153, 111, 0.22), transparent 34%),
    linear-gradient(135deg, rgba(255, 255, 255, 0.86), rgba(238, 244, 236, 0.92));
  border: 1px solid var(--card-border);
  border-radius: 26px;
  padding: 22px 24px;
  box-shadow: 0 14px 40px rgba(34, 58, 43, 0.08);
}

.hero h1 {
  font-family: Georgia, "Palatino Linotype", serif;
  font-size: 2rem;
  margin: 0 0 8px 0;
}

.hero p {
  margin: 0;
  color: var(--muted);
  max-width: 74ch;
  line-height: 1.5;
}

.overview-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
  gap: 14px;
  margin-top: 18px;
}

.overview-card,
.status-card {
  background: var(--card-bg);
  border: 1px solid var(--card-border);
  border-radius: 20px;
  padding: 16px 18px;
  box-shadow: 0 10px 28px rgba(34, 58, 43, 0.06);
}

.overview-card .label {
  font-size: 0.82rem;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: var(--muted);
}

.overview-card .value {
  font-family: Georgia, "Palatino Linotype", serif;
  font-size: 1.8rem;
  margin-top: 6px;
}

.overview-card .meta {
  color: var(--muted);
  font-size: 0.92rem;
  margin-top: 6px;
}

.panel-card {
  background: var(--card-bg);
  border: 1px solid var(--card-border);
  border-radius: 22px;
  padding: 14px;
  box-shadow: 0 10px 28px rgba(34, 58, 43, 0.05);
}

.status-card .title {
  font-family: Georgia, "Palatino Linotype", serif;
  font-size: 1.1rem;
}

.status-card .detail {
  margin-top: 6px;
  color: var(--muted);
}

.status-card.running {
  border-color: rgba(47, 109, 70, 0.34);
  background: linear-gradient(135deg, rgba(229, 240, 231, 0.92), rgba(255, 255, 255, 0.92));
}

.status-card.complete {
  border-color: rgba(47, 109, 70, 0.34);
}

.status-card.failed {
  border-color: rgba(140, 53, 53, 0.3);
  background: linear-gradient(135deg, rgba(251, 236, 236, 0.92), rgba(255, 255, 255, 0.92));
}

.status-card.idle {
  background: rgba(255, 255, 255, 0.8);
}

.gradio-container .gr-button-primary {
  background: linear-gradient(135deg, #2f6d46, #4b8b63);
  border: none;
}

.gradio-container .gr-button-secondary {
  border-color: rgba(47, 109, 70, 0.22);
}
"""


def _sorted_dir_names(root: Path) -> list[str]:
    if not root.exists():
        return []
    return sorted([path.name for path in root.iterdir() if path.is_dir()])


def _sorted_file_names(root: Path, pattern: str) -> list[str]:
    if not root.exists():
        return []
    return sorted([path.name for path in root.glob(pattern)])


def list_exports() -> list[str]:
    return _sorted_dir_names(EXPORTS_DIR)


def list_processed() -> list[str]:
    return _sorted_dir_names(PROCESSED_DIR)


def list_models() -> list[str]:
    return sorted(path.name for path in list_model_paths() if path.suffix == ".pt")


def _latest_modified(paths: list[Path]) -> str:
    if not paths:
        return "none yet"
    latest = max(paths, key=lambda path: path.stat().st_mtime)
    stamp = datetime.fromtimestamp(latest.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
    return f"{latest.name} · {stamp}"


def overview_html() -> str:
    exports = list(EXPORTS_DIR.iterdir()) if EXPORTS_DIR.exists() else []
    processed = list(PROCESSED_DIR.iterdir()) if PROCESSED_DIR.exists() else []
    model_files = [record.path for record in build_artifact_records("models")]
    metrics_files = list_run_metrics_paths()

    cards = [
        ("Exports", str(len([path for path in exports if path.is_dir()])), _latest_modified([path for path in exports if path.is_dir()])),
        ("Processed", str(len([path for path in processed if path.is_dir()])), _latest_modified([path for path in processed if path.is_dir()])),
        ("Models", str(len(model_files)), _latest_modified(model_files)),
        ("Runs", str(len(metrics_files)), _latest_modified(metrics_files)),
    ]

    card_html = "".join(
        (
            "<div class='overview-card'>"
            f"<div class='label'>{html.escape(label)}</div>"
            f"<div class='value'>{html.escape(value)}</div>"
            f"<div class='meta'>{html.escape(meta)}</div>"
            "</div>"
        )
        for label, value, meta in cards
    )

    return (
        "<div class='hero'>"
        "<h1>Arboretum Control Panel</h1>"
        "<p>Run the existing export, dataset, training, and inspection scripts from one place. "
        "Each action streams stdout live, stores non-interactive figures under <code>runs/control_panel</code>, "
        "and keeps model training ready for repeated sweeps instead of one-off manual runs.</p>"
        f"<div class='overview-grid'>{card_html}</div>"
        "</div>"
    )


def status_html(title: str, detail: str, tone: str = "idle") -> str:
    return (
        f"<div class='status-card {html.escape(tone)}'>"
        f"<div class='title'>{html.escape(title)}</div>"
        f"<div class='detail'>{html.escape(detail)}</div>"
        "</div>"
    )


def _timestamp_tag() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _default_name(prefix: str, subject: str) -> str:
    safe_subject = "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in subject)
    return f"{prefix}_{safe_subject}_{_timestamp_tag()}"


def _artifact_dir(job_name: str) -> Path:
    artifact_dir = RUNS_DIR / "control_panel" / f"{job_name}_{_timestamp_tag()}"
    artifact_dir.mkdir(parents=True, exist_ok=True)
    return artifact_dir


def _python_env() -> dict[str, str]:
    env = os.environ.copy()
    src_path = str(PROJECT_ROOT / "src")
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = src_path if not existing else f"{src_path}{os.pathsep}{existing}"
    env["PYTHONUNBUFFERED"] = "1"
    return env


def _tail_logs(lines: list[str], limit: int = 400) -> str:
    return "\n".join(lines[-limit:])


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def _parse_list(raw: str, cast: Callable[[str], Any]) -> list[Any]:
    parts = [part.strip() for part in raw.replace(";", ",").split(",")]
    values = [part for part in parts if part]
    if not values:
        raise ValueError("At least one value is required.")
    return [cast(value) for value in values]


def _iter_script(
    script_name: str,
    args: list[str],
    job_label: str,
    figure_paths: list[Path] | None = None,
) -> Iterator[dict[str, Any]]:
    script_path = SCRIPTS_DIR / script_name
    if not script_path.exists():
        raise FileNotFoundError(f"Missing script: {script_path}")

    command = [sys.executable, str(script_path), *args]
    logs: list[str] = []
    yield {
        "status": status_html(job_label, "Launching job...", tone="running"),
        "logs": "",
        "gallery": [],
        "done": False,
        "success": None,
    }

    process = subprocess.Popen(
        command,
        cwd=str(PROJECT_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
        env=_python_env(),
    )

    assert process.stdout is not None
    for line in process.stdout:
        logs.append(line.rstrip())
        yield {
            "status": status_html(job_label, "Running...", tone="running"),
            "logs": _tail_logs(logs),
            "gallery": [],
            "done": False,
            "success": None,
        }

    return_code = process.wait()
    gallery = [str(path) for path in (figure_paths or []) if path.exists()] if return_code == 0 else []
    tone = "complete" if return_code == 0 else "failed"
    detail = "Completed successfully." if return_code == 0 else f"Failed with exit code {return_code}."
    yield {
        "status": status_html(job_label, detail, tone=tone),
        "logs": _tail_logs(logs),
        "gallery": gallery,
        "done": True,
        "success": return_code == 0,
    }


def _compact_training_metrics(metrics: dict[str, Any] | None) -> dict[str, Any] | None:
    if metrics is None:
        return None
    return {
        "run_name": metrics.get("run_name"),
        "processed_name": metrics.get("processed_name"),
        "index_csv": metrics.get("index_csv"),
        "patch_size": metrics.get("patch_size"),
        "batch_size": metrics.get("batch_size"),
        "epochs": metrics.get("epochs"),
        "learning_rate": metrics.get("learning_rate"),
        "seed": metrics.get("seed"),
        "position_mode": metrics.get("position_mode"),
        "device": metrics.get("device"),
        "n_total": metrics.get("n_total"),
        "n_train": metrics.get("n_train"),
        "n_val": metrics.get("n_val"),
        "n_test": metrics.get("n_test"),
        "best_epoch": metrics.get("best_epoch"),
        "best_val_rmse": metrics.get("best_val_rmse"),
        "test_metrics": metrics.get("test_metrics"),
        "model_path": metrics.get("model_path"),
    }


def run_validate_export(export_name: str, coord_tol_px: float):
    try:
        args = ["--export-name", export_name, "--coord-tol-px", str(coord_tol_px)]
        for update in _iter_script("validate_export.py", args, "Validate export"):
            yield update["status"], update["logs"]
    except Exception as exc:
        yield status_html("Validate export", str(exc), tone="failed"), str(exc)


def run_plot_export_example(export_name: str, plot_id: str):
    try:
        artifact_dir = _artifact_dir("plot_export")
        figure_path = artifact_dir / "export_preview.png"
        args = ["--export-name", export_name, "--figure-path", str(figure_path), "--no-show"]
        if plot_id.strip():
            args.extend(["--plot-id", plot_id.strip()])

        for update in _iter_script("plot_export_example.py", args, "Preview export", [figure_path]):
            yield update["status"], update["logs"], update["gallery"]
    except Exception as exc:
        yield status_html("Preview export", str(exc), tone="failed"), str(exc), []


def run_make_dataset_index(
    export_name: str,
    output_name: str,
    exclude_edge_trees: bool,
    edge_buffer_m: float,
    species_id: float | None,
):
    try:
        args = ["--export-name", export_name]
        if output_name.strip():
            args.extend(["--output-name", output_name.strip()])
        if exclude_edge_trees:
            args.append("--exclude-edge-trees")
            args.extend(["--edge-buffer-m", str(edge_buffer_m)])
        if species_id is not None:
            args.extend(["--species-id", str(int(species_id))])

        for update in _iter_script("make_dataset_index.py", args, "Create dataset index"):
            yield update["status"], update["logs"]
    except Exception as exc:
        yield status_html("Create dataset index", str(exc), tone="failed"), str(exc)


def run_full_pipeline(
    export_name: str,
    output_name: str,
    coord_tol_px: float,
    exclude_edge_trees: bool,
    edge_buffer_m: float,
    species_id: float | None,
    refine_output_csv: str,
    search_radius_px: float,
    max_move_px: float,
    distance_penalty: float,
    min_height_gain: float,
    min_score_gain: float,
    comparison_patch_size: float,
    num_samples: float,
):
    try:
        resolved_output_name = output_name.strip() or export_name
        resolved_refine_output = refine_output_csv.strip() or "tree_index_refined.csv"
        artifact_dir = _artifact_dir("full_pipeline")
        figure_path = artifact_dir / "pipeline_refinement.png"

        steps: list[tuple[str, str, list[str], list[Path]]] = []
        steps.append(
            (
                "Validate export",
                "validate_export.py",
                ["--export-name", export_name, "--coord-tol-px", str(coord_tol_px)],
                [],
            )
        )

        make_args = ["--export-name", export_name, "--output-name", resolved_output_name]
        if exclude_edge_trees:
            make_args.append("--exclude-edge-trees")
            make_args.extend(["--edge-buffer-m", str(edge_buffer_m)])
        if species_id is not None:
            make_args.extend(["--species-id", str(int(species_id))])
        steps.append(("Create dataset index", "make_dataset_index.py", make_args, []))

        refine_args = [
            "--processed-name", resolved_output_name,
            "--input-csv", "tree_index.csv",
            "--output-csv", resolved_refine_output,
            "--search-radius-px", str(int(search_radius_px)),
            "--max-move-px", str(max_move_px),
            "--distance-penalty", str(distance_penalty),
            "--min-height-gain", str(min_height_gain),
            "--min-score-gain", str(min_score_gain),
            "--comparison-patch-size", str(int(comparison_patch_size)),
            "--num-samples", str(int(num_samples)),
            "--figure-path", str(figure_path),
            "--no-show",
        ]
        if species_id is not None:
            refine_args.extend(["--species-id", str(int(species_id))])
        steps.append(("Refine tree positions", "refine_tree_positions.py", refine_args, [figure_path]))

        logs: list[str] = [
            f"Pipeline export: {export_name}",
            f"Processed dataset: {resolved_output_name}",
            f"Refined CSV: {resolved_refine_output}",
        ]
        yield status_html("Run full pipeline", "Launching pipeline...", tone="running"), _tail_logs(logs), []

        total = len(steps)
        for idx, (label, script_name, args, figure_paths) in enumerate(steps, start=1):
            logs.append("")
            logs.append(f"=== Step {idx}/{total}: {label} ===")
            script_path = SCRIPTS_DIR / script_name
            command = [sys.executable, str(script_path), *args]

            process = subprocess.Popen(
                command,
                cwd=str(PROJECT_ROOT),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                env=_python_env(),
            )

            assert process.stdout is not None
            for line in process.stdout:
                logs.append(line.rstrip())
                yield (
                    status_html("Run full pipeline", f"Step {idx}/{total}: {label}", tone="running"),
                    _tail_logs(logs),
                    [],
                )

            return_code = process.wait()
            if return_code != 0:
                yield (
                    status_html("Run full pipeline", f"{label} failed with exit code {return_code}.", tone="failed"),
                    _tail_logs(logs),
                    [],
                )
                return

        gallery = [str(path) for path in [figure_path] if path.exists()]
        yield (
            status_html(
                "Run full pipeline",
                f"Completed. '{resolved_output_name}' is ready for training or sweeping.",
                tone="complete",
            ),
            _tail_logs(logs),
            gallery,
        )
    except Exception as exc:
        yield status_html("Run full pipeline", str(exc), tone="failed"), str(exc), []


def run_refine_tree_positions(
    processed_name: str,
    input_csv: str,
    output_csv: str,
    search_radius_px: float,
    max_move_px: float,
    distance_penalty: float,
    min_height_gain: float,
    min_score_gain: float,
    comparison_patch_size: float,
    num_samples: float,
    species_id: float | None,
):
    try:
        artifact_dir = _artifact_dir("refine_positions")
        figure_path = artifact_dir / "refinement_preview.png"
        args = [
            "--processed-name", processed_name,
            "--input-csv", input_csv.strip() or "tree_index.csv",
            "--output-csv", output_csv.strip() or "tree_index_refined.csv",
            "--search-radius-px", str(int(search_radius_px)),
            "--max-move-px", str(max_move_px),
            "--distance-penalty", str(distance_penalty),
            "--min-height-gain", str(min_height_gain),
            "--min-score-gain", str(min_score_gain),
            "--comparison-patch-size", str(int(comparison_patch_size)),
            "--num-samples", str(int(num_samples)),
            "--figure-path", str(figure_path),
            "--no-show",
        ]
        if species_id is not None:
            args.extend(["--species-id", str(int(species_id))])

        for update in _iter_script("refine_tree_positions.py", args, "Refine tree positions", [figure_path]):
            yield update["status"], update["logs"], update["gallery"]
    except Exception as exc:
        yield status_html("Refine tree positions", str(exc), tone="failed"), str(exc), []


def run_inspect_dbh_patches(processed_name: str, index_csv: str, patch_size: float, num_samples: float):
    try:
        artifact_dir = _artifact_dir("inspect_patches")
        figure_path = artifact_dir / "patches.png"
        args = [
            "--processed-name", processed_name,
            "--index-csv", index_csv.strip() or "tree_index.csv",
            "--patch-size", str(int(patch_size)),
            "--num-samples", str(int(num_samples)),
            "--figure-path", str(figure_path),
            "--no-show",
        ]
        for update in _iter_script("inspect_dbh_patches.py", args, "Inspect patches", [figure_path]):
            yield update["status"], update["logs"], update["gallery"]
    except Exception as exc:
        yield status_html("Inspect patches", str(exc), tone="failed"), str(exc), []


def run_train_dbh_cnn(
    processed_name: str,
    index_csv: str,
    patch_size: float,
    batch_size: float,
    epochs: float,
    learning_rate: float,
    seed: float,
    num_workers: float,
    position_mode: str,
    run_name: str,
):
    try:
        dbh_runs_dir = get_runs_dir(infer_methodology_key(model_family="global_dbh"))
        resolved_run_name = run_name.strip() or _default_name("dbh_cnn", processed_name)
        artifact_dir = _artifact_dir("train_dbh")
        figure_path = artifact_dir / f"{resolved_run_name}_history.png"
        metrics_path = dbh_runs_dir / f"{resolved_run_name}_metrics.json"

        args = [
            "--processed-name", processed_name,
            "--index-csv", index_csv.strip() or "tree_index_refined.csv",
            "--patch-size", str(int(patch_size)),
            "--batch-size", str(int(batch_size)),
            "--epochs", str(int(epochs)),
            "--lr", str(learning_rate),
            "--seed", str(int(seed)),
            "--num-workers", str(int(num_workers)),
            "--position-mode", position_mode,
            "--run-name", resolved_run_name,
            "--history-figure", str(figure_path),
        ]

        for update in _iter_script("train_dbh_cnn.py", args, "Train DBH CNN", [figure_path]):
            payload = _compact_training_metrics(_read_json(metrics_path)) if update["done"] and update["success"] else None
            yield update["status"], update["logs"], update["gallery"], payload
    except Exception as exc:
        yield status_html("Train DBH CNN", str(exc), tone="failed"), str(exc), [], None


def run_inspect_dbh_predictions(
    processed_name: str,
    model_name: str,
    index_csv: str,
    patch_size: str,
    position_mode: str,
    num_samples: float,
    seed: float,
    split: str,
):
    try:
        artifact_dir = _artifact_dir("inspect_predictions")
        figure_path = artifact_dir / "predictions.png"
        args = [
            "--processed-name", processed_name,
            "--model-name", model_name,
            "--index-csv", index_csv.strip() or "tree_index_refined.csv",
            "--num-samples", str(int(num_samples)),
            "--seed", str(int(seed)),
            "--split", split,
            "--figure-path", str(figure_path),
            "--no-show",
        ]
        if patch_size.strip():
            args.extend(["--patch-size", patch_size.strip()])
        if position_mode.strip():
            args.extend(["--position-mode", position_mode.strip()])

        for update in _iter_script("inspect_dbh_predictions.py", args, "Inspect predictions", [figure_path]):
            yield update["status"], update["logs"], update["gallery"]
    except Exception as exc:
        yield status_html("Inspect predictions", str(exc), tone="failed"), str(exc), []


def run_dbh_sweep_from_panel(
    processed_name: str,
    index_csv: str,
    patch_sizes: str,
    batch_sizes: str,
    epochs_list: str,
    learning_rates: str,
    seeds: str,
    position_modes: str,
    num_workers: float,
    strategy: str,
    max_runs: float | None,
    sweep_name: str,
):
    try:
        dbh_sweeps_dir = get_sweeps_dir(infer_methodology_key(model_family="global_dbh"))
        resolved_sweep_name = sweep_name.strip() or _default_name("dbh_sweep", processed_name)
        artifact_dir = _artifact_dir("dbh_sweep")
        figure_path = artifact_dir / f"{resolved_sweep_name}_summary.png"
        summary_csv = dbh_sweeps_dir / f"{resolved_sweep_name}_summary.csv"

        if max_runs is not None and max_runs == max_runs and int(max_runs) < 1:
            raise ValueError("Max runs must be at least 1 when provided.")

        args = [
            "--processed-name", processed_name,
            "--index-csv", index_csv.strip() or "tree_index_refined.csv",
            "--patch-sizes", *[str(value) for value in _parse_list(patch_sizes, int)],
            "--batch-sizes", *[str(value) for value in _parse_list(batch_sizes, int)],
            "--epochs-list", *[str(value) for value in _parse_list(epochs_list, int)],
            "--learning-rates", *[str(value) for value in _parse_list(learning_rates, float)],
            "--seeds", *[str(value) for value in _parse_list(seeds, int)],
            "--position-modes", *[str(value) for value in _parse_list(position_modes, str)],
            "--num-workers", str(int(num_workers)),
            "--strategy", strategy,
            "--sweep-name", resolved_sweep_name,
            "--summary-figure", str(figure_path),
        ]
        if max_runs is not None and max_runs == max_runs:
            args.extend(["--max-runs", str(int(max_runs))])

        for update in _iter_script("run_dbh_sweep.py", args, "Run DBH sweep", [figure_path]):
            table = pd.read_csv(summary_csv) if update["done"] and update["success"] and summary_csv.exists() else pd.DataFrame()
            yield update["status"], update["logs"], update["gallery"], table
    except Exception as exc:
        yield status_html("Run DBH sweep", str(exc), tone="failed"), str(exc), [], pd.DataFrame()


def refresh_state(
    pipeline_export_name: str | None,
    main_train_processed_name: str | None,
    main_sweep_processed_name: str | None,
    validate_export_name: str | None,
    preview_export_name: str | None,
    make_export_name: str | None,
    refine_processed_name: str | None,
    patches_processed_name: str | None,
    train_processed_name: str | None,
    predictions_processed_name: str | None,
    model_name: str | None,
    sweep_processed_name: str | None,
):
    export_choices = list_exports()
    processed_choices = list_processed()
    model_choices = list_models()

    def choose(current: str | None, choices: list[str]) -> str | None:
        if current in choices:
            return current
        return choices[0] if choices else None

    return (
        overview_html(),
        gr.update(choices=export_choices, value=choose(pipeline_export_name, export_choices)),
        gr.update(choices=processed_choices, value=choose(main_train_processed_name, processed_choices)),
        gr.update(choices=processed_choices, value=choose(main_sweep_processed_name, processed_choices)),
        gr.update(choices=export_choices, value=choose(validate_export_name, export_choices)),
        gr.update(choices=export_choices, value=choose(preview_export_name, export_choices)),
        gr.update(choices=export_choices, value=choose(make_export_name, export_choices)),
        gr.update(choices=processed_choices, value=choose(refine_processed_name, processed_choices)),
        gr.update(choices=processed_choices, value=choose(patches_processed_name, processed_choices)),
        gr.update(choices=processed_choices, value=choose(train_processed_name, processed_choices)),
        gr.update(choices=processed_choices, value=choose(predictions_processed_name, processed_choices)),
        gr.update(choices=model_choices, value=choose(model_name, model_choices)),
        gr.update(choices=processed_choices, value=choose(sweep_processed_name, processed_choices)),
    )


def build_app() -> gr.Blocks:
    export_choices = list_exports()
    processed_choices = list_processed()
    model_choices = list_models()

    with gr.Blocks(title="Arboretum Control Panel") as app:
        with gr.Column(elem_classes="shell"):
            gr.HTML(f"<style>{CSS}</style>")
            overview = gr.HTML(overview_html())

            with gr.Row():
                refresh_button = gr.Button("Refresh project state", variant="secondary")

            gr.Markdown("## Main Workflows")

            with gr.Row():
                with gr.Column(elem_classes="panel-card"):
                    gr.Markdown("### Run Full Pipeline")
                    gr.Markdown("Validate export, create the processed dataset, and refine tree positions in one go.")
                    pipeline_export_name = gr.Dropdown(export_choices, value=export_choices[0] if export_choices else None, label="Export")
                    pipeline_output_name = gr.Textbox(label="Processed dataset name", placeholder="Defaults to the export name")
                    pipeline_coord_tol = gr.Number(value=1.0, precision=2, label="Validation coordinate tolerance (px)")
                    pipeline_exclude_edge_trees = gr.Checkbox(label="Exclude edge trees", value=False)
                    pipeline_edge_buffer = gr.Number(value=1.0, precision=2, label="Edge buffer (m)")
                    pipeline_species_id = gr.Number(value=2, precision=0, label="Species ID")
                    pipeline_refine_output_csv = gr.Textbox(value="tree_index_refined.csv", label="Refined output CSV")
                    pipeline_search_radius = gr.Number(value=4, precision=0, label="Search radius (px)")
                    pipeline_max_move = gr.Number(value=3.0, precision=2, label="Max move (px)")
                    pipeline_distance_penalty = gr.Number(value=0.35, precision=3, label="Distance penalty")
                    pipeline_min_height_gain = gr.Number(value=0.0, precision=3, label="Min height gain")
                    pipeline_min_score_gain = gr.Number(value=0.0, precision=3, label="Min score gain")
                    pipeline_patch_size = gr.Number(value=33, precision=0, label="Comparison patch size")
                    pipeline_num_samples = gr.Number(value=9, precision=0, label="Preview samples")
                    pipeline_button = gr.Button("Run full pipeline", variant="primary")
                    pipeline_status = gr.HTML(status_html("Run full pipeline", "Waiting to run."))
                    pipeline_logs = gr.Textbox(label="Logs", lines=14, max_lines=24)
                    pipeline_gallery = gr.Gallery(label="Pipeline figure", columns=1, height=280)

                with gr.Column(elem_classes="panel-card"):
                    gr.Markdown("### Train DBH CNN")
                    gr.Markdown("Use the prepared dataset directly from the main page.")
                    main_train_processed_name = gr.Dropdown(processed_choices, value=processed_choices[0] if processed_choices else None, label="Processed dataset")
                    main_train_index_csv = gr.Textbox(value="tree_index_refined.csv", label="Index CSV")
                    main_train_patch_size = gr.Number(value=33, precision=0, label="Patch size")
                    main_train_batch_size = gr.Number(value=32, precision=0, label="Batch size")
                    main_train_epochs = gr.Number(value=25, precision=0, label="Epochs")
                    main_train_lr = gr.Number(value=0.001, precision=6, label="Learning rate")
                    main_train_seed = gr.Number(value=42, precision=0, label="Seed")
                    main_train_num_workers = gr.Number(value=0, precision=0, label="Workers")
                    main_train_position_mode = gr.Dropdown(["refined", "original"], value="refined", label="Position mode")
                    main_train_run_name = gr.Textbox(label="Run name", placeholder="Leave blank to auto-generate")
                    main_train_button = gr.Button("Start training", variant="primary")
                    main_train_status = gr.HTML(status_html("Train DBH CNN", "Waiting to run."))
                    main_train_logs = gr.Textbox(label="Logs", lines=14, max_lines=24)
                    main_train_gallery = gr.Gallery(label="Training figure", columns=1, height=280)
                    main_train_metrics = gr.JSON(label="Run summary")

            with gr.Row():
                with gr.Column(elem_classes="panel-card"):
                    gr.Markdown("### Hyperparameter Sweep")
                    gr.Markdown("Run a sweep without leaving the main page. Use comma-separated values.")
                    main_sweep_processed_name = gr.Dropdown(processed_choices, value=processed_choices[0] if processed_choices else None, label="Processed dataset")
                    main_sweep_index_csv = gr.Textbox(value="tree_index_refined.csv", label="Index CSV")
                    main_sweep_patch_sizes = gr.Textbox(value="33, 45", label="Patch sizes")
                    main_sweep_batch_sizes = gr.Textbox(value="16, 32", label="Batch sizes")
                    main_sweep_epochs = gr.Textbox(value="15, 25", label="Epoch counts")
                    main_sweep_learning_rates = gr.Textbox(value="0.001, 0.0003", label="Learning rates")
                    main_sweep_seeds = gr.Textbox(value="42, 1337", label="Seeds")
                    main_sweep_position_modes = gr.Textbox(value="refined, original", label="Position modes")
                    main_sweep_num_workers = gr.Number(value=0, precision=0, label="Workers")
                    main_sweep_strategy = gr.Radio(["grid", "random"], value="grid", label="Strategy")
                    main_sweep_max_runs = gr.Number(value=None, precision=0, label="Max runs", info="Optional")
                    main_sweep_name = gr.Textbox(label="Sweep name", placeholder="Leave blank to auto-generate")
                    main_sweep_button = gr.Button("Run sweep", variant="primary")
                    main_sweep_status = gr.HTML(status_html("Run DBH sweep", "Waiting to run."))
                    main_sweep_logs = gr.Textbox(label="Logs", lines=14, max_lines=24)
                    main_sweep_gallery = gr.Gallery(label="Sweep figure", columns=1, height=280)
                    main_sweep_table = gr.Dataframe(label="Sweep summary", interactive=False)

            gr.Markdown("## Advanced Tools")

            with gr.Tabs():
                with gr.Tab("Exports"):
                    with gr.Row():
                        with gr.Column(elem_classes="panel-card"):
                            gr.Markdown("### Validate export")
                            validate_export_name = gr.Dropdown(export_choices, value=export_choices[0] if export_choices else None, label="Export")
                            coord_tol_px = gr.Number(value=1.0, precision=2, label="Coordinate tolerance (px)")
                            validate_button = gr.Button("Run validation", variant="primary")
                            validate_status = gr.HTML(status_html("Validate export", "Waiting to run."))
                            validate_logs = gr.Textbox(label="Logs", lines=12, max_lines=24)

                        with gr.Column(elem_classes="panel-card"):
                            gr.Markdown("### Preview export")
                            preview_export_name = gr.Dropdown(export_choices, value=export_choices[0] if export_choices else None, label="Export")
                            preview_plot_id = gr.Textbox(label="Plot ID", placeholder="Optional. Leave blank for a random plot.")
                            preview_button = gr.Button("Show export figure", variant="primary")
                            preview_status = gr.HTML(status_html("Preview export", "Waiting to run."))
                            preview_logs = gr.Textbox(label="Logs", lines=12, max_lines=24)
                            preview_gallery = gr.Gallery(label="Figure", columns=1, height=360)

                with gr.Tab("Dataset"):
                    with gr.Row():
                        with gr.Column(elem_classes="panel-card"):
                            gr.Markdown("### Create processed index")
                            make_export_name = gr.Dropdown(export_choices, value=export_choices[0] if export_choices else None, label="Export")
                            make_output_name = gr.Textbox(label="Output name", placeholder="Defaults to export name")
                            exclude_edge_trees = gr.Checkbox(label="Exclude edge trees", value=False)
                            edge_buffer_m = gr.Number(value=1.0, precision=2, label="Edge buffer (m)")
                            make_species_id = gr.Number(value=2, precision=0, label="Species ID")
                            make_button = gr.Button("Create dataset index", variant="primary")
                            make_status = gr.HTML(status_html("Create dataset index", "Waiting to run."))
                            make_logs = gr.Textbox(label="Logs", lines=14, max_lines=24)

                        with gr.Column(elem_classes="panel-card"):
                            gr.Markdown("### Refine tree positions")
                            refine_processed_name = gr.Dropdown(processed_choices, value=processed_choices[0] if processed_choices else None, label="Processed dataset")
                            refine_input_csv = gr.Textbox(value="tree_index.csv", label="Input CSV")
                            refine_output_csv = gr.Textbox(value="tree_index_refined.csv", label="Output CSV")
                            refine_search_radius = gr.Number(value=4, precision=0, label="Search radius (px)")
                            refine_max_move = gr.Number(value=3.0, precision=2, label="Max move (px)")
                            refine_distance_penalty = gr.Number(value=0.35, precision=3, label="Distance penalty")
                            refine_min_height_gain = gr.Number(value=0.0, precision=3, label="Min height gain")
                            refine_min_score_gain = gr.Number(value=0.0, precision=3, label="Min score gain")
                            refine_patch_size = gr.Number(value=33, precision=0, label="Comparison patch size")
                            refine_num_samples = gr.Number(value=9, precision=0, label="Samples")
                            refine_species_id = gr.Number(value=2, precision=0, label="Species ID")
                            refine_button = gr.Button("Refine positions", variant="primary")
                            refine_status = gr.HTML(status_html("Refine tree positions", "Waiting to run."))
                            refine_logs = gr.Textbox(label="Logs", lines=14, max_lines=24)
                            refine_gallery = gr.Gallery(label="Comparison figure", columns=1, height=360)

                    with gr.Row():
                        with gr.Column(elem_classes="panel-card"):
                            gr.Markdown("### Inspect extracted patches")
                            patches_processed_name = gr.Dropdown(processed_choices, value=processed_choices[0] if processed_choices else None, label="Processed dataset")
                            patches_index_csv = gr.Textbox(value="tree_index.csv", label="Index CSV")
                            patches_patch_size = gr.Number(value=33, precision=0, label="Patch size")
                            patches_num_samples = gr.Number(value=9, precision=0, label="Samples")
                            patches_button = gr.Button("Inspect patches", variant="primary")
                            patches_status = gr.HTML(status_html("Inspect patches", "Waiting to run."))
                            patches_logs = gr.Textbox(label="Logs", lines=10, max_lines=20)
                            patches_gallery = gr.Gallery(label="Patch grid", columns=1, height=360)

                with gr.Tab("Training"):
                    with gr.Row():
                        with gr.Column(elem_classes="panel-card"):
                            gr.Markdown("### Train DBH CNN")
                            train_processed_name = gr.Dropdown(processed_choices, value=processed_choices[0] if processed_choices else None, label="Processed dataset")
                            train_index_csv = gr.Textbox(value="tree_index_refined.csv", label="Index CSV")
                            train_patch_size = gr.Number(value=33, precision=0, label="Patch size")
                            train_batch_size = gr.Number(value=32, precision=0, label="Batch size")
                            train_epochs = gr.Number(value=25, precision=0, label="Epochs")
                            train_lr = gr.Number(value=0.001, precision=6, label="Learning rate")
                            train_seed = gr.Number(value=42, precision=0, label="Seed")
                            train_num_workers = gr.Number(value=0, precision=0, label="Workers")
                            train_position_mode = gr.Dropdown(["refined", "original"], value="refined", label="Position mode")
                            train_run_name = gr.Textbox(label="Run name", placeholder="Leave blank to auto-generate")
                            train_button = gr.Button("Start training", variant="primary")
                            train_status = gr.HTML(status_html("Train DBH CNN", "Waiting to run."))
                            train_logs = gr.Textbox(label="Logs", lines=18, max_lines=28)
                            train_gallery = gr.Gallery(label="Training figure", columns=1, height=360)
                            train_metrics = gr.JSON(label="Run summary")

                        with gr.Column(elem_classes="panel-card"):
                            gr.Markdown("### Inspect predictions")
                            predictions_processed_name = gr.Dropdown(processed_choices, value=processed_choices[0] if processed_choices else None, label="Processed dataset")
                            predictions_model_name = gr.Dropdown(model_choices, value=model_choices[0] if model_choices else None, label="Model")
                            predictions_index_csv = gr.Textbox(value="tree_index_refined.csv", label="Index CSV")
                            predictions_patch_size = gr.Textbox(label="Patch size override", placeholder="Optional")
                            predictions_position_mode = gr.Textbox(label="Position mode override", placeholder="Optional")
                            predictions_num_samples = gr.Number(value=9, precision=0, label="Samples")
                            predictions_seed = gr.Number(value=42, precision=0, label="Seed")
                            predictions_split = gr.Dropdown(["test", "val", "train", "all"], value="test", label="Split")
                            predictions_button = gr.Button("Inspect predictions", variant="primary")
                            predictions_status = gr.HTML(status_html("Inspect predictions", "Waiting to run."))
                            predictions_logs = gr.Textbox(label="Logs", lines=18, max_lines=28)
                            predictions_gallery = gr.Gallery(label="Prediction figure", columns=1, height=360)

                with gr.Tab("Sweeps"):
                    with gr.Column(elem_classes="panel-card"):
                        gr.Markdown("### Hyperparameter sweep")
                        gr.Markdown("Use comma-separated values such as `33, 45` or `0.001, 0.0003`.")
                        sweep_processed_name = gr.Dropdown(processed_choices, value=processed_choices[0] if processed_choices else None, label="Processed dataset")
                        sweep_index_csv = gr.Textbox(value="tree_index_refined.csv", label="Index CSV")
                        sweep_patch_sizes = gr.Textbox(value="33, 45", label="Patch sizes")
                        sweep_batch_sizes = gr.Textbox(value="16, 32", label="Batch sizes")
                        sweep_epochs = gr.Textbox(value="15, 25", label="Epoch counts")
                        sweep_learning_rates = gr.Textbox(value="0.001, 0.0003", label="Learning rates")
                        sweep_seeds = gr.Textbox(value="42, 1337", label="Seeds")
                        sweep_position_modes = gr.Textbox(value="refined, original", label="Position modes")
                        sweep_num_workers = gr.Number(value=0, precision=0, label="Workers")
                        sweep_strategy = gr.Radio(["grid", "random"], value="grid", label="Strategy")
                        sweep_max_runs = gr.Number(value=None, precision=0, label="Max runs", info="Optional")
                        sweep_name = gr.Textbox(label="Sweep name", placeholder="Leave blank to auto-generate")
                        sweep_button = gr.Button("Run sweep", variant="primary")
                        sweep_status = gr.HTML(status_html("Run DBH sweep", "Waiting to run."))
                        sweep_logs = gr.Textbox(label="Logs", lines=18, max_lines=28)
                        sweep_gallery = gr.Gallery(label="Sweep figure", columns=1, height=360)
                        sweep_table = gr.Dataframe(label="Sweep summary", interactive=False)

            refresh_inputs = [
                pipeline_export_name,
                main_train_processed_name,
                main_sweep_processed_name,
                validate_export_name,
                preview_export_name,
                make_export_name,
                refine_processed_name,
                patches_processed_name,
                train_processed_name,
                predictions_processed_name,
                predictions_model_name,
                sweep_processed_name,
            ]
            refresh_outputs = [
                overview,
                pipeline_export_name,
                main_train_processed_name,
                main_sweep_processed_name,
                validate_export_name,
                preview_export_name,
                make_export_name,
                refine_processed_name,
                patches_processed_name,
                train_processed_name,
                predictions_processed_name,
                predictions_model_name,
                sweep_processed_name,
            ]

            refresh_button.click(refresh_state, inputs=refresh_inputs, outputs=refresh_outputs)

            pipeline_event = pipeline_button.click(
                run_full_pipeline,
                inputs=[
                    pipeline_export_name,
                    pipeline_output_name,
                    pipeline_coord_tol,
                    pipeline_exclude_edge_trees,
                    pipeline_edge_buffer,
                    pipeline_species_id,
                    pipeline_refine_output_csv,
                    pipeline_search_radius,
                    pipeline_max_move,
                    pipeline_distance_penalty,
                    pipeline_min_height_gain,
                    pipeline_min_score_gain,
                    pipeline_patch_size,
                    pipeline_num_samples,
                ],
                outputs=[pipeline_status, pipeline_logs, pipeline_gallery],
            )
            main_train_event = main_train_button.click(
                run_train_dbh_cnn,
                inputs=[
                    main_train_processed_name,
                    main_train_index_csv,
                    main_train_patch_size,
                    main_train_batch_size,
                    main_train_epochs,
                    main_train_lr,
                    main_train_seed,
                    main_train_num_workers,
                    main_train_position_mode,
                    main_train_run_name,
                ],
                outputs=[main_train_status, main_train_logs, main_train_gallery, main_train_metrics],
            )
            main_sweep_event = main_sweep_button.click(
                run_dbh_sweep_from_panel,
                inputs=[
                    main_sweep_processed_name,
                    main_sweep_index_csv,
                    main_sweep_patch_sizes,
                    main_sweep_batch_sizes,
                    main_sweep_epochs,
                    main_sweep_learning_rates,
                    main_sweep_seeds,
                    main_sweep_position_modes,
                    main_sweep_num_workers,
                    main_sweep_strategy,
                    main_sweep_max_runs,
                    main_sweep_name,
                ],
                outputs=[main_sweep_status, main_sweep_logs, main_sweep_gallery, main_sweep_table],
            )

            validate_button.click(
                run_validate_export,
                inputs=[validate_export_name, coord_tol_px],
                outputs=[validate_status, validate_logs],
            )
            preview_button.click(
                run_plot_export_example,
                inputs=[preview_export_name, preview_plot_id],
                outputs=[preview_status, preview_logs, preview_gallery],
            )
            make_event = make_button.click(
                run_make_dataset_index,
                inputs=[make_export_name, make_output_name, exclude_edge_trees, edge_buffer_m, make_species_id],
                outputs=[make_status, make_logs],
            )
            refine_event = refine_button.click(
                run_refine_tree_positions,
                inputs=[
                    refine_processed_name,
                    refine_input_csv,
                    refine_output_csv,
                    refine_search_radius,
                    refine_max_move,
                    refine_distance_penalty,
                    refine_min_height_gain,
                    refine_min_score_gain,
                    refine_patch_size,
                    refine_num_samples,
                    refine_species_id,
                ],
                outputs=[refine_status, refine_logs, refine_gallery],
            )
            patches_button.click(
                run_inspect_dbh_patches,
                inputs=[patches_processed_name, patches_index_csv, patches_patch_size, patches_num_samples],
                outputs=[patches_status, patches_logs, patches_gallery],
            )
            train_event = train_button.click(
                run_train_dbh_cnn,
                inputs=[
                    train_processed_name,
                    train_index_csv,
                    train_patch_size,
                    train_batch_size,
                    train_epochs,
                    train_lr,
                    train_seed,
                    train_num_workers,
                    train_position_mode,
                    train_run_name,
                ],
                outputs=[train_status, train_logs, train_gallery, train_metrics],
            )
            predictions_button.click(
                run_inspect_dbh_predictions,
                inputs=[
                    predictions_processed_name,
                    predictions_model_name,
                    predictions_index_csv,
                    predictions_patch_size,
                    predictions_position_mode,
                    predictions_num_samples,
                    predictions_seed,
                    predictions_split,
                ],
                outputs=[predictions_status, predictions_logs, predictions_gallery],
            )
            sweep_event = sweep_button.click(
                run_dbh_sweep_from_panel,
                inputs=[
                    sweep_processed_name,
                    sweep_index_csv,
                    sweep_patch_sizes,
                    sweep_batch_sizes,
                    sweep_epochs,
                    sweep_learning_rates,
                    sweep_seeds,
                    sweep_position_modes,
                    sweep_num_workers,
                    sweep_strategy,
                    sweep_max_runs,
                    sweep_name,
                ],
                outputs=[sweep_status, sweep_logs, sweep_gallery, sweep_table],
            )

            for event in [pipeline_event, main_train_event, main_sweep_event, make_event, refine_event, train_event, sweep_event]:
                event.then(refresh_state, inputs=refresh_inputs, outputs=refresh_outputs)

    return app


def launch_control_panel(host: str = "127.0.0.1", port: int = 7860, inbrowser: bool = True) -> None:
    app = build_app()
    app.queue().launch(server_name=host, server_port=port, inbrowser=inbrowser)
