from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from arboretum_ml.config.methodologies import METHODOLOGY_SPECS, infer_methodology_key, normalize_methodology_key
from arboretum_ml.paths import get_models_dir, get_model_sweeps_dir, get_runs_dir, get_sweeps_dir


ARTIFACT_ID_SEPARATOR = "::"


@dataclass(frozen=True, slots=True)
class ArtifactRecord:
    id: str
    name: str
    methodology: str
    path: Path

    def to_dict(self) -> dict[str, str]:
        return {
            "id": self.id,
            "name": self.name,
            "methodology": self.methodology,
            "path": str(self.path),
        }


def build_artifact_id(methodology_key: str, file_name: str) -> str:
    return f"{methodology_key}{ARTIFACT_ID_SEPARATOR}{file_name}"


def parse_artifact_id(value: str | Path) -> tuple[str | None, str]:
    raw = Path(value).name if isinstance(value, Path) else str(value or "").strip()
    if ARTIFACT_ID_SEPARATOR in raw:
        methodology_key, file_name = raw.split(ARTIFACT_ID_SEPARATOR, 1)
        normalized_key = methodology_key.strip().lower()
        if normalized_key in METHODOLOGY_SPECS and file_name.strip():
            return normalized_key, file_name.strip()
    return None, Path(raw).name


def list_model_paths() -> list[Path]:
    return _unique_sorted_paths(
        [
            *(
                path
                for methodology_key in sorted(METHODOLOGY_SPECS)
                for pattern in ("*.pt", "*.joblib")
                for path in get_models_dir(methodology_key).glob(pattern)
            ),
        ]
    )


def list_run_metrics_paths() -> list[Path]:
    return _unique_sorted_paths(
        [
            *(
                path
                for methodology_key in sorted(METHODOLOGY_SPECS)
                for path in get_runs_dir(methodology_key).glob("*_metrics.json")
            ),
        ]
    )


def list_sweep_summary_paths(include_partial: bool = False) -> list[Path]:
    actual_paths = _unique_sorted_paths(
        [
            *(
                path
                for methodology_key in sorted(METHODOLOGY_SPECS)
                for path in get_sweeps_dir(methodology_key).glob("*_summary.json")
            ),
        ]
    )
    if not include_partial:
        return actual_paths
    return _unique_sorted_paths([*actual_paths, *list_partial_sweep_summary_paths()])


def list_partial_sweep_summary_paths() -> list[Path]:
    actual_summary_resolved = {path.resolve(strict=False) for path in list_sweep_summary_paths(include_partial=False)}
    partial_paths: dict[Path, Path] = {}
    for metrics_path in list_run_metrics_paths():
        methodology_key = _infer_methodology_from_path(metrics_path, "runs")
        payload = _load_json_payload(metrics_path)
        if not isinstance(payload, dict):
            continue
        sweep_name = _normalize_sweep_name(payload.get("sweep_name")) or _normalize_sweep_name_from_run_name(payload.get("run_name"))
        if not sweep_name:
            continue
        candidate = get_sweeps_dir(methodology_key) / f"{sweep_name}_summary.json"
        candidate_resolved = candidate.resolve(strict=False)
        if candidate_resolved in actual_summary_resolved:
            continue
        partial_paths[candidate_resolved] = candidate
    return sorted(partial_paths.values(), key=lambda item: str(item).lower())


def list_run_metrics_paths_for_sweep(methodology_key: str, sweep_name: str) -> list[Path]:
    normalized_methodology = normalize_methodology_key(methodology_key, default=infer_methodology_key(model_family="global_dbh"))
    normalized_sweep_name = _normalize_sweep_name(sweep_name)
    if not normalized_sweep_name:
        return []
    paths: list[Path] = []
    for path in list_run_metrics_paths():
        if _infer_methodology_from_path(path, "runs") != normalized_methodology:
            continue
        payload = _load_json_payload(path)
        if not isinstance(payload, dict):
            continue
        payload_sweep_name = _normalize_sweep_name(payload.get("sweep_name"))
        payload_run_name_prefix = _normalize_sweep_name_from_run_name(payload.get("run_name"))
        if payload_sweep_name == normalized_sweep_name or payload_run_name_prefix == normalized_sweep_name:
            paths.append(path)
    return sorted(paths, key=lambda item: str(item).lower())


def resolve_model_path(value: str | Path) -> Path:
    return _resolve_artifact_path(
        value=value,
        methodology_dir_factory=get_models_dir,
        default_methodology_key=infer_methodology_key(model_family="global_dbh"),
    )


def resolve_run_metrics_path(value: str | Path) -> Path:
    return _resolve_artifact_path(
        value=value,
        methodology_dir_factory=get_runs_dir,
        default_methodology_key=infer_methodology_key(model_family="global_dbh"),
    )


def resolve_sweep_summary_path(value: str | Path) -> Path:
    return _resolve_artifact_path(
        value=value,
        methodology_dir_factory=get_sweeps_dir,
        default_methodology_key=infer_methodology_key(model_family="global_dbh"),
    )


def build_artifact_records(kind: str) -> list[ArtifactRecord]:
    if kind == "models":
        paths = list_model_paths()
    elif kind == "runs":
        paths = list_run_metrics_paths()
    elif kind == "sweeps":
        paths = list_sweep_summary_paths(include_partial=True)
    else:
        raise ValueError(f"Unsupported artifact kind: {kind}")
    return [
        ArtifactRecord(
            id=build_artifact_id(methodology_key, path.name),
            name=path.name,
            methodology=methodology_key,
            path=path,
        )
        for path in paths
        for methodology_key in [_infer_methodology_from_path(path, kind)]
    ]


def group_artifact_records(kind: str) -> dict[str, list[dict[str, str]]]:
    grouped: dict[str, list[dict[str, str]]] = {key: [] for key in sorted(METHODOLOGY_SPECS)}
    for record in build_artifact_records(kind):
        grouped.setdefault(record.methodology, []).append(record.to_dict())
    return grouped


def _resolve_artifact_path(
    *,
    value: str | Path,
    methodology_dir_factory,
    default_methodology_key: str,
) -> Path:
    raw_path = Path(value)
    if raw_path.is_absolute() and raw_path.exists():
        return raw_path

    requested_methodology, file_name = parse_artifact_id(raw_path.name if raw_path.is_absolute() else value)
    candidate_paths: list[Path] = []
    if requested_methodology is not None:
        candidate_paths.append(methodology_dir_factory(requested_methodology) / file_name)
    candidate_paths.append(methodology_dir_factory(default_methodology_key) / file_name)
    for methodology_key in sorted(METHODOLOGY_SPECS):
        if methodology_key == requested_methodology or methodology_key == default_methodology_key:
            continue
        candidate_paths.append(methodology_dir_factory(methodology_key) / file_name)

    for candidate in _unique_paths_in_order(candidate_paths):
        if candidate.exists():
            return candidate

    recursive_roots: list[Path] = []
    if methodology_dir_factory is get_models_dir:
        if requested_methodology is not None:
            recursive_roots.append(get_model_sweeps_dir(requested_methodology))
        recursive_roots.append(get_model_sweeps_dir(default_methodology_key))
        for methodology_key in sorted(METHODOLOGY_SPECS):
            if methodology_key == requested_methodology or methodology_key == default_methodology_key:
                continue
            recursive_roots.append(get_model_sweeps_dir(methodology_key))

    for root in _unique_paths_in_order(recursive_roots):
        if not root.exists():
            continue
        for candidate in sorted(root.rglob(file_name), key=lambda item: str(item).lower()):
            if candidate.exists():
                return candidate

    normalized_methodology = normalize_methodology_key(requested_methodology, default=default_methodology_key)
    return methodology_dir_factory(normalized_methodology) / file_name


def _load_json_payload(path: Path) -> dict | list | None:
    try:
        with path.open("r", encoding="utf-8") as file:
            return json.load(file)
    except OSError:
        return None


def _normalize_sweep_name(value: str | Path | None) -> str:
    raw = Path(value).name if isinstance(value, Path) else str(value or "").strip()
    if not raw:
        return ""
    if raw.endswith("_summary.json"):
        return raw[: -len("_summary.json")]
    if raw.endswith("_summary"):
        return raw[: -len("_summary")]
    return Path(raw).stem


def _normalize_sweep_name_from_run_name(value: str | Path | None) -> str:
    raw = Path(value).name if isinstance(value, Path) else str(value or "").strip()
    if not raw:
        return ""
    return re.sub(r"_(\d{3})$", "", raw)


def _infer_methodology_from_path(path: Path, kind: str) -> str:
    models_root = get_models_dir()
    runs_root = get_runs_dir()
    if kind == "models":
        try:
            relative = path.relative_to(models_root)
        except ValueError:
            relative = Path(path.name)
        parts = relative.parts
        if len(parts) >= 2 and parts[0] in METHODOLOGY_SPECS:
            return parts[0]
    elif kind == "runs":
        try:
            relative = path.relative_to(runs_root)
        except ValueError:
            relative = Path(path.name)
        parts = relative.parts
        if len(parts) >= 2 and parts[0] in METHODOLOGY_SPECS:
            return parts[0]
    elif kind == "sweeps":
        try:
            relative = path.relative_to(runs_root)
        except ValueError:
            relative = Path(path.name)
        parts = relative.parts
        if len(parts) >= 3 and parts[0] in METHODOLOGY_SPECS and parts[1] == "sweeps":
            return parts[0]

    raise ValueError(f"Artifact path is not inside a methodology subfolder: {path}")


def _unique_sorted_paths(paths: list[Path]) -> list[Path]:
    unique: dict[Path, Path] = {}
    for path in paths:
        unique[path.resolve(strict=False)] = path
    return sorted(unique.values(), key=lambda item: str(item).lower())


def _unique_paths_in_order(paths: list[Path]) -> list[Path]:
    unique: list[Path] = []
    seen: set[Path] = set()
    for path in paths:
        resolved = path.resolve(strict=False)
        if resolved in seen:
            continue
        seen.add(resolved)
        unique.append(path)
    return unique
