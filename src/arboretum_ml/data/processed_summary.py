from __future__ import annotations

from pathlib import Path

import pandas as pd

from arboretum_ml.config.defaults import DEFAULT_INDEX_CSV, DEFAULT_REFINED_INDEX_CSV
from arboretum_ml.paths import PROCESSED_DIR


def _normalize_years(values) -> list[int]:
    series = pd.to_numeric(pd.Series(list(values)), errors="coerce").dropna()
    return sorted({int(value) for value in series.tolist() if 1000 <= int(value) <= 9999})


def summarize_processed_dataset(
    processed_name: str,
    index_csv: str | None = None,
) -> dict[str, object]:
    normalized_name = str(processed_name or "").strip()
    if not normalized_name:
        raise ValueError("processed_name is required.")

    processed_dir = PROCESSED_DIR / normalized_name
    if not processed_dir.exists():
        raise FileNotFoundError(f"Processed dataset not found: {processed_dir}")

    preferred_name = str(index_csv or "").strip()
    candidates = [preferred_name] if preferred_name else []
    candidates.extend([DEFAULT_REFINED_INDEX_CSV, DEFAULT_INDEX_CSV])
    seen = set()
    unique_candidates = []
    for candidate in candidates:
        if not candidate or candidate in seen:
            continue
        seen.add(candidate)
        unique_candidates.append(candidate)

    chosen_path: Path | None = None
    chosen_name = ""
    for candidate in unique_candidates:
        path = processed_dir / candidate
        if path.exists():
            chosen_path = path
            chosen_name = candidate
            break
    if chosen_path is None:
        raise FileNotFoundError(
            f"No index CSV found for {normalized_name}. Tried: {', '.join(unique_candidates)}"
        )

    frame = pd.read_csv(chosen_path)
    stand_ids = sorted({str(value).strip() for value in frame.get("stand_id", pd.Series(dtype=object)).tolist() if str(value).strip()})
    plot_ids = sorted({str(value).strip() for value in frame.get("plot_id", pd.Series(dtype=object)).tolist() if str(value).strip()})
    survey_years = _normalize_years(frame.get("survey_year", pd.Series(dtype=float)).tolist())
    measurement_years = _normalize_years(frame.get("measurement_year", pd.Series(dtype=float)).tolist())

    return {
        "processed_name": normalized_name,
        "index_csv": chosen_name,
        "row_count": int(len(frame)),
        "plot_count": len(plot_ids),
        "stand_ids": stand_ids,
        "plot_ids": plot_ids,
        "survey_years": survey_years,
        "measurement_years": measurement_years,
    }
