from __future__ import annotations

from collections.abc import Iterable

SPECIES_ID_TO_NAME = {
  1: "Unknown",
  2: "Norway spruce",
  3: "Scots pine",
  4: "Douglas fir",
  5: "Sitka spruce",
  6: "Serbian spruce",
  7: "Mountain pine",
  8: "French mountain pine",
  9: "Lodgepole pine",
  10: "Larch",
  11: "European larch",
  12: "Cypress",
  13: "Tsuga",
  14: "Noble fir",
  15: "Grand fir",
  16: "Nordmann fir",
  17: "Common silver fir",
  18: "Beech",
  19: "Maple",
  20: "Oak",
  21: "Red oak",
  22: "Birch",
  23: "Alder",
  24: "Ash",
  25: "Wild cherry",
  26: "Linden",
  27: "Field",
  28: "Bog",
  29: "Meadow",
  30: "Public",
  31: "House",
  32: "Lake",
  33: "Grassland",
}

SPECIES_NAME_TO_ID = {v: k for k, v in SPECIES_ID_TO_NAME.items()}
MODEL_SPECIES_CONTEXT_IDS = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26)
MODEL_SPECIES_CONTEXT_LABELS = tuple(SPECIES_ID_TO_NAME[species_id] for species_id in MODEL_SPECIES_CONTEXT_IDS)
OTHER_SPECIES_CONTEXT_LABEL = "Other / unknown"
MODEL_SPECIES_OUTPUT_IDS = MODEL_SPECIES_CONTEXT_IDS
MODEL_SPECIES_OUTPUT_LABELS = MODEL_SPECIES_CONTEXT_LABELS
OTHER_SPECIES_OUTPUT_LABEL = OTHER_SPECIES_CONTEXT_LABEL


def get_species_name(species_id):
    if species_id is None:
        return "Unknown"

    try:
        if str(species_id).strip() == "":
            return "Unknown"
        species_id = int(float(species_id))
    except (TypeError, ValueError):
        return "Unknown"

    return SPECIES_ID_TO_NAME.get(species_id, f"Unknown ({species_id})")


def normalize_species_id(species_id) -> int | None:
    if species_id is None:
        return None
    try:
        if str(species_id).strip() == "":
            return None
        return int(float(species_id))
    except (TypeError, ValueError):
        return None


def list_model_species_ids() -> list[int]:
    return list(MODEL_SPECIES_CONTEXT_IDS)


def list_model_species_labels(include_other: bool = True) -> list[str]:
    labels = list(MODEL_SPECIES_CONTEXT_LABELS)
    if include_other:
        labels.append(OTHER_SPECIES_CONTEXT_LABEL)
    return labels


def list_model_output_species_ids(include_other: bool = True) -> list[int | None]:
    ids: list[int | None] = list(MODEL_SPECIES_OUTPUT_IDS)
    if include_other:
        ids.append(None)
    return ids


def list_model_output_species_labels(include_other: bool = True) -> list[str]:
    labels = list(MODEL_SPECIES_OUTPUT_LABELS)
    if include_other:
        labels.append(OTHER_SPECIES_OUTPUT_LABEL)
    return labels


def model_species_feature_dim(include_other: bool = True) -> int:
    return len(MODEL_SPECIES_CONTEXT_IDS) + (1 if include_other else 0)


def species_to_model_feature_index(species_id, include_other: bool = True) -> int | None:
    normalized = normalize_species_id(species_id)
    if normalized in MODEL_SPECIES_CONTEXT_IDS:
        return MODEL_SPECIES_CONTEXT_IDS.index(normalized)
    if include_other:
        return len(MODEL_SPECIES_CONTEXT_IDS)
    return None


def species_to_model_output_index(species_id, include_other: bool = True) -> int | None:
    normalized = normalize_species_id(species_id)
    if normalized in MODEL_SPECIES_OUTPUT_IDS:
        return MODEL_SPECIES_OUTPUT_IDS.index(normalized)
    if include_other:
        return len(MODEL_SPECIES_OUTPUT_IDS)
    return None


def encode_species_one_hot(species_id, include_other: bool = True) -> list[float]:
    length = model_species_feature_dim(include_other=include_other)
    vector = [0.0] * length
    feature_index = species_to_model_feature_index(species_id, include_other=include_other)
    if feature_index is not None:
        vector[feature_index] = 1.0
    return vector


def encode_species_distribution(
    species_ids,
    include_other: bool = True,
    normalize: bool = True,
) -> list[float]:
    if species_ids is None:
        return [0.0] * model_species_feature_dim(include_other=include_other)

    if isinstance(species_ids, (str, bytes)) or not isinstance(species_ids, Iterable):
        iterable = [species_ids]
    else:
        iterable = list(species_ids)

    vector = [0.0] * model_species_feature_dim(include_other=include_other)
    total = 0.0
    for species_id in iterable:
        feature_index = species_to_model_feature_index(species_id, include_other=include_other)
        if feature_index is None:
            continue
        vector[feature_index] += 1.0
        total += 1.0

    if normalize and total > 0.0:
        vector = [value / total for value in vector]
    return vector


def count_species_contexts(
    species_ids,
    include_other: bool = True,
) -> dict[str, int]:
    labels = list_model_species_labels(include_other=include_other)
    counts = {label: 0 for label in labels}
    if species_ids is None:
        return counts

    if isinstance(species_ids, (str, bytes)) or not isinstance(species_ids, Iterable):
        iterable = [species_ids]
    else:
        iterable = list(species_ids)

    for species_id in iterable:
        feature_index = species_to_model_feature_index(species_id, include_other=include_other)
        if feature_index is None:
            continue
        counts[labels[feature_index]] += 1
    return counts
