SPECIES_ID_TO_NAME = {
    2: "Norway spruce",
    18: "Beech",
    22: "Birch",
}

SPECIES_NAME_TO_ID = {v: k for k, v in SPECIES_ID_TO_NAME.items()}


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