"""Educational diagram generator and resolver."""

from pathlib import Path

# Mapping of geological concepts to their generated asset paths.
DIAGRAM_ASSETS = {
    "rock cycle": "app/visuals/assets/rock_cycle.png",
    "bowen's reaction": "app/visuals/assets/bowen_reaction_series.png",
    "bowen reaction": "app/visuals/assets/bowen_reaction_series.png",
    "fault": "app/visuals/assets/fault_types.png",
    "fold": "app/visuals/assets/fold_types.png",
    "crystal system": "app/visuals/assets/crystal_systems.png",
    "volcano": "app/visuals/assets/volcanoes.png",
    "plate boundar": "app/visuals/assets/plate_boundaries.png",
    "time scale": "app/visuals/assets/geological_time_scale.png",
}

def resolve_diagrams_from_text(text: str) -> list[str]:
    """Find and return diagram paths for geological concepts mentioned in the text."""
    lower_text = text.lower()
    found_diagrams = set()
    for keyword, path in DIAGRAM_ASSETS.items():
        if keyword in lower_text:
            if Path(path).exists():
                found_diagrams.add(path)
    return list(found_diagrams)
