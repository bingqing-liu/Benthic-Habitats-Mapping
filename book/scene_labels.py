"""Project glue for the merged HyperCoast editor and scene-aware GeoJSON export."""
from pathlib import Path
import re


def scene_label_path(root, scene_id):
    """Return the annotated scene's editable GeoJSON path."""
    if not re.fullmatch(r"[A-Za-z0-9_-]+", scene_id):
        raise ValueError("Use the original scene identifier without an extension.")
    path = Path(root) / "data" / "labels" / scene_id / f"{scene_id}_polygon_labels.geojson"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


