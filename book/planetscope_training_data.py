"""Notebook adapter for native-grid PlanetScope Level-2 surface reflectance."""

import hashlib
import json
import math
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np
import rasterio as rio
from rasterio.warp import transform_bounds
from rasterio.windows import Window, from_bounds

BANDS = {
    4: ("Blue", "Green", "Red", "NIR"),
    8: ("Coastal Blue", "Blue", "Green I", "Green II", "Yellow", "Red", "Red Edge", "NIR"),
}
RGB = {4: (3, 2, 1), 8: (6, 4, 2)}


def prepare_planetscope_scene(delivery, scene_id, output, *, bounds):
    """Crop one delivered Ortho Analytic SR + UDM2 pair, without resampling."""
    if not re.fullmatch(r"[A-Za-z0-9_-]+", scene_id):
        raise ValueError("Use the Planet scene ID without a filename suffix.")
    delivery = Path(delivery)
    candidates = sorted(delivery.rglob(f"{scene_id}_3B_AnalyticMS_SR*.tif"))
    if len(candidates) != 1:
        raise FileNotFoundError(f"Expected exactly one extracted PlanetScope SR GeoTIFF for {scene_id} under {delivery}.")
    source = candidates[0]
    mask = source.with_name(re.sub(r"_AnalyticMS_SR(?:_[48]b)?", "_udm2", source.name, count=1))
    if not mask.is_file():
        raise FileNotFoundError(f"Put the matching UDM2 beside the SR raster: {mask.name}")
    stamp = [(f.name, f.stat().st_size, f.stat().st_mtime_ns) for f in (source, mask)]
    key = hashlib.sha256(repr((stamp, bounds, "planet-sr-v1")).encode()).hexdigest()[:12]
    dest = Path(output) / "planetscope" / scene_id / key
    dest.mkdir(parents=True, exist_ok=True)
    image, clear = dest / f"{scene_id}_sr.tif", dest / f"{scene_id}_clear.tif"
    with rio.open(source) as src, rio.open(mask) as udm:
        grid = lambda d: (d.crs, d.transform, d.width, d.height)
        if src.count not in BANDS or udm.count != 8:
            raise ValueError("Expected a 4- or 8-band SR GeoTIFF and an 8-layer UDM2 GeoTIFF.")
        if src.crs is None or src.transform.is_identity or grid(src) != grid(udm):
            raise ValueError("Surface reflectance and UDM2 must have the same georeferenced grid.")
        rgb = RGB[src.count]
        if image.is_file() and clear.is_file():
            return image, clear, rgb
        w, s, e, n = bounds
        if not (-180 <= w < e <= 180 and -90 <= s < n <= 90):
            raise ValueError("Expected W, S, E, N bounds in longitude/latitude.")
        f = from_bounds(*transform_bounds("EPSG:4326", src.crs, *bounds), transform=src.transform)
        x, y = math.floor(f.col_off), math.floor(f.row_off)
        try:
            win = Window(x, y, math.ceil(f.col_off + f.width) - x,
                         math.ceil(f.row_off + f.height) - y).intersection(Window(0, 0, src.width, src.height))
        except rio.errors.WindowError:
            raise ValueError("The selected crop does not intersect the PlanetScope scene.") from None
        if win.width * win.height > 5_000_000:
            raise ValueError("Choose a smaller review area for this local tutorial (at most 5 million pixels).")
        raw = src.read(window=win, masked=True, out_dtype="float32").filled(np.nan)
        reflectance = raw / 10000.0
        flags = udm.read((1, 8), window=win)
        qa = (flags[0] == 1) & (flags[1] == 0) & np.isfinite(reflectance).all(axis=0)
        if not qa.any():
            raise ValueError("The selected area has no clear, usable pixels in this PlanetScope scene.")
        profile = dict(driver="GTiff", count=src.count, width=int(win.width), height=int(win.height),
                       transform=src.window_transform(win), crs=src.crs, dtype="float32",
                       compress="deflate", nodata=-9999.0)
        with TemporaryDirectory(dir=dest) as temp:
            pending_image, pending_mask = Path(temp) / image.name, Path(temp) / clear.name
            with rio.open(pending_image, "w", **profile) as out:
                out.write(np.where(np.isfinite(reflectance), reflectance, -9999.0))
                out.descriptions = BANDS[src.count]
                out.update_tags(source_product=scene_id, units="surface reflectance")
            profile.update(count=1, dtype="uint8", nodata=255)
            with rio.open(pending_mask, "w", **profile) as out:
                out.write(qa.astype("uint8"), 1)
            pending_image.replace(image)
            pending_mask.replace(clear)
    return image, clear, rgb


def check_planet_label_scene(path, scene_id):
    """Reject a GeoJSON exported for another scene before rasterizing."""
    if not Path(path).is_file():
        raise FileNotFoundError(f"Export GeoJSON from the editor first: {path}")
    data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if data.get("source_product") != scene_id or any(
        f.get("properties", {}).get("source_product") != scene_id for f in data.get("features", [])
    ):
        raise ValueError(f"Import and re-export the polygons in the editor for {scene_id}.")
