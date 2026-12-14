"""Write GeoTIFFs from a HyperCoast PlanetScope scene for the notebook."""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import rasterio
from rasterio.transform import Affine


def save_planetscope_geotiffs(scene, out_dir, scene_id):
    """Save full-spectrum reflectance and the separate clear-pixel mask."""
    data = scene.reflectance.values
    clear = scene.clear.values & np.isfinite(data).all(axis=0)
    if data.shape[0] != 8 or not clear.any():
        raise ValueError("Expected eight bands and at least one usable pixel.")
    directory = Path(out_dir) / "planetscope" / scene_id
    directory.mkdir(parents=True, exist_ok=True)
    image = directory / f"{scene_id}_sr.tif"
    mask = directory / f"{scene_id}_clear.tif"
    profile = dict(
        driver="GTiff", count=8, width=data.shape[2], height=data.shape[1],
        crs=scene.attrs["crs"], transform=Affine(*scene.attrs["transform"]),
        compress="deflate", dtype="float32", nodata=-9999.0,
    )
    with TemporaryDirectory(dir=directory) as staging:
        staged_image, staged_mask = Path(staging) / image.name, Path(staging) / mask.name
        with rasterio.open(staged_image, "w", **profile) as dst:
            dst.write(np.where(np.isfinite(data), data, -9999.0))
            dst.descriptions = tuple(str(b) for b in scene.band.values)
            dst.update_tags(source_product=scene_id, units="surface reflectance")
        profile.update(count=1, dtype="uint8", nodata=255)
        with rasterio.open(staged_mask, "w", **profile) as dst:
            dst.write(clear.astype("uint8"), 1)
        staged_image.replace(image)
        staged_mask.replace(mask)
    return image, mask
