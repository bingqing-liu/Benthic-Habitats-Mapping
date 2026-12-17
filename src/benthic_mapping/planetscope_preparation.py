"""Prepare native-grid PlanetScope surface reflectance for annotation."""

from pathlib import Path

import numpy as np
import rasterio as rio
from rasterio.warp import transform_bounds
from rasterio.windows import Window, from_bounds

BANDS = ("coastal_blue", "blue", "green_i", "green", "yellow", "red", "rededge", "nir")
RGB = (6, 4, 2)


def prepare_planetscope_scene(image, output, *, bounds=None, udm2=None):
    """Copy a native 8-band SR window and an aligned 1=usable training mask.

    Bounds are longitude/latitude (west, south, east, north). A supplied UDM2
    must be from the same scene and grid. No reflectance resampling is done.
    """
    output = Path(output)
    with rio.open(image) as src:
        if src.driver != "GTiff" or src.count != len(BANDS) or not src.crs:
            raise ValueError("Choose a georeferenced PlanetScope 8-band SR GeoTIFF.")
        if udm2 is not None and Path(image).resolve() == Path(udm2).resolve():
            raise ValueError("The reflectance image and UDM2 must be separate files.")
        win = Window(0, 0, src.width, src.height)
        if bounds is not None:
            west, south, east, north = bounds
            if not (-180 <= west < east <= 180 and -90 <= south < north <= 90):
                raise ValueError("Use west, south, east, north in longitude/latitude.")
            extent = transform_bounds("EPSG:4326", src.crs, *bounds)
            win = from_bounds(*extent, transform=src.transform)
            win = win.round_offsets().round_lengths().intersection(
                Window(0, 0, src.width, src.height)
            )
        if not (0 < win.width * win.height <= 4_000_000):
            raise ValueError("Set bounds to a smaller study area (up to 4 million pixels).")
        data = src.read(window=win, masked=True)
        usable = (~np.ma.getmaskarray(data)).all(axis=0) & np.isfinite(data.data).all(axis=0)
        if not usable.any():
            raise ValueError("No valid surface reflectance in the selected area.")
        if udm2 is not None:
            with rio.open(udm2) as mask:
                if (mask.count != 8 or (mask.shape, mask.transform, mask.crs)
                        != (src.shape, src.transform, src.crs)):
                    raise ValueError("Provide the matching 8-band UDM2 on the same grid.")
                clear, unusable = mask.read((1, 8), window=win, masked=True).filled(255)
                usable &= (clear == 1) & (unusable == 0)
        profile = dict(
            driver="GTiff", width=int(win.width), height=int(win.height),
            crs=src.crs, transform=src.window_transform(win), compress="deflate",
        )
        nodata = src.nodata if src.nodata is not None else 0
        output.mkdir(parents=True, exist_ok=False)
        cropped = output / "planetscope_8band_sr.tif"
        with rio.open(cropped, "w", count=8, dtype=data.dtype, nodata=nodata, **profile) as dst:
            dst.write(data.filled(nodata))
            dst.descriptions = BANDS
        valid = output / "usable_pixels.tif"
        with rio.open(valid, "w", count=1, dtype="uint8", **profile) as dst:
            dst.write(usable.astype("uint8"), 1)
    return cropped, valid


def save_planetscope_training_labels(crop, labels, output):
    """Save manual labels on the native grid, excluding only unobserved pixels."""
    output = Path(output)
    with rio.open(crop) as src:
        valid = src.dataset_mask() > 0
        profile = src.profile
    labels.raster[~valid] = 255
    labels.polygon_ids[~valid] = 0
    profile.update(count=1, dtype="uint8", nodata=255)
    with rio.open(output, "w", **profile) as dst:
        dst.write(labels.raster, 1)
    return output
