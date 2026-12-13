"""Build or reuse a scene-specific reflectance stack and clear mask."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

BANDS = ("B02", "B03", "B04", "B08", "B05", "B06", "B07", "B8A", "B11", "B12")
RGB = (3, 2, 1)


def _write_msi_scene(safe, output, *, bounds):
    """Write the calibrated 10-band stack and SCL mask on the same 10 m grid."""
    import numpy as np
    import rasterio as rio
    from rasterio.enums import Resampling
    from rasterio.transform import Affine
    from rasterio.warp import reproject

    safe, output = Path(safe).resolve(strict=True), Path(output)
    import hypercoast

    ds = hypercoast.read_msi_l2a(safe, BANDS, target_resolution=10, bounds=bounds, backend="legacy")
    transform = Affine(*ds.attrs["transform"])
    profile = dict(driver="GTiff", width=ds.sizes["x"], height=ds.sizes["y"],
                   transform=transform, crs=ds.attrs["crs"], compress="deflate")
    image, clear = output / "s2_reflectance_10band.tif", output / "s2_clear_mask.tif"
    with rio.open(image, "w", **profile, count=len(BANDS), dtype="float32", nodata=np.nan) as dst:
        for i, band in enumerate(BANDS, 1):
            dst.write(ds[band].values, i)
            dst.set_band_description(i, band)
        dst.update_tags(source_product=safe.name, granule=ds.attrs["granule"])
    files = list((safe / "GRANULE" / ds.attrs["granule"] / "IMG_DATA" / "R20m").glob("*_SCL_20m.jp2"))
    if len(files) != 1:
        raise ValueError("Expected one 20 m Scene Classification Layer in the selected granule.")
    scl = np.zeros((profile["height"], profile["width"]), dtype=np.uint8)
    with rio.open(files[0]) as src:
        reproject(rio.band(src, 1), scl, src_transform=src.transform, src_crs=src.crs,
                  dst_transform=transform, dst_crs=profile["crs"],
                  dst_nodata=0, resampling=Resampling.nearest)
    with rio.open(clear, "w", **profile, count=1, dtype="uint8", nodata=255) as dst:
        dst.write(np.isin(scl, (4, 5, 6, 7)).astype("uint8"), 1)
    return image, clear


def prepare_msi_scene(safe, cache, *, bounds):
    """Reuse the same prepared GeoTIFF and clear mask for this product and crop."""
    key = sha256(repr((tuple(bounds), BANDS, 10)).encode()).hexdigest()[:12]
    folder = Path(cache) / (Path(safe).stem + "_" + key)
    image = folder / "s2_reflectance_10band.tif"
    clear = folder / "s2_clear_mask.tif"
    if image.is_file() and clear.is_file():
        return image, clear
    if folder.exists():
        raise FileExistsError(f"Incomplete cache: {folder}. Use a new cache directory.")
    folder.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".msi-prep-", dir=folder.parent) as tmp:
        work = Path(tmp) / "scene"
        work.mkdir()
        _write_msi_scene(safe, work, bounds=bounds)
        try:
            work.rename(folder)
        except OSError:
            if not (image.is_file() and clear.is_file()):
                raise
    return image, clear
