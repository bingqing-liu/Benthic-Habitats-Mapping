"""Launch a local, sensor-independent GeoTIFF polygon annotator."""
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
import webbrowser


def open_geotiff_annotator(
    image, *, rgb_bands=None, scene_date=None, output=None, open_browser=True
):
    """Open a local GeoTIFF editor that exports geographic polygons as GeoJSON.

    rgb_bands are one-based red, green, and blue band indexes.
    No image is uploaded. HTML output is kept on the user's computer.
    """
    import rasterio

    image = Path(image).expanduser().resolve(strict=True)
    with rasterio.open(image) as raster:
        if raster.driver != "GTiff" or not raster.crs or raster.transform.is_identity:
            raise ValueError("Provide a georeferenced GeoTIFF with a CRS and transform.")
        if rgb_bands is not None and (
            len(rgb_bands) != 3 or any(type(b) is not int or not 1 <= b <= raster.count for b in rgb_bands)
        ):
            raise ValueError("Specify three valid, one-based RGB band indexes.")
    fingerprint = sha256(
        repr((image, image.stat().st_mtime_ns, rgb_bands, scene_date)).encode()
    ).hexdigest()[:12]
    page = (Path(output) if output else image.with_name(f"{image.stem}_{fingerprint}_annotator.html")).resolve()
    if page == image or page.suffix.lower() != ".html":
        raise ValueError("The annotation output must be a separate .html file.")
    args = [sys.executable, str(Path(__file__).with_name("_make_annotator.py")), str(image)]
    if rgb_bands is not None:
        args += ["--bands", *map(str, rgb_bands)]
    if scene_date:
        args += ["--date", scene_date]
    if not page.exists():
        subprocess.run(args + ["-o", str(page)], check=True)
    if open_browser:
        webbrowser.open(page.as_uri(), new=2)
    return page
