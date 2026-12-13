"""Download the matching EMIT Level-2A scene files if needed."""

from pathlib import Path

import hypercoast


def download_emit_scene(source, mask, output):
    """Return local reflectance and mask paths, downloading only missing files."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    downloads = output / "downloads"
    result = []
    for file, kind, version in (
        (Path(source), "EMITL2ARFL", "002"),
        (Path(mask), "EMITL2AMASK", "003"),
    ):
        if file.is_file():
            result.append(file)
            continue

        matches = sorted(downloads.glob(f"{file.stem}*.nc"))
        if not matches:
            downloads.mkdir(exist_ok=True)
            granules = hypercoast.search_emit(
                short_name=kind, version=version, granule_name=f"{file.stem}*"
            )
            if len(granules) != 1:
                raise ValueError(f"Expected exactly one NASA granule for {file.stem}.")
            hypercoast.download_emit(granules, out_dir=str(downloads))
            matches = sorted(downloads.glob(f"{file.stem}*.nc"))
        if len(matches) != 1:
            raise FileNotFoundError(f"Expected exactly one local NetCDF for {file.stem}.")
        result.append(matches[0])
    return tuple(result)
