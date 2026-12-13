# Benthic Habitats Mapping

Notebook workflows for mapping benthic habitats from satellite imagery.

## Sentinel-2 MSI Quick Start

- [Open the Sentinel-2 Level-2A seagrass notebook](book/sentinel-2-benthic-habitat-mapping.ipynb)
- Use an extracted Copernicus SAFE and export geographic polygons from the local editor.

## PlanetScope Quick Start

- [Open the PlanetScope Level-2 seagrass notebook](book/planetscope-benthic-habitat-mapping.ipynb)
- Use the surface reflectance and matching UDM2 GeoTIFFs from an existing Planet order. The notebook does not create orders.

## EMIT Quick Start

**Review draft.** Start with NASA Level-2A surface reflectance. No ACOLITE.

1. Download or open the matching EMIT reflectance and mask NetCDF files.
2. Open the local browser editor, draw habitat polygons, and export GeoJSON.
3. Train from the full set of usable EMIT wavelengths within the review area, then save human and model-generated labels separately.

- [Review the EMIT notebook on GitHub](book/emit-benthic-habitat-mapping.ipynb)

To run locally from a Python 3.11 or newer environment:

```bash
python -m pip install -r requirements.txt
```

The repository includes code only. Imagery, label exports and generated predictions stay local.
