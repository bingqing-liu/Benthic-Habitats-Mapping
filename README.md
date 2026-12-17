# Benthic Habitat Mapping

<img src="seagrass-banner.png" width="850" alt="Seagrass bed photographed from the waterline">

This repository provides Jupyter notebooks for high-resolution benthic habitat mapping, with a focus on seagrass ecosystems. The workflows use hyperspectral and multispectral satellite imagery from **EMIT (60 m), Sentinel-2 MSI (10–20 m), and PlanetScope (3 m)**.

The goal is to make seagrass and other benthic habitat mapping accessible, reproducible, and interactive across diverse coastal environments.

The notebooks and workflows in development cover:

- **Data Acquisition**: Search for and download satellite observations that overlap in space and time.
- **Data Visualization**: Explore interactive maps and spectra, and compare imagery across sensors.
- **Training Label Preparation**: Draw georeferenced annotations and create reference labels.
- **Multi-Sensor Data Fusion**: Combine hyperspectral imagery with higher-spatial-resolution multispectral imagery to retain spectral detail at finer spatial scales.
- **Foundation Model–Enabled Seagrass Mapping**: Develop and evaluate foundation models and downstream classification and segmentation methods for seagrass and other benthic habitats.

This repository is under active development. New notebooks, datasets, and examples will be added as the workflows evolve.

## Data Search, Preparation, and Visualization

Satellite observations often involve a trade-off between spatial and spectral resolution. EMIT measures many narrow wavelength bands at 60 m, while Sentinel-2 MSI and PlanetScope provide finer spatial detail with fewer bands. Pairing scenes that overlap in space and are acquired close in time gives us the inputs for data fusion: combining spectral information that can help distinguish seagrass from other habitats with finer imagery that can help delineate bed boundaries.

These two notebooks show how to search for, download, and visualize paired surface-reflectance scenes:

- [EMIT × Sentinel-2 MSI](book/match-emit-sentinel-2-scenes.ipynb): Find Level-2A scenes acquired within 24 hours of each other, preview the matches, and compare a selected pair with aligned RGB and interactive spectral maps. [Open in Colab](https://colab.research.google.com/github/bingqing-liu/Benthic-Habitats-Mapping/blob/main/book/match-emit-sentinel-2-scenes.ipynb)
- [Sentinel-2 MSI × PlanetScope](book/match-sentinel-2-planetscope-scenes.ipynb): Find same-day pairs, compare RGB imagery, and screen their shared coverage for clouds and sunglint. Downloading PlanetScope imagery requires authorized Planet access. [Open in Colab](https://colab.research.google.com/github/bingqing-liu/Benthic-Habitats-Mapping/blob/main/book/match-sentinel-2-planetscope-scenes.ipynb)

## Prepare Seagrass Labels

Start with reliable manual labels for seagrass and other known habitats. Draw georeferenced polygons, export them as GeoJSON, and rasterize them on the same grid as the source imagery. Leave uncertain and unmarked areas unknown rather than labeling them as non-seagrass. Keep the manual labels separate from model-generated predictions.

The same labeling workflow is planned for PlanetScope; a PlanetScope labeling notebook is not available yet.

<a name="sentinel-2-msi-quick-start"></a>

### Sentinel-2 MSI

![Sentinel-2 MSI RGB and candidate seagrass overlay for Apalachicola Bay and St. George Sound](sentinel-2-msi-seagrass-comparison.png)

- [Open the Sentinel-2 MSI Level-2A seagrass notebook](book/sentinel-2-benthic-habitat-mapping.ipynb)
- Use an extracted Copernicus SAFE and export geographic polygons from the local editor.

<a name="emit-quick-start"></a>

### EMIT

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
