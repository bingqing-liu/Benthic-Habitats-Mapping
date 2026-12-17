# Benthic Habitat Mapping

<img src="assets/seagrass-banner.png" width="850" alt="Seagrass bed photographed from the waterline">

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

Automated seagrass mapping starts with enough reliable labels to represent the habitats and conditions students will encounter. The Sentinel-2 MSI and EMIT notebooks show how to draw georeferenced polygons, export them as GeoJSON, and turn them into raster labels aligned with the imagery for model training. Leave uncertain and unmarked areas unknown.

<a name="sentinel-2-msi-quick-start"></a>

### Sentinel-2 MSI

Start with Sentinel-2 MSI Level-2A surface reflectance from an extracted Copernicus SAFE. In the local editor, use the RGB view to outline recognizable seagrass and other habitats, then export the polygons and rasterize them on the 10 m imagery grid. The notebook uses all ten 10 m and 20 m reflectance bands for training and keeps the manual labels separate from model predictions.

[Sentinel 2-MSI Seagrass Labels](book/sentinel-2-benthic-habitat-mapping.ipynb)

![Sentinel-2 MSI RGB and candidate seagrass overlay for Apalachicola Bay and St. George Sound](assets/sentinel-2-msi-seagrass-comparison.png)

<a name="emit-quick-start"></a>

### EMIT

Start with NASA EMIT Level-2A surface reflectance and its matching quality mask. In the local editor, draw habitat polygons on the RGB image and export them as GeoJSON. The notebook turns those polygons into raster labels on the EMIT grid and uses the usable hyperspectral bands for training. Manual labels and model predictions are saved separately.

[EMIT Seagrass Labels](book/emit-benthic-habitat-mapping.ipynb)

![Side-by-side EMIT RGB and model-predicted seagrass in Apalachicola Bay and St. George Sound, February 1, 2025](assets/emit-seagrass-comparison.png)

### PlanetScope

Start with an authorized PlanetScope 8-band surface-reflectance GeoTIFF. Draw habitat polygons in the RGB editor, export them as GeoJSON, and create raster labels on the PlanetScope image grid. The notebook can use a matching UDM2 quality mask, and keeps any model predictions separate from the manual labels.

[PlanetScope Seagrass Labels](book/planetscope-benthic-habitat-mapping.ipynb)

### Run the annotation and training notebooks locally

From the repository root, in a Python 3.11 or newer environment:

```bash
python -m pip install -r requirements.txt
python -m pip install -e .
```

The two paired-scene notebooks use HyperCoast directly and do not require the local workflow package. Follow their setup cells on GitHub or Colab.

### Repository layout

- [book/](book/): the notebooks and their saved outputs.
- [src/benthic_mapping/](src/benthic_mapping/): the local polygon editor, shared label rasterization and training functions, and sensor-specific preparation modules for EMIT, Sentinel-2 MSI, and PlanetScope.

Source imagery, exported labels, and generated predictions stay local.

## Multi-Sensor Data Fusion

This notebook combines EMIT hyperspectral reflectance with the finer spatial detail of Sentinel-2 MSI. It starts with an aligned pair of GeoTIFFs, runs a pretrained fusion model, and exports a georeferenced 51-band reflectance image on a 20 m grid. The fused image is an input for downstream habitat mapping, not a seagrass classification.

[EMIT × Sentinel-2 MSI Fusion](https://github.com/bingqing-liu/EMIT-Sentinel2-Fusion/blob/main/EMIT-Sentinel2-Fusion.ipynb) · [Open in Colab](https://colab.research.google.com/github/bingqing-liu/EMIT-Sentinel2-Fusion/blob/main/EMIT-Sentinel2-Fusion.ipynb)
