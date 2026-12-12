"""Review implementation of EMIT polygon-to-training-data preparation."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rasterio as rio
from netCDF4 import Dataset
from rasterio.features import bounds, rasterize
from rasterio.transform import Affine
from rasterio.warp import transform_geom
from rasterio.windows import Window, from_bounds
from shapely.geometry import shape

UNKNOWN = 255

def _require_geo(src):
    if src.crs is None or src.transform.is_identity:
        raise ValueError("Use a georeferenced GeoTIFF with a CRS and affine transform.")
    if src.driver != "GTiff":
        raise ValueError("This workflow expects a GeoTIFF.")

@dataclass
class Labels:
    raster: np.ndarray
    polygon_ids: np.ndarray
    group_by_polygon: np.ndarray
    features: dict
    reference: Path
    conflict_pixels: int
    buffer_m: float
    class_names: dict

def _components(boxes, spacing):
    parent=list(range(len(boxes)))
    def root(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]]; i=parent[i]
        return i
    for i,(a,b,c,d) in enumerate(boxes):
        for j,(e,f,g,h) in enumerate(boxes[:i]):
            if np.hypot(max(e-c,a-g,0),max(f-d,b-h,0))<=spacing:
                parent[root(i)]=root(j)
    return np.asarray([root(i) for i in range(len(boxes))])

def rasterize_training_labels(image, polygons, *, scene_date=None, buffer_m=80):
    """Align Polygon/MultiPolygon GeoJSON classes (0–254; 255 is unknown) to a reference GeoTIFF."""
    image=Path(image).resolve(strict=True)
    data=json.loads(Path(polygons).read_text(encoding="utf-8-sig"))
    if data.get("type")!="FeatureCollection" or data.get("coordinate_space") or data.get("crs"):
        raise ValueError("Provide WGS84 geographic GeoJSON from the editor, not pixel JSON or legacy custom-CRS GeoJSON.")
    allfs=data["features"]
    def feature_date(f):
        p=f.get("properties",{})
        a,b=p.get("scene_date"),p.get("date")
        if a and b and a!=b:
            raise ValueError("Conflicting acquisition dates on the same polygon.")
        return a or b
    dates={feature_date(f) for f in allfs}-{None}
    if len(dates)>1 and scene_date is None:
        raise ValueError("Select the image date for a mixed-date export.")
    fs=[f for f in allfs if scene_date is None or feature_date(f) in (scene_date,None)]
    if not fs:
        raise ValueError("No polygons for this scene.")
    if buffer_m<0:
        raise ValueError("The spatial buffer must be nonnegative.")
    with rio.open(image) as src:
        _require_geo(src)
        if src.width*src.height>25_000_000:
            raise ValueError("Crop the GeoTIFF to a local study area before using this in-memory draft.")
        S=src.shape; transform=src.transform; crs=src.crs
    by={}; train=[]; boxes=[]; names={}
    _,_,lon,lat=bounds(fs[0]["geometry"])
    zone=min(60,max(1,int((lon+180)//6)+1))
    metres=f"EPSG:{(32600 if lat>=0 else 32700)+zone}"
    for f in fs:
        g=f.get("geometry") or {}
        prop=f.get("properties",{})
        c=prop.get("class_code")
        if type(c) is not int or not 0<=c<=UNKNOWN or g.get("type") not in ("Polygon","MultiPolygon"):
            raise ValueError("Each feature needs a polygon and an integer class code 0–255.")
        name=prop.get("class_name") or {0:"non_seagrass",1:"seagrass",UNKNOWN:"unknown"}.get(c,f"class_{c}")
        if c in names and names[c].casefold()!=name.casefold():
            raise ValueError(f"Class code {c} has inconsistent names.")
        names[c]=name
        gg=transform_geom("EPSG:4326",crs,g)
        by.setdefault(c,[]).append((gg,1))
        if c!=UNKNOWN:
            train.append((gg,len(train)+1))
            boxes.append(bounds(transform_geom("EPSG:4326",metres,g)))
    if not train:
        raise ValueError("Draw at least two confirmed training classes.")
    y=np.full(S,UNKNOWN,np.uint8)
    conflict=np.zeros(S,bool)
    for c,shapes in by.items():
        if c==UNKNOWN: continue
        m=rasterize(shapes,out_shape=S,transform=transform,dtype="uint8").astype(bool)
        conflict |= m & (y!=UNKNOWN) & (y!=c)
        y[m]=c
    y[conflict]=UNKNOWN
    if UNKNOWN in by:
        unsure=rasterize(by[UNKNOWN],out_shape=S,transform=transform,dtype="uint8").astype(bool)
        y[unsure]=UNKNOWN
    ids=rasterize(train,out_shape=S,transform=transform,dtype="int32")
    ids[y==UNKNOWN]=0
    return Labels(y,ids,_components(boxes,buffer_m),{"type":"FeatureCollection","features":fs},image,int(conflict.sum()),buffer_m,names)


def _prepare_spectra(source, mask, polygons, output, *, scene_date, pad):
    """Use all good native wavelengths on a declared WGS84 window around annotations."""
    features=json.loads(Path(polygons).read_bytes())['features']
    if not features or any((f['properties'].get('scene_date') or f['properties'].get('date'))!=scene_date for f in features):
        raise ValueError('Select a GeoJSON exported from the selected EMIT scene date.')
    bb=np.array([shape(f['geometry']).bounds for f in features])
    bounds=(bb[:,0].min()-pad,bb[:,1].min()-pad,bb[:,2].max()+pad,bb[:,3].max()+pad)
    output=Path(output)
    spectra=output/'emit_good_wavelengths.tif'; clear=output/'emit_clear_pixels.tif'
    with Dataset(source) as r, Dataset(mask) as m:
        affine=Affine.from_gdal(*r.geotransform)
        loc=r.groups['location']
        gx=loc['glt_x']; gy=loc['glt_y']
        full=Window(0,0,gx.shape[1],gx.shape[0])
        w=from_bounds(*bounds,transform=affine).round_offsets().round_lengths().intersection(full)
        sl=w.toslices()
        nrow,ncol=map(int,(w.height,w.width))
        par=r.groups['sensor_band_parameters']
        good=np.flatnonzero(np.asarray(par['good_wavelengths'][:])==1)
        wl=np.asarray(par['wavelengths'][:])[good]
        if len(good)*nrow*ncol>100_000_000:
            raise ValueError('The selected area is too large for this local baseline. Reduce padding or use a smaller review area.')
        x,y=[np.ma.filled(a[sl],0).astype(int)-1 for a in (gx,gy)]
        keep=(x>=0)&(y>=0)
        if not keep.any(): raise ValueError('No EMIT observation in this area.')
        x0,x1=x[keep].min(),x[keep].max()+1
        y0,y1=y[keep].min(),y[keep].max()+1
        xi=x[keep]-x0; yi=y[keep]-y0
        t=rio.windows.transform(w,affine)
        common=dict(driver='GTiff',width=ncol,height=nrow,crs='EPSG:4326',transform=t,compress='deflate')
        flag_names=[str(s) for s in m.groups['sensor_band_parameters']['mask_bands'][:]]
        flags=[flag_names.index(s) for s in ('Cloud Flag','Cirrus Flag','Dilated Cloud Flag','SpecTf-Cloud Flag')]
        qa=m['mask'][y0:y1,x0:x1,:]
        qa=np.ma.filled(qa,255)
        quality=np.zeros((nrow,ncol),dtype='uint8')
        quality[keep]=(qa[yi,xi][:,flags]==0).all(axis=1)
        with rio.open(clear,'w',**common,count=1,dtype='uint8',nodata=255) as out: out.write(quality,1)
        finite=np.ones((nrow,ncol),dtype=bool)
        with rio.open(spectra,'w',**common,count=len(good),dtype='float32',nodata=-9999) as out:
            for i,k in enumerate(good,1):
                band=np.ma.filled(r['reflectance'][y0:y1,x0:x1,int(k)],-9999).astype('float32')
                a=np.full((nrow,ncol),-9999,np.float32)
                a[keep]=band[yi,xi]
                finite &= np.isfinite(a) & (a != -9999)
                out.write(a,i);out.set_band_description(i,f'{wl[i-1]:.3f} nm')
    rgb=tuple(int(np.argmin(abs(wl-target)))+1 for target in (650,550,470))
    return spectra,clear,rgb,finite & (quality == 1)

@dataclass
class EMITTrainingData:
    spectra: Path
    clear_mask: Path
    rgb_bands: tuple
    labels: Labels
    class_counts: dict


def prepare_emit_training_data(source, mask, polygons, output, *, scene_date, pad=0.05):
    """Align exported polygons and good EMIT L2A wavelengths on the native GLT grid.

    The output directory must not exist. Counts exclude invalid spectra, cloud
    flags, overlapping classes, and unmarked pixels; they are before sampling.
    This function prepares data only; it does not fit a model.
    """
    if not np.isfinite(pad) or pad < 0:
        raise ValueError("Padding must be finite and nonnegative.")
    if not scene_date:
        raise ValueError("Supply the EMIT acquisition date.")
    features = json.loads(Path(polygons).read_text(encoding="utf-8-sig"))
    if features.get("type") != "FeatureCollection" or features.get("coordinate_space") or features.get("crs"):
        raise ValueError("Provide WGS84 geographic GeoJSON from the editor.")
    classes = {f.get("properties", {}).get("class_code") for f in features.get("features", [])}
    if any(type(c) is not int or not 0 <= c <= 255 for c in classes):
        raise ValueError("Every polygon needs an integer class code between 0 and 255.")
    classes.discard(UNKNOWN)
    if len(classes) < 2:
        raise ValueError("Draw a second confirmed class, then export again. Unmarked pixels stay unknown.")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    spectra, clear, rgb, valid = _prepare_spectra(
        source, mask, polygons, output, scene_date=scene_date, pad=pad,
    )
    labels = rasterize_training_labels(spectra, polygons, scene_date=scene_date)
    usable = valid & (labels.polygon_ids > 0)
    counts = {c: int(np.count_nonzero(usable & (labels.raster == c))) for c in sorted(classes)}
    if not all(counts.values()):
        missing = ", ".join(labels.class_names.get(c, str(c)) for c, n in counts.items() if not n)
        raise ValueError(f"No usable clear spectra for: {missing}. Check the labels and cloud mask.")
    return EMITTrainingData(spectra, clear, rgb, labels,
                            {labels.class_names[c]: n for c, n in counts.items()})
