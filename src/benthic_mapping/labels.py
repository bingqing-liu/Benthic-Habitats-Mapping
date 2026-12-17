"""Shared rasterization of geographic habitat labels."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rasterio as rio
from rasterio.features import bounds, rasterize
from rasterio.warp import transform_geom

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
