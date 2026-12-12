"""Build an offline polygon annotator from one local image."""
import argparse
import base64
import hashlib
import html
import io
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

def geogrid(crs, affine, source_w, source_h):
    from rasterio.warp import transform

    def points(uv):
        xy = [affine * (u * source_w, v * source_h) for u, v in uv]
        x, y = transform(crs, "EPSG:4326", *zip(*xy))
        return list(zip(x,y))

    for n in (16, 32, 64, 128):
        g = points((i/n,j/n) for j in range(n+1) for i in range(n+1))
        grid = [g[j*(n+1):(j+1)*(n+1)] for j in range(n+1)]
        samples=[(i,j,f,h) for i in range(n) for j in range(n)
                 for f,h in ((.5,.5),(.25,.75),(.75,.25))]
        control=points(((i+f)/n,(j+h)/n) for i,j,f,h in samples)
        errors=[]
        for (i,j,f,h), true in zip(samples,control):
            v = [(1-h)*((1-f)*grid[j][i][k]+f*grid[j][i+1][k])+
                 h*((1-f)*grid[j+1][i][k]+f*grid[j+1][i+1][k]) for k in (0,1)]
            errors.append(math.hypot((true[0]-v[0])*111320*math.cos(math.radians(true[1])),
                                     (true[1]-v[1])*111320))
        error=max(errors)
        if math.isfinite(error) and error < .15:
            return n, grid, error
    raise ValueError("This image is too wide or crosses the dateline; crop it to a local area first.")

def read_image(p, bands, max_size):
    scale = lambda w,h:min(1,max_size/max(w,h))
    if p.suffix.lower() in (".tif",".tiff"):
        import rasterio
        from rasterio.enums import Resampling
        with rasterio.open(p) as d:
            w,h=d.width,d.height
            s=scale(w,h); W,H=max(1,round(w*s)),max(1,round(h*s))
            if bands is None:
                names=[c.name for c in d.colorinterp]
                if all(x in names for x in ("red","green","blue")):
                    bands=[names.index(x)+1 for x in ("red","green","blue")]
                elif d.count==1:
                    bands=[1,1,1]
                elif d.count==3:
                    bands=[1,2,3]
                else:
                    raise ValueError("For a multiband image supply its 1-based red, green and blue indexes with --bands.")
            if max(bands)>d.count or min(bands)<1: raise ValueError("Band index outside the raster.")
            a=d.read(bands, out_shape=(3,H,W), masked=True, resampling=Resampling.nearest)
            if a.dtype==np.uint8:
                rgb=a.filled(0)
            else:
                rgb=np.zeros(a.shape,dtype=np.uint8)
                for i, channel in enumerate(a):
                    v=channel.compressed().astype(float); v=v[np.isfinite(v)]
                    if v.size:
                        lo,hi=np.percentile(v,(2,98))
                        if hi>lo:
                            rgb[i]=np.nan_to_num(np.clip((channel.astype(float).filled(np.nan)-lo)/(hi-lo),0,1)*255).astype(np.uint8)
            im=Image.fromarray(np.moveaxis(rgb,0,-1))
            n,g,error=geogrid(d.crs,d.transform,w,h) if d.crs is not None and not d.transform.is_identity else (0,None,None)
            return im,w,h,n,g,error
    if bands: raise ValueError("--bands is only used with GeoTIFF.")
    with Image.open(p) as d:
        w,h=d.size
        im=d.convert("RGB")
        im.thumbnail((max_size,max_size),Image.Resampling.LANCZOS)
    return im,w,h,0,None,None

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("image",type=Path)
    p.add_argument("--bands",nargs=3,type=int,metavar=("RED","GREEN","BLUE"))
    p.add_argument("--date",help="Optional acquisition date (YYYY-MM-DD).")
    p.add_argument("--max-size",type=int,default=3600,help="Max display pixels per side; exports preserve original pixel coordinates.")
    p.add_argument("-o","--output",type=Path)
    a=p.parse_args()
    if a.max_size<64: p.error("--max-size must be at least 64")
    try: im,w,h,n,g,err=read_image(a.image,a.bands,a.max_size)
    except (ValueError,OSError) as e:p.error(str(e))
    buf=io.BytesIO();im.save(buf,format="PNG")
    src=buf.getvalue()
    item={"name":a.image.name,"date":a.date,"sx":0,"sy":0,"w":im.width,"h":im.height,"pixelScale":[w/im.width,h/im.height],"n":n,"g":g,"url":"data:image/png;base64,"+base64.b64encode(src).decode()}
    payload=json.dumps({"scene":item},separators=(",",":"),allow_nan=False).replace("<","\\u003c")
    output=a.output or a.image.with_name(a.image.stem+"_annotator.html")
    page=Path(__file__).with_name("annotator_template.html").read_text(encoding="utf-8")
    page=(page.replace("__SUBTITLE__", "Local-only · "+html.escape(a.image.name)+" · "+("Geographic GeoJSON" if g else "Pixel labels only; no geographic coordinates"))
          .replace("__OPTIONS__",'<option value="scene">'+html.escape(a.date or a.image.name)+'</option>')
          .replace("__KEY__",hashlib.sha256(src+payload.encode()).hexdigest()[:20])
          .replace("__DATA__",payload))
    with output.open("x",encoding="utf-8") as f:f.write(page)
    print(output.resolve())
    print(("WGS84 GeoJSON export; projection interpolation check < %.3f m (not sensor accuracy)."%max(err,.001)) if g else "No georeferencing: exports JSON in original image pixels.")

if __name__=="__main__":main()
