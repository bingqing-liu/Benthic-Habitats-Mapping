"""File and map helpers; model fitting is handled by HyperCoast."""
import json
from pathlib import Path

import joblib
import numpy as np
import rasterio as rio

UNKNOWN = 255


def save_training_inputs(labels, folder, scene_id):
    """Save named manual inputs, separately from the new prediction path."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    manual = folder / f"{scene_id}_raster_labels.tif"
    candidate = folder / f"{scene_id}_candidate_raster_labels.tif"
    with rio.open(labels.reference) as src:
        grid = dict(width=src.width, height=src.height, crs=src.crs, transform=src.transform)
    with rio.open(manual, "w", driver="GTiff", count=1, dtype="uint8",
                  nodata=UNKNOWN, compress="deflate", **grid) as dst:
        dst.write(labels.raster, 1)
        dst.update_tags(meaning="Manual labels; 255 is unknown.")
    (folder / f"{scene_id}_polygon_labels.geojson").write_text(
        json.dumps(labels.features, indent=2), encoding="utf-8",
    )
    return manual, candidate


def save_training_review(image, labels, fit, rgb_bands):
    """Save the score raster and visual review without fitting another model."""
    model = fit["model"]
    folder = Path(fit["path"]).parent
    with rio.open(fit["path"]) as src:
        candidates = src.read(1)
        profile = src.profile.copy()
    with rio.open(image) as src:
        values = src.read(masked=True, out_dtype="float32").filled(np.nan)
        features = values.reshape(src.count, -1).T
        bands = [name or f"Band {i}" for i, name in enumerate(src.descriptions, 1)]
    use = np.flatnonzero(candidates.ravel() != UNKNOWN)
    scores = np.full(candidates.shape, np.nan, dtype=np.float32)
    grass = np.flatnonzero(model.classes_ == 1)
    for offset in range(0, len(use), 100_000):
        ix = use[offset:offset + 100_000]
        proba = model.predict_proba(features[ix])
        scores.ravel()[ix] = proba[:, grass[0]] if grass.size else proba.max(axis=1)
    profile.update(dtype="float32", nodata=-9999)
    with rio.open(folder / "candidate_scores.tif", "w", **profile) as dst:
        dst.write(np.where(np.isfinite(scores), scores, -9999), 1)
        dst.update_tags(meaning="Uncalibrated model score; not field-confirmed.")
    report = {
        "model": fit["classifier"],
        "training_pixels": fit["training_pixels"],
        "prediction_pixels": int(use.size),
        "bands": bands,
        "training_classes": {int(c): labels.class_names.get(int(c), str(c)) for c in model.classes_},
        "group_scores": fit["group_scores"],
        "score_meaning": "uncalibrated seagrass score" if grass.size else "highest class score",
        "validation_status": "Candidate predictions, not independent field validation.",
    }
    (folder / "model_review.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    joblib.dump({"model": model, "report": report}, folder / "fitted_model.joblib", compress=3)
    figure = plot_seagrass_review(image, labels, {
        "report": report, "score": scores, "candidates": candidates,
    }, rgb_bands)
    figure.savefig(folder / "review.png", dpi=140, bbox_inches="tight")
    return figure


def plot_seagrass_review(image,labels,run,rgb_bands):
    """Show RGB/train labels, model score, and candidate mask side by side."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    with rio.open(image) as src:
        z=np.moveaxis(src.read(rgb_bands,masked=True).astype("float32").filled(np.nan),0,-1)
    rgb=np.zeros_like(z)
    for b in range(3):
        v=z[:,:,b];q=v[np.isfinite(v)]
        if q.size:
            lo,hi=np.percentile(q,[2,98]);rgb[:,:,b]=np.nan_to_num(np.clip((v-lo)/max(hi-lo,1e-9),0,1))
    fig,ax=plt.subplots(1,3,figsize=(14,5),layout="constrained")
    for a in ax:
        a.imshow(rgb);a.set_axis_off()
    from matplotlib.patches import Patch
    colors={0:"#69c5ff",1:"#ff6a64"};palette=["#c0a1ff","#68e8a7","#ffa65c","#ff95c9","#aad86d","#efcc65","#74e5e0","#9db6ff"]
    colors.update({i:palette[(i-2)%len(palette)] for i in range(2,255)})
    cmap=ListedColormap([colors[i] for i in range(255)])
    ax[0].imshow(np.ma.masked_equal(labels.raster,UNKNOWN),cmap=cmap,vmin=0,vmax=254,alpha=.72)
    score=ax[1].imshow(np.ma.masked_invalid(run["score"]),cmap="viridis",vmin=0,vmax=1,alpha=.8)
    cand=run["candidates"]
    hide=(cand==UNKNOWN)|(cand==0) if set(run["report"]["training_classes"])=={0,1} else (cand==UNKNOWN)
    ax[2].imshow(np.ma.masked_where(hide,cand),cmap=cmap,vmin=0,vmax=254,alpha=.8)
    for a,t in zip(ax,["Your training classes","Model score","Candidate classes | review first"]):
        a.set_title(t,fontsize=9)
    ax[0].legend(handles=[Patch(color=colors[i],label=n) for i,n in labels.class_names.items() if i<255],fontsize=6,loc="lower left")
    fig.colorbar(score,ax=ax[1],orientation="horizontal",fraction=.045,label=run["report"]["score_meaning"])
    plt.close(fig)
    return fig
