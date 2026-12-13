"""Shared supervised habitat mapping used by both sensor notebooks."""
# Model and output routines (run as-is).
import joblib
import numpy as np
import rasterio as rio
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score, balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold

UNKNOWN = 255

def _mask(path,src):
    if path is None:
        return np.ones(src.shape,bool)
    with rio.open(path) as m:
        if m.count!=1 or (m.shape,m.transform,m.crs)!=(src.shape,src.transform,src.crs):
            raise ValueError("Use a single-band mask aligned to the feature stack (1 means usable, 0 or nodata means excluded).")
        return m.read(1,masked=True).filled(0)==1

def train_seagrass(image, labels, *, valid_mask=None, prediction_mask=None, threshold=.5, sample_cap=1200, seed=42, class_map=None):
    """Compare four baselines on identical grouped holdouts; default to RF when needed."""
    image=Path(image).resolve(strict=True)
    if image!=labels.reference:
        raise ValueError("Rasterize labels on the same GeoTIFF used for training.")
    if not 0<threshold<1 or sample_cap<5:
        raise ValueError("Set threshold between 0 and 1 and sample_cap >= 5.")
    with rio.open(image) as src:
        if src.count*src.width*src.height>100_000_000:
            raise ValueError("Crop the feature stack to a smaller area for this draft.")
        features=np.moveaxis(src.read(masked=True).astype("float32").filled(np.nan),0,-1)
        clear=_mask(valid_mask,src)&np.isfinite(features).all(axis=2)
        domain=clear&_mask(prediction_mask,src)
        bands=[name or f"Band {i}" for i,name in enumerate(src.descriptions,1)]
    rng=np.random.default_rng(seed)
    entries=[]
    flatids=labels.polygon_ids.ravel()
    for i,group in enumerate(labels.group_by_polygon,1):
        x=np.flatnonzero((flatids==i)&clear.ravel())
        if x.size:
            if x.size>sample_cap:
                x=rng.choice(x,sample_cap,replace=False)
            entries.append((x,int(group)))
    if not entries:
        raise ValueError("The polygons do not cover any eligible image pixels.")
    idx=np.concatenate([x for x,g in entries])
    groups=np.concatenate([np.full(len(x),g) for x,g in entries])
    X=features.reshape(-1,len(bands))[idx]
    targets=labels.raster.copy()
    mapping=class_map or {}
    if any(type(k) is not int or type(v) is not int or not (0<=k<255 and 0<=v<255)
           for k,v in mapping.items()):
        raise ValueError("class_map must map confirmed integer classes 0–254 to classes 0–254.")
    for old,new in mapping.items():
        targets[labels.raster==old]=new
    y=targets.ravel()[idx]
    codes=np.unique(y)
    if len(codes)<2:
        raise ValueError("Need usable pixels from at least two training classes.")
    binary=set(codes)=={0,1}
    target_names={int(c):labels.class_names.get(int(c),f"class_{int(c)}") for c in codes}
    factories={
      "random_forest":lambda:RandomForestClassifier(n_estimators=140,min_samples_leaf=6,random_state=seed,class_weight="balanced",n_jobs=4),
      "logistic_regression":lambda:make_pipeline(StandardScaler(),LogisticRegression(max_iter=500,class_weight="balanced",random_state=seed)),
      "gradient_boosting":lambda:HistGradientBoostingClassifier(max_iter=120,min_samples_leaf=12,class_weight="balanced",random_state=seed),
      "extra_trees":lambda:ExtraTreesClassifier(n_estimators=140,min_samples_leaf=6,random_state=seed,class_weight="balanced",n_jobs=4),
    }
    folds=[]
    n=min(3,*(len(np.unique(groups[y==v])) for v in codes))
    if n>=2:
        for tr,te in StratifiedGroupKFold(n_splits=n,shuffle=True,random_state=seed).split(X,y,groups):
            assert not set(groups[tr])&set(groups[te])
            if np.array_equal(np.unique(y[tr]),codes) and np.array_equal(np.unique(y[te]),codes):
                folds.append((tr,te))
    results={}
    if len(folds)>=2:
        for name,make in factories.items():
            tests=[]
            for tr,te in folds:
                prob=make().fit(X[tr],y[tr]).predict_proba(X[te])
                if binary:
                    ap=average_precision_score(y[te],prob[:,1])
                    predicted=(prob[:,1]>=threshold).astype(np.uint8)
                else:
                    ap=np.mean([average_precision_score(y[te]==v,prob[:,i]) for i,v in enumerate(codes)])
                    predicted=codes[np.argmax(prob,axis=1)]
                tests.append({"average_precision":float(ap),
                              "balanced_accuracy":float(balanced_accuracy_score(y[te],predicted)),
                              "test_pixels":int(len(te))})
            results[name]={"folds":tests,"mean_average_precision":float(np.mean([z["average_precision"] for z in tests])),
                           "mean_balanced_accuracy":float(np.mean([z["balanced_accuracy"] for z in tests]))}
        chosen=max(results,key=lambda k:(results[k]["mean_average_precision"],results[k]["mean_balanced_accuracy"]))
        selection="Highest mean average precision on the identical polygon-group folds. Same-scene check, not field accuracy."
    else:
        chosen="random_forest"; selection="Too few usable spatial folds to select a winner; random forest is the baseline only."
    model=factories[chosen]().fit(X,y)
    scores=np.full(domain.shape,np.nan,np.float32)
    candidates=np.full(domain.shape,UNKNOWN,np.uint8)
    indexes=np.flatnonzero(domain)
    if not indexes.size:
        raise ValueError("No usable prediction pixels in the requested mask.")
    cube=features.reshape(-1,len(bands))
    grass=np.flatnonzero(codes==1)
    for i in range(0,len(indexes),100_000):
        q=indexes[i:i+100_000]
        prob=model.predict_proba(cube[q])
        conf=prob.max(axis=1)
        scores.ravel()[q]=prob[:,grass[0]] if grass.size else conf
        if binary:
            candidates.ravel()[q]=(prob[:,1]>=threshold).astype(np.uint8)
        else:
            candidates.ravel()[q]=np.where(conf>=threshold,codes[prob.argmax(axis=1)],UNKNOWN)
    report={"model":chosen,"selection":selection,"heldout_folds":len(folds),"comparison":results,
            "threshold":float(threshold),"spatial_buffer_m":float(labels.buffer_m),"bands":bands,
            "training_pixels":{str(int(i)):int((y==i).sum()) for i in codes},"prediction_pixels":int(domain.sum()),
            "conflict_pixels_ignored":labels.conflict_pixels,"label_classes":labels.class_names,
            "training_classes":target_names,"class_map":mapping,
            "average_precision_metric":"binary seagrass AP" if binary else "macro one-vs-rest AP",
            "score_meaning":"uncalibrated seagrass score" if grass.size else "highest class score"}
    return {"model":model,"report":report,"score":scores,"candidates":candidates,"targets":targets}

def save_seagrass_outputs(folder, labels, run):
    """Save reference and predicted labels separately, without replacing a previous run."""
    folder=Path(folder)
    folder.mkdir(parents=True,exist_ok=False)
    with rio.open(labels.reference) as src:
        template={"driver":"GTiff","crs":src.crs,"transform":src.transform,
                  "width":src.width,"height":src.height,"count":1,"compress":"deflate"}
    for name,z,nodata in [
        ("training_labels.tif",labels.raster,UNKNOWN),
        ("candidate_labels.tif",run["candidates"],UNKNOWN),
        ("candidate_scores.tif",np.where(np.isfinite(run["score"]),run["score"],-9999).astype("float32"),-9999)]:
        with rio.open(folder/name,"w",**template,dtype=z.dtype,nodata=nodata) as d:
            d.write(z,1);d.update_tags(meaning={"training_labels.tif":"Human label classes; see model_review.json; 255 unknown",
                "candidate_labels.tif":"Predicted class codes; 255 excluded or uncertain; see model_review.json",
                "candidate_scores.tif":"uncalibrated model score; not field-confirmed"}[name])
    if run["report"]["class_map"]:
        with rio.open(folder/"mapped_training_targets.tif","w",**template,dtype="uint8",nodata=UNKNOWN) as d:
            d.write(run["targets"],1)
    (folder/"review_polygons.geojson").write_text(json.dumps(labels.features,indent=2),encoding="utf-8")
    (folder/"model_review.json").write_text(json.dumps(run["report"],indent=2),encoding="utf-8")
    joblib.dump({"model":run["model"],"report":run["report"]},folder/"fitted_model.joblib",compress=3)
    return folder.resolve()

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



from pathlib import Path
import json
import numpy as np
import rasterio as rio
from affine import Affine
from netCDF4 import Dataset
from rasterio.windows import Window, from_bounds
from rasterio.features import geometry_mask
from shapely.geometry import shape


def train_benthic_labels(image, labels, output, *, valid_mask, rgb_bands):
    """Train from aligned manual labels and save separate candidate label outputs.

    Uses the full feature stack; rgb_bands affect the review figure only.
    The resulting prediction is not an independent field-validated label set.
    Returns the output directory and the review figure.
    """
    fit = train_seagrass(image, labels, valid_mask=valid_mask)
    folder = save_seagrass_outputs(output, labels, fit)
    figure = plot_seagrass_review(image, labels, fit, rgb_bands)
    figure.savefig(folder / "review.png", dpi=140, bbox_inches="tight")
    print(fit["report"]["selection"])
    for name, metrics in fit["report"]["comparison"].items():
        print(f"{name}: AP={metrics['mean_average_precision']:.3f}, balanced accuracy={metrics['mean_balanced_accuracy']:.3f}")
    return folder, figure
