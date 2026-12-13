"""Project glue for the merged HyperCoast editor and scene-aware GeoJSON export."""
import json
from pathlib import Path
import re
import webbrowser

import hypercoast


def scene_label_path(root, scene_id):
    """Return the annotated scene's editable GeoJSON path."""
    if not re.fullmatch(r"[A-Za-z0-9_-]+", scene_id):
        raise ValueError("Use the original scene identifier without an extension.")
    path = Path(root) / "data" / "labels" / scene_id / f"{scene_id}_polygon_labels.geojson"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def open_scene_annotator(image, *, rgb_bands, scene_date, label_path, open_browser=True):
    """Open the HyperCoast editor with a source-product name and Save As."""
    label_path = Path(label_path).resolve()
    scene_id = label_path.parent.name
    metadata = json.dumps(
        {"product": scene_id, "date": scene_date, "path": str(label_path), "name": label_path.name},
        ensure_ascii=True,
    ).replace("<", "\\u003c")
    base = hypercoast.open_geotiff_annotator(
        image, rgb_bands=rgb_bands, scene_date=scene_date, open_browser=False,
    )
    html = base.read_text(encoding="utf-8")
    start = html.index("function save(){")
    stop = html.index("\n", start)
    export = r'''
const EXPORT_SCENE = __EXPORT_CONFIG__;
async function save(){
 const data = collection();
 if (!data.features.length) { setMsg('Draw at least one polygon before exporting.'); return; }
 data.source_product = EXPORT_SCENE.product;
 data.scene_date = EXPORT_SCENE.date;
 for (const f of data.features) f.properties.source_product = EXPORT_SCENE.product;
 const blob = new Blob([JSON.stringify(data,null,2)],{type:'application/geo+json'});
 if (typeof window.showSaveFilePicker === 'function') {
   try {
     const handle = await window.showSaveFilePicker({
       suggestedName:EXPORT_SCENE.name, id:'seagrass-labels',
       types:[{description:'GeoJSON polygons', accept:{'application/geo+json':['.geojson']}}]
     });
     const writer = await handle.createWritable();
     await writer.write(blob);
     await writer.close();
     setMsg('Saved '+handle.name+'. Project input: '+EXPORT_SCENE.path);
     return;
   } catch (err) {
     if (err.name === 'AbortError') { setMsg('Save cancelled.'); return; }
   }
 }
 const a=document.createElement('a'), u=URL.createObjectURL(blob);
 a.href=u; a.download=EXPORT_SCENE.name; a.click();
 setTimeout(()=>URL.revokeObjectURL(u),2000);
 setMsg('Browser download: '+EXPORT_SCENE.name+'. Place it at '+EXPORT_SCENE.path);
}
'''.strip().replace("__EXPORT_CONFIG__", metadata)
    page = base.with_name(f"{base.stem}_{scene_id}.html")
    page.write_text(html[:start] + export + html[stop:], encoding="utf-8")
    if open_browser:
        webbrowser.open(page.resolve().as_uri())
    return page
