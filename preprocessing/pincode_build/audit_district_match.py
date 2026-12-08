# Independent check of every PO-district -> ASUSE-code mapping (exact, alias and fuzzy alike): drop each office's
# coordinates into the district polygons and see which ASUSE codes' shape the offices actually land in.
import json, os, re
import numpy as np, pandas as pd
import shapely
from shapely.geometry import shape
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(BASE, "pincode_outputs")
po = pd.read_csv(os.path.join(BASE, "5c2f62fe-5afa-4119-a499-fec9d604d5bd.csv"), dtype=str)
for c in po.columns: po[c] = po[c].str.strip()
la, lo = pd.to_numeric(po.latitude, errors="coerce"), pd.to_numeric(po.longitude, errors="coerce")
box = lambda a, b: a.between(6, 37.5) & b.between(68, 97.5)
sw = ~box(la, lo) & box(lo, la); la, lo = la.where(~sw, lo), lo.where(~sw, la)
pt = la.round(5).astype(str) + "," + lo.round(5).astype(str)
_g = po.assign(pt=pt).groupby("pt"); _np = _g["pincode"].transform("nunique")
placeholder = (_np >= 3) & ((_g["district"].transform("nunique") >= 2) | (_np > 10))   # same rule as the build
po = po[box(la, lo) & ~placeholder].assign(lat=la, lon=lo)
g = json.load(open(os.path.join(BASE, "gnn_outputs", "district_crosswalk.geojson"), encoding="utf-8"))
geoms = [shape(f["geometry"]) for f in g["features"]]
unit_keys = [f["properties"]["asuse_dkeys"] for f in g["features"]]
tree = shapely.STRtree(geoms)
pts = shapely.points(po.lon.to_numpy(), po.lat.to_numpy())
pi, gi = tree.query(pts, predicate="within")
hitunit = pd.Series(-1, index=range(len(po))); hitunit.iloc[pi] = gi
po["unit"] = hitunit.to_numpy()
po["unit_keys"] = po["unit"].map(lambda u: unit_keys[u] if u >= 0 else "NONE")
m = pd.read_csv(os.path.join(OUT, "district_match_review.csv"), dtype=str)
def skey(s):
    s = str(s).upper().replace("&", " AND "); s = re.sub(r"^THE ", "", s)
    s = re.sub(r"[^A-Z]", "", s).replace("ISLANDS", "ISLAND")
    return {"ANDAMANANDNICOBARISLAND": "AANDNISLAND"}.get(s, s)
po["skey"] = po.statename.map(lambda s: skey(s) if pd.notna(s) else None)
cw = pd.read_csv(os.path.join(BASE, "gnn_outputs", "district_crosswalk.csv"), dtype=str)
name = dict(zip(cw.dkey, cw.asuse_name))
rows = []
for r in m.itertuples():
    sub = po[(po.skey == r.skey) & (po.district == r.po_district)]
    mapped = set(str(r.dkeys).split("; ")) if isinstance(r.dkeys, str) else set()
    if len(sub) == 0:
        rows.append((r.skey, r.po_district, r.how, r.dkeys, r.asuse_names, 0, np.nan, "", "", np.nan)); continue
    inside = sub.unit_keys.map(lambda u: bool(mapped & set(u.split("; "))))
    vc = sub.unit_keys.value_counts(normalize=True)
    top = vc.index[0]
    rows.append((r.skey, r.po_district, r.how, r.dkeys, r.asuse_names, len(sub), inside.mean(), top,
                 "; ".join(name.get(k, k) for k in top.split("; ")), vc.iat[0]))
a = pd.DataFrame(rows, columns=["state", "po_district", "how", "mapped_dkeys", "mapped_names", "n_with_coords",
                                "share_inside_mapped", "top_shape_dkeys", "top_shape_names", "top_shape_share"])
a.to_csv(os.path.join(OUT, "district_match_audit.csv"), index=False)
print("share of offices inside the mapped district's shape, by match type:")
print(a.groupby("how").share_inside_mapped.describe()[["count", "mean", "25%", "50%", "min"]].round(3))
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 45); pd.set_option("display.max_rows", 200)
sus = a[(a.share_inside_mapped < 0.6) | a.share_inside_mapped.isna()].sort_values("share_inside_mapped")
print(f"\n{len(sus)} PO districts with <60% of offices inside the mapped shape:")
print(sus.drop(columns=["top_shape_dkeys"]).to_string(index=False))
print("\nall fuzzy matches:")
print(a[a.how == "fuzzy"][["state", "po_district", "mapped_names", "share_inside_mapped", "top_shape_names"]].to_string(index=False))
