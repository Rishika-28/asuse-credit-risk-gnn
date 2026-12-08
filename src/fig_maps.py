"""fig_maps.py (2026-12-08): redraw the two district maps with rasterised polygon fills (vector text), from saved CSVs."""
import os, json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.colors import TwoSlopeNorm, Normalize, LinearSegmentedColormap
HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(HERE, "results"); OD = os.path.join(R, "report")
FD = os.path.join(OD, "figs"); B = os.path.join(HERE, "build")
DARK, MID = "#191919", "#666666"
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.titlesize": 9.5, "savefig.bbox": "tight",
                     "savefig.pad_inches": 0.02, "pdf.fonttype": 42})
DIV = LinearSegmentedColormap.from_list("div", ["#1757ac", "#84b9f3", "#efefef", "#f4a3a3", "#c62a2b"])
SEQ = LinearSegmentedColormap.from_list("seq", ["#eef5fe", "#9dc8f7", "#338ced", "#1757ac", "#0e3d7e"])
gj = json.load(open(os.path.join(B, "geoBoundaries-IND-ADM2.geojson")))
shapes = {}
for ft in gj["features"]:
    gm = ft["geometry"]; polys = [gm["coordinates"]] if gm["type"] == "Polygon" else gm["coordinates"]
    shapes[ft["properties"]["shapeID"]] = [np.asarray(pg[0])[:, :2] for pg in polys]
cw = pd.read_csv(os.path.join(B, "gnn_outputs", "district_crosswalk.csv"), dtype={"dkey": str})
d2s = cw.dropna(subset=["map_shape_id"]).set_index("dkey").map_shape_id

def by_shape(vals, w=None):
    df = pd.DataFrame(dict(dkey=list(vals.index), v=vals.values, w=1.0 if w is None else w.reindex(vals.index).values))
    df["sid"] = df.dkey.map(d2s); df = df.dropna(subset=["sid", "v"])
    return df.groupby("sid").apply(lambda g: np.average(g.v, weights=g.w), include_groups=False).to_dict()

def choro(ax, v, cmap, norm, title):
    polys, cols, empty = [], [], []
    for sid, rings in shapes.items():
        for rg in rings:
            if sid in v and np.isfinite(v[sid]): polys.append(rg); cols.append(v[sid])
            else: empty.append(rg)
    e = PolyCollection(empty, facecolor="#f4f4f4", edgecolor="white", linewidth=0.15); e.set_rasterized(True); ax.add_collection(e)
    pc = PolyCollection(polys, array=np.asarray(cols), cmap=cmap, norm=norm, edgecolor="white", linewidth=0.15)
    pc.set_rasterized(True); ax.add_collection(pc)
    ax.set_xlim(68, 97.5); ax.set_ylim(6.5, 37.5); ax.set_aspect(1 / np.cos(np.deg2rad(22)))
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_visible(False)
    if title: ax.set_title(title)
    return pc

dg = pd.read_csv(os.path.join(B, "asuse_domain_diagnostics_level2.csv"))
d1 = dg[(dg.feature == "share_problem_credit") & dg.domain.str.endswith("_1") & (dg.domain.str.count("_") == 2)].copy()
d1["dkey"] = d1.domain.str[:6]
vd, vs = by_shape(d1.set_index("dkey").direct), by_shape(d1.set_index("dkey").shrunk)
nm = Normalize(0, np.nanpercentile(list(vd.values()), 97))
fig, axs = plt.subplots(1, 2, figsize=(6.4, 3.6), gridspec_kw=dict(wspace=0.02))
choro(axs[0], vd, SEQ, nm, "(a) Direct survey estimate")
pc = choro(axs[1], vs, SEQ, nm, "(b) After Fay\u2013Herriot shrinkage")
cb = fig.colorbar(pc, ax=axs, fraction=0.03, pad=0.01, shrink=0.8); cb.outline.set_visible(False)
cb.set_label("Share of rural enterprises citing credit problems", fontsize=7.5)
fig.savefig(os.path.join(FD, "fig_fh_map.pdf"), dpi=300); plt.close(fig)

dist = pd.read_csv(os.path.join(OD, "district_place.csv"), dtype={"dkey": str})
v = by_shape(dist.set_index("dkey").pl, dist.set_index("dkey").n)
lim = np.nanpercentile(np.abs(list(v.values())), 97)
fig, ax = plt.subplots(figsize=(4.4, 4.4))
pc = choro(ax, v, DIV, TwoSlopeNorm(0, -lim, lim), None)
cb = fig.colorbar(pc, ax=ax, fraction=0.04, pad=0.01, shrink=0.75); cb.outline.set_visible(False)
cb.set_label(r"Mean location effect $\bar\pi$ (logit); red = riskier", fontsize=7.5)
fig.savefig(os.path.join(FD, "fig_place_map.pdf"), dpi=300); plt.close(fig)
print("maps ok")
