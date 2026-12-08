"""fig_fix.py (2026-12-08): redraw the forest plot (stacked panels) and the location-effect map (map only) from the CSVs that
report_stats.py saved. No model outputs are recomputed."""
import os, json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.colors import TwoSlopeNorm, LinearSegmentedColormap

HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(HERE, "results"); OD = os.path.join(R, "report")
FD = os.path.join(OD, "figs"); B = os.path.join(HERE, "build")
BLUE, ORANGE, GREY, DARK, MID = "#257de0", "#f47230", "#9a9a9a", "#191919", "#666666"
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9,
                     "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": MID, "axes.labelcolor": DARK, "xtick.color": MID,
                     "ytick.color": MID, "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
                     "axes.axisbelow": True, "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "pdf.fonttype": 42})
DIV = LinearSegmentedColormap.from_list("div", ["#1757ac", "#84b9f3", "#efefef", "#f4a3a3", "#c62a2b"])

bs = pd.read_csv(os.path.join(OD, "bootstrap.csv")).set_index(["a", "b"])
ce = pd.read_csv(os.path.join(R, "gnn_inxgb", "compare_combo.csv")).set_index("model")
ho = pd.read_csv(os.path.join(R, "gnn_homo", "vs_hetero.csv")).set_index("arm")
f_ = bs.loc[("final", "base")]
A = [("Logit + location effect  vs  base", f_["diff"], f_["lo"], f_["hi"], int(f_["folds_better"]))]
for k, lab in [("A2 - base", "Logit only  vs  base"), ("AP - A2", "+ location effect  vs  logit only"),
               ("AT - A2", "+ attention summaries  vs  logit only"), ("AE - A2", "+ geographic embedding  vs  logit only"),
               ("EAP - A2", "+ all three  vs  logit only")]:
    A.append((lab, ce.loc[k, "auc"], ce.loc[k, "ci_lo"], ce.loc[k, "ci_hi"], int(ce.loc[k, "better"])))
Bv = [(lab, ho.loc[a, "auc_minus_hetero"], ho.loc[a, "ci_lo"], ho.loc[a, "ci_hi"], int(ho.loc[a, "folds_better"]))
      for a, lab in [("flat", "Flattened graph (GATv2)"), ("gcn", "GCN"), ("gat", "GAT"), ("sage", "GraphSAGE"),
                     ("nograph", "No graph (MLP)")]]
fig, axs = plt.subplots(2, 1, figsize=(6.0, 4.4), gridspec_kw=dict(hspace=0.62, height_ratios=[6, 5]))
for ax, rws, ttl in [(axs[0], A, "(a) GNN outputs added to XGBoost (bureau + ASUSE + mix)"),
                     (axs[1], Bv, "(b) Alternative graph designs vs the heterogeneous GNN (GNN alone)")]:
    ys = np.arange(len(rws))[::-1]
    for y_, (lab, m, lo, hi, nb) in zip(ys, rws):
        c = BLUE if lo > 0 else (ORANGE if hi < 0 else GREY)
        ax.plot([lo * 1e3, hi * 1e3], [y_, y_], color=c, lw=2.2, solid_capstyle="round")
        ax.plot(m * 1e3, y_, "o", color=c, ms=6, mec="white", mew=1)
        ax.annotate(f"{m*1e3:+.2f}   ({nb}/5 folds)", (hi * 1e3, y_), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=7.5, color=MID)
    ax.axvline(0, color=DARK, lw=0.8); ax.set_yticks(ys); ax.set_yticklabels([r[0] for r in rws])
    ax.set_title(ttl, loc="left"); ax.grid(axis="y", visible=False)
    lo_ = min(r[2] for r in rws) * 1e3; hi_ = max(r[3] for r in rws) * 1e3
    ax.set_xlim(min(lo_, 0) - 0.15, max(hi_, 0) + 1.1)
axs[1].set_xlabel(r"Change in test AUC $\times 10^{3}$ (95% paired-bootstrap CI)")
fig.savefig(os.path.join(FD, "fig_forest.pdf")); plt.close(fig)

# location-effect map only
gj = json.load(open(os.path.join(B, "geoBoundaries-IND-ADM2.geojson")))
shapes = {}
for ft in gj["features"]:
    gm = ft["geometry"]; polys = [gm["coordinates"]] if gm["type"] == "Polygon" else gm["coordinates"]
    shapes[ft["properties"]["shapeID"]] = [np.asarray(pg[0])[:, :2] for pg in polys]
cw = pd.read_csv(os.path.join(B, "gnn_outputs", "district_crosswalk.csv"), dtype={"dkey": str})
d2s = cw.dropna(subset=["map_shape_id"]).set_index("dkey").map_shape_id
dist = pd.read_csv(os.path.join(OD, "district_place.csv"), dtype={"dkey": str})
dist["sid"] = dist.dkey.map(d2s); dist = dist.dropna(subset=["sid"])
v = dist.groupby("sid").apply(lambda g: np.average(g.pl, weights=g.n), include_groups=False).to_dict()
lim = np.nanpercentile(np.abs(list(v.values())), 97)
fig, ax = plt.subplots(figsize=(4.4, 4.4))
polys, cols, empty = [], [], []
for sid, rings in shapes.items():
    for rg in rings:
        (polys if sid in v else empty).append(rg)
        if sid in v: cols.append(v[sid])
ax.add_collection(PolyCollection(empty, facecolor="#f4f4f4", edgecolor="white", linewidth=0.15))
pc = PolyCollection(polys, array=np.asarray(cols), cmap=DIV, norm=TwoSlopeNorm(0, -lim, lim), edgecolor="white", linewidth=0.15)
ax.add_collection(pc); ax.set_xlim(68, 97.5); ax.set_ylim(6.5, 37.5); ax.set_aspect(1 / np.cos(np.deg2rad(22)))
ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
for s in ax.spines.values(): s.set_visible(False)
cb = fig.colorbar(pc, ax=ax, fraction=0.04, pad=0.01, shrink=0.75); cb.outline.set_visible(False)
cb.set_label(r"Mean location effect $\bar\pi$ (logit); red = riskier", fontsize=7.5)
fig.savefig(os.path.join(FD, "fig_place_map.pdf"), dpi=300); plt.close(fig)
print("ok", len(v), "district shapes; lim", lim)
