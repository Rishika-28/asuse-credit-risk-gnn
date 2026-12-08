"""report_stats.py (2026-12-08): statistics and figures for the midterm report, from SAVED predictions only (no training).

Models (grouped 5-fold scheme G, same test rows everywhere):
  base  = XGB bureau + ASUSE + borrower mix            (robust/gx_pred_G_tB+mix)
  logit = base + GNN logit                              (robust/gx_pred_G_mix+gnn2Logit)
  final = base + GNN logit + GNN location effect           (robust/gx_pred_G_mix+gnn2LogitPlace)
  gnn   = the GNN alone (outer model of gnn_oof2)        (gnn_oof2/feats_f*.npz gl[te])
Outputs: results/report/*.csv, results/report/figs/*.pdf, stdout log.
"""
import os, json
import numpy as np, pandas as pd, pyarrow.parquet as pq
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, log_loss
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection, LineCollection
from matplotlib.colors import TwoSlopeNorm, Normalize, LinearSegmentedColormap

HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(HERE, "results")
OD = os.path.join(R, "report"); FD = os.path.join(OD, "figs"); os.makedirs(FD, exist_ok=True)
B = os.path.join(HERE, "build"); D = os.path.join(HERE, "data")
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)

# ------------------------------------------------------------------ style (reference palette)
BLUE, ORANGE, AQUA, GREY, DARK, MID = "#257de0", "#f47230", "#00b894", "#9a9a9a", "#191919", "#666666"
RED = "#ec4647"
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9,
                     "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": MID, "axes.labelcolor": DARK, "xtick.color": MID,
                     "ytick.color": MID, "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
                     "axes.axisbelow": True, "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "pdf.fonttype": 42})
DIV = LinearSegmentedColormap.from_list("div", ["#1757ac", "#84b9f3", "#efefef", "#f4a3a3", "#c62a2b"])
SEQ = LinearSegmentedColormap.from_list("seq", ["#eef5fe", "#9dc8f7", "#338ced", "#1757ac", "#0e3d7e"])

# ------------------------------------------------------------------ data
t = pq.read_table(os.path.join(D, "final_iitm.parquet"),
                  columns=["tarvar", "pincode", "credit_age_months_all", "credit_age_months_mfi",
                           "credit_age_months_retail"]).to_pandas()
y = t.tarvar.astype(int).values; N = len(y)
pin = pd.to_numeric(t.pincode, errors="coerce").fillna(-1).astype(int).values
lg = lambda p: np.log(np.clip(p, 1e-7, 1 - 1e-7) / (1 - np.clip(p, 1e-7, 1 - 1e-7)))
sg = lambda z: 1 / (1 + np.exp(-z))
RB = os.path.join(R, "robust")
TE = [np.load(os.path.join(RB, f"gx_te_idx_G_f{f}.npy")) for f in range(5)]
P = {}
for name, arm in [("base", "tB+mix"), ("logit", "mix+gnn2Logit"), ("final", "mix+gnn2LogitPlace")]:
    P[name] = [np.load(os.path.join(RB, f"gx_pred_G_{arm}_f{f}.npy")).astype(np.float64) for f in range(5)]
FZ = [np.load(os.path.join(R, "gnn_oof2", f"feats_f{f}.npz")) for f in range(5)]
for f in range(5):
    assert np.array_equal(np.sort(TE[f]), np.sort(FZ[f]["te"])), "test rows differ"
    assert np.array_equal(TE[f], FZ[f]["te"]), "test row ORDER differs"
    for k in P:
        assert P[k][f].min() >= 0 and P[k][f].max() <= 1 and len(P[k][f]) == len(TE[f])
P["gnn"] = [sg(FZ[f]["gl"][TE[f]].astype(np.float64)) for f in range(5)]
PL = np.full(N, np.nan); GL = np.full(N, np.nan)
for f in range(5):
    PL[TE[f]] = FZ[f]["pl"][TE[f]]; GL[TE[f]] = FZ[f]["gl"][TE[f]]
NAMES = {"base": "Bureau + ASUSE + mix", "logit": "+ GNN logit", "final": "Final (+ GNN logit + location effect)",
         "gnn": "GNN alone"}

# ------------------------------------------------------------------ 0. dataset facts
w = pd.read_csv(os.path.join(D, "gnn", "pincode_domain_weights.csv"))
w["dkey"] = w.domain.str[:6]
dom = w.groupby(["pincode", "dkey"]).n_offices.sum().reset_index().sort_values("n_offices", ascending=False)
pin2d = dom.drop_duplicates("pincode").set_index("pincode").dkey
dk = pd.Series(pin).map(pin2d).values
facts = dict(N=N, default_rate=y.mean(), pincodes=len(np.unique(pin)), districts_dom=pd.Series(dk).nunique(),
             loans_no_district=pd.isna(dk).mean())
for f in range(5):
    facts[f"fold{f}_test_n"] = len(TE[f]); facts[f"fold{f}_test_dr"] = y[TE[f]].mean()
pc = pd.Series(pin).map(pd.Series(pin).value_counts()).values
facts["median_loans_per_pincode"] = float(pd.Series(pin).value_counts().median())
facts["share_loans_pincode_lt20"] = (pc < 20).mean()
print("FACTS"); [print(f"  {k}: {v}") for k, v in facts.items()]

# ------------------------------------------------------------------ 1. headline table from CSVs + saved preds
rob = pd.read_csv(os.path.join(RB, "robust.csv")); rob = rob[rob.scheme == "G"]
mixb = pd.read_csv(os.path.join(RB, "robust_mixbase.csv")); emb = pd.read_csv(os.path.join(RB, "robust_emb.csv"))
allr = pd.concat([rob, mixb, emb])
rows = []
for lab, arm in [("Bureau only (baseline)", "tA_bureau"), ("Bureau + lat/lon (control)", "tC_bureau+latlon"),
                 ("Bureau + ASUSE", "tB_bureau+asuse"), ("Bureau + ASUSE + mix", "tB+mix"),
                 ("+ GNN logit", "mix+gnn2Logit"), ("+ GNN logit + location effect (final)", "mix+gnn2LogitPlace")]:
    a = allr[allr.arm == arm].sort_values("fold")
    assert len(a) == 5, arm
    rows.append(dict(model=lab, arm=arm, auc=a.auc.mean(), auc_sd=a.auc.std(ddof=1), pr=a.pr_auc.mean(),
                     pr_sd=a.pr_auc.std(ddof=1), ll=a.logloss.mean(), ll_sd=a.logloss.std(ddof=1),
                     folds=list(np.round(a.auc.values, 5))))
g = [roc_auc_score(y[TE[f]], P["gnn"][f]) for f in range(5)]
gp = [average_precision_score(y[TE[f]], P["gnn"][f]) for f in range(5)]
gl_ = [log_loss(y[TE[f]], P["gnn"][f]) for f in range(5)]
rows.append(dict(model="GNN alone", arm="gnn_oof2 outer", auc=np.mean(g), auc_sd=np.std(g, ddof=1), pr=np.mean(gp),
                 pr_sd=np.std(gp, ddof=1), ll=np.mean(gl_), ll_sd=np.std(gl_, ddof=1), folds=list(np.round(g, 5))))
main = pd.DataFrame(rows); main.to_csv(os.path.join(OD, "main.csv"), index=False)
print("\nMAIN"); print(main.round(5).to_string(index=False))
# per-fold paired steps (from fold AUCs)
F = {r.arm: np.array(r.folds) for r in main.itertuples()}
steps = [("ASUSE - bureau", "tB_bureau+asuse", "tA_bureau"), ("lat/lon - bureau", "tC_bureau+latlon", "tA_bureau"),
         ("ASUSE - lat/lon", "tB_bureau+asuse", "tC_bureau+latlon"), ("mix - ASUSE", "tB+mix", "tB_bureau+asuse"),
         ("final - bureau", "mix+gnn2LogitPlace", "tA_bureau")]
print("\nFOLD-PAIRED STEPS (mean, sd of per-fold diff, folds better)")
srows = []
for lab, a, b in steps:
    d = F[a] - F[b]; srows.append(dict(step=lab, mean=d.mean(), sd=d.std(ddof=1), better=int((d > 0).sum())))
print(pd.DataFrame(srows).round(5).to_string(index=False)); pd.DataFrame(srows).to_csv(os.path.join(OD, "steps.csv"), index=False)

# ------------------------------------------------------------------ 2. paired bootstrap of whole-fold differences
rng = np.random.default_rng(0); NB = 300
pairs = [("final", "base"), ("logit", "base"), ("final", "logit"), ("final", "gnn")]
Dd = np.zeros((NB, len(pairs))); full = np.zeros(len(pairs)); better = np.zeros(len(pairs), int)
for f in range(5):
    yk = y[TE[f]]
    for j, (a, b) in enumerate(pairs):
        d = roc_auc_score(yk, P[a][f]) - roc_auc_score(yk, P[b][f]); full[j] += d / 5; better[j] += d > 0
    for i in range(NB):
        s = rng.integers(0, len(yk), len(yk))
        for j, (a, b) in enumerate(pairs):
            Dd[i, j] += (roc_auc_score(yk[s], P[a][f][s]) - roc_auc_score(yk[s], P[b][f][s])) / 5
bs = pd.DataFrame([dict(a=a, b=b, diff=full[j], lo=np.percentile(Dd[:, j], 2.5), hi=np.percentile(Dd[:, j], 97.5),
                        folds_better=better[j]) for j, (a, b) in enumerate(pairs)])
bs.to_csv(os.path.join(OD, "bootstrap.csv"), index=False); print("\nBOOTSTRAP"); print(bs.round(5).to_string(index=False))

# ------------------------------------------------------------------ 3. subgroups: final vs base
a_all, a_m, a_r = (t[c].to_numpy(np.float64) for c in ["credit_age_months_all", "credit_age_months_mfi", "credit_age_months_retail"])
hm, hr = ~np.isnan(a_m) & (a_m > 0), ~np.isnan(a_r) & (a_r > 0)
seg = np.where(hm & hr, "MFI + retail", np.where(hm, "MFI only", np.where(hr, "Retail only", "No history")))
age = np.where(np.isnan(a_all), "missing", np.where(a_all < 24, "< 2 years", np.where(a_all < 60, "2-5 years", "5+ years")))
psz = np.where(pc < 20, "< 20 loans", np.where(pc < 100, "20-99", np.where(pc < 500, "100-499", "500+")))
NBS = 200; rows = []
for dim, lab, order in [("Borrower segment", seg, ["Retail only", "MFI only", "MFI + retail"]),
                        ("Credit history length", age, ["< 2 years", "2-5 years", "5+ years"]),
                        ("Loans in pincode", psz, ["< 20 loans", "20-99", "100-499", "500+"])]:
    for gname in order:
        diffs, ab, af, bt = np.zeros(NBS), [], [], 0
        for f in range(5):
            m_ = lab[TE[f]] == gname; yk = y[TE[f]][m_]; pb, pf = P["base"][f][m_], P["final"][f][m_]
            ab.append(roc_auc_score(yk, pb)); af.append(roc_auc_score(yk, pf)); bt += af[-1] > ab[-1]
            for i in range(NBS):
                s = rng.integers(0, len(yk), len(yk))
                diffs[i] += (roc_auc_score(yk[s], pf[s]) - roc_auc_score(yk[s], pb[s])) / 5
        rows.append(dict(dimension=dim, group=gname, share=(lab == gname).mean(), default_rate=y[lab == gname].mean(),
                         auc_base=np.mean(ab), auc_final=np.mean(af), diff=np.mean(af) - np.mean(ab),
                         lo=np.percentile(diffs, 2.5), hi=np.percentile(diffs, 97.5), folds_better=bt))
sub = pd.DataFrame(rows); sub.to_csv(os.path.join(OD, "subgroups.csv"), index=False)
print("\nSUBGROUPS"); print(sub.round(4).to_string(index=False))

# ------------------------------------------------------------------ 4. calibration and operating points
def ece(yk, p, nb=10):
    q = np.quantile(p, np.linspace(0, 1, nb + 1)); b = np.clip(np.searchsorted(q, p, side="right") - 1, 0, nb - 1)
    return sum(abs(y_.mean() - p_.mean()) * len(y_) for y_, p_ in ((yk[b == i], p[b == i]) for i in range(nb))) / len(yk)
rows = []
for k in ["base", "final", "gnn"]:
    r = dict(model=NAMES[k])
    for nm, fn in [("brier", brier_score_loss), ("logloss", log_loss), ("ece", ece)]:
        v = [fn(y[TE[f]], P[k][f]) for f in range(5)]; r[nm] = np.mean(v); r[nm + "_sd"] = np.std(v, ddof=1)
    for q in [0.1, 0.2, 0.3]:   # default capture when the riskiest q of loans are flagged
        v = []
        for f in range(5):
            yk, p = y[TE[f]], P[k][f]; thr = np.quantile(p, 1 - q); v.append(yk[p >= thr].sum() / yk.sum())
        r[f"capture@{int(q*100)}"] = np.mean(v)
    rows.append(r)
cal = pd.DataFrame(rows); cal.to_csv(os.path.join(OD, "calibration.csv"), index=False)
print("\nCALIBRATION / CAPTURE"); print(cal.round(5).to_string(index=False))

# ------------------------------------------------------------------ 5. error analysis: missed defaulters of the final model
rows = []
for f in range(5):
    yk, p = y[TE[f]], P["final"][f]; pb = P["base"][f]; thr = np.quantile(p, 0.8); thb = np.quantile(pb, 0.8)
    fl, flb = p >= thr, pb >= thb
    d = pd.DataFrame(dict(y=yk, flag=fl, flag_base=flb, seg=seg[TE[f]], age=age[TE[f]], psz=psz[TE[f]],
                          pl=PL[TE[f]], p=p))
    rows.append(d)
E = pd.concat(rows)
dd = E[E.y == 1]
ea = {}
ea["defaulters"] = len(dd); ea["caught_final"] = dd.flag.mean(); ea["caught_base"] = dd.flag_base.mean()
ea["newly_caught"] = (dd.flag & ~dd.flag_base).mean(); ea["newly_missed"] = (~dd.flag & dd.flag_base).mean()
nd = E[E.y == 0]; ea["false_alarm_final"] = nd.flag.mean(); ea["false_alarm_base"] = nd.flag_base.mean()
print("\nERROR ANALYSIS @ top-20% flagged"); [print(f"  {k}: {v}") for k, v in ea.items()]
prof = []
for col in ["seg", "age", "psz"]:
    for gname, gg in dd.groupby(col):
        prof.append(dict(var=col, group=gname, share_of_defaulters=len(gg) / len(dd), miss_rate=1 - gg.flag.mean(),
                         miss_rate_base=1 - gg.flag_base.mean(), mean_p_missed=gg.p[~gg.flag].mean()))
prof = pd.DataFrame(prof); prof.to_csv(os.path.join(OD, "missed_profile.csv"), index=False)
print(prof.round(4).to_string(index=False))
mis = dd[~dd.flag]
print(f"  missed defaulters: median predicted PD {mis.p.median():.3f}; share with predicted PD < 0.10: {(mis.p < 0.10).mean():.3f}")
pd.DataFrame([ea]).to_csv(os.path.join(OD, "error_summary.csv"), index=False)

# ------------------------------------------------------------------ 6. location effect at district level
te_all = np.concatenate(TE); pb_all = np.concatenate(P["base"]); dk_te = dk[te_all]
pe = pd.DataFrame(dict(dkey=dk_te, y=y[te_all], pb=pb_all, pl=PL[te_all])).dropna(subset=["dkey"])
dist = pe.groupby("dkey").agg(n=("y", "size"), O=("y", "sum"), E=("pb", "sum"), pl=("pl", "mean")).reset_index()
dist["log_oe"] = np.log((dist.O + 0.5) / (dist.E + 0.5))
big = dist[dist.n >= 100]
wc = lambda a, b, w_: np.cov(a, b, aweights=w_)[0, 1] / np.sqrt(np.cov(a, a, aweights=w_)[0, 1] * np.cov(b, b, aweights=w_)[0, 1])
pstat = dict(pl_sd_loans=np.nanstd(PL), pl_iqr=np.nanpercentile(PL, 75) - np.nanpercentile(PL, 25),
             pl_p5=np.nanpercentile(PL, 5), pl_p95=np.nanpercentile(PL, 95), districts=len(dist),
             districts_100=len(big), corr_pl_logoe_w=wc(big.pl.values, big.log_oe.values, big.n.values),
             corr_pl_logoe=np.corrcoef(big.pl, big.log_oe)[0, 1])
print("\nLOCATION EFFECT"); [print(f"  {k}: {v}") for k, v in pstat.items()]
dist.to_csv(os.path.join(OD, "district_place.csv"), index=False)
# location effect vs the base model's within-district residual, per loan (does pl explain what base misses?)
r_ = []
for f in range(5):
    yk = y[TE[f]]; r_.append(np.corrcoef(yk - P["base"][f], PL[TE[f]])[0, 1])
print(f"  loan-level corr(y - p_base, location effect): mean over folds {np.mean(r_):.4f} ({np.round(r_, 4)})")
pd.DataFrame([pstat]).to_csv(os.path.join(OD, "place_stats.csv"), index=False)

# ------------------------------------------------------------------ geometry helpers
gj = json.load(open(os.path.join(B, "geoBoundaries-IND-ADM2.geojson")))
shapes = {}
for ft in gj["features"]:
    gm = ft["geometry"]; polys = [gm["coordinates"]] if gm["type"] == "Polygon" else gm["coordinates"]
    shapes[ft["properties"]["shapeID"]] = [np.asarray(pg[0])[:, :2] for pg in polys]
cw = pd.read_csv(os.path.join(B, "gnn_outputs", "district_crosswalk.csv"), dtype={"dkey": str})
d2s = cw.dropna(subset=["map_shape_id"]).set_index("dkey").map_shape_id
ASP = 1 / np.cos(np.deg2rad(22))

def choropleth(ax, val_by_shape, cmap, norm, title):
    polys, cols, empty = [], [], []
    for sid, rings in shapes.items():
        for rg in rings:
            if sid in val_by_shape and np.isfinite(val_by_shape[sid]):
                polys.append(rg); cols.append(val_by_shape[sid])
            else:
                empty.append(rg)
    ax.add_collection(PolyCollection(empty, facecolor="#f4f4f4", edgecolor="white", linewidth=0.15))
    pc_ = PolyCollection(polys, array=np.asarray(cols), cmap=cmap, norm=norm, edgecolor="white", linewidth=0.15)
    ax.add_collection(pc_); ax.set_xlim(68, 97.5); ax.set_ylim(6.5, 37.5); ax.set_aspect(ASP)
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    for s in ax.spines.values(): s.set_visible(False)
    ax.set_title(title)
    return pc_

def by_shape(dkey_vals, weights=None):
    df = pd.DataFrame(dict(dkey=list(dkey_vals.index), v=dkey_vals.values,
                           w=1.0 if weights is None else weights.reindex(dkey_vals.index).values))
    df["sid"] = df.dkey.map(d2s); df = df.dropna(subset=["sid", "v"])
    return df.groupby("sid").apply(lambda g_: np.average(g_.v, weights=g_.w), include_groups=False).to_dict()

# ------------------------------------------------------------------ FIG: ladder (paired folds)
lad = main.iloc[[0, 2, 3, 4, 5]]
fig, ax = plt.subplots(figsize=(6.2, 2.9))
xs = np.arange(len(lad)); M_ = np.vstack(lad.folds.values)
for f in range(5):
    ax.plot(xs, M_[:, f], color=GREY, lw=0.9, alpha=0.8, zorder=1, marker="o", ms=2.5)
ax.plot(xs, M_.mean(1), color=BLUE, lw=2, marker="o", ms=6, zorder=3, label="mean of 5 folds")
for x_, v in zip(xs, M_.mean(1)):
    ax.annotate(f"{v:.4f}", (x_, v), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=8, color=DARK)
ax.set_xticks(xs); ax.set_xticklabels(["Bureau only\n(baseline)", "+ ASUSE survey\nfeatures", "+ borrower\nmix",
                                         "+ GNN\nlogit", "+ GNN location\neffect (final)"])
ax.set_ylabel("Test AUC"); ax.set_ylim(0.808, 0.858)
ax.plot([], [], color=GREY, lw=0.9, marker="o", ms=2.5, label="one outer fold")
ax.legend(loc="lower right", frameon=False)
fig.savefig(os.path.join(FD, "fig_ladder.pdf")); plt.close(fig)

# ------------------------------------------------------------------ FIG: forest (ablations)
ce = pd.read_csv(os.path.join(R, "gnn_inxgb", "compare_combo.csv")).set_index("model")
ho = pd.read_csv(os.path.join(R, "gnn_homo", "vs_hetero.csv")).set_index("arm")
fin = bs.set_index(["a", "b"])
A_rows = [("GNN logit + location effect vs base", fin.loc[("final", "base"), "diff"], fin.loc[("final", "base"), "lo"],
           fin.loc[("final", "base"), "hi"], int(fin.loc[("final", "base"), "folds_better"]), True),
          ("GNN logit only vs base", ce.loc["A2 - base", "auc"], ce.loc["A2 - base", "ci_lo"], ce.loc["A2 - base", "ci_hi"],
           int(ce.loc["A2 - base", "better"]), True),
          ("+ location effect vs logit only", ce.loc["AP - A2", "auc"], ce.loc["AP - A2", "ci_lo"], ce.loc["AP - A2", "ci_hi"],
           int(ce.loc["AP - A2", "better"]), False),
          ("+ attention summaries vs logit only", ce.loc["AT - A2", "auc"], ce.loc["AT - A2", "ci_lo"], ce.loc["AT - A2", "ci_hi"],
           int(ce.loc["AT - A2", "better"]), False),
          ("+ geographic embedding vs logit only", ce.loc["AE - A2", "auc"], ce.loc["AE - A2", "ci_lo"], ce.loc["AE - A2", "ci_hi"],
           int(ce.loc["AE - A2", "better"]), False),
          ("+ all three vs logit only", ce.loc["EAP - A2", "auc"], ce.loc["EAP - A2", "ci_lo"], ce.loc["EAP - A2", "ci_hi"],
           int(ce.loc["EAP - A2", "better"]), False)]
B_rows = [(f"{lab} vs heterogeneous", ho.loc[a, "auc_minus_hetero"], ho.loc[a, "ci_lo"], ho.loc[a, "ci_hi"],
           int(ho.loc[a, "folds_better"]), ho.loc[a, "ci_hi"] < 0)
          for a, lab in [("flat", "Flattened hetero graph (GATv2)"), ("gcn", "GCN"), ("gat", "GAT"),
                         ("sage", "GraphSAGE"), ("nograph", "No graph")]]
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.6), gridspec_kw=dict(wspace=1.25))
for ax, rws, ttl in [(axs[0], A_rows, "(a) GNN outputs inside XGBoost"), (axs[1], B_rows, "(b) Graph design, GNN alone")]:
    ys = np.arange(len(rws))[::-1]
    for y_, (lab, m, lo, hi, nb, sig) in zip(ys, rws):
        c = BLUE if (lo > 0) else (ORANGE if hi < 0 else GREY)
        ax.plot([lo * 1e3, hi * 1e3], [y_, y_], color=c, lw=2, solid_capstyle="round")
        ax.plot(m * 1e3, y_, "o", color=c, ms=5.5, mec="white", mew=1)
        ax.annotate(f"{nb}/5", (max(hi * 1e3, 0), y_), xytext=(5, 0), textcoords="offset points", va="center",
                    fontsize=7.5, color=MID)
    ax.axvline(0, color=DARK, lw=0.8); ax.set_yticks(ys); ax.set_yticklabels([r[0] for r in rws], fontsize=7.8)
    ax.set_xlabel(r"$\Delta$AUC $\times 10^{3}$ (95% CI)"); ax.set_title(ttl, loc="left"); ax.grid(axis="y", visible=False)
fig.savefig(os.path.join(FD, "fig_forest.pdf")); plt.close(fig)

# ------------------------------------------------------------------ FIG: subgroups
fig, ax = plt.subplots(figsize=(6.2, 3.1))
yy, labs, ypos = 0, [], []
for dim in sub.dimension.unique():
    s_ = sub[sub.dimension == dim]
    ax.text(-0.6, yy + 0.25, dim, fontsize=8.5, fontweight="bold", color=DARK, transform=ax.get_yaxis_transform(),
            ha="left") if False else None
    for r in s_.itertuples():
        c = BLUE if r.lo > 0 else GREY
        ax.plot([r.lo * 1e3, r.hi * 1e3], [yy, yy], color=c, lw=2, solid_capstyle="round")
        ax.plot(r.diff * 1e3, yy, "o", color=c, ms=5.5, mec="white", mew=1)
        ax.annotate(f"{r.share*100:.0f}% of loans, {r.folds_better}/5", (r.hi * 1e3, yy), xytext=(5, 0),
                    textcoords="offset points", va="center", fontsize=7.3, color=MID)
        labs.append(f"{dim.split()[0] if dim.startswith('Loans') else ''}{r.group}" if False else r.group); ypos.append(yy)
        yy -= 1
    yy -= 0.6
ax.set_yticks(ypos); ax.set_yticklabels(labs); ax.axvline(0, color=DARK, lw=0.8)
ax.set_xlabel(r"AUC gain of final model over base $\times 10^{3}$ (95% CI)"); ax.grid(axis="y", visible=False)
# group brackets
yy = 0
for dim in sub.dimension.unique():
    n_ = (sub.dimension == dim).sum()
    ax.annotate(dim, xy=(0, yy + 0.45), xycoords=("axes fraction", "data"), xytext=(-62, 0), textcoords="offset points",
                fontsize=8, fontweight="bold", color=DARK, ha="left", va="bottom", annotation_clip=False)
    yy -= n_ + 0.6
xmax = max(sub.hi.max() * 1e3, 1); ax.set_xlim(min(sub.lo.min() * 1e3, 0) - 0.3, xmax + 2.6)
fig.savefig(os.path.join(FD, "fig_subgroups.pdf")); plt.close(fig)

# ------------------------------------------------------------------ FIG: calibration (appendix)
fig, ax = plt.subplots(figsize=(3.3, 3.0))
for k, c in [("base", GREY), ("final", BLUE)]:
    p = np.concatenate(P[k]); yk = y[np.concatenate(TE)]
    q = np.quantile(p, np.linspace(0, 1, 21)); b = np.clip(np.searchsorted(q, p, side="right") - 1, 0, 19)
    ax.plot([p[b == i].mean() for i in range(20)], [yk[b == i].mean() for i in range(20)], "o-", color=c, ms=3.5, lw=1.3,
            label=NAMES[k])
ax.plot([0, 1], [0, 1], color=MID, lw=0.8, ls="--"); ax.set_xlim(0, 0.85); ax.set_ylim(0, 0.85)
ax.set_xlabel("Mean predicted PD (20 quantile bins)"); ax.set_ylabel("Observed default rate"); ax.legend(frameon=False, loc="upper left")
fig.savefig(os.path.join(FD, "fig_calibration.pdf")); plt.close(fig)

# ------------------------------------------------------------------ FIG: shrinkage (Fay-Herriot)
dg = pd.read_csv(os.path.join(B, "asuse_domain_diagnostics_level2.csv"))
dg = dg[dg.domain.str.count("_") == 2]   # domain level only
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.8), gridspec_kw=dict(wspace=0.32))
ax = axs[0]
xj = dg.n_fsu.values * np.exp(np.random.default_rng(1).normal(0, 0.06, len(dg)))
ax.scatter(xj, dg.alpha, s=2, color=BLUE, alpha=0.06, lw=0, rasterized=True)
bins = np.unique(np.round(np.logspace(0, np.log10(dg.n_fsu.max() + 1), 14)).astype(int))
med = [(np.sqrt(lo * hi), dg.alpha[(dg.n_fsu >= lo) & (dg.n_fsu < hi)].median()) for lo, hi in zip(bins[:-1], bins[1:])
       if ((dg.n_fsu >= lo) & (dg.n_fsu < hi)).sum() > 30]
ax.plot(*zip(*med), color=DARK, lw=1.8, label="median")
ax.set_xscale("log"); ax.set_xlabel("FSUs sampled in the domain (log scale)"); ax.set_ylabel(r"Weight on direct estimate $\alpha_d$")
ax.set_title(r"(a) Thin domains lean on their parent", loc="left"); ax.legend(frameon=False, loc="upper left"); ax.set_ylim(0, 1)
FEAT = "share_problem_credit"
d1 = dg[(dg.feature == FEAT)]
ax = axs[1]
sc = ax.scatter(d1.direct, d1.shrunk, c=np.log10(d1.n_fsu), cmap=SEQ, s=7, lw=0, alpha=0.9)
lim = [0, np.nanpercentile(d1.direct, 99.5)]
ax.plot(lim, lim, color=MID, lw=0.8, ls="--"); ax.set_xlim(lim); ax.set_ylim(lim)
ax.set_xlabel("Direct (Hájek) estimate"); ax.set_ylabel("Shrunk estimate")
ax.set_title("(b) Share of enterprises citing credit problems", loc="left")
cb = fig.colorbar(sc, ax=ax, fraction=0.045, pad=0.02); cb.set_label("FSUs (log$_{10}$)", fontsize=7.5); cb.outline.set_visible(False)
fig.savefig(os.path.join(FD, "fig_shrinkage.pdf"), dpi=300); plt.close(fig)
print(f"\nSHRINK: domains {dg.domain.nunique()}, median alpha {dg.alpha.median():.3f}, "
      f"median alpha n_fsu<=2 {dg.alpha[dg.n_fsu <= 2].median():.3f}; {FEAT}: sd direct {d1.direct.std():.4f} shrunk {d1.shrunk.std():.4f}")

# ------------------------------------------------------------------ FIG: direct vs shrunk map (rural, one feature)
d1r = d1[d1.domain.str.endswith("_1")].copy(); d1r["dkey"] = d1r.domain.str[:6]
vd, vs = by_shape(d1r.set_index("dkey").direct), by_shape(d1r.set_index("dkey").shrunk)
hi_ = np.nanpercentile(list(vd.values()), 97)
fig, axs = plt.subplots(1, 2, figsize=(6.4, 3.6), gridspec_kw=dict(wspace=0.02))
nm = Normalize(0, hi_)
choropleth(axs[0], vd, SEQ, nm, "(a) Direct survey estimate")
pc_ = choropleth(axs[1], vs, SEQ, nm, "(b) After Fay–Herriot shrinkage")
cb = fig.colorbar(pc_, ax=axs, fraction=0.03, pad=0.01, shrink=0.8); cb.outline.set_visible(False)
cb.set_label("Share of rural enterprises citing credit problems", fontsize=7.5)
fig.savefig(os.path.join(FD, "fig_fh_map.pdf"), dpi=300); plt.close(fig)

# ------------------------------------------------------------------ FIG: location effect map + validation scatter
fig = plt.figure(figsize=(7.0, 3.5)); ax0 = fig.add_axes([0.0, 0.0, 0.5, 1.0]); ax1 = fig.add_axes([0.62, 0.15, 0.36, 0.75])
v = by_shape(dist.set_index("dkey").pl, dist.set_index("dkey").n)
lim = np.nanpercentile(np.abs(list(v.values())), 97)
pc_ = choropleth(ax0, v, DIV, TwoSlopeNorm(0, -lim, lim), "(a) Mean GNN location effect by district")
cb = fig.colorbar(pc_, ax=ax0, fraction=0.035, pad=0.0, shrink=0.7); cb.outline.set_visible(False)
cb.set_label(r"$\bar\pi$ (logit; red = riskier area)", fontsize=7.5)
ax1.scatter(big.pl, big.log_oe, s=np.clip(big.n / 60, 3, 40), color=BLUE, alpha=0.55, lw=0)
z = np.polyfit(big.pl, big.log_oe, 1, w=np.sqrt(big.n)); xx = np.linspace(big.pl.min(), big.pl.max(), 10)
ax1.plot(xx, np.polyval(z, xx), color=DARK, lw=1.2)
ax1.axhline(0, color=MID, lw=0.6); ax1.axvline(0, color=MID, lw=0.6)
ax1.set_xlabel(r"Mean location effect $\bar\pi$ (test loans)"); ax1.set_ylabel("log(observed / expected)\nunder base model")
ax1.set_title(f"(b) Districts with ≥100 test loans (r = {pstat['corr_pl_logoe_w']:.2f})", loc="left")
fig.savefig(os.path.join(FD, "fig_place_map.pdf"), dpi=300); plt.close(fig)

# ------------------------------------------------------------------ FIG: real neighbourhood (10-NN pincode graph)
pf = pd.read_csv(os.path.join(D, "pincode_features.csv"), usecols=["pincode", "lat", "lon", "urban_office_share", "n_offices"])
pf = pf.dropna(subset=["lat", "lon"]).reset_index(drop=True)
from sklearn.neighbors import BallTree
X_ = np.deg2rad(pf[["lat", "lon"]].values); bt = BallTree(X_, metric="haversine")
CEN = 603103 if 603103 in set(pf.pincode) else int(pf.pincode.iloc[0])
c0 = pf[pf.pincode == CEN].iloc[0]
win = pf[(abs(pf.lat - c0.lat) < 0.42) & (abs(pf.lon - c0.lon) < 0.45)].copy()
_, nn = bt.query(np.deg2rad(win[["lat", "lon"]].values), k=11)
segs = []
for i_row, row in enumerate(nn):
    a = win.iloc[i_row]
    for j in row[1:]:
        b = pf.iloc[j]; segs.append([(a.lon, a.lat), (b.lon, b.lat)])
fig, ax = plt.subplots(figsize=(5.6, 4.6))
ax.add_collection(LineCollection(segs, color="#b9b9b9", lw=0.35, zorder=1))
# district outlines of the window
wdk = set(win.pincode.map(pin2d).dropna()); sids = set(d2s.reindex(list(wdk)).dropna())
for sid in sids:
    for rg in shapes.get(sid, []):
        ax.plot(rg[:, 0], rg[:, 1], color=DARK, lw=0.8, zorder=2)
u = win.urban_office_share.fillna(0)
ax.scatter(win.lon[u < 0.5], win.lat[u < 0.5], s=9, color=AQUA, zorder=3, lw=0.3, edgecolor="white", label="mostly branch offices (rural)")
ax.scatter(win.lon[u >= 0.5], win.lat[u >= 0.5], s=9, color=ORANGE, zorder=3, lw=0.3, edgecolor="white", label="mostly sub/head offices (urban)")
_, nn0 = bt.query(np.deg2rad([[c0.lat, c0.lon]]), k=11)
for j in nn0[0][1:]:
    b = pf.iloc[j]; ax.plot([c0.lon, b.lon], [c0.lat, b.lat], color=BLUE, lw=1.4, zorder=4)
ax.scatter([c0.lon], [c0.lat], s=60, marker="*", color=BLUE, zorder=5, edgecolor="white", lw=0.5, label=f"pincode {CEN} and its 10 neighbours")
ax.set_xlim(c0.lon - 0.45, c0.lon + 0.45); ax.set_ylim(c0.lat - 0.42, c0.lat + 0.42); ax.set_aspect(1 / np.cos(np.deg2rad(c0.lat)))
ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude"); ax.grid(False)
ax.legend(loc="lower left", frameon=True, framealpha=0.92, edgecolor="none", fontsize=7.5)
fig.savefig(os.path.join(FD, "fig_realgraph.pdf"), dpi=300); plt.close(fig)
print(f"\nREALGRAPH centre {CEN}: {len(win)} pincodes in window, {len(sids)} district shapes, districts {sorted(wdk)}")
print("done")
