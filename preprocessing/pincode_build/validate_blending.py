# Leave-one-domain-out test of the Step B spatial blending: hide a well-sampled domain, rebuild it from the other
# domains of the same sector at its own pincodes' locations, and score against its held-out DIRECT survey estimate.
# Every variant is scored on the same hidden domains, so the survey noise in the target is a constant offset and
# the ranking between variants is fair. The region fallback is recomputed WITHOUT the hidden domain.
import os
import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EARTH_KM = 6371.0088
MIN_FSU_EVAL = 8          # evaluate on domains with enough FSUs that the direct estimate is a usable target
KMAX = 10                 # donor domains pre-computed per recipient point

F = pd.read_csv(os.path.join(BASE, "asuse_domain_features_level2.csv"),
                dtype={"nss_region": str, "district": str, "sector": str}).set_index("domain")
diag = pd.read_csv(os.path.join(BASE, "asuse_domain_diagnostics_level2.csv"),
                   usecols=["domain", "feature", "neff", "direct", "n_fsu"])
FEATS = sorted(set(diag["feature"]) & set(F.columns))
F["neff"] = diag.groupby("domain")["neff"].median().reindex(F.index)
F["rel"] = np.maximum(1.0, np.log1p(F["neff"]))
DIRECT = diag.pivot_table(index="domain", columns="feature", values="direct").reindex(index=F.index, columns=FEATS)
Fv = F[FEATS].to_numpy()
drow = {d: i for i, d in enumerate(F.index)}

# donor points = (pincode, domain) at the mean of its offices' coordinates (offices with a single code only)
o = pd.read_csv(os.path.join(BASE, "pincode_outputs", "office_assignment.csv"), dtype={"sector": str, "dkeys": str})
o = o[o["dkeys"].notna() & ~o["dkeys"].fillna("").str.contains(";")]
o["domain"] = o["dkeys"] + "_" + o["sector"]
o = o[o["domain"].isin(drow)]
pts = o.groupby(["sector", "pincode", "domain"], as_index=False).agg(lat=("lat", "mean"), lon=("lon", "mean"),
                                                                    n=("lat", "size"))

# region / state / national neff-weighted sums so the fallback can exclude the hidden domain
F["region"], F["state"] = F["nss_region"], F["nss_region"].str[:2]
wsum = {}
for lvl in ["region", "state"]:
    for (k, s), g in F.groupby([lvl, "sector"]):
        wsum[(lvl, k, s)] = ((g[FEATS].to_numpy() * g["neff"].to_numpy()[:, None]).sum(0), g["neff"].sum())
for s, g in F.groupby("sector"):
    wsum[("nat", "", s)] = ((g[FEATS].to_numpy() * g["neff"].to_numpy()[:, None]).sum(0), g["neff"].sum())


def fallback_excl(d):
    r = F.loc[d]
    own = Fv[drow[d]] * r["neff"]
    for key in [("region", r["region"], r["sector"]), ("state", r["state"], r["sector"]), ("nat", "", r["sector"])]:
        S, W = wsum[key]
        if W - r["neff"] > 1e-9:
            return (S - own) / (W - r["neff"]), key[0]


eval_doms = [d for d in F.index if F.at[d, "n_fsu"] >= MIN_FSU_EVAL]
results = []
for s, P in pts.groupby("sector"):
    P = P.reset_index(drop=True)
    tree = BallTree(np.radians(P[["lat", "lon"]].to_numpy()), metric="haversine")
    rec = P[P["domain"].isin(eval_doms)].reset_index(drop=True)
    dist, idx = tree.query(np.radians(rec[["lat", "lon"]].to_numpy()), k=min(600, len(P)))
    dist *= EARTH_KM
    pdom = P["domain"].to_numpy()
    D_dom = np.full((len(rec), KMAX), -1)
    D_km = np.full((len(rec), KMAX), np.inf)
    for i, own in enumerate(rec["domain"].to_numpy()):
        seen = 0
        got = set()
        for dk, j in zip(dist[i], idx[i]):
            dm = pdom[j]
            if dm == own or dm in got:
                continue
            got.add(dm)
            D_dom[i, seen], D_km[i, seen] = drow[dm], dk
            seen += 1
            if seen == KMAX:
                break
    rec["fb"] = [None] * len(rec)
    FB = np.vstack([fallback_excl(d)[0] for d in rec["domain"]])
    results.append((s, rec, D_dom, D_km, FB))
print("eval domains:", {s: r[0]["domain"].nunique() for s, *r in [(s, rec) for s, rec, *_ in results]})


def score(sigma, K, use_rel, trust_mode, only=None):
    out = {}
    for s, rec, D_dom, D_km, FB in results:
        dd, dk = D_dom[:, :K], D_km[:, :K]
        valid = dd >= 0
        kern = np.exp(-dk ** 2 / (2 * sigma ** 2)) if sigma else np.where(np.arange(K) == 0, 1.0, 0.0)[None, :] * 1.0
        rel = np.where(valid, F["rel"].to_numpy()[np.maximum(dd, 0)], 0.0) if use_rel else valid * 1.0
        w = kern * rel * valid
        sw = w.sum(1)
        donor = np.einsum("ik,ikf->if", w, Fv[np.maximum(dd, 0)]) / np.where(sw > 0, sw, 1)[:, None]
        nearest = dk[:, 0]
        neff_d = sw ** 2 / np.maximum((w ** 2).sum(1), 1e-300)
        fail = (nearest >= 300) | (sw <= 0)
        t_k = np.exp(-nearest ** 2 / (2 * (sigma or 75) ** 2))
        trust = {"always": t_k, "literal": np.where(fail, t_k, 1.0), "none": np.where(sw > 0, 1.0, 0.0),
                 "fallback_only": np.zeros_like(t_k)}[trust_mode]
        pred = trust[:, None] * donor + (1 - trust[:, None]) * FB
        agg = pd.DataFrame(pred * rec["n"].to_numpy()[:, None], columns=FEATS).groupby(rec["domain"].to_numpy()).sum()
        agg = agg.div(rec.groupby("domain")["n"].sum().reindex(agg.index), axis=0)
        truth = DIRECT.loc[agg.index]
        err = (agg - truth) ** 2
        var = truth.var()
        nmse = (err.mean() / var).replace([np.inf], np.nan)
        out[s] = float(nmse.mean())
    return out


rows = []
rows.append(("region fallback only (no donors)", score(75, 3, False, "fallback_only")))
rows.append(("nearest single donor, no fallback", score(None, 1, False, "none")))
for sig in [15, 25, 40, 50, 75, 100, 150]:
    for K in [3, 5, 10]:
        for use_rel in [True, False]:
            for tm in ["literal", "always"]:
                rows.append((f"sigma={sig:>3} K={K:>2} rel={'log(1+neff)' if use_rel else 'none       '} trust={tm}",
                             score(sig, K, use_rel, tm)))
res = pd.DataFrame([(n, v["1"], v["2"]) for n, v in rows], columns=["variant", "rural_nmse", "urban_nmse"])
res["mean_nmse"] = res[["rural_nmse", "urban_nmse"]].mean(1)
res.to_csv(os.path.join(BASE, "pincode_outputs", "blending_validation.csv"), index=False)
pd.set_option("display.width", 200)
print("normalised MSE vs held-out direct estimate (lower is better; 1.0 = no better than the eval-set mean)")
print(res.head(2).to_string(index=False))
print("\nbest 12 variants:")
print(res.iloc[2:].sort_values("mean_nmse").head(12).to_string(index=False))
spec = res[res.variant.str.contains("sigma= 75 K= 3 rel=log") & res.variant.str.contains("literal")]
print("\noriginal specification:"); print(spec.to_string(index=False))


# ---- separate bandwidths: sigma_w for weighting donors against each other, sigma_t for trusting them at all
def score2(sig_w, sig_t, K=10):
    out = {}
    for s, rec, D_dom, D_km, FB in results:
        dd, dk = D_dom[:, :K], D_km[:, :K]
        valid = dd >= 0
        w = np.exp(-dk ** 2 / (2 * sig_w ** 2)) * np.where(valid, F["rel"].to_numpy()[np.maximum(dd, 0)], 0)
        sw = w.sum(1)
        donor = np.einsum("ik,ikf->if", w, Fv[np.maximum(dd, 0)]) / np.where(sw > 0, sw, 1)[:, None]
        t = np.where(sw > 0, np.exp(-dk[:, 0] ** 2 / (2 * sig_t ** 2)), 0.0)
        pred = t[:, None] * donor + (1 - t[:, None]) * FB
        agg = pd.DataFrame(pred * rec["n"].to_numpy()[:, None], columns=FEATS).groupby(rec["domain"].to_numpy()).sum()
        agg = agg.div(rec.groupby("domain")["n"].sum().reindex(agg.index), axis=0)
        truth = DIRECT.loc[agg.index]
        out[s] = float((((agg - truth) ** 2).mean() / truth.var()).mean())
    return out


grid = []
for sw_ in [10, 25, 50, 75, 150]:
    for st_ in [5, 10, 15, 20, 30, 50]:
        v = score2(sw_, st_)
        grid.append((sw_, st_, v["1"], v["2"], (v["1"] + v["2"]) / 2))
g2 = pd.DataFrame(grid, columns=["sigma_weight", "sigma_trust", "rural", "urban", "mean"])
print("\nseparate bandwidths (K=10, rel weights), best 8:")
print(g2.sort_values("mean").head(8).to_string(index=False))
print("\nmedian nearest-donor km in this test:", {s: round(float(np.median(r[3][:, 0])), 1) for s, *r in
                                                [(s, *x) for s, *x in results]})

# ---- residual correlogram: how alike are two domains' deviations from their own region mean, by distance?
cw = pd.read_csv(os.path.join(BASE, "gnn_outputs", "district_crosswalk.csv"), dtype=str).set_index("dkey")
F["lat"] = (F["nss_region"] + "_" + F["district"]).map(cw["lat"].astype(float))
F["lon"] = (F["nss_region"] + "_" + F["district"]).map(cw["lon"].astype(float))
print("\nresidual correlation (domain feature minus its region x sector mean), pairs of domains, same sector:")
rows = []
for s, G in F[F["n_fsu"] >= MIN_FSU_EVAL].groupby("sector"):
    Rm = G[FEATS] - G.groupby("region")[FEATS].transform("mean")
    Z = ((Rm - Rm.mean()) / Rm.std()).fillna(0).to_numpy()
    xy = np.radians(G[["lat", "lon"]].to_numpy())
    reg = G["region"].to_numpy()
    i, j = np.triu_indices(len(G), 1)
    dlat, dlon = xy[j, 0] - xy[i, 0], xy[j, 1] - xy[i, 1]
    a = np.sin(dlat / 2) ** 2 + np.cos(xy[i, 0]) * np.cos(xy[j, 0]) * np.sin(dlon / 2) ** 2
    dkm = 2 * EARTH_KM * np.arcsin(np.sqrt(a))
    prod = (Z[i] * Z[j]).mean(1)
    same = reg[i] == reg[j]
    for lo, hi in [(0, 50), (50, 100), (100, 200), (200, 400), (400, 5000)]:
        for sr in [True, False]:
            m = (dkm >= lo) & (dkm < hi) & (same == sr)
            if m.sum() >= 30:
                rows.append((s, f"{lo}-{hi} km", "same region" if sr else "other region", int(m.sum()),
                             round(float(prod[m].mean()), 3)))
print(pd.DataFrame(rows, columns=["sector", "distance", "pair", "n_pairs", "mean_residual_corr"]).to_string(index=False))
