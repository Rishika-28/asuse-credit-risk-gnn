"""Steps 1-2 after the data diagnostics: honest validation of the ASUSE / area gains, and segment-specific area rates.

SCHEMES (5 outer folds each, tuned XGBoost setting from tune.py)
  R  the original random stratified folds (compare.py / tune.py / stack.py)
  G  repeat-applicant folds: rows with an identical full bureau vector (2.1% of rows) always share a fold
  D  district held out: whole districts (dominant district of the pincode) are test-only, so test pincodes have
     no training loans and ASUSE / lat-lon must carry the area signal
ARMS
  tA bureau | tC bureau+lat/lon | tB bureau+Level 2 ASUSE | tB+TE + hierarchical area default rates (7 cols)
  tB+TE+seg  + the same rates computed separately per borrower segment (retail only / MFI only / both / none)
  For R, tA/tC/tB already exist in folds_tuned.csv (same setting and folds) and are not refitted.
LEAKAGE CONTROL
  Area rates for training rows are out-of-fold over 5 inner folds built with the SAME grouping as the outer scheme
  (so in D a training loan's own district is hidden from its rates, exactly as for test loans). Test rows use all
  training rows. Observed/expected rates use an out-of-fold light bureau XGBoost margin (top 500 bureau features
  ranked by this split's own tA model; R reuses the margin saved by gnn_feats.py).
  Early-stopping rows are a 10% slice of training GROUPS for G and D.
Results: results/robust.csv (appended per fit, rerun resumes). SMOKE=1: fold 0 of each scheme, 20 rounds.
"""
import os, time, json, hashlib, threading
import numpy as np, pandas as pd, pyarrow.parquet as pq, xgboost as xgb
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold, GroupKFold, train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score, log_loss

HERE = os.path.dirname(os.path.abspath(__file__))
D, R = os.path.join(HERE, "data"), os.path.join(HERE, "results")
SMOKE = os.environ.get("SMOKE") == "1"
OD = os.path.join(R, "robust_smoke" if SMOKE else "robust"); os.makedirs(OD, exist_ok=True)
OUT = os.path.join(OD, os.environ.get("OUT_NAME", "robust.csv"))
SAVE_PRED = os.environ.get("SAVE_PRED") == "1"            # save test-fold probabilities (for stacking with the GNN)
SCHEMES = os.environ.get("SCHEMES", "R,G").split(",")     # D (district held out) dropped 2026-12-05
ONLY = os.environ.get("ONLY_ARMS")                         # comma-separated subset of arms
NROUND, MROUND = (20, 20) if SMOKE else (4000, 3000)
t0 = time.time()
log = lambda *a: print(f"[{time.time() - t0:7.0f}s]", *a, flush=True)

# ---- memory guard (same as compare.py)
MAX_RSS_GB, MIN_AVAIL_GB = float(os.environ.get("MAX_RSS_GB", 11)), float(os.environ.get("MIN_AVAIL_GB", 6))
PEAK = [0.0]


def _kb(path, key):
    with open(path) as f:
        for line in f:
            if line.startswith(key):
                return int(line.split()[1])
    return 0


def _guard():
    while True:
        rss, avail = _kb("/proc/self/status", "VmRSS:") / 2**20, _kb("/proc/meminfo", "MemAvailable:") / 2**20
        PEAK[0] = max(PEAK[0], rss)
        if rss > MAX_RSS_GB or avail < MIN_AVAIL_GB:
            print(f"MEMORY GUARD: rss {rss:.1f} GB, machine available {avail:.1f} GB -> exiting", flush=True)
            os._exit(3)
        time.sleep(1)


threading.Thread(target=_guard, daemon=True).start()

# ---- bureau features (same cleaning as compare.py) + a hash of the FULL raw bureau vector for repeat applicants
PQF = os.path.join(D, "final_iitm.parquet")
meta = pq.read_table(PQF, columns=["pincode", "tarvar"]).to_pandas()
y = meta.tarvar.astype(int).values
pin = meta.pincode.astype(int).values
N = len(y)
allf = [c for c in pq.ParquetFile(PQF).schema_arrow.names if c not in ("pincode", "tarvar", "applied_loan_id_hash")]
feat = [c for c in allf if not c.startswith("cnt_retail_enquiries_")]
batches = lambda: (feat[i:i + 200] for i in range(0, len(feat), 200))
keep, seen = [], set()
for cols in batches():
    t = pq.read_table(PQF, columns=cols)
    for c in cols:
        col = t.column(c).to_numpy(zero_copy_only=False).astype(np.float32)
        if np.nanmin(col) == np.nanmax(col):
            continue
        h = hashlib.md5(np.nan_to_num(col, nan=-7.77e7).tobytes()).hexdigest()
        if h in seen:
            continue
        seen.add(h); keep.append(c)
bureau = keep
X = np.empty((N, len(bureau)), dtype=np.float32)
pos = {c: j for j, c in enumerate(bureau)}
for cols in batches():
    cols = [c for c in cols if c in pos]
    t = pq.read_table(PQF, columns=cols)
    for c in cols:
        X[:, pos[c]] = t.column(c).to_numpy(zero_copy_only=False)
del t
NB = X.shape[1]
hsh = np.zeros(N, dtype=np.uint64)
for i in range(0, len(allf), 200):
    tb = pq.read_table(PQF, columns=allf[i:i + 200]).to_pandas()
    hsh = hsh * np.uint64(1000003) ^ pd.util.hash_pandas_object(tb, index=False).values
del tb
dup_g = np.unique(hsh, return_inverse=True)[1]
log(f"bureau matrix {X.nbytes / 2**30:.2f} GB, {NB} features; rows in repeat groups {(np.bincount(dup_g)[dup_g] > 1).mean():.4f}"
    f" | peak rss {PEAK[0]:.1f} GB")

# ---- borrower segment
sg = pq.read_table(PQF, columns=["credit_age_months_all", "credit_age_months_mfi", "credit_age_months_retail"]).to_pandas()
a_all, a_mfi, a_ret = (sg[c].to_numpy(np.float64) for c in sg.columns)
has_m, has_r = ~np.isnan(a_mfi) & (a_mfi > 0), ~np.isnan(a_ret) & (a_ret > 0)
seg = np.where(has_m & has_r, 2, np.where(has_m, 1, np.where(has_r, 0, 3)))
log("segments (0 retail only, 1 MFI only, 2 both, 3 none): shares", np.round(np.bincount(seg, minlength=4) / N, 3).tolist(),
    "default", [round(float(y[seg == s].mean()), 3) for s in range(4)])

# ---- Level 2 ASUSE features and lat/lon (same as compare.py)
sec = pd.read_csv(os.path.join(D, "pincode_sector_features.csv"))
AF = list(sec.columns[sec.columns.get_loc("share_mixed_activity"):])
rur = sec[sec.sector == 1].set_index("pincode")[AF].add_prefix("r_")
urb = sec[sec.sector == 2].set_index("pincode")[AF].add_prefix("u_")
mixed = pd.read_csv(os.path.join(D, "pincode_features.csv")).set_index("pincode")
asuse = rur.join(urb, how="outer").join(mixed[["urban_office_share"]], how="outer")
A_X = asuse.reindex(pin).to_numpy(np.float32)
L_X = mixed[["lat", "lon"]].reindex(pin).to_numpy(np.float32)

# ---- district / region of each loan (dominant domain of its pincode, as in gnn_feats.py)
wts = pd.read_csv(os.path.join(D, "gnn", "pincode_domain_weights.csv"))
main = wts.sort_values("n_offices").groupby("pincode").domain.last()
st = mixed.state_code.astype("Int64").astype(str).reindex(pin).to_numpy(dtype=object)
ldist = pd.Series(main.str[:6]).reindex(pin).to_numpy(dtype=object)
lreg = pd.Series(main.str[:3]).reindex(pin).to_numpy(dtype=object)
miss = np.array([not isinstance(v, str) for v in ldist])
ldist[miss] = np.array([f"p{p}" for p in pin[miss]], dtype=object); lreg[miss] = np.array([f"s{s}" for s in st[miss]], dtype=object)
pin_c = np.unique(pin, return_inverse=True)[1]
dist_c = np.unique(ldist.astype(str), return_inverse=True)[1]
reg_c = np.unique(lreg.astype(str), return_inverse=True)[1]
log(f"pincodes {pin_c.max() + 1}, districts {dist_c.max() + 1} ({miss.mean():.4f} of rows without a district use their pincode),"
    f" regions {reg_c.max() + 1}")
segc = lambda c: c * 4 + seg

# ---- tuned XGBoost (identical to stack.py)
BEST = json.loads(pd.read_csv(os.path.join(R, "tune_search.csv")).sort_values("auc", ascending=False).iloc[0].cfg)
BASE = dict(objective="binary:logistic", tree_method="hist", device="cuda", eta=0.05, max_bin=256,
            eval_metric="logloss", seed=0, max_depth=6, min_child_weight=5, subsample=0.8, colsample_bytree=0.5,
            reg_lambda=1.0, reg_alpha=0.0, gamma=0.0)
LP = dict(objective="binary:logistic", tree_method="hist", device="cuda", max_depth=8, eta=0.1, subsample=0.8,
          colsample_bytree=0.5, min_child_weight=5, max_bin=256, eval_metric="logloss", seed=0)
log(f"tuned setting {BEST}")


def rows(parts, idx):
    out = np.empty((len(idx), sum(p.shape[1] for p in parts)), dtype=np.float32); j = 0
    for p in parts:
        out[:, j:j + p.shape[1]] = p[idx]; j += p.shape[1]
    return out


def fit(parts, fit_idx, es_idx, ev_idx):
    ts = time.time()
    m_ = rows(parts, fit_idx); dtr = xgb.QuantileDMatrix(m_, label=y[fit_idx], max_bin=256); del m_
    m_ = rows(parts, es_idx); des = xgb.QuantileDMatrix(m_, label=y[es_idx], ref=dtr); del m_
    bst = xgb.train({**BASE, **BEST}, dtr, num_boost_round=NROUND, evals=[(des, "es")], early_stopping_rounds=150,
                    verbose_eval=False)
    del dtr, des
    m_ = rows(parts, ev_idx); dte = xgb.DMatrix(m_); del m_
    p = bst.predict(dte, iteration_range=(0, bst.best_iteration + 1)); del dte
    gain = {int(k[1:]): v for k, v in bst.get_score(importance_type="total_gain").items()}
    res = dict(auc=roc_auc_score(y[ev_idx], p), pr_auc=average_precision_score(y[ev_idx], p),
               logloss=log_loss(y[ev_idx], p), best_iter=bst.best_iteration, secs=round(time.time() - ts))
    del bst
    return res, gain, p


def margin(tr_idx, pr_idx, cols, groups):
    fi, es = es_split(tr_idx, groups, 7)
    dtr = xgb.QuantileDMatrix(X[np.ix_(fi, cols)], label=y[fi], max_bin=256)
    des = xgb.QuantileDMatrix(X[np.ix_(es, cols)], label=y[es], ref=dtr)
    bst = xgb.train(LP, dtr, MROUND, evals=[(des, "es")], early_stopping_rounds=100, verbose_eval=False)
    del dtr, des
    out = bst.predict(xgb.DMatrix(X[np.ix_(pr_idx, cols)]), output_margin=True, iteration_range=(0, bst.best_iteration + 1))
    del bst
    return out.astype(np.float32)


def es_split(tr_idx, groups, seed):
    """10% early-stopping rows: stratified random (R) or whole groups (G, D)."""
    if groups is None:
        return train_test_split(tr_idx, test_size=0.1, stratify=y[tr_idx], random_state=seed)
    ug = np.unique(groups[tr_idx]); rng = np.random.default_rng(seed)
    pick = set(rng.choice(ug, max(1, int(round(0.1 * len(ug)))), replace=False).tolist())
    m = np.array([g in pick for g in groups[tr_idx]])
    return tr_idx[~m], tr_idx[m]


def hier(lab, levels, e, r0, o0, a_r=(50.0, 30.0, 20.0), a_e=(10.0, 5.0, 3.0)):
    """Empirical-Bayes chain coarse -> fine over row-level codes; returns per-row (rate, O/E) per level and n at the finest."""
    rp, op, outs = r0, o0, []
    for codes, ar, ae in zip(levels, a_r, a_e):
        m = codes.max() + 1; c = codes[lab]
        n_ = np.bincount(c, minlength=m); y_ = np.bincount(c, y[lab], m); e_ = np.bincount(c, e[lab], m)
        r = (y_[codes] + ar * rp) / (n_[codes] + ar); o = (y_[codes] + ae * op) / (e_[codes] + ae)
        outs.append((r, o)); rp, op = r, o
    return outs, n_[levels[-1]]


lg = lambda r: np.log(np.clip(r, 1e-4, 1 - 1e-4) / (1 - np.clip(r, 1e-4, 1 - 1e-4)))


def area_feats(lab, tgt, e):
    """7 plain + 7 segment-specific area columns for rows tgt, using labels of rows lab only."""
    pbar = y[lab].mean()
    (reg, dis, pn), npin = hier(lab, [reg_c, dist_c, pin_c], e, np.full(N, pbar), np.ones(N))
    plain = np.c_[lg(pn[0]), lg(dis[0]), lg(reg[0]), np.log(pn[1]), np.log(dis[1]), np.log(reg[1]), np.log1p(npin)][tgt]
    ns = np.bincount(seg[lab], minlength=4); ys = np.bincount(seg[lab], y[lab], 4); es_ = np.bincount(seg[lab], e[lab], 4)
    r0 = ((ys + 50 * pbar) / (ns + 50))[seg]; o0 = ((ys + 10) / (es_ + 10))[seg]
    (reg, dis, pn), npin = hier(lab, [segc(reg_c), segc(dist_c), segc(pin_c)], e, r0, o0)
    sgf = np.c_[lg(pn[0]), lg(dis[0]), lg(reg[0]), np.log(pn[1]), np.log(dis[1]), np.log(reg[1]), np.log1p(npin)][tgt]
    return plain.astype(np.float32), sgf.astype(np.float32)


TE_N = ["te_rate_pin", "te_rate_dist", "te_rate_reg", "te_oe_pin", "te_oe_dist", "te_oe_reg", "te_logn_pin"]
SEG_N = ["seg_" + c for c in TE_N]


def outer_splits(scheme):
    z = np.zeros(N)
    if scheme == "R":
        return list(StratifiedKFold(5, shuffle=True, random_state=0).split(z, y)), None
    if scheme == "G":
        return list(StratifiedGroupKFold(5, shuffle=True, random_state=0).split(z, y, dup_g)), dup_g
    perm = np.random.default_rng(0).permutation(dist_c.max() + 1)   # GroupKFold balances sizes; permute ids first
    return list(GroupKFold(5).split(z, y, perm[dist_c])), dist_c


def inner_splits(scheme, tr, groups):
    z = np.zeros(len(tr))
    if scheme == "R":
        sp = StratifiedKFold(5, shuffle=True, random_state=1).split(z, y[tr])
    elif scheme == "G":
        sp = StratifiedGroupKFold(5, shuffle=True, random_state=1).split(z, y[tr], groups[tr])
    else:
        perm = np.random.default_rng(1).permutation(groups.max() + 1)
        sp = GroupKFold(5).split(z, y[tr], perm[groups[tr]])
    return [(tr[a], tr[b]) for a, b in sp]


done = set()
if os.path.exists(OUT):
    prev = pd.read_csv(OUT); done = set(zip(prev.scheme, prev.arm, prev.fold))
ARMS = ["tA_bureau", "tC_bureau+latlon", "tB_bureau+asuse", "tB+TE", "tB+TE+seg", "tB+TE+mix"]
if ONLY:
    ARMS = ONLY.split(",")


def mix_feats(tr, O, topcols):
    """Borrower mix of each loan's pincode and district, from TRAINING loans' features only (no labels; O is the
    out-of-fold bureau margin, so its training-row values never saw their own label). A training loan is left out of
    its own area's means. Columns: mean predicted risk, segment shares (retail only / MFI only / both),
    log #loans, means of the top bureau features (missing -> training median)."""
    V = [1 / (1 + np.exp(-O)), (seg == 0).astype(float), (seg == 1).astype(float), (seg == 2).astype(float)]
    for j in topcols:
        v = X[:, j].astype(np.float64); V.append(np.where(np.isnan(v), np.nanmedian(v[tr]), v))
    V = np.stack(V, 1); inlab = np.zeros(N, bool); inlab[tr] = True
    out, names = [], []
    for nm, codes in (("pin", pin_c), ("dist", dist_c)):
        m = codes.max() + 1
        n_ = np.bincount(codes[tr], minlength=m)[codes] - inlab
        S = np.stack([np.bincount(codes[tr], V[tr, k], m) for k in range(V.shape[1])], 1)[codes] - V * inlab[:, None]
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = np.where(n_[:, None] > 0, S / np.maximum(n_, 1)[:, None], np.nan)
        out += [mean, np.log1p(n_)[:, None]]
        names += [f"mix_{nm}_{c}" for c in ["risk", "sh_retail", "sh_mfi", "sh_both"] + [bureau[j] for j in topcols]] + [f"mix_{nm}_logn"]
    return np.hstack(out).astype(np.float32), names


for scheme in SCHEMES:
    splits, groups = outer_splits(scheme)
    for fold, (tr, te) in enumerate(splits):
        if SMOKE and fold > 0:
            break
        todo = [a for a in ARMS if (scheme, a, fold) not in done and not (scheme == "R" and a[:3] in ("tA_", "tC_", "tB_"))]
        if not todo:
            continue
        fit_idx, es_idx = es_split(tr, groups, fold)
        overlap = len(np.intersect1d(np.unique(pin[te]), np.unique(pin[tr]))) / len(np.unique(pin[te]))
        log(f"== scheme {scheme} fold {fold}: train {len(tr)}, test {len(te)} (default {y[te].mean():.3f}); "
            f"test pincodes that also have training loans: {overlap:.3f}")
        for arm in todo:
            if arm.startswith("tB+"):
                continue
            parts = {"tA_bureau": [X], "tC_bureau+latlon": [X, L_X], "tB_bureau+asuse": [X, A_X]}[arm]
            res, g, p = fit(parts, fit_idx, es_idx, te)
            if SAVE_PRED:
                np.save(os.path.join(OD, f"pred_{scheme}_{arm}_f{fold}.npy"), p.astype(np.float32))
            pd.DataFrame([dict(scheme=scheme, arm=arm, fold=fold, **res)]).to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False)
            if arm == "tA_bureau":
                pd.Series(g, dtype=float).to_csv(os.path.join(OD, f"gain_tA_{scheme}_f{fold}.csv"))
            log(scheme, arm, f"fold {fold}", {k: round(v, 5) if isinstance(v, float) else v for k, v in res.items()},
                f"| peak rss {PEAK[0]:.1f} GB")
        te_arms = [a for a in todo if a.startswith("tB+")]
        if not te_arms:
            continue
        # out-of-fold bureau margin for observed/expected rates
        if scheme == "R":
            O = np.load(os.path.join(R, "gnn", f"feats_f{fold}.npz"))["O"].astype(np.float64)
        else:
            gA = pd.read_csv(os.path.join(OD, f"gain_tA_{scheme}_f{fold}.csv"), index_col=0).iloc[:, 0]
            top = [int(i) for i in gA.sort_values(ascending=False).index][:500]
            O = np.full(N, np.nan)
            for itr, ite in inner_splits(scheme, tr, groups):
                O[ite] = margin(itr, ite, top, groups)
            O[te] = margin(tr, te, top, groups)
            log(f"  margins done: inner OOF AUC {roc_auc_score(y[tr], O[tr]):.4f}, test AUC {roc_auc_score(y[te], O[te]):.4f}")
        e = 1 / (1 + np.exp(-O))
        TEf, SGf = np.zeros((N, 7), np.float32), np.zeros((N, 7), np.float32)
        for itr, ite in inner_splits(scheme, tr, groups):
            TEf[ite], SGf[ite] = area_feats(itr, ite, e)
        TEf[te], SGf[te] = area_feats(tr, te, e)
        log(f"  area rates: AUC of te_rate_pin on test {roc_auc_score(y[te], TEf[te, 0]):.4f}, "
            f"seg_te_rate_pin {roc_auc_score(y[te], SGf[te, 0]):.4f}; margin + te_oe_pin offset "
            f"{roc_auc_score(y[te], O[te] + TEf[te, 3]):.4f}, + seg offset {roc_auc_score(y[te], O[te] + SGf[te, 3]):.4f}")
        if "tB+TE+mix" in te_arms:
            gA = pd.read_csv(os.path.join(OD, f"gain_tA_{scheme}_f{fold}.csv"), index_col=0).iloc[:, 0]
            MXf, MX_N = mix_feats(tr, O, [int(i) for i in gA.sort_values(ascending=False).index][:10])
            log(f"  borrower mix: AUC of mix_pin_risk on test {roc_auc_score(y[te], np.nan_to_num(MXf[te, 0], nan=0.15)):.4f}")
        for arm in te_arms:
            if arm == "tB+TE":
                parts, names = [X, A_X, TEf], TE_N
            elif arm == "tB+TE+seg":
                parts, names = [X, A_X, TEf, SGf], TE_N + SEG_N
            else:
                parts, names = [X, A_X, TEf, MXf], TE_N + MX_N
            res, g, p = fit(parts, fit_idx, es_idx, te)
            if SAVE_PRED:
                np.save(os.path.join(OD, f"pred_{scheme}_{arm}_f{fold}.npy"), p.astype(np.float32))
                np.save(os.path.join(OD, f"te_idx_{scheme}_f{fold}.npy"), te)
            tot = sum(g.values()); ex = {names[i - NB - A_X.shape[1]]: v for i, v in g.items() if i >= NB + A_X.shape[1]}
            row = dict(scheme=scheme, arm=arm, fold=fold, **res, extra_gain_share=sum(ex.values()) / tot)
            pd.DataFrame([row]).to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False)
            pd.Series(ex, dtype=float).to_csv(os.path.join(OD, f"gain_{arm}_{scheme}_f{fold}.csv"))
            log(scheme, arm, f"fold {fold}", {k: round(v, 5) if isinstance(v, float) else v for k, v in row.items()
                                              if k not in ("scheme", "arm", "fold")}, f"| peak rss {PEAK[0]:.1f} GB")
        del TEf, SGf, O, e
        MXf = None

# ---- summary
res_ = pd.read_csv(OUT)
ref = pd.read_csv(os.path.join(R, "folds_tuned.csv")).assign(scheme="R")
allr = pd.concat([res_, ref[ref.arm.isin(ARMS)]], ignore_index=True)
log("\n" + allr.groupby(["scheme", "arm"])[["auc", "pr_auc", "logloss", "best_iter"]].agg(["mean", "std"]).round(5).to_string())
for sch in ("R", "G", "D"):
    w = allr[allr.scheme == sch].pivot_table(index="fold", columns="arm", values="auc")
    for a_, b_ in [("tC_bureau+latlon", "tA_bureau"), ("tB_bureau+asuse", "tA_bureau"), ("tB_bureau+asuse", "tC_bureau+latlon"),
                   ("tB+TE", "tB_bureau+asuse"), ("tB+TE+seg", "tB+TE"), ("tB+TE+mix", "tB+TE")]:
        if a_ in w and b_ in w:
            d = (w[a_] - w[b_]).dropna()
            log(f"[{sch}] AUC {a_} - {b_} per fold: {d.round(5).tolist()}  mean {d.mean():+.5f}  sd {d.std():.5f}")
log(f"done | peak rss {PEAK[0]:.1f} GB")
