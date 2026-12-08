"""Check only (2026-12-05): LightGBM and XGBoost, each tuned with Optuna, on the same data as the best
XGBoost. No stacking.

Folds   repeat-applicant-grouped (scheme G of robust_cv.py), early stopping on 10% of training groups.
Data    bureau (2,280 cleaned columns) + Level 2 ASUSE (175) + 7 hierarchical area default rates, built leak-free
        exactly as in robust_cv.py (out-of-fold inner rates, O/E from an out-of-fold light bureau XGBoost margin).
Tuning  Optuna TPE sampler (seed 42), 40 trials per library, at learning rate 0.1
        with early stopping; on fold 0's training rows only, split by repeat groups 72% fit / 8% early stop /
        20% validation, bureau + Level 2. Trials are journaled (results/gbdt/optuna_{lib}.log), so a rerun resumes.
Final   best setting refit at learning rate 0.05 on all 5 folds (bureau + Level 2 + area rates).
        Reference: the earlier random-search-tuned XGBoost tB+TE on the same folds (robust.csv).
Outputs results/gbdt/trials_{lib}.csv, results/gbdt/gbdt.csv. SMOKE=1: 2 trials, 20 rounds.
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


import lightgbm as lgb
import optuna
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend

optuna.logging.set_verbosity(optuna.logging.WARNING)
GD = os.path.join(R, "gbdt_smoke" if SMOKE else "gbdt"); os.makedirs(GD, exist_ok=True)
NTRIAL, LR_SEARCH, LR_FINAL = (2 if SMOKE else 40), 0.1, 0.05
ROUNDS = 20 if SMOKE else 4000
LGB_BASE = dict(objective="binary", max_bin=255, num_threads=8, verbose=-1, seed=0, bagging_freq=1)
XGB_BASE = dict(objective="binary:logistic", tree_method="hist", device="cuda", max_bin=256, eval_metric="logloss", seed=0)


def space(lib, t):
    """Column sampling extended down to 0.1 (2,455 columns here)."""
    if lib == "lgb":
        return dict(num_leaves=t.suggest_int("num_leaves", 16, 512, log=True),
                    min_child_samples=t.suggest_int("min_child_samples", 10, 500, log=True),
                    bagging_fraction=t.suggest_float("bagging_fraction", 0.5, 1.0),
                    feature_fraction=t.suggest_float("feature_fraction", 0.1, 1.0),
                    lambda_l2=t.suggest_float("lambda_l2", 1e-3, 30, log=True),
                    lambda_l1=t.suggest_float("lambda_l1", 1e-3, 10, log=True))
    return dict(max_depth=t.suggest_int("max_depth", 3, 12),
                min_child_weight=t.suggest_float("min_child_weight", 1, 100, log=True),
                subsample=t.suggest_float("subsample", 0.5, 1.0),
                colsample_bytree=t.suggest_float("colsample_bytree", 0.1, 1.0),
                gamma=t.suggest_float("gamma", 1e-3, 5, log=True),
                reg_lambda=t.suggest_float("reg_lambda", 1e-3, 30, log=True),
                reg_alpha=t.suggest_float("reg_alpha", 1e-3, 10, log=True))


def fit_gb(lib, cfg, lr, parts, fit_idx, es_idx, ev_idx):
    ts = time.time()
    m_ = rows(parts, fit_idx); e_ = rows(parts, es_idx)
    if lib == "lgb":
        dp = dict(max_bin=255, feature_pre_filter=False)   # binning must not depend on the trial's min_child_samples
        dtr = lgb.Dataset(m_, label=y[fit_idx], params=dp, free_raw_data=True)
        des = lgb.Dataset(e_, label=y[es_idx], reference=dtr, params=dp, free_raw_data=True)
        dtr.construct(); des.construct(); del m_, e_   # binned copies only: frees the raw float32 rows before training
        bst = lgb.train({**LGB_BASE, **cfg, "learning_rate": lr}, dtr, num_boost_round=ROUNDS, valid_sets=[des],
                        callbacks=[lgb.early_stopping(100 if lr > 0.05 else 150, verbose=False)])
        del dtr, des
        m_ = rows(parts, ev_idx); p = bst.predict(m_, num_iteration=bst.best_iteration); it = bst.best_iteration
    else:
        dtr = xgb.QuantileDMatrix(m_, label=y[fit_idx], max_bin=256); del m_
        des = xgb.QuantileDMatrix(e_, label=y[es_idx], ref=dtr); del e_
        bst = xgb.train({**XGB_BASE, **cfg, "eta": lr}, dtr, num_boost_round=ROUNDS, evals=[(des, "es")],
                        early_stopping_rounds=100 if lr > 0.05 else 150, verbose_eval=False)
        del dtr, des
        m_ = rows(parts, ev_idx); p = bst.predict(xgb.DMatrix(m_), iteration_range=(0, bst.best_iteration + 1))
        it = bst.best_iteration
    del m_, bst
    return dict(auc=roc_auc_score(y[ev_idx], p), pr_auc=average_precision_score(y[ev_idx], p),
                logloss=log_loss(y[ev_idx], p), best_iter=it, secs=round(time.time() - ts))


read = lambda p: pd.read_csv(p) if os.path.exists(p) else pd.DataFrame()
fmt = lambda r: {k: round(v, 5) if isinstance(v, float) else v for k, v in r.items()}
splits, groups = outer_splits("G")

# ---- Optuna tuning on fold 0's training rows (inner split by repeat groups), bureau + Level 2
tr0 = splits[0][0]
ug = np.unique(groups[tr0]); rng = np.random.default_rng(100)
vg = set(rng.choice(ug, int(round(0.2 * len(ug))), replace=False).tolist())
mval = np.array([g in vg for g in groups[tr0]])
in_tr, in_val = tr0[~mval], tr0[mval]
in_fit, in_es = es_split(in_tr, groups, 101)
if SMOKE:
    in_fit = np.random.default_rng(0).choice(in_fit, 20000, replace=False)
BESTCFG = {}
for lib in ("xgb", "lgb"):
    store = JournalStorage(JournalFileBackend(os.path.join(GD, f"optuna_{lib}.log")))
    study = optuna.create_study(study_name=lib, storage=store, direction="maximize", load_if_exists=True,
                                sampler=optuna.samplers.TPESampler(seed=42))
    tpath = os.path.join(GD, f"trials_{lib}.csv")

    def objective(t, lib=lib, tpath=tpath):
        cfg = space(lib, t)
        res = fit_gb(lib, cfg, LR_SEARCH, [X, A_X], in_fit, in_es, in_val)
        pd.DataFrame([dict(trial=t.number, cfg=json.dumps(cfg), **res)]).to_csv(tpath, mode="a", header=not os.path.exists(tpath), index=False)
        log("trial", lib, t.number, fmt(res), f"| peak rss {PEAK[0]:.1f} GB")
        return res["auc"]

    left = NTRIAL - len([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE])
    if left > 0:
        study.optimize(objective, n_trials=left)
    BESTCFG[lib] = study.best_params
    log(f"{lib} best trial {study.best_trial.number}: inner AUC {study.best_value:.5f} {study.best_params}")

# ---- final: best setting refit at learning rate 0.05 on all 5 folds, bureau + Level 2 + area default rates
OUTG = os.path.join(GD, "gbdt.csv")
doneg = set(zip(read(OUTG).get("arm", []), read(OUTG).get("fold", [])))
ARMS_G = ["xgb_optuna_tB+TE", "lgb_optuna_tB+TE"]
for fold, (tr, te) in enumerate(splits):
    if SMOKE and fold > 0:
        break
    todo = [a for a in ARMS_G if (a, fold) not in doneg]
    if not todo:
        continue
    fit_idx, es_idx = es_split(tr, groups, fold)
    gA = pd.read_csv(os.path.join(R, "robust", f"gain_tA_G_f{fold}.csv"), index_col=0).iloc[:, 0]
    top = [int(i) for i in gA.sort_values(ascending=False).index][:500]
    O = np.full(N, np.nan)
    for itr, ite in inner_splits("G", tr, groups):
        O[ite] = margin(itr, ite, top, groups)
    O[te] = margin(tr, te, top, groups)
    e = 1 / (1 + np.exp(-O))
    TEf = np.zeros((N, 7), np.float32)
    for itr, ite in inner_splits("G", tr, groups):
        TEf[ite] = area_feats(itr, ite, e)[0]
    TEf[te] = area_feats(tr, te, e)[0]
    log(f"== fold {fold}: area rates built (margin test AUC {roc_auc_score(y[te], O[te]):.4f})")
    for arm in todo:
        lib = arm[:3]
        res = fit_gb(lib, BESTCFG[lib], LR_FINAL, [X, A_X, TEf], fit_idx, es_idx, te)
        pd.DataFrame([dict(arm=arm, fold=fold, **res)]).to_csv(OUTG, mode="a", header=not os.path.exists(OUTG), index=False)
        log(arm, f"fold {fold}", fmt(res), f"| peak rss {PEAK[0]:.1f} GB")
    del TEf, O, e

res_ = read(OUTG)
ref = read(os.path.join(R, "robust", "robust.csv"))
ref = ref[(ref.scheme == "G") & (ref.arm == "tB+TE")].assign(arm="xgb_randsearch_tB+TE")[["arm", "fold", "auc", "pr_auc", "logloss", "best_iter"]]
allr = pd.concat([res_, ref], ignore_index=True)
log("\n" + allr.groupby("arm")[["auc", "pr_auc", "logloss", "best_iter"]].agg(["mean", "std"]).round(5).to_string())
w = allr.pivot_table(index="fold", columns="arm", values="auc")
for a_, b_ in [("xgb_optuna_tB+TE", "xgb_randsearch_tB+TE"), ("lgb_optuna_tB+TE", "xgb_randsearch_tB+TE"),
               ("lgb_optuna_tB+TE", "xgb_optuna_tB+TE")]:
    if a_ in w and b_ in w:
        d = (w[a_] - w[b_]).dropna()
        log(f"AUC {a_} - {b_} per fold: {d.round(5).tolist()}  mean {d.mean():+.5f}  sd {d.std():.5f}")
log(f"done | peak rss {PEAK[0]:.1f} GB")
