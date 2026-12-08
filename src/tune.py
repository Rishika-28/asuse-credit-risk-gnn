"""Option 4: tune XGBoost and trim bureau features, then re-check the ASUSE gain with the tuned model.

Stage 1  random search (current setting + 20 random) on an inner split of outer fold 0's TRAINING rows only,
         arm B (bureau + Level 2). Inner split: 72% fit / 8% early stopping / 20% validation (scored).
Stage 2  bureau feature trimming: top-K bureau columns by the best stage-1 model's gain (K = 250, 500, 1000),
         all Level 2 columns kept. Trimming is used in stage 3 only if it beats the full set by > 0.0003 inner AUC.
Stage 3  best setting on all 5 outer folds (same folds as compare.py) for A (bureau), C (bureau+lat/lon),
         B (bureau+Level 2), and the trimmed versions if chosen. Trimmed features are ranked per fold from that
         fold's own tB model, so no test rows are used for selection.
Caveat: stage 1 uses fold 0's training rows, which include the test rows of folds 1-4. Fold 0 is fully clean.
Every fit is appended to a CSV, so a rerun skips finished work. Memory guard and loading are as in compare.py.
"""
import os, time, json, hashlib, threading
import numpy as np, pandas as pd, pyarrow.parquet as pq, xgboost as xgb
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score, log_loss

HERE = os.path.dirname(os.path.abspath(__file__))
D, R = os.path.join(HERE, "data"), os.path.join(HERE, "results")
S1, S2, S3 = (os.path.join(R, f) for f in ("tune_search.csv", "tune_trim.csv", "folds_tuned.csv"))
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

# ---- bureau features (same cleaning as compare.py: drop constant, duplicate and cnt_retail_enquiries_* columns)
PQF = os.path.join(D, "final_iitm.parquet")
meta = pq.read_table(PQF, columns=["pincode", "tarvar"]).to_pandas()
y = meta.tarvar.astype(int).values
pin = meta.pincode.astype(int).values
feat = [c for c in pq.ParquetFile(PQF).schema_arrow.names if c not in ("pincode", "tarvar", "applied_loan_id_hash")
        and not c.startswith("cnt_retail_enquiries_")]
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
X = np.empty((len(y), len(bureau)), dtype=np.float32)
pos = {c: j for j, c in enumerate(bureau)}
for cols in batches():
    cols = [c for c in cols if c in pos]
    t = pq.read_table(PQF, columns=cols)
    for c in cols:
        X[:, pos[c]] = t.column(c).to_numpy(zero_copy_only=False)
del t
NB = X.shape[1]   # bureau columns come first in every arm
log(f"bureau matrix {X.nbytes / 2**30:.2f} GB, {NB} features | peak rss {PEAK[0]:.1f} GB")

# ---- Level 2 ASUSE features and lat/lon (same as compare.py)
sec = pd.read_csv(os.path.join(D, "pincode_sector_features.csv"))
AF = list(sec.columns[sec.columns.get_loc("share_mixed_activity"):])
rur = sec[sec.sector == 1].set_index("pincode")[AF].add_prefix("r_")
urb = sec[sec.sector == 2].set_index("pincode")[AF].add_prefix("u_")
mixed = pd.read_csv(os.path.join(D, "pincode_features.csv")).set_index("pincode")
asuse = rur.join(urb, how="outer").join(mixed[["urban_office_share"]], how="outer")
A_X = asuse.reindex(pin).to_numpy(np.float32)
L_X = mixed[["lat", "lon"]].reindex(pin).to_numpy(np.float32)
PARTS = {"A": [X], "B": [X, A_X], "C": [X, L_X]}
EXTRA_B = list(range(NB, NB + A_X.shape[1]))   # Level 2 column indices inside arm B
NAMES_B = bureau + list(asuse.columns)

BASE = dict(objective="binary:logistic", tree_method="hist", device="cuda", eta=0.05, max_bin=256,
            eval_metric="logloss", seed=0, max_depth=6, min_child_weight=5, subsample=0.8, colsample_bytree=0.5,
            reg_lambda=1.0, reg_alpha=0.0, gamma=0.0)   # = the untuned setting used in compare.py
SPACE = dict(max_depth=[4, 6, 8, 10], min_child_weight=[1, 5, 20, 50], subsample=[0.6, 0.8, 1.0],
             colsample_bytree=[0.2, 0.35, 0.5, 0.7], reg_lambda=[1, 5, 20], reg_alpha=[0, 0.5, 2], gamma=[0, 0.5, 2])
rng = np.random.default_rng(1)
CONFIGS, _seen = [{}], set()
while len(CONFIGS) < 21:
    c = {k: v[int(rng.integers(len(v)))] for k, v in SPACE.items()}
    key = json.dumps(c, sort_keys=True)
    if key not in _seen:
        _seen.add(key); CONFIGS.append(c)


def rows(parts, idx, cols=None):
    """Rows idx of the arm (parts side by side), optionally only arm columns `cols`, as one float32 array."""
    if cols is None:
        out = np.empty((len(idx), sum(p.shape[1] for p in parts)), dtype=np.float32); j = 0
        for p in parts:
            out[:, j:j + p.shape[1]] = p[idx]; j += p.shape[1]
        return out
    cols = np.asarray(cols); out = np.empty((len(idx), len(cols)), dtype=np.float32); off = 0
    for p in parts:
        sel = np.where((cols >= off) & (cols < off + p.shape[1]))[0]
        if len(sel):
            out[:, sel] = p[np.ix_(idx, cols[sel] - off)]
        off += p.shape[1]
    return out


def fit(cfg, parts, fit_idx, es_idx, ev_idx, cols=None):
    """Train on fit_idx, early-stop on es_idx, score ev_idx. Gain is keyed by arm column index."""
    ts = time.time()
    m_ = rows(parts, fit_idx, cols); dtr = xgb.QuantileDMatrix(m_, label=y[fit_idx], max_bin=256); del m_
    m_ = rows(parts, es_idx, cols); des = xgb.QuantileDMatrix(m_, label=y[es_idx], ref=dtr); del m_
    bst = xgb.train({**BASE, **cfg}, dtr, num_boost_round=4000, evals=[(des, "es")], early_stopping_rounds=150,
                    verbose_eval=False)
    del dtr, des
    m_ = rows(parts, ev_idx, cols); dte = xgb.DMatrix(m_); del m_
    p = bst.predict(dte, iteration_range=(0, bst.best_iteration + 1)); del dte
    cmap = np.asarray(cols) if cols is not None else None
    gain = {(int(cmap[int(k[1:])]) if cmap is not None else int(k[1:])): v
            for k, v in bst.get_score(importance_type="total_gain").items()}
    res = dict(auc=roc_auc_score(y[ev_idx], p), pr_auc=average_precision_score(y[ev_idx], p),
               logloss=log_loss(y[ev_idx], p), best_iter=bst.best_iteration, secs=round(time.time() - ts))
    del bst
    return res, gain


def append(path, row):
    pd.DataFrame([row]).to_csv(path, mode="a", header=not os.path.exists(path), index=False)


def read(path):
    return pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()


def save_gain(g, name):
    pd.Series(g, dtype=float).sort_values(ascending=False).to_csv(os.path.join(R, name))


def load_gain(name):
    return pd.read_csv(os.path.join(R, name), index_col=0).iloc[:, 0]


def bureau_rank(g):
    return [int(i) for i in g.sort_values(ascending=False).index if int(i) < NB]


fmt = lambda r: {k: round(v, 5) if isinstance(v, float) else v for k, v in r.items()}
skf = StratifiedKFold(5, shuffle=True, random_state=0)   # same outer folds as compare.py
SPLITS = [(fold, tr, te, *train_test_split(tr, test_size=0.1, stratify=y[tr], random_state=fold))
          for fold, (tr, te) in enumerate(skf.split(np.zeros(len(y)), y))]

# ---- stage 1: random search on fold 0's training rows
tr0 = SPLITS[0][1]
in_tr, in_val = train_test_split(tr0, test_size=0.2, stratify=y[tr0], random_state=100)
in_fit, in_es = train_test_split(in_tr, test_size=0.1, stratify=y[in_tr], random_state=101)
done1 = set(read(S1).get("cid", []))
for cid, cfg in enumerate(CONFIGS):
    if cid in done1:
        continue
    res, g = fit(cfg, PARTS["B"], in_fit, in_es, in_val)
    append(S1, dict(cid=cid, cfg=json.dumps(cfg), **res)); save_gain(g, f"tune_gain_c{cid}.csv")
    log("search", cid, cfg or "(untuned setting)", fmt(res), f"| peak rss {PEAK[0]:.1f} GB")
s1 = read(S1).sort_values("auc", ascending=False)
log("\nstage 1 (inner validation AUC, best first):\n" + s1[["cid", "auc", "pr_auc", "best_iter", "secs", "cfg"]]
    .head(10).to_string(index=False))
best = s1.iloc[0]; BEST = json.loads(best.cfg); base_auc = float(s1[s1.cid == 0].auc.iloc[0])
log(f"best cid {int(best.cid)} {BEST} inner AUC {best.auc:.5f} vs untuned {base_auc:.5f} ({best.auc - base_auc:+.5f})")

# ---- stage 2: trim bureau features with the best setting
rank0 = bureau_rank(load_gain(f"tune_gain_c{int(best.cid)}.csv"))
log(f"bureau features used by the best model (gain > 0): {len(rank0)} of {NB}")
done2 = set(read(S2).get("k", []))
for k in (250, 500, 1000):
    if k in done2 or k >= len(rank0):
        continue
    res, _ = fit(BEST, PARTS["B"], in_fit, in_es, in_val, cols=rank0[:k] + EXTRA_B)
    append(S2, dict(k=k, cid=int(best.cid), **res))
    log("trim", f"top {k} bureau", fmt(res), f"| peak rss {PEAK[0]:.1f} GB")
s2 = read(S2)
K = None
if len(s2):
    b2 = s2.sort_values("auc", ascending=False).iloc[0]
    log("\nstage 2:\n" + s2[["k", "auc", "pr_auc", "best_iter", "secs"]].to_string(index=False))
    if b2.auc > best.auc + 0.0003:
        K = int(b2.k)
log(f"trimming: {'use top ' + str(K) + ' bureau features' if K else 'not used (no clear gain over all features)'}")

# ---- stage 3: best setting on all 5 outer folds
done3 = set(zip(read(S3).get("arm", []), read(S3).get("fold", [])))
for fold, tr, te, fit_idx, es_idx in SPLITS:
    jobs = [("tB_bureau+asuse", "B", None), ("tA_bureau", "A", None), ("tC_bureau+latlon", "C", None)]
    if K:
        jobs += [(f"tB{K}_bureau+asuse", "B", "B"), (f"tA{K}_bureau", "A", "A")]
    for arm, part, trim in jobs:
        if (arm, fold) in done3:
            continue
        cols = None
        if trim:   # this fold's own tB model ranks the bureau features (training rows only)
            top = bureau_rank(load_gain(f"tune_gain_tB_f{fold}.csv"))[:K]
            cols = top + EXTRA_B if trim == "B" else top
        res, g = fit(BEST, PARTS[part], fit_idx, es_idx, te, cols)
        if arm == "tB_bureau+asuse":
            save_gain(g, f"tune_gain_tB_f{fold}.csv")
        n_feat = len(cols) if cols is not None else sum(p.shape[1] for p in PARTS[part])
        append(S3, dict(arm=arm, fold=fold, n_feat=n_feat, **res))
        log(arm, f"fold {fold}", fmt(res), f"| peak rss {PEAK[0]:.1f} GB")

# ---- summary
t3 = read(S3); u = read(os.path.join(R, "folds.csv"))
log("\ntuned, 5 outer folds:\n" + t3.groupby("arm")[["auc", "pr_auc", "logloss", "best_iter", "n_feat"]]
    .agg(["mean", "std"]).round(5).to_string())
w = pd.concat([t3.pivot(index="fold", columns="arm", values="auc"),
               u.pivot(index="fold", columns="arm", values="auc")], axis=1)
pairs = [("tA_bureau", "A_bureau"), ("tC_bureau+latlon", "C_bureau+latlon"), ("tB_bureau+asuse", "B_bureau+asuse"),
         ("tB_bureau+asuse", "tA_bureau"), ("tB_bureau+asuse", "tC_bureau+latlon")]
if K:
    pairs += [(f"tB{K}_bureau+asuse", "tB_bureau+asuse"), (f"tA{K}_bureau", "tA_bureau"),
              (f"tB{K}_bureau+asuse", "B_bureau+asuse")]
for a_, b_ in pairs:
    if a_ in w and b_ in w:
        d = w[a_] - w[b_]
        log(f"AUC {a_} - {b_} per fold: {d.round(5).tolist()}  mean {d.mean():+.5f}  sd {d.std():.5f}")
gB = load_gain("tune_gain_tB_f0.csv") if os.path.exists(os.path.join(R, "tune_gain_tB_f0.csv")) else None
if gB is not None:
    top = gB.head(25)
    log("tuned B fold 0 top 25 features by gain:\n" + "\n".join(f"  {NAMES_B[int(i)]}  {v:.0f}" for i, v in top.items()))
log(f"done | peak rss {PEAK[0]:.1f} GB")
