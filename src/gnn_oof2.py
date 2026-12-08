"""gnn_oof2.py (2026-12-07): as gnn_oof.py (same model, folds, inner splits, seeds) but saves EVERYTHING so nothing
needs retraining again:
  - every trained model's state_dict (25 inner + 5 outer): results/gnn_oof2/model_f{fold}_k{k}.pt, k = "outer" for outer
  - per loan, out-of-fold: GNN logit (gl) and the 64-d pincode state the head sees (pe = hp[pincode] after the
    3 message-passing layers, with label counts from the model's own training rows)
Training rows get both from inner models (never saw the loan's label); test rows from a freshly trained outer model
(trained exactly like gnn2.py oneway on the outer fit/val split). Outputs: feats_f{fold}.npz (gl (N,), pe (N,64)
float16, te), inner.csv. SMOKE=1: fold 0, 40k training rows, 2 epochs -> results/gnn_oof2_smoke.
(Model/graph/encoder code below copied unchanged from gnn2.py.)
"""
import os, time, copy, hashlib, threading, warnings
import numpy as np, pandas as pd, pyarrow.parquet as pq
import torch, torch.nn as nn, torch.nn.functional as F
from torch_geometric.utils import softmax as seg_softmax
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score, average_precision_score, log_loss
from sklearn.neighbors import BallTree

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=UserWarning)
HERE = os.path.dirname(os.path.abspath(__file__))
D, R = os.path.join(HERE, "data"), os.path.join(HERE, "results")
G_ = os.path.join(D, "gnn")
SMOKE = os.environ.get("SMOKE") == "1"
OUTD = os.path.join(R, "gnn_oof2_smoke" if SMOKE else "gnn_oof2"); os.makedirs(OUTD, exist_ok=True)
OUT = os.path.join(OUTD, "inner.csv")
NSEED = 1 if SMOKE else int(os.environ.get("NSEED", 1))
MAXEP, PATIENCE = (2, 1) if SMOKE else (50, 8)
BATCH, TOPK, KENS = 2048, 500, 8
FOLDS = [0] if SMOKE else list(range(5))
ARMS = ["oneway"]
DEV = torch.device("cuda")
t0 = time.time()
log = lambda *a: print(f"[{time.time() - t0:7.0f}s]", *a, flush=True)

# ---- memory guard (host RAM; same as compare.py)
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

# ---- bureau features (same cleaning as compare.py) + repeat-applicant groups (same as robust_cv.py)
PQF = os.path.join(D, "final_iitm.parquet")
meta = pq.read_table(PQF, columns=["pincode", "tarvar"]).to_pandas()
y = meta.tarvar.astype(int).values; pin = meta.pincode.astype(int).values; N = len(y)
allf = [c for c in pq.ParquetFile(PQF).schema_arrow.names if c not in ("pincode", "tarvar", "applied_loan_id_hash")]
feat = [c for c in allf if not c.startswith("cnt_retail_enquiries_")]
batches = lambda: (feat[i:i + 200] for i in range(0, len(feat), 200))
bureau, seen = [], set()
for cols in batches():
    t = pq.read_table(PQF, columns=cols)
    for c in cols:
        col = t.column(c).to_numpy(zero_copy_only=False).astype(np.float32)
        if np.nanmin(col) == np.nanmax(col):
            continue
        h = hashlib.md5(np.nan_to_num(col, nan=-7.77e7).tobytes()).hexdigest()
        if h in seen:
            continue
        seen.add(h); bureau.append(c)
X = np.empty((N, len(bureau)), dtype=np.float32)
pos = {c: j for j, c in enumerate(bureau)}
for cols in batches():
    cols = [c for c in cols if c in pos]
    t = pq.read_table(PQF, columns=cols)
    for c in cols:
        X[:, pos[c]] = t.column(c).to_numpy(zero_copy_only=False)
del t
hsh = np.zeros(N, dtype=np.uint64)
for i in range(0, len(allf), 200):
    tb = pq.read_table(PQF, columns=allf[i:i + 200]).to_pandas()
    hsh = hsh * np.uint64(1000003) ^ pd.util.hash_pandas_object(tb, index=False).values
del tb
dup_g = np.unique(hsh, return_inverse=True)[1]
log(f"loans {N:,} | bureau features {X.shape[1]} | rows in repeat groups {(np.bincount(dup_g)[dup_g] > 1).mean():.4f}"
    f" | peak rss {PEAK[0]:.1f} GB")


# ---- area graph (same construction as gnn_feats.py)
def stdz(a):
    a = np.asarray(a, dtype=np.float64)
    mu, sd = np.nanmean(a, 0), np.nanstd(a, 0)
    sd = np.where(sd > 0, sd, 1.0)
    return np.nan_to_num((a - mu) / sd, nan=0.0, posinf=0.0, neginf=0.0)


pf = pd.read_csv(os.path.join(D, "pincode_features.csv"))
AF = list(pf.columns[pf.columns.get_loc("share_mixed_activity"):])
PINS = np.union1d(pf.pincode.values.astype(int), np.unique(pin)); NP_ = len(PINS)
pf = pf.set_index("pincode").reindex(PINS)
lidx = np.searchsorted(PINS, pin)
asu = pf[AF].to_numpy(dtype=float)
lat, lon = pf.lat.to_numpy(dtype=float), pf.lon.to_numpy(dtype=float)
hasll = ~np.isnan(lat) & ~np.isnan(lon)
four = []
for s in (1, 2, 4, 8, 16, 32):
    for v, lo, hi in ((lat, 6.0, 37.0), (lon, 68.0, 98.0)):
        u = (np.nan_to_num(v, nan=(lo + hi) / 2) - lo) / (hi - lo) * np.pi * s
        four += [np.sin(u), np.cos(u)]
four = np.stack(four, 1) * hasll[:, None]
vol = np.log1p(np.bincount(lidx, minlength=NP_))
XP = np.hstack([stdz(asu), np.isnan(asu).all(1, keepdims=True),
                stdz(np.c_[np.log1p(pf.n_offices.to_numpy(dtype=float)), pf.urban_office_share.to_numpy(dtype=float),
                           pf.direct_share.to_numpy(dtype=float), vol]),
                four, (~hasll)[:, None]]).astype(np.float32)

dfeat = pd.read_csv(os.path.join(G_, "asuse_domain_features_level2.csv")).set_index("domain")
emb = pd.read_csv(os.path.join(G_, "domain_scores_embeddings.csv")).set_index("domain")
wts = pd.read_csv(os.path.join(G_, "pincode_domain_weights.csv"))
DOMS = np.array(sorted(set(dfeat.index) | set(wts.domain))); ND = len(DOMS)
dpos = pd.Index(DOMS)
sector = np.array([int(d[-1]) for d in DOMS]); dkey = np.array([d[:6] for d in DOMS]); dreg = np.array([d[:3] for d in DOMS])
ecols = [c for c in emb.columns if c.startswith("emb_")] + ["pred_stress_share"]
e_ = emb.reindex(DOMS)
XD = np.hstack([stdz(dfeat.reindex(DOMS).to_numpy(dtype=float)), stdz(e_[ecols].to_numpy(dtype=float)),
                stdz(np.log1p(e_.n_fsu.to_numpy(dtype=float))[:, None]), (sector == 2)[:, None],
                e_[ecols[0]].isna().to_numpy()[:, None]]).astype(np.float32)
wts = wts[np.isin(wts.pincode.values, PINS) & wts.domain.isin(dpos)]
pd_p = np.searchsorted(PINS, wts.pincode.values.astype(int)); pd_d = dpos.get_indexer(wts.domain)
pd_w = wts.n_offices.to_numpy(dtype=float)
w_pn = pd_w / np.bincount(pd_p, pd_w, NP_)[pd_p]
w_dn = pd_w / np.bincount(pd_d, pd_w, ND)[pd_d]
adj = pd.read_csv(os.path.join(G_, "district_adjacency.csv"))
dom_by = {(k, s): i for i, (k, s) in enumerate(zip(dkey, sector))}
dd_s, dd_d, dd_w = [], [], []
for a_, b_, c_ in adj[["key_a", "key_b", "edge_confidence"]].itertuples(index=False):
    for s in (1, 2):
        i, j = dom_by.get((a_, s)), dom_by.get((b_, s))
        if i is not None and j is not None:
            dd_s += [i, j]; dd_d += [j, i]; dd_w += [c_, c_]
dd_s, dd_d, dd_w = np.array(dd_s), np.array(dd_d), np.array(dd_w, dtype=float)
dd_w = dd_w / np.bincount(dd_d, dd_w, ND)[dd_d]
twin = np.array([dom_by.get((k, 3 - s), -1) for k, s in zip(dkey, sector)])
rs_codes, rs = np.unique([f"{r}_{s}" for r, s in zip(dreg, sector)], return_inverse=True); NRS = len(rs_codes)
rs_w = 1.0 / np.bincount(rs, minlength=NRS)[rs]
K = 10
ok = np.where(hasll)[0]
tree = BallTree(np.radians(np.c_[lat[ok], lon[ok]]), metric="haversine")
dist, nb = tree.query(np.radians(np.c_[lat[ok], lon[ok]]), k=K + 1)
kn_s = ok[nb[:, 1:]].ravel(); kn_d = np.repeat(ok, K); dkm = dist[:, 1:].ravel() * 6371.0
kn_e = np.exp(-(dkm[:, None] / np.array([2.0, 5.0, 10.0, 25.0, 50.0])) ** 2).astype(np.float32)

T = lambda a, dt=torch.float32: torch.as_tensor(np.array(a), dtype=dt, device=DEV)
L_ = lambda a: torch.as_tensor(np.array(a), dtype=torch.long, device=DEV)
GR = dict(pd_p=L_(pd_p), pd_d=L_(pd_d), w_pn=T(w_pn), w_dn=T(w_dn), dd_s=L_(dd_s), dd_d=L_(dd_d), dd_w=T(dd_w),
          twin=L_(np.maximum(twin, 0)), has_twin=T(twin >= 0), rs=L_(rs), rs_w=T(rs_w),
          kn_s=L_(kn_s), kn_d=L_(kn_d), kn_e=T(kn_e))
XP_t, XD_t, LIDX, Y = T(XP), T(XD), L_(lidx), T(y)
log(f"graph: {NP_:,} pincodes, {ND} areas, {len(pd_p):,} pincode-area, {len(kn_s):,} spatial, {len(dd_s):,} border edges")



# ---- quantile -> normal transform of the selected bureau columns, fitted on training rows, on the GPU
def quantile_normal(Xs, tr, nq=1024, chunk=48):
    nf = Xs.shape[1]
    Xq = torch.empty((N, nf), dtype=torch.float32, device=DEV)
    M = torch.empty((N, nf), dtype=torch.bool, device=DEV)
    qg = torch.linspace(0, 1, nq, device=DEV)
    tr_t = L_(tr)
    for j in range(0, nf, chunk):
        c = torch.as_tensor(np.ascontiguousarray(Xs[:, j:j + chunk]), device=DEV)
        qs = torch.nan_to_num(torch.nanquantile(c[tr_t], qg, dim=0), nan=0.0).T.contiguous()
        v = c.T.contiguous(); m = torch.isnan(v); v0 = torch.nan_to_num(v, nan=0.0)
        lo_ = torch.searchsorted(qs, v0, right=False).float(); hi_ = torch.searchsorted(qs, v0, right=True).float()
        u = ((lo_ + hi_) / 2 / nq).clamp(0.5 / nq, 1 - 0.5 / nq)
        z = (2 ** 0.5) * torch.erfinv(2 * u - 1)
        z[m] = 0.0
        Xq[:, j:j + chunk] = z.T; M[:, j:j + chunk] = m.T
        del c, qs, v, m, v0, lo_, hi_, u, z
    return Xq, M


# ---- model
def wsum(x, idx, w, n):
    return torch.zeros(n, x.shape[1], device=x.device).index_add_(0, idx, x * w[:, None])


def mlp(i, o, drop):
    return nn.Sequential(nn.Linear(i, o), nn.GELU(), nn.Dropout(drop), nn.Linear(o, o))


class Attn(nn.Module):
    def __init__(s, H, heads=4, edim=5):
        super().__init__()
        s.h, s.dh = heads, H // heads
        s.q, s.k, s.v, s.e = nn.Linear(H, H), nn.Linear(H, H), nn.Linear(H, H), nn.Linear(edim, H)
        s.att = nn.Parameter(torch.randn(heads, s.dh) * 0.1)

    def forward(s, h, src, dst, ea):
        n = h.shape[0]
        z = F.leaky_relu((s.q(h)[dst] + s.k(h)[src] + s.e(ea)).view(-1, s.h, s.dh), 0.2)
        a = seg_softmax((z * s.att).sum(-1), dst, num_nodes=n)
        s.last = a.detach()        # gnn_oof2: kept for the attention summaries (no effect on training)
        m = s.v(h)[src].view(-1, s.h, s.dh) * a[..., None]
        return torch.zeros(n, s.h, s.dh, device=h.device).index_add_(0, dst, m).view(n, -1)


class Layer(nn.Module):
    def __init__(s, H, drop):
        super().__init__()
        s.att = Attn(H)
        s.fd, s.fp = mlp(5 * H, H, drop), mlp(3 * H, H, drop)
        s.lnd, s.lnp = nn.LayerNorm(H), nn.LayerNorm(H)

    def forward(s, hp, hd):
        up = wsum(hp[GR["pd_p"]], GR["pd_d"], GR["w_dn"], ND)
        adj_ = wsum(hd[GR["dd_s"]], GR["dd_d"], GR["dd_w"], ND)
        tw = hd[GR["twin"]] * GR["has_twin"][:, None]
        pool = wsum(hd, GR["rs"], GR["rs_w"], NRS)[GR["rs"]]
        hd = s.lnd(hd + s.fd(torch.cat([hd, up, adj_, tw, pool], 1)))
        down = wsum(hd[GR["pd_d"]], GR["pd_p"], GR["w_pn"], NP_)
        sp = s.att(hp, GR["kn_s"], GR["kn_d"], GR["kn_e"])
        hp = s.lnp(hp + s.fp(torch.cat([hp, down, sp], 1)))
        return hp, hd


class Plain(nn.Module):
    def __init__(s, H, drop):
        super().__init__()
        s.f, s.ln = mlp(H, H, drop), nn.LayerNorm(H)

    def forward(s, hp, hd):
        return s.ln(hp + s.f(hp)), hd

def label_feats(n_p, y_p, pbar):
    alloc = lambda v: torch.zeros(ND, device=DEV).index_add_(0, GR["pd_d"], v[GR["pd_p"]] * GR["w_pn"])
    n_d, y_d = alloc(n_p), alloc(y_p)
    lp = np.log(pbar / (1 - pbar))

    def tf(n_, y_, a):
        r = ((y_ + a * pbar) / (n_ + a)).clamp(1e-4, 1 - 1e-4)
        return torch.stack([(n_ > 0.5).float(), torch.log1p(n_.clamp(min=0)), torch.log(r / (1 - r)) - lp], 1)
    return tf(n_p, y_p, 10.0), tf(n_d, y_d, 30.0)


EMB = 128


class Area(nn.Module):
    """Pincode states from the area graph; mix=True adds the pooled borrower embedding of each pincode's loans."""
    def __init__(s, mix, H=64, nl=3, drop=0.2):
        super().__init__()
        s.mix = mix
        s.ep = nn.Sequential(nn.Linear(XP.shape[1] + 3 + ((EMB + 1) if mix else 0), H), nn.GELU(), nn.Linear(H, H))
        s.ed = nn.Sequential(nn.Linear(XD.shape[1] + 3, H), nn.GELU(), nn.Linear(H, H))
        s.layers = nn.ModuleList([Layer(H, drop) for _ in range(nl)])

    def forward(s, n_p, y_p, pbar, mixp=None):
        lp, ld = label_feats(n_p, y_p, pbar)
        ip = [XP_t, lp] + ([mixp] if s.mix else [])
        hp, hd = s.ep(torch.cat(ip, 1)), s.ed(torch.cat([XD_t, ld], 1))
        for layer in s.layers:
            hp, hd = layer(hp, hd)
        return hp


class PLR(nn.Module):
    """Per-feature periodic embedding (Gorishniy et al. 2022): [x, sin(2pi c x), cos(2pi c x), missing] -> linear -> ReLU."""
    def __init__(s, nf, k=8, d=8, sigma=0.3):
        super().__init__()
        s.c = nn.Parameter(torch.randn(nf, k) * sigma)
        s.W = nn.Parameter(torch.randn(nf, 2 * k + 2, d) * (2 * k + 2) ** -0.5)
        s.b = nn.Parameter(torch.zeros(nf, d))
        s.out = nf * d

    def forward(s, x, m):
        a = 2 * np.pi * x[..., None] * s.c
        f = torch.cat([x[..., None], torch.sin(a), torch.cos(a), m[..., None].float()], -1)
        return F.relu(torch.einsum("bfi,fio->bfo", f, s.W) + s.b).flatten(1)


class Block(nn.Module):
    def __init__(s, W, drop):
        super().__init__()
        s.ln, s.f = nn.LayerNorm(W), nn.Sequential(nn.Linear(W, W), nn.GELU(), nn.Dropout(drop), nn.Linear(W, W))

    def forward(s, h):
        return h + s.f(s.ln(h))



class Model(nn.Module):
    """PLR -> TabM-mini (k members: per-member input scaling, shared MLP, per-member output) + area state."""
    def __init__(s, arm, nf, W=512, nblk=3, drop=0.15, k=KENS):
        super().__init__()
        s.k = k
        s.plr = PLR(nf); din = s.plr.out
        s.r = nn.Parameter((torch.randint(0, 2, (k, din)) * 2 - 1).float())    # random-sign init (TabM)
        s.inp = nn.Sequential(nn.Linear(din, W), nn.Dropout(drop))
        s.blocks = nn.Sequential(*[Block(W, drop) for _ in range(nblk)], nn.LayerNorm(W), nn.Linear(W, EMB), nn.GELU())
        s.area = Area(mix=(arm == "twoway"))
        s.h1 = nn.Sequential(nn.Linear(EMB + 64, 128), nn.GELU(), nn.Dropout(drop))
        s.ow = nn.Parameter(torch.randn(k, 128) * 128 ** -0.5); s.ob = nn.Parameter(torch.zeros(k))

    def embed(s, x, m):                      # (B, k, EMB)
        return s.blocks(s.inp(s.plr(x, m)[:, None, :] * s.r))

    def forward(s, x, m, hp, li):            # (B, k) logits
        z = s.embed(x, m)
        a = hp[li][:, None, :].expand(-1, s.k, -1)
        return (s.h1(torch.cat([z, a], -1)) * s.ow).sum(-1) + s.ob


def counts(idx):
    n_p = torch.zeros(NP_, device=DEV).index_add_(0, LIDX[idx], torch.ones(len(idx), device=DEV))
    y_p = torch.zeros(NP_, device=DEV).index_add_(0, LIDX[idx], Y[idx])
    return n_p, y_p


@torch.no_grad()
def embeddings(model, Xq, M, idx_t):
    """Mean member embedding of loans idx_t, model in eval mode; returns (N, EMB) with rows idx_t filled."""
    was = model.training; model.eval()
    E = torch.zeros(N, EMB, device=DEV)
    for b in idx_t.split(8192):
        E[b] = model.embed(Xq[b], M[b]).mean(1)
    model.train(was)
    return E


def pool(E, idx_t, n_p, sub=None):
    """Mean embedding per pincode over loans idx_t (minus loans `sub`), plus a has-loans flag."""
    S = torch.zeros(NP_, EMB, device=DEV).index_add_(0, LIDX[idx_t], E[idx_t])
    if sub is not None:
        S = S - torch.zeros(NP_, EMB, device=DEV).index_add_(0, LIDX[sub], E[sub])
    return torch.cat([S / n_p.clamp(min=1)[:, None], (n_p > 0.5).float()[:, None]], 1)


@torch.no_grad()
def predict(model, Xq, M, idx_t, ref_t, pbar):
    """Logits for idx_t with label counts and borrower summaries from reference loans ref_t."""
    model.eval()
    n_p, y_p = counts(ref_t)
    mixp = pool(embeddings(model, Xq, M, ref_t), ref_t, n_p) if model.area.mix else None
    hp = model.area(n_p, y_p, pbar, mixp)
    out = [model(Xq[b], M[b], hp, LIDX[b]).mean(1) for b in idx_t.split(8192)]
    return torch.cat(out).cpu().numpy()


def train(arm, fit, val, seed, Xq, M):
    torch.manual_seed(seed)
    model = Model(arm, Xq.shape[1]).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.3, patience=2)
    fit_t = L_(fit)
    pbar = float(y[fit].mean())
    n0, y0 = counts(fit_t)
    E = embeddings(model, Xq, M, fit_t) if model.area.mix else None
    best, best_state, best_ep = -1.0, None, 0
    for ep in range(MAXEP):
        model.train()
        for b in fit_t[torch.randperm(len(fit_t), device=DEV)].split(BATCH):
            nb_, yb_ = counts(b)                       # leave the batch's own loans out of label counts and summaries
            mixp = pool(E, fit_t, n0 - nb_, sub=b) if E is not None else None
            hp = model.area(n0 - nb_, y0 - yb_, pbar, mixp)
            logit = model(Xq[b], M[b], hp, LIDX[b])
            loss = F.binary_cross_entropy_with_logits(logit, Y[b][:, None].expand_as(logit))
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        if E is not None:
            E = embeddings(model, Xq, M, fit_t)
        auc = roc_auc_score(y[val], predict(model, Xq, M, L_(val), fit_t, pbar))
        sched.step(auc)
        if auc > best + 1e-5:
            best, best_state, best_ep = auc, copy.deepcopy(model.state_dict()), ep
        elif ep - best_ep >= PATIENCE:
            break
    model.load_state_dict(best_state)
    return model, best, best_ep


def es_split(tr_idx, groups, seed):
    """10% early-stopping rows = whole repeat groups (identical to robust_cv.py)."""
    ug = np.unique(groups[tr_idx]); rng = np.random.default_rng(seed)
    pick = set(rng.choice(ug, max(1, int(round(0.1 * len(ug)))), replace=False).tolist())
    m = np.array([g in pick for g in groups[tr_idx]])
    return tr_idx[~m], tr_idx[m]




SPLITS = list(StratifiedGroupKFold(5, shuffle=True, random_state=0).split(np.zeros(N), y, dup_g))


def inner_splits(tr):
    """Identical to robust_gnn.py / gnn_oof.py inner_splits for scheme G."""
    sp = StratifiedGroupKFold(5, shuffle=True, random_state=1).split(np.zeros(len(tr)), y[tr], dup_g[tr])
    return [(tr[a], tr[b]) for a, b in sp]


DKM_T = T(dkm)


@torch.no_grad()
def predict_full(model, Xq, M, idx_t, ref_t, pbar):
    """For loans idx_t, label counts from reference loans ref_t (as predict()):
      z   GNN logit (identical to predict())
      e   64-d pincode state after message passing (what the head sees)
      at  4 attention summaries of the loan's pincode, last layer, 10 nearest pincodes, heads averaged:
          entropy, max weight, attention-weighted distance (km), attention-weighted neighbour default rate
          (neighbours' shrunk rates from ref_t, prior 10 loans, logit scale)
      pl  location effect: logit with the loan's own pincode state minus logit with the average pincode state
          (mean over ref_t loans' pincodes), same borrower -> how much this place shifts this borrower's risk"""
    model.eval()
    n_p, y_p = counts(ref_t)
    hp = model.area(n_p, y_p, pbar, None)
    a = model.area.layers[-1].att.last.mean(1)                              # (E,) heads averaged
    dst, src = GR["kn_d"], GR["kn_s"]
    ent = torch.zeros(NP_, device=DEV).index_add_(0, dst, -a * torch.log(a.clamp(min=1e-12)))
    amax = torch.zeros(NP_, device=DEV).scatter_reduce_(0, dst, a, reduce="amax", include_self=True)
    adist = torch.zeros(NP_, device=DEV).index_add_(0, dst, a * DKM_T)
    r = ((y_p + 10.0 * pbar) / (n_p + 10.0)).clamp(1e-4, 1 - 1e-4); r = torch.log(r / (1 - r))
    arate = torch.zeros(NP_, device=DEV).index_add_(0, dst, a * r[src])
    hasnb = torch.zeros(NP_, device=DEV).index_add_(0, dst, torch.ones_like(a)) > 0
    ATT = torch.stack([ent, amax, adist, arate], 1)
    ATT[~hasnb] = float("nan")                                              # pincodes without coordinates
    hbar = hp[LIDX[ref_t]].mean(0, keepdim=True)
    z, zbar = [], []
    for b in idx_t.split(8192):
        z.append(model(Xq[b], M[b], hp, LIDX[b]).mean(1))
        zbar.append(model(Xq[b], M[b], hbar, torch.zeros_like(LIDX[b])).mean(1))
    z, zbar = torch.cat(z), torch.cat(zbar)
    li = LIDX[idx_t]
    return (z.cpu().numpy(), hp[li].cpu().numpy().astype(np.float16), ATT[li].cpu().numpy().astype(np.float32),
            (z - zbar).cpu().numpy().astype(np.float32))


def fit_and_score(tag, fold, fit, val, score_idx, ref_idx, Xq, M):
    ts = time.time()
    model, vauc, ep_ = train("oneway", fit, val, 100, Xq, M)
    torch.save(model.state_dict(), os.path.join(OUTD, f"model_f{fold}_{tag}.pt"))
    z, e, at, pl = predict_full(model, Xq, M, L_(score_idx), L_(ref_idx), float(y[ref_idx].mean())); del model
    row = dict(fold=fold, model=tag, n_train=len(ref_idx), n_scored=len(score_idx), auc=roc_auc_score(y[score_idx], z),
               val_auc=round(vauc, 5), best_ep=ep_, secs=round(time.time() - ts))
    pd.DataFrame([row]).to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False)
    log(f"fold {fold} {tag}: scored AUC {row['auc']:.4f}, val {vauc:.4f} @ epoch {ep_}, {row['secs']}s"
        f" | GPU peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB | peak rss {PEAK[0]:.1f} GB")
    torch.cuda.empty_cache()
    return z, e, at, pl


for fold in FOLDS:
    tr, te = SPLITS[fold]
    assert np.array_equal(te, np.load(os.path.join(R, "gnn2", f"te_idx_f{fold}.npy"))), f"fold {fold}: test rows differ"
    fz = os.path.join(OUTD, f"feats_f{fold}.npz")
    if os.path.exists(fz):
        continue
    gA = pd.read_csv(os.path.join(R, "robust", f"gain_tA_G_f{fold}.csv"), index_col=0).iloc[:, 0]
    top = [int(i) for i in gA.sort_values(ascending=False).index][:TOPK]
    Xq, M = quantile_normal(X[:, top], tr)
    gl = np.full(N, np.nan, np.float32); pe = np.full((N, 64), np.nan, np.float16)
    at = np.full((N, 4), np.nan, np.float32); pl = np.full(N, np.nan, np.float32)
    jobs = [(f"k{k}", itr, ite) for k, (itr, ite) in enumerate(inner_splits(tr))] + [("outer", tr, te)]
    for tag, ref, sc in jobs:
        fk = os.path.join(OUTD, f"part_f{fold}_{tag}.npz")
        if os.path.exists(fk):
            p_ = np.load(fk); gl[sc], pe[sc], at[sc], pl[sc] = p_["z"], p_["e"], p_["at"], p_["pl"]; continue
        seed_es = fold if tag == "outer" else 100 + 10 * fold + int(tag[1:])
        fit, val = es_split(ref, dup_g, seed_es)       # outer: same split as gnn2.py; inner: same as gnn_oof.py
        if SMOKE:
            fit = np.random.default_rng(0).choice(fit, 40000, replace=False)
        z, e, a_, p_ = fit_and_score(tag, fold, fit, val, sc, ref, Xq, M)
        gl[sc], pe[sc], at[sc], pl[sc] = z, e, a_, p_
        np.savez(fk, z=z.astype(np.float32), e=e, at=a_, pl=p_)
    assert np.isfinite(gl[tr]).all() and np.isfinite(gl[te]).all(), f"fold {fold}: GNN logit missing"
    np.savez(fz, gl=gl, pe=pe, at=at, pl=pl, te=te)
    log(f"fold {fold}: location effect sd {np.nanstd(pl):.3f}, AUC of location effect alone on test "
        f"{roc_auc_score(y[te], pl[te]):.4f}; attention rows with neighbours {np.isfinite(at[:, 0]).mean():.3f}")
    log(f"fold {fold}: inner-OOF GNN AUC on training rows {roc_auc_score(y[tr], gl[tr]):.4f}, "
        f"outer GNN AUC on test {roc_auc_score(y[te], gl[te]):.4f}")
    del Xq, M; torch.cuda.empty_cache()

log(f"done | peak rss {PEAK[0]:.1f} GB")
