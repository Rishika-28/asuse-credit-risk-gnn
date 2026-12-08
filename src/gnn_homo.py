"""Homogeneous-graph baselines vs the heterogeneous GNN (2026-12-07). Copy of gnn2.py ("oneway"); ONLY the place
module (class Area) changes. Same data, grouped folds, early-stopping groups, encoder (top 500, PLR, TabM-mini), label
channels with leave-batch-out counts, head, optimiser, patience, seed 100. Reference = gnn2.py oneway
(results/gnn2/folds.csv, pred_oneway_f*.npy).

Every arm: 3 layers, H = 64, update h <- LN(h + MLP[h ; message]) (same rule as the heterogeneous Layer); only the
message differs.
  nograph  no edges: h <- LN(h + MLP[h]). Pincode input = own 117 features + 3 pincode label channels + its areas'
           161 features and 3 area label channels, office-share weighted (284). The same input for gcn/sage/gat, so
           area information is not lost, only the structure.
  gcn      GCNConv (symmetric degree normalisation, self-loops) on a homogeneous pincode graph.
  sage     SAGEConv (mean aggregation) on the same graph.
  gat      GATv2Conv (4 heads x 16) on the same graph, edge features = distance at 5 scales + same-district + has-distance.
  pincode graph: 10 nearest pincodes (both directions) + up to 10 random other pincodes of the same dominant district.
  flat     the heterogeneous graph flattened to one node type and one edge type: pincodes + areas as one node set
           (zero-padded inputs, one encoder), the union of all edges (pincode-area both ways, 10-NN, border, twin,
           region x sector pool), one GATv2Conv per layer (edge features = distance at 5 scales on 10-NN edges, 0 else).
Outputs: results/gnn_homo/folds.csv, pred_{arm}_f{fold}.npy, summary vs oneway with a paired bootstrap.
SMOKE=1: fold 0, 40k training rows, 2 epochs. ARMS=a,b to choose arms.
"""
import os, time, copy, hashlib, threading, warnings
import numpy as np, pandas as pd, pyarrow.parquet as pq
import torch, torch.nn as nn, torch.nn.functional as F
from torch_geometric.utils import softmax as seg_softmax
from torch_geometric.nn import GCNConv, SAGEConv, GATv2Conv
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score, average_precision_score, log_loss
from sklearn.neighbors import BallTree

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=UserWarning)
HERE = os.path.dirname(os.path.abspath(__file__))
D, R = os.path.join(HERE, "data"), os.path.join(HERE, "results")
G_ = os.path.join(D, "gnn")
SMOKE = os.environ.get("SMOKE") == "1"
OUTD = os.path.join(R, "gnn_homo_smoke" if SMOKE else "gnn_homo"); os.makedirs(OUTD, exist_ok=True)
OUT = os.path.join(OUTD, "folds.csv")
NSEED = 1 if SMOKE else int(os.environ.get("NSEED", 1))
MAXEP, PATIENCE = (2, 1) if SMOKE else (50, 8)
BATCH, TOPK, KENS = 2048, 500, 8
FOLDS = [0] if SMOKE else list(range(5))
ARMS = os.environ.get("ARMS", "nograph,gcn,sage,gat,flat").split(",")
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

# ---- homogeneous pincode graph: 10-NN both directions + up to 10 random same-district pincodes
SC = np.array([2.0, 5.0, 10.0, 25.0, 50.0])


def hav(a, b):
    la1, lo1, la2, lo2 = (np.radians(v) for v in (lat[a], lon[a], lat[b], lon[b]))
    h = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(np.clip(h, 0, 1)))


order = np.lexsort((-w_pn, pd_p))                                   # per pincode, largest office share first
first = order[np.r_[True, pd_p[order][1:] != pd_p[order][:-1]]]
dom_pin = np.full(NP_, -1); dom_pin[pd_p[first]] = pd_d[first]
dk_codes = np.unique(dkey, return_inverse=True)[1]
pdk = np.where(dom_pin >= 0, dk_codes[np.maximum(dom_pin, 0)], -1)    # dominant district of each pincode
rng_ = np.random.default_rng(0); sd_s, sd_d = [], []
for g in np.unique(pdk[pdk >= 0]):
    mem = np.where(pdk == g)[0]
    for i in mem:
        oth = mem[mem != i]
        pick = oth if len(oth) <= 10 else rng_.choice(oth, 10, replace=False)
        sd_s += pick.tolist(); sd_d += [i] * len(pick)
he = pd.DataFrame(dict(s=np.r_[kn_s, kn_d, sd_s], d=np.r_[kn_d, kn_s, sd_d])).drop_duplicates()
hs_, hd_ = he.s.to_numpy(), he.d.to_numpy()
dk_ = hav(hs_, hd_); hasd = ~np.isnan(dk_)
h_ea = np.c_[np.exp(-(np.nan_to_num(dk_, nan=1e6)[:, None] / SC) ** 2) * hasd[:, None],
             (pdk[hs_] == pdk[hd_]) & (pdk[hs_] >= 0), hasd].astype(np.float32)

# ---- flattened heterogeneous graph: pincodes 0..NP_-1, areas NP_.., all edges one type
pool_s, pool_d = [], []
for g in range(NRS):
    mem = np.where(rs == g)[0]
    for i in mem:
        oth = mem[mem != i]; pool_s += oth.tolist(); pool_d += [i] * len(oth)
tw_d = np.where(twin >= 0)[0]
fs_ = np.r_[kn_s, pd_p, NP_ + pd_d, NP_ + dd_s, NP_ + twin[tw_d], NP_ + np.array(pool_s, dtype=int)]
fd_ = np.r_[kn_d, NP_ + pd_d, pd_p, NP_ + dd_d, NP_ + tw_d, NP_ + np.array(pool_d, dtype=int)]
fe = pd.DataFrame(dict(s=fs_, d=fd_, e=np.r_[np.arange(len(kn_s)), -np.ones(len(fs_) - len(kn_s), dtype=int)]))
fe = fe.sort_values("e", ascending=False).drop_duplicates(["s", "d"])            # keep the 10-NN copy of an edge
f_ea = np.zeros((len(fe), 5), dtype=np.float32)
f_ea[fe.e.to_numpy() >= 0] = kn_e[fe.e.to_numpy()[fe.e.to_numpy() >= 0]]
GH = dict(h_ei=L_(np.vstack([hs_, hd_])), h_ea=T(h_ea),
          f_ei=L_(np.vstack([fe.s.to_numpy(), fe.d.to_numpy()])), f_ea=T(f_ea))
log(f"homogeneous pincode graph: {len(hs_):,} edges ({len(sd_s):,} same-district before dedup), "
    f"{(pdk < 0).sum()} pincodes without a district | flat graph: {NP_ + ND:,} nodes, {len(fe):,} edges")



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


class HomoLayer(nn.Module):
    """One homogeneous message-passing layer: h <- LN(h + MLP[h ; conv(h)])."""
    def __init__(s, kind, H, drop, edim):
        super().__init__()
        s.kind = kind
        if kind == "gcn":
            s.conv = GCNConv(H, H)
        elif kind == "sage":
            s.conv = SAGEConv(H, H, aggr="mean")
        else:
            s.conv = GATv2Conv(H, H // 4, heads=4, edge_dim=edim)
        s.f, s.ln = mlp(2 * H, H, drop), nn.LayerNorm(H)

    def forward(s, h, ei, ea):
        m = s.conv(h, ei, edge_attr=ea) if s.kind in ("gat", "flat") else s.conv(h, ei)
        return s.ln(h + s.f(torch.cat([h, m], 1)))


DIN = XP.shape[1] + 3 + XD.shape[1] + 3


class Area(nn.Module):
    """Pincode states from a homogeneous graph (or none); same input information as the heterogeneous model."""
    def __init__(s, arm, H=64, nl=3, drop=0.2):
        super().__init__()
        s.arm, s.mix = arm, False
        s.enc = nn.Sequential(nn.Linear(DIN, H), nn.GELU(), nn.Linear(H, H))
        if arm == "nograph":
            s.layers = nn.ModuleList([mlp(H, H, drop) for _ in range(nl)])
            s.lns = nn.ModuleList([nn.LayerNorm(H) for _ in range(nl)])
        else:
            s.layers = nn.ModuleList([HomoLayer(arm, H, drop, 5 if arm == "flat" else 7) for _ in range(nl)])

    def forward(s, n_p, y_p, pbar, mixp=None):
        lp, ld = label_feats(n_p, y_p, pbar)
        if s.arm == "flat":
            xp = torch.cat([XP_t, lp, torch.zeros(NP_, XD.shape[1] + 3, device=DEV)], 1)
            xd = torch.cat([torch.zeros(ND, XP.shape[1] + 3, device=DEV), XD_t, ld], 1)
            h = s.enc(torch.cat([xp, xd], 0))
            for layer in s.layers:
                h = layer(h, GH["f_ei"], GH["f_ea"])
            return h[:NP_]
        xa = wsum(torch.cat([XD_t, ld], 1)[GR["pd_d"]], GR["pd_p"], GR["w_pn"], NP_)   # its areas, office-share mix
        h = s.enc(torch.cat([XP_t, lp, xa], 1))
        if s.arm == "nograph":
            for f, ln in zip(s.layers, s.lns):
                h = ln(h + f(h))
            return h
        for layer in s.layers:
            h = layer(h, GH["h_ei"], GH["h_ea"])
        return h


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
        s.area = Area(arm)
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
done = set(zip(*[pd.read_csv(OUT)[c] for c in ("arm", "fold")])) if os.path.exists(OUT) else set()
for fold in FOLDS:
    tr, te = SPLITS[fold]
    todo = [a for a in ARMS if (a, fold) not in done]
    if not todo:
        continue
    fit, val = es_split(tr, dup_g, fold)
    if SMOKE:
        fit = np.random.default_rng(0).choice(fit, 40000, replace=False)
    gA = pd.read_csv(os.path.join(R, "robust", f"gain_tA_G_f{fold}.csv"), index_col=0).iloc[:, 0]
    top = [int(i) for i in gA.sort_values(ascending=False).index][:TOPK]
    Xq, M = quantile_normal(X[:, top], tr)
    np.save(os.path.join(OUTD, f"te_idx_f{fold}.npy"), te)
    log(f"fold {fold}: {len(top)} bureau columns, transform done | GPU {torch.cuda.memory_allocated() / 2**30:.1f} GB"
        f" | peak rss {PEAK[0]:.1f} GB")
    tr_t, te_t = L_(tr), L_(te); pbar_tr = float(y[tr].mean())
    for arm in todo:
        ts = time.time(); logits, info = [], []
        for sd in range(NSEED):
            model, vauc, ep_ = train(arm, fit, val, 100 + sd, Xq, M)
            logits.append(predict(model, Xq, M, te_t, tr_t, pbar_tr)); info.append((round(vauc, 5), ep_))
            del model
        z = np.mean(logits, 0); p = 1 / (1 + np.exp(-z))
        np.save(os.path.join(OUTD, f"pred_{arm}_f{fold}.npy"), z.astype(np.float32))
        row = dict(arm=arm, fold=fold, auc=roc_auc_score(y[te], z), pr_auc=average_precision_score(y[te], z),
                   logloss=log_loss(y[te], np.clip(p, 1e-6, 1 - 1e-6)), val_auc_epoch=str(info),
                   secs=round(time.time() - ts))
        pd.DataFrame([row]).to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False)
        log(arm, f"fold {fold}", {k: round(v, 5) if isinstance(v, float) else v for k, v in row.items()
                                   if k not in ("arm", "fold")}, f"| GPU peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB"
            f" | peak rss {PEAK[0]:.1f} GB")
        torch.cuda.empty_cache()
    del Xq, M; torch.cuda.empty_cache()

res = pd.read_csv(OUT)
ref = pd.read_csv(os.path.join(R, "gnn2", "folds.csv")); ref = ref[ref.arm == "oneway"].assign(arm="hetero")
allr = pd.concat([ref, res])[["arm", "fold", "auc", "pr_auc", "logloss"]]
log("\n" + allr.groupby("arm")[["auc", "pr_auc", "logloss"]].agg(["mean", "std"]).round(5).to_string())
rows = []
for arm in res.arm.unique():
    fds = sorted(res[res.arm == arm].fold)
    per, boots = [], np.zeros(300)
    for f in fds:
        te = np.load(os.path.join(OUTD, f"te_idx_f{f}.npy"))
        assert np.array_equal(te, np.load(os.path.join(R, "gnn2", f"te_idx_f{f}.npy")))
        za, zb, yt = np.load(os.path.join(OUTD, f"pred_{arm}_f{f}.npy")), \
            np.load(os.path.join(R, "gnn2", f"pred_oneway_f{f}.npy")), y[te]
        per.append(roc_auc_score(yt, za) - roc_auc_score(yt, zb))
        rng = np.random.default_rng(f)
        for b in range(300):
            ii = rng.integers(0, len(te), len(te))
            boots[b] += (roc_auc_score(yt[ii], za[ii]) - roc_auc_score(yt[ii], zb[ii])) / len(fds)
    rows.append(dict(arm=arm, folds=len(fds), auc_minus_hetero=np.mean(per), ci_lo=np.quantile(boots, 0.025),
                     ci_hi=np.quantile(boots, 0.975), folds_better=int(np.sum(np.array(per) > 0)),
                     per_fold=str(np.round(per, 5).tolist())))
cmp_ = pd.DataFrame(rows); cmp_.to_csv(os.path.join(OUTD, "vs_hetero.csv"), index=False)
log("\nvs heterogeneous GNN (paired bootstrap, 300 per fold):\n" + cmp_.round(5).to_string(index=False))
log(f"done | peak rss {PEAK[0]:.1f} GB")
