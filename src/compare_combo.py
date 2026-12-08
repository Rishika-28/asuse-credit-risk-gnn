"""compare_combo.py (2026-12-08): combinations of the extra GNN outputs on top of A2 (base + GNN logit). Same scheme-G folds.
  base  bureau + ASUSE + borrower mix                         (robust/gx_pred_G_tB+mix)
  A     base + GNN logit (gnn_oof, original outer gnn2 model)  (robust/gx_pred_G_mix+gnnLogitNoRates)
  A2    base + GNN logit (gnn_oof2, retrained outer model)    (robust/gx_pred_G_mix+gnn2Logit)
  AE    A2 + 16 PCA components of the GNN place embedding     (robust/gx_pred_G_mix+gnn2LogitEmb)
  AT    A2 + 4 attention summaries                            (robust/gx_pred_G_mix+gnn2LogitAtt)
  AP    A2 + location effect (own vs average pincode state)      (robust/gx_pred_G_mix+gnn2LogitPlace)
Paired bootstrap, 300 resamples per fold. Output results/gnn_inxgb/compare_combo.csv
"""
import os
import numpy as np, pandas as pd, pyarrow.parquet as pq
from sklearn.metrics import roc_auc_score, average_precision_score

HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(HERE, "results")
OD = os.path.join(R, "gnn_inxgb"); os.makedirs(OD, exist_ok=True)
y = pq.read_table(os.path.join(HERE, "data", "final_iitm.parquet"), columns=["tarvar"]).to_pandas().tarvar.astype(int).values
TE = [np.load(os.path.join(R, "robust", f"gx_te_idx_G_f{f}.npy")) for f in range(5)]
ARM = {"base": "tB+mix", "A2": "mix+gnn2Logit", "AE": "mix+gnn2LogitEmb", "AT": "mix+gnn2LogitAtt",
       "AP": "mix+gnn2LogitPlace", "EA": "mix+gnn2ComboEA", "EP": "mix+gnn2ComboEP", "AP2": "mix+gnn2ComboAP",
       "EAP": "mix+gnn2ComboEAP"}
_unused = {
       "AT": "mix+gnn2LogitAtt", "AP": "mix+gnn2LogitPlace"}
P = {k: [np.load(os.path.join(R, "robust", f"gx_pred_G_{a}_f{f}.npy")) for f in range(5)] for k, a in ARM.items()}
A = {k: np.array([roc_auc_score(y[TE[f]], P[k][f]) for f in range(5)]) for k in P}
PR = {k: np.array([average_precision_score(y[TE[f]], P[k][f]) for f in range(5)]) for k in P}
rng = np.random.default_rng(0); rows = []
for k in P:
    rows.append(dict(model=k, auc=A[k].mean(), auc_sd=A[k].std(ddof=1), pr_auc=PR[k].mean(), per_fold=A[k].round(5).tolist()))
for a, b in [("A2", "base"), ("AE", "A2"), ("AT", "A2"), ("AP", "A2"), ("EA", "A2"), ("EP", "A2"), ("AP2", "A2"),
             ("EAP", "A2"), ("EAP", "base")]:
    d = A[a] - A[b]; bs = np.zeros(300)
    for f in range(5):
        yk, pa, pb = y[TE[f]], P[a][f], P[b][f]
        for r in range(300):
            i = rng.integers(0, len(yk), len(yk))
            bs[r] += (roc_auc_score(yk[i], pa[i]) - roc_auc_score(yk[i], pb[i])) / 5
    rows.append(dict(model=f"{a} - {b}", auc=d.mean(), per_fold=d.round(5).tolist(), better=int((d > 0).sum()),
                     ci_lo=np.percentile(bs, 2.5), ci_hi=np.percentile(bs, 97.5)))
res = pd.DataFrame(rows)
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 70)
print(res.round(5).to_string(index=False))
res.to_csv(os.path.join(OD, "compare_combo.csv"), index=False)
