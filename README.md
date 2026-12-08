# Research on Unconventional Methods in Credit Risk Modelling

Do official enterprise-survey data about a borrower's place (India's ASUSE 2023-24) and a graph neural network (GNN)
over places improve loan default prediction beyond a tuned credit-bureau model?

Dual Degree project, Department of Data Science and AI, IIT Madras. Rishika Samyam (CE22B101).
Advisor: Dr. Nandan Sudarsanam.

## Results

Five test folds, grouped so repeat applications stay together; mean over folds. 272,667 loans, 14.4% default.

| XGBoost inputs | AUC | PR-AUC |
|---|---|---|
| Bureau only (baseline) | 0.8180 | 0.4949 |
| *Bureau + latitude/longitude (control)* | *0.8415* | *0.5316* |
| Bureau + ASUSE | 0.8455 | 0.5385 |
| + borrower mix | 0.8468 | 0.5436 |
| + GNN logit | 0.8480 | 0.5473 |
| + GNN logit + location effect (**final**) | **0.8484** | **0.5481** |
| *GNN alone* | *0.8421* | *0.5306* |

The two GNN outputs add 0.0016 AUC (95% CI 0.0010 to 0.0022, 5/5 folds), and 0.0055 in pincodes with under 20 loans.
The location effect on its own is not a significant addition to the GNN logit.

## Method

1. **Survey features.** Fay-Herriot-type small-area estimates for district x rural/urban domains.
2. **Geography.** District name matching and a post-office based mapping from districts to pincodes.
3. **Geographic graph and GNN.** Pincode and survey-area nodes, three message-passing layers, a borrower encoder, and label
   channels that never include a loan's own label.
4. **Nested cross-fitting.** Every GNN feature comes from a model that never saw that loan.
5. **Final model.** XGBoost on bureau, survey, borrower-mix and GNN features.

## Layout

| Path | Contents |
|---|---|
| `preprocessing/asuse_level2_features.ipynb` | Survey features and shrinkage |
| `preprocessing/asuse_domain_embeddings.ipynb` | Domain embeddings from ASUSE alone (no credit labels) |
| `preprocessing/build_district_crosswalk.py` | District shapes, names and adjacency |
| `preprocessing/pincode_build/build_pincode_features.py` | District to pincode mapping |
| `preprocessing/pincode_build/validate_blending.py`, `audit_district_match.py` | Checks of the neighbour blending and the district name matching |
| `src/convert_to_parquet.py` | Loan CSV to Parquet |
| `src/tune.py`, `src/gbdt_check.py` | Hyperparameter search; Optuna and LightGBM check |
| `src/robust_cv.py` | Bureau, coordinate-control and ASUSE models |
| `src/gnn2.py`, `src/gnn_oof2.py` | GNN, and its nested cross-fitted outputs |
| `src/robust_gnn.py` | XGBoost with borrower mix and GNN outputs |
| `src/gnn_homo.py` | GCN, GAT, GraphSAGE, flattened and no-graph comparisons |
| `src/compare_combo.py`, `src/report_stats.py`, `src/fig_*.py` | Intervals, tables and figures |
| `sample_outputs/` | Aggregate results behind the report's tables |

## Data (not included)

| Data | Source | Put it at |
|---|---|---|
| ASUSE 2023-24 unit-level CSVs and layout file | MoSPI microdata portal | `preprocessing/ASUSE_DATA_2023_24_CSV/`, `preprocessing/` |
| India Post office directory | data.gov.in | `preprocessing/5c2f62fe-5afa-4119-a499-fec9d604d5bd.csv` |
| `geoBoundaries-IND-ADM2.geojson` | geoBoundaries | `preprocessing/` |
| Loan-level bureau data | Private; cannot be shared | `src/data/final_iitm_engagement_labelled_dataset.csv` |

The loan file needs the columns `pincode`, `tarvar` (1 = default), `applied_loan_id_hash` and numeric bureau features.

## Running

Python 3.11 and a GPU with 12 GB. `pip install -r requirements.txt`

```bash
# 1. public data -> pincode features
cd preprocessing
jupyter nbconvert --to notebook --execute --inplace asuse_level2_features.ipynb
python build_district_crosswalk.py
jupyter nbconvert --to notebook --execute --inplace asuse_domain_embeddings.ipynb
python pincode_build/build_pincode_features.py
python pincode_build/audit_district_match.py   # check
python pincode_build/validate_blending.py      # check

# 2. place the inputs where the model scripts read them
cd ../src
mkdir -p data/gnn build/gnn_outputs
cp ../preprocessing/pincode_outputs/pincode_features.csv ../preprocessing/pincode_outputs/pincode_sector_features.csv data/
cp ../preprocessing/pincode_outputs/pincode_domain_weights.csv ../preprocessing/asuse_domain_features_level2.csv data/gnn/
cp ../preprocessing/gnn_outputs/district_adjacency.csv ../preprocessing/gnn_outputs/domain_scores_embeddings.csv data/gnn/
cp ../preprocessing/gnn_outputs/district_crosswalk.csv build/gnn_outputs/
cp ../preprocessing/asuse_domain_diagnostics_level2.csv ../preprocessing/geoBoundaries-IND-ADM2.geojson build/

# 3. models
python convert_to_parquet.py
python tune.py
SCHEMES=G SAVE_PRED=1 ONLY_ARMS="tA_bureau,tC_bureau+latlon,tB_bureau+asuse" python robust_cv.py
python gnn2.py
python gnn_oof2.py
SAVE_PRED=1 ONLY_ARMS="tB+mix" OUT_NAME=robust_mixbase.csv python robust_gnn.py
SAVE_PRED=1 ONLY_ARMS="mix+gnn2Logit,mix+gnn2LogitEmb,mix+gnn2LogitAtt,mix+gnn2LogitPlace" OUT_NAME=robust_emb.csv python robust_gnn.py
SAVE_PRED=1 ONLY_ARMS="mix+gnn2ComboEA,mix+gnn2ComboEP,mix+gnn2ComboAP,mix+gnn2ComboEAP" OUT_NAME=robust_combo.csv python robust_gnn.py
python gnn_homo.py

# 4. tables and figures
python compare_combo.py
python report_stats.py
python fig_fix.py
python fig_maps.py
```

Outputs go to `src/results/`. Seeds are fixed in the scripts. Script headers carry development notes, some of which
mention earlier experiments that are not part of this repository.

## What is original and what is library code

Written for this project: the small-area estimation, district and pincode mapping, geographic-graph construction,
heterogeneous message-passing layers, label channels, nested cross-fitting and evaluation. Libraries: XGBoost, LightGBM,
Optuna, PyTorch, PyTorch Geometric (segment softmax), scikit-learn, rapidfuzz and shapely.
