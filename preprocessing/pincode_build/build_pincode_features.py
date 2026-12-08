# Maps ASUSE 2023-24 domain features (nss_region x district x sector) onto pincodes, keeping rural and urban apart.
#
# Step A (direct): each post office -> its ASUSE district (by name) and sector (by office type), so a pincode is a
#   mix of domains d1, d2, d3 weighted by their share of the pincode's delivery offices.
# Step B (spatial blending): offices whose district x sector has no ASUSE domain (district not sampled in that sector,
#   or district name not in ASUSE) borrow from the nearest donor domains of the SAME sector (one BallTree per sector),
#   weighted by reliability x Gaussian distance kernel, blended toward a region -> state -> national fallback.
#
# Inputs : 5c2f62fe-5afa-4119-a499-fec9d604d5bd.csv     India Post office directory (data.gov.in)
#          asuse_domain_features_level2.csv              domain features (asuse_feature_engineering (1).ipynb)
#          asuse_domain_diagnostics_level2.csv           per (domain, feature) neff
#          gnn_outputs/district_crosswalk.csv / .geojson district names, centres, shapes
#          iitm_engagement_labelled_dataset.csv          only for the coverage report
# Outputs: pincode_outputs/  (see README.md there)
# Run    : python pincode_build/build_pincode_features.py   (from E:\asuse)
import json
import os
import re
import sys

import numpy as np
import pandas as pd
from rapidfuzz import fuzz
from shapely import contains_xy, prepare
from shapely.geometry import shape
from shapely.ops import unary_union
from sklearn.neighbors import BallTree

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(BASE, "pincode_outputs")
os.makedirs(OUT, exist_ok=True)

# ---------------------------------------------------------------- settings
BANDWIDTH_KM = 75.0          # sigma of the Gaussian distance kernel
MAX_DIST_KM = 300.0          # hard bound 1: nearest donor must be closer than this (4 sigma)
MIN_DONOR_NEFF = 1.0         # hard bound 3 (as specified; note Kish neff of >=1 positive weight is always >=1)
K_QUERY = 50                 # nearest donor pincodes queried before collapsing to donor groups (domains)
N_DONORS = 3                 # donor groups kept per recipient
ALWAYS_TRUST_BLEND = True    # True: blend toward fallback by trust = kernel(nearest distance) even when hard bounds
                             # pass (normalised weights otherwise ignore absolute distance). False: only on failure.
STEP_A_RELIABILITY_WEIGHT = False   # True: Step A weight = office share x max(1, log(1+neff)) (original spec).
                                    # False: office share only (features are already Fay-Herriot shrunk).
POLY_BUFFER_DEG = 0.05       # ~5 km tolerance when checking an office's point lies in its district
PLACEHOLDER_MIN_PINCODES = 3  # an exact coordinate shared by offices of this many distinct pincodes is a default
EARTH_KM = 6371.0088
SECTOR_NAME = {"1": "rural", "2": "urban"}

# --literal: the spec exactly as written (Step A weight = office share x reliability; trust blend only when a hard
# bound fails). Default run uses the two changes discussed. Outputs go to pincode_outputs/literal/.
if "--literal" in sys.argv:
    STEP_A_RELIABILITY_WEIGHT, ALWAYS_TRUST_BLEND = True, False
    OUT = os.path.join(OUT, "literal")
    os.makedirs(OUT, exist_ok=True)
print(f"settings: STEP_A_RELIABILITY_WEIGHT={STEP_A_RELIABILITY_WEIGHT} ALWAYS_TRUST_BLEND={ALWAYS_TRUST_BLEND} -> {OUT}")

# ---------------------------------------------------------------- 1. load
po = pd.read_csv(os.path.join(BASE, "5c2f62fe-5afa-4119-a499-fec9d604d5bd.csv"), dtype=str)
for c in po.columns:
    po[c] = po[c].str.strip()
po["pincode"] = po["pincode"].astype(int)
cw = pd.read_csv(os.path.join(BASE, "gnn_outputs", "district_crosswalk.csv"), dtype=str)
F = pd.read_csv(os.path.join(BASE, "asuse_domain_features_level2.csv"),
                dtype={"nss_region": str, "district": str, "sector": str})
META = ["domain", "nss_region", "district", "sector", "n_units", "n_fsu", "total_weight"]
FEATS = [c for c in F.columns if c not in META]
F["dkey"] = F["nss_region"] + "_" + F["district"]
F = F.set_index("domain")
diag = pd.read_csv(os.path.join(BASE, "asuse_domain_diagnostics_level2.csv"), usecols=["domain", "neff"])
F["neff"] = diag.groupby("domain")["neff"].median().reindex(F.index)
F["rel"] = np.maximum(1.0, np.log1p(F["neff"]))
assert F[FEATS].notna().all().all(), "domain features contain NaN"
DOMAINS = set(F.index)
print(f"post offices {len(po):,} | pincodes {po.pincode.nunique():,} | domains {len(F):,} | features {len(FEATS)}")

# sector proxy: branch offices serve villages; sub/head offices sit in towns
po["sector"] = np.where(po["officetype"] == "BO", "1", "2")
# share weights use delivery offices; a pincode with only non-delivery offices keeps those
has_deliv = po.groupby("pincode")["delivery"].transform(lambda s: (s == "Delivery").any())
po = po[(po["delivery"] == "Delivery") | ~has_deliv].reset_index(drop=True)
print(f"offices used (delivery, or only office type in pincode): {len(po):,}")


# ---------------------------------------------------------------- 2. state keys
def skey(s):
    s = str(s).upper().replace("&", " AND ")
    s = re.sub(r"^THE ", "", s)
    s = re.sub(r"[^A-Z]", "", s).replace("ISLANDS", "ISLAND")
    return {"ANDAMANANDNICOBARISLAND": "AANDNISLAND"}.get(s, s)


cw["skey"] = cw["state_name"].map(skey)
state_code_of = dict(zip(cw["skey"], cw["state_code"]))
po["skey"] = po["statename"].map(lambda s: skey(s) if pd.notna(s) else None)
# 715 offices have no district/state: take the state from other offices of the same pincode, then same division
for grp in ["pincode", "divisionname"]:
    fill = po.dropna(subset=["skey"]).groupby(grp)["skey"].agg(lambda s: s.mode().iat[0])
    po["skey"] = po["skey"].fillna(po[grp].map(fill))
po["state_code"] = po["skey"].map(state_code_of)
assert po["state_code"].notna().all(), po[po.state_code.isna()].statename.unique()

# ---------------------------------------------------------------- 3. district name -> ASUSE dkey(s)
# Hand-mapped renames / new districts. Several targets: a PO district covering more than one ASUSE code
# (district split across NSS regions, or ASUSE using an old code for one sector and the new code for the other).
ALIASES = {
    ("PUDUCHERRY", "PONDICHERRY"): ["341_02"], ("PUDUCHERRY", "MAHE"): [],        # Mahe: no ASUSE district
    ("HARYANA", "NUH"): ["061_19"], ("HARYANA", "GURUGRAM"): ["061_18"],
    ("MANIPUR", "NONEY"): ["142_02"], ("MANIPUR", "KAMJONG"): ["142_08"], ("MANIPUR", "PHERZAWL"): ["142_03"],
    ("WESTBENGAL", "24 PARAGANAS NORTH"): ["193_11"], ("WESTBENGAL", "24 PARAGANAS SOUTH"): ["193_17"],
    ("WESTBENGAL", "HOOGHLY"): ["194_12"], ("WESTBENGAL", "HOWRAH"): ["194_15"],
    ("WESTBENGAL", "DINAJPUR DAKSHIN"): ["192_05"], ("WESTBENGAL", "DINAJPUR UTTAR"): ["192_04"],
    ("WESTBENGAL", "MEDINIPUR WEST"): ["195_18"], ("WESTBENGAL", "MEDINIPUR EAST"): ["195_19"],
    ("WESTBENGAL", "COOCHBEHAR"): ["191_03"], ("WESTBENGAL", "DARJEELING"): ["191_01"],
    ("CHHATTISGARH", "GAURELLA PENDRA MARWAHI"): ["222_07"], ("CHHATTISGARH", "KANKER"): ["223_14"],
    ("CHHATTISGARH", "DANTEWADA"): ["223_17"], ("CHHATTISGARH", "KOREA"): ["221_01"],
    ("CHHATTISGARH", "KABIRDHAM"): ["222_08"],
    ("TAMILNADU", "TUTICORIN"): ["333_26"], ("LADAKH", "LEH LADAKH"): ["371_01"],
    ("UTTARPRADESH", "AYODHYA"): ["093_46"], ("UTTARPRADESH", "KASGANJ"): ["095_71"],
    ("UTTARPRADESH", "AMROHA"): ["092_06"], ("UTTARPRADESH", "PRAYAGRAJ"): ["093_44"],
    ("UTTARPRADESH", "HATHRAS"): ["095_13"], ("UTTARPRADESH", "BHADOHI"): ["093_67"],
    ("ARUNACHALPRADESH", "KRA DAADI"): ["121_12"], ("ARUNACHALPRADESH", "KAMLE"): ["121_11"],
    ("ARUNACHALPRADESH", "PAKKE KESSANG"): ["121_03"],
    ("MIZORAM", "HNAHTHIAL"): ["151_06"], ("MIZORAM", "KHAWZAWL"): ["151_04"], ("MIZORAM", "SAITUAL"): ["151_03"],
    ("NAGALAND", "NOKLAK"): ["131_07"], ("NAGALAND", "DIMAPUR"): ["131_05", "131_12", "131_13"],
    ("PUNJAB", "MALERKOTLA"): ["032_19"], ("PUNJAB", "SRI MUKTSAR SAHIB"): ["032_10"],
    ("PUNJAB", "S.A.S NAGAR"): ["031_18"],
    ("KARNATAKA", "KALABURAGI"): ["294_25"], ("KARNATAKA", "BENGALURU URBAN"): ["293_18"],
    ("KARNATAKA", "BENGALURU RURAL"): ["293_29"], ("KARNATAKA", "MYSURU"): ["293_23"],
    ("KARNATAKA", "BELAGAVI"): ["294_01"], ("KARNATAKA", "BALLARI"): ["294_11"],
    ("KARNATAKA", "VIJAYAPURA"): ["294_03"], ("KARNATAKA", "SHIVAMOGGA"): ["292_14"],
    ("MAHARASHTRA", "BEED"): ["274_27"], ("MAHARASHTRA", "RAIGAD"): ["271_24"],
    ("MAHARASHTRA", "MUMBAI"): ["271_22"],     # ASUSE has no Mumbai City code; Mumbai Suburban is the same metro
    ("ODISHA", "SONEPUR"): ["212_23"], ("ODISHA", "BOUDH"): ["212_22"], ("ODISHA", "DEOGARH"): ["213_04"],
    ("MADHYAPRADESH", "EAST NIMAR"): ["235_49"], ("MADHYAPRADESH", "NARSINGHPUR"): ["234_35"],
    ("ANDHRAPRADESH", "KONASEEMA"): ["281_22"], ("ANDHRAPRADESH", "SPSR NELLORE"): ["282_09"],
    ("ANDHRAPRADESH", "TIRUPATI"): ["282_16", "283_16"], ("ANDHRAPRADESH", "ELURU"): ["281_23", "282_23"],
    ("TELANGANA", "KUMURAM BHEEM ASIFABAD"): ["361_02"], ("TELANGANA", "HANUMAKONDA"): ["362_12"],
    ("TELANGANA", "WARANGAL"): ["362_11"], ("TELANGANA", "BHADRADRI KOTHAGUDEM"): ["362_09"],
    ("TELANGANA", "JAYASHANKAR BHUPALAPALLY"): ["362_08"], ("TELANGANA", "JOGULAMBA GADWAL"): ["361_26"],
    ("TELANGANA", "YADADRI BHUVANAGIRI"): ["362_20"],
    ("JHARKHAND", "WEST SINGHBHUM"): ["201_23"], ("JHARKHAND", "EAST SINGHBUM"): ["201_12"],
    ("GUJARAT", "DANG"): ["241_22"],
    ("JAMMUANDKASHMIR", "POONCH"): ["012_05"], ("JAMMUANDKASHMIR", "SHOPIAN"): ["013_13"],
    ("JAMMUANDKASHMIR", "BUDGAM"): ["013_02"],
    ("UTTARAKHAND", "PAURI GARHWAL"): ["051_06"],
    ("ASSAM", "BAJALI"): ["182_04"], ("ASSAM", "KAMRUP METRO"): ["182_23"],
    ("RAJASTHAN", "DHOLPUR"): ["082_08"],
    # ASUSE keeps the pre-2021 code for urban and the new code for rural (see domain list)
    ("SIKKIM", "SOUTH DISTRICT"): ["111_03", "111_08"], ("SIKKIM", "EAST DISTRICT"): ["111_04", "111_09"],
    ("SIKKIM", "NORTH DISTRICT"): ["111_05"], ("SIKKIM", "WEST DISTRICT"): ["111_06"],
    ("MEGHALAYA", "WEST JAINTIA HILLS"): ["171_11", "171_07"],
    ("MEGHALAYA", "EAST JAINTIA HILLS"): ["171_12", "171_07"],
    ("MEGHALAYA", "WEST KHASI HILLS"): ["171_04", "171_13"],
}


def dn(s):
    s = str(s).upper().replace("&", " AND ")
    s = re.sub(r"\(.*?\)", " ", s)
    s = re.sub(r"\b(DISTRICT|DIST)\b", " ", s)
    return re.sub(r"[^A-Z0-9]", "", s)


cw["dn"] = cw["asuse_name"].map(dn)
# map names only when the shape is the district's own (a borrowed parent shape carries the parent's name)
cw["dn_map"] = np.where(cw["match_type"].isin(["parent", "parent_multi"]), "", cw["map_name"].map(dn))
pod = po.dropna(subset=["district"]).groupby(["skey", "district"]).size().rename("n_offices").reset_index()
rows = []
for r in pod.itertuples():
    c = cw[cw["skey"] == r.skey]
    key = (r.skey, r.district.upper())
    if key in ALIASES:
        rows.append((r.skey, r.district, r.n_offices, ALIASES[key], "alias", 100.0))
        continue
    d = dn(r.district)
    exact = c[(c["dn"] == d) | (c["dn_map"] == d)]["dkey"].tolist()
    if exact:
        rows.append((r.skey, r.district, r.n_offices, exact, "exact", 100.0))
        continue
    sc = c.assign(s=c["dn"].map(lambda a: fuzz.ratio(d, a))).sort_values("s", ascending=False)
    top, second = sc["s"].iat[0], (sc["s"].iat[1] if len(sc) > 1 else 0)
    if top >= 85 and top - second >= 10:
        rows.append((r.skey, r.district, r.n_offices, [sc["dkey"].iat[0]], "fuzzy", top))
    else:
        rows.append((r.skey, r.district, r.n_offices, [], "unmatched", top))
dmatch = pd.DataFrame(rows, columns=["skey", "po_district", "n_offices", "dkeys", "how", "score"])
name_of = dict(zip(cw["dkey"], cw["asuse_name"]))
dmatch.assign(asuse_names=dmatch["dkeys"].map(lambda ks: "; ".join(name_of[k] for k in ks)),
              dkeys=dmatch["dkeys"].map("; ".join)).sort_values(["how", "score"]) \
    .to_csv(os.path.join(OUT, "district_match_review.csv"), index=False)
print("district names:", dmatch["how"].value_counts().to_dict())
print("  unmatched:", dmatch[dmatch.how == "unmatched"][["skey", "po_district", "n_offices"]].values.tolist())
hit = {k for ks in dmatch["dkeys"] for k in ks}
print("  ASUSE codes no PO district maps to:",
      [(k, name_of[k]) for k in cw["dkey"] if k not in hit])

cand_map = {(r.skey, r.po_district): r.dkeys for r in dmatch.itertuples()}
po["cands"] = [cand_map.get((s, d), []) if pd.notna(d) else [] for s, d in zip(po["skey"], po["district"])]

# ---------------------------------------------------------------- 4. coordinates: basic cleaning
lat = pd.to_numeric(po["latitude"], errors="coerce")
lon = pd.to_numeric(po["longitude"], errors="coerce")
in_box = lambda a, b: a.between(6.0, 37.5) & b.between(68.0, 97.5)
swapped = ~in_box(lat, lon) & in_box(lon, lat)
lat, lon = lat.where(~swapped, lon), lon.where(~swapped, lat)
ok = in_box(lat, lon)
# placeholder points: the exact same coordinate given to offices in several different pincodes (e.g. ~450
# Chhattisgarh offices sit on 21.5N 81.5E / 81.2E) is a geocoding default, not a location
pt = lat.round(5).astype(str) + "," + lon.round(5).astype(str)
# Shared by >=3 pincodes AND (spanning >=2 districts, or >10 pincodes). Smaller single-district clusters are usually
# a town/district point: kept, and still subject to the district-polygon check below.
by_pt = po.assign(pt=pt).groupby("pt")
n_pins_at_pt = by_pt["pincode"].transform("nunique")
n_dist_at_pt = by_pt["district"].transform("nunique")
placeholder = ok & (n_pins_at_pt >= PLACEHOLDER_MIN_PINCODES) & ((n_dist_at_pt >= 2) | (n_pins_at_pt > 10))
ok = ok & ~placeholder
po["lat"], po["lon"] = lat.where(ok), lon.where(ok)
print(f"coords: swapped-and-fixed {int(swapped.sum()):,} | placeholder {int(placeholder.sum()):,} | "
      f"missing/outside India/placeholder {int((~ok).sum()):,}")

# ---------------------------------------------------------------- 5. resolve offices with several candidate codes
# Candidates without a domain in the office's sector are dropped first (handles old-code/new-code by sector).
# Left with codes in different NSS regions (district split across regions): the region whose single-code
# offices are nearest. Left with several in one region: split the office by ASUSE domain total_weight.
dkey_region = dict(zip(cw["dkey"], cw["nss_region"]))
single = po[po["cands"].map(len) == 1].dropna(subset=["lat"])
single_region = single["cands"].map(lambda ks: dkey_region[ks[0]])
region_tree = {}
for reg, g in single.groupby(single_region):
    region_tree[reg] = BallTree(np.radians(g[["lat", "lon"]].to_numpy()), metric="haversine")

assign = []   # (office index, dkey or None, fraction, region hint)
for i, ks, s, la, lo in zip(po.index, po["cands"], po["sector"], po["lat"], po["lon"]):
    if not ks:
        assign.append((i, None, 1.0, None))
        continue
    live = [k for k in ks if f"{k}_{s}" in DOMAINS]
    if not live:                                   # district known, but ASUSE has no domain in this sector
        assign.append((i, None, 1.0, dkey_region[ks[0]]))
        continue
    regs = sorted({dkey_region[k] for k in live})
    if len(regs) > 1 and not np.isnan(la):
        dist = {r: region_tree[r].query(np.radians([[la, lo]]), k=1)[0][0, 0] if r in region_tree else np.inf
                for r in regs}
        best = min(dist, key=dist.get)
        live = [k for k in live if dkey_region[k] == best]
    tw = np.array([F.at[f"{k}_{s}", "total_weight"] for k in live], dtype=float)
    for k, f in zip(live, tw / tw.sum()):
        assign.append((i, k, float(f), dkey_region[k]))
A = pd.DataFrame(assign, columns=["office", "dkey", "frac", "region"])

# ---------------------------------------------------------------- 6. coordinates: point must sit in its district
g = json.load(open(os.path.join(BASE, "gnn_outputs", "district_crosswalk.geojson"), encoding="utf-8"))
shape_of_name = {}
dkey_shape = {}
for ft in g["features"]:
    gm = shape(ft["geometry"])
    shape_of_name[ft["properties"]["map_name"]] = gm
    for k in ft["properties"]["asuse_dkeys"].split("; "):
        dkey_shape[k] = gm
src_geo = json.load(open(os.path.join(BASE, "geoBoundaries-IND-ADM2.geojson"), encoding="utf-8"))
src_shape = {f["properties"]["shapeName"].strip(): shape(f["geometry"]) for f in src_geo["features"]}
for r in cw[cw["extra_parents"].notna()].itertuples():    # districts formed from two parents: allow both shapes
    dkey_shape[r.dkey] = unary_union([dkey_shape[r.dkey]] + [src_shape[p] for p in r.extra_parents.split("; ")])
dkey_shape = {k: v.buffer(POLY_BUFFER_DEG) for k, v in dkey_shape.items()}
for v in dkey_shape.values():
    prepare(v)

first_dkey = A.dropna(subset=["dkey"]).drop_duplicates("office").set_index("office")["dkey"]
# offices with no domain in their sector still have a district: check against it as well
first_dkey = first_dkey.reindex(po.index).fillna(po["cands"].map(lambda ks: ks[0] if ks else None))
bad = pd.Series(False, index=po.index)
for k, idx in first_dkey.dropna().groupby(first_dkey.dropna()).groups.items():
    sub = po.loc[idx].dropna(subset=["lat"])
    if len(sub) and k in dkey_shape:
        inside = contains_xy(dkey_shape[k], sub["lon"].to_numpy(), sub["lat"].to_numpy())
        bad.loc[sub.index[~inside]] = True
po["coord_source"] = np.where(po["lat"].isna(), "missing", np.where(bad, "outside_district", "own"))
po.loc[bad, ["lat", "lon"]] = np.nan
print("coord check:", po["coord_source"].value_counts().to_dict())

# impute: same pincode & sector -> same pincode -> district centre -> state mean
for keys, label in [(["pincode", "sector"], "pincode_sector_mean"), (["pincode"], "pincode_mean")]:
    m = po.groupby(keys)[["lat", "lon"]].transform("mean")
    fill = po["lat"].isna() & m["lat"].notna()
    po.loc[fill, ["lat", "lon"]] = m.loc[fill, ["lat", "lon"]].to_numpy()
    po.loc[fill, "coord_source"] = np.where(po.loc[fill, "coord_source"] == "own", label, "imputed_" + label)
cen = cw.set_index("dkey")[["lat", "lon"]].astype(float)
fill = po["lat"].isna() & first_dkey.notna()
po.loc[fill, ["lat", "lon"]] = cen.reindex(first_dkey[fill]).to_numpy()
po.loc[fill, "coord_source"] = "imputed_district_centre"
sm = po.groupby("state_code")[["lat", "lon"]].transform("mean")
fill = po["lat"].isna()
po.loc[fill, ["lat", "lon"]] = sm.loc[fill].to_numpy()
po.loc[fill, "coord_source"] = "imputed_state_mean"
assert po["lat"].notna().all()

# ---------------------------------------------------------------- 7. Step A: pincode x sector -> domain weights
A = A.join(po[["pincode", "sector", "state_code", "lat", "lon"]], on="office")
A["domain"] = np.where(A["dkey"].notna(), A["dkey"].astype(str) + "_" + A["sector"], None)
n_off = po.groupby(["pincode", "sector"]).size().rename("n_offices")
A["share"] = A["frac"] / A.set_index(["pincode", "sector"]).index.map(n_off).to_numpy()

direct = A.dropna(subset=["domain"]).groupby(["pincode", "sector", "domain"], as_index=False) \
    .agg(share=("share", "sum"), n_offices=("frac", "sum"))
direct["rel"] = direct["domain"].map(F["rel"])
direct["w_raw"] = direct["share"] * (direct["rel"] if STEP_A_RELIABILITY_WEIGHT else 1.0)
direct["w"] = direct["w_raw"] / direct.groupby(["pincode", "sector"])["w_raw"].transform("sum")
ps = n_off.to_frame()
ps["direct_share"] = direct.groupby(["pincode", "sector"])["share"].sum().reindex(ps.index).fillna(0.0).clip(0, 1)
ps["blend_share"] = 1.0 - ps["direct_share"]
ps.loc[ps["blend_share"] < 1e-9, "blend_share"] = 0.0

Fv = F[FEATS].to_numpy()
drow = {d: i for i, d in enumerate(F.index)}
direct_val = direct.assign(r=direct["domain"].map(drow))
vals = Fv[direct_val["r"].to_numpy()] * direct_val["w"].to_numpy()[:, None]
direct_feat = pd.DataFrame(vals, columns=FEATS).groupby(
    [direct_val["pincode"].to_numpy(), direct_val["sector"].to_numpy()]).sum()
direct_feat.index.names = ["pincode", "sector"]
direct_neff = (direct.assign(x=direct["w"] * direct["domain"].map(F["neff"]))
               .groupby(["pincode", "sector"])["x"].sum())

# ---------------------------------------------------------------- 8. fallbacks (neff-weighted, same sector)
Fd = F.assign(region=F["nss_region"], state=F["nss_region"].str[:2])


def wmean(g):
    return pd.Series(np.average(g[FEATS].to_numpy(), axis=0, weights=g["neff"].to_numpy()), index=FEATS)


fb_region = Fd.groupby(["region", "sector"]).apply(wmean, include_groups=False)
fb_state = Fd.groupby(["state", "sector"]).apply(wmean, include_groups=False)
fb_nat = Fd.groupby("sector").apply(wmean, include_groups=False)


def fallback(region, state, sector):
    if region is not None and (region, sector) in fb_region.index:
        return fb_region.loc[(region, sector)].to_numpy(), "region"
    if (state, sector) in fb_state.index:
        return fb_state.loc[(state, sector)].to_numpy(), "state"
    return fb_nat.loc[sector].to_numpy(), "national"


# ---------------------------------------------------------------- 9. Step B: spatial blending for the rest
# donor points: (pincode, sector, domain) at the centroid of the offices assigned to that domain
dpts = A.dropna(subset=["domain"]).assign(wl=lambda x: x["lat"] * x["frac"], wo=lambda x: x["lon"] * x["frac"]) \
    .groupby(["pincode", "sector", "domain"], as_index=False)[["wl", "wo", "frac"]].sum()
dpts["lat"], dpts["lon"] = dpts["wl"] / dpts["frac"], dpts["wo"] / dpts["frac"]
trees = {s: (BallTree(np.radians(g[["lat", "lon"]].to_numpy()), metric="haversine"), g.reset_index(drop=True))
         for s, g in dpts.groupby("sector")}

# recipients: centroid of each pincode-sector's offices that have no domain
rec = A[A["domain"].isna()].groupby(["pincode", "sector"]).agg(
    lat=("lat", "mean"), lon=("lon", "mean"), state_code=("state_code", "first"),
    region=("region", lambda r: r.dropna().mode().iat[0] if r.notna().any() else None))
print(f"Step B recipients (pincode x sector slots with offices lacking a domain): {len(rec):,}")

blend_rows, blend_vals = [], []
kern = lambda d: np.exp(-d ** 2 / (2 * BANDWIDTH_KM ** 2))
for (pin, s), r in rec.iterrows():
    tree, pts = trees[s]
    k = K_QUERY
    while True:
        kk = min(k, len(pts))
        dist, idx = tree.query(np.radians([[r.lat, r.lon]]), k=kk)
        dist, idx = dist[0] * EARTH_KM, idx[0]
        seen = {}
        for d_km, j in zip(dist, idx):        # collapse to donor groups, keeping each group's nearest pincode
            dom = pts.at[j, "domain"]
            if dom not in seen:
                seen[dom] = (d_km, pts.at[j, "pincode"])
            if len(seen) == N_DONORS:
                break
        if len(seen) == N_DONORS or kk == len(pts):
            break
        k *= 4
    doms = list(seen)
    d_km = np.array([seen[x][0] for x in doms])
    w = F.loc[doms, "rel"].to_numpy() * kern(d_km)
    sw, sw2 = w.sum(), (w ** 2).sum()
    donor_neff = sw ** 2 / sw2 if sw2 > 0 else 0.0
    nearest = d_km.min()
    ok_bounds = (nearest < MAX_DIST_KM) and (sw2 > 0) and (donor_neff >= MIN_DONOR_NEFF)
    fb, fb_level = fallback(r.region, r.state_code, s)
    trust = float(kern(nearest)) if (ALWAYS_TRUST_BLEND or not ok_bounds) else 1.0
    if sw2 > 0:
        donor_val = (w[:, None] * Fv[[drow[x] for x in doms]]).sum(0) / sw
    else:
        donor_val, trust = fb, 0.0
    blend_vals.append(trust * donor_val + (1 - trust) * fb)
    blend_rows.append({"pincode": pin, "sector": s, "blend_nearest_km": nearest, "blend_n_donors": len(doms),
                       "blend_donor_neff": donor_neff, "blend_hardbound_ok": ok_bounds, "blend_trust": trust,
                       "fallback_level": fb_level, "blend_donors": "; ".join(
                           f"{x}@{seen[x][1]}:{seen[x][0]:.1f}km" for x in doms)})
blend_meta = pd.DataFrame(blend_rows).set_index(["pincode", "sector"])
blend_feat = pd.DataFrame(np.array(blend_vals), index=blend_meta.index, columns=FEATS)

# ---------------------------------------------------------------- 10. combine and write
ps = ps.join(blend_meta)
dfeat = direct_feat.reindex(ps.index).fillna(0.0)
bfeat = blend_feat.reindex(ps.index).fillna(0.0)
feat_ps = dfeat.mul(ps["direct_share"], axis=0) + bfeat.mul(ps["blend_share"], axis=0)
ps["direct_neff"] = direct_neff.reindex(ps.index)
ps["source"] = np.select([ps["blend_share"] == 0, ps["direct_share"] == 0], ["direct", "blended"], "mixed")
ps["n_domains"] = direct.groupby(["pincode", "sector"]).size().reindex(ps.index).fillna(0).astype(int)
ctr = po.groupby(["pincode", "sector"])[["lat", "lon"]].mean()
ps = ps.join(ctr)
ps["sector_office_share"] = ps["n_offices"] / ps.groupby(level="pincode")["n_offices"].transform("sum")
ps = ps.reset_index()
ps.insert(2, "sector_name", ps["sector"].map(SECTOR_NAME))
meta_cols = ["pincode", "sector", "sector_name", "n_offices", "sector_office_share", "lat", "lon", "source",
             "direct_share", "blend_share", "n_domains", "direct_neff", "blend_nearest_km", "blend_n_donors",
             "blend_donor_neff", "blend_hardbound_ok", "blend_trust", "fallback_level", "blend_donors"]
out_ps = pd.concat([ps[meta_cols], feat_ps.reset_index(drop=True)], axis=1)
out_ps.to_csv(os.path.join(OUT, "pincode_sector_features.csv"), index=False)

# pincode level: sectors mixed by their share of the pincode's offices
wsec = out_ps["sector_office_share"].to_numpy()[:, None]
comb = pd.DataFrame(out_ps[FEATS].to_numpy() * wsec, columns=FEATS).groupby(out_ps["pincode"].to_numpy()).sum()
pin = out_ps.assign(ds=out_ps["direct_share"] * out_ps["sector_office_share"],
                    urb=np.where(out_ps["sector"] == "2", out_ps["sector_office_share"], 0.0)) \
    .groupby("pincode").agg(n_offices=("n_offices", "sum"), urban_office_share=("urb", "sum"),
                            direct_share=("ds", "sum"))
pc = po.groupby("pincode").agg(lat=("lat", "mean"), lon=("lon", "mean"), state_code=("state_code", "first"))
pin = pin.join(pc).join(comb)
pin.index.name = "pincode"
pin.reset_index().to_csv(os.path.join(OUT, "pincode_features.csv"), index=False)

direct[["pincode", "sector", "domain", "share", "n_offices", "rel", "w"]] \
    .to_csv(os.path.join(OUT, "pincode_domain_weights.csv"), index=False)
po_out = po[["pincode", "officename", "officetype", "sector", "district", "state_code", "lat", "lon",
             "coord_source"]].join(A.groupby("office").agg(
                 dkeys=("dkey", lambda x: "; ".join(x.dropna())),
                 fracs=("frac", lambda x: "; ".join(f"{v:.3f}" for v in x))))
po_out.to_csv(os.path.join(OUT, "office_assignment.csv"), index=False)

# ---------------------------------------------------------------- 11. report
print("\n=== pincode x sector slots ===")
print(out_ps.groupby(["sector_name", "source"]).size().unstack(fill_value=0).to_string())
b = out_ps.dropna(subset=["blend_trust"])
print(f"\nStep B: {len(b):,} blended slots | nearest donor km median {b.blend_nearest_km.median():.1f}, "
      f"p90 {b.blend_nearest_km.quantile(.9):.1f}, max {b.blend_nearest_km.max():.1f} | "
      f"hard bounds failed {int((~b.blend_hardbound_ok.astype(bool)).sum())} | trust median {b.blend_trust.median():.2f}")
print("fallback level used:", b.fallback_level.value_counts().to_dict())

# coverage report only; skipped when the private loan file is not there
if os.path.exists(os.path.join(BASE, "iitm_engagement_labelled_dataset.csv")):
    lab = pd.read_csv(os.path.join(BASE, "iitm_engagement_labelled_dataset.csv"), usecols=["pincode", "tarvar"])
    lp = lab.groupby("pincode").size()
    have = lp.index.isin(pin.index)
    print(f"\n=== labelled dataset coverage ===\npincodes {have.sum():,}/{len(lp):,} ({have.mean():.1%}) | "
          f"loans {lp[have].sum():,}/{lp.sum():,} ({lp[have].sum() / lp.sum():.1%})")
    lj = pin.reindex(lp.index[have])
    print(f"of covered loans: fully direct {(lp[have][lj.direct_share.to_numpy() > 0.999]).sum() / lp[have].sum():.1%}, "
          f"urban-office share (loan-weighted) {np.average(lj.urban_office_share, weights=lp[have]):.2f}")
    pd.Series(lp.index[~have]).rename("pincode").to_csv(os.path.join(OUT, "labelled_pincodes_not_in_directory.csv"),
                                                        index=False)
print("wrote", sorted(os.listdir(OUT)))
