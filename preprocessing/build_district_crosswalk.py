# Builds the ASUSE 2023-24 district <-> map crosswalk with a confidence score per district.
#
# Inputs : ASUSE_2324_Vol_I (1).pdf (Appendix II: NSS regions, district names and codes)
#          ASUSE_DATA_2023_24_CSV/LEVEL - 02 ... (district codes actually present in the data)
#          NSS_ASUSE_23_24_Layout_mult_post.xlsx (state names)
#          geoBoundaries-IND-ADM2.geojson (district polygons)
# Outputs: gnn_outputs/district_crosswalk.csv, district_adjacency.csv, district_crosswalk.geojson,
#          district_crosswalk_map.png  (see gnn_outputs/district_crosswalk_README.md)
# Run    : py -3 build_district_crosswalk.py
import collections
import difflib
import json
import math
import os
import re

import numpy as np
import openpyxl
import pandas as pd
import pypdf
from shapely.geometry import mapping, shape
from shapely.ops import nearest_points, unary_union
from shapely.strtree import STRtree
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "gnn_outputs")
os.makedirs(OUT, exist_ok=True)

# ---------------------------------------------------------------- 1. Vol I Appendix II
pdf = pypdf.PdfReader(os.path.join(BASE, "ASUSE_2324_Vol_I (1).pdf"))
t = "\n".join(f"===PAGE {i + 1}===\n" + (p.extract_text() or "") for i, p in enumerate(pdf.pages)).replace("\x00", "")
start = t.find("LIST OF NSS REGIONS AND THEIR COMPOSITION")
end = t.find("APPENDIX - III", start)
app = t[start:end if end > 0 else None]
app = re.sub(r"===PAGE \d+===.*?\(1\) \(2\) \(3\) \(4\) \(5\) \(6\) \(7\)", " ", app, flags=re.S)
app = re.sub(r"\s+", " ", app)
# region: 3-digit code (leading zeros allowed) before a capitalised word; PDF extraction glues junk like "6B"
# onto some names. district: "<serial>. <name> (<2-digit code>)"; names carry no digits except a leading "24 ".
tok = re.compile(r"(?P<region>(?<![\d.(])\b\d{3}\b)(?!\.)(?=\s+(?:\d{1,2}B)?[A-Z])"
                 r"|(?P<sl>\b\d{1,3})\.\s+(?:\d{1,2}B)?(?P<name>(?:\d{1,2}\s+)?[A-Za-z][^()\d]*?"
                 r"(?:\([A-Za-z .]+\)[^()\d]*?)?)\s*\((?P<code>\d{2})\)")
rows, region = [], None
for m in tok.finditer(app):
    if m.group("region"):
        region = m.group("region")
    elif region:
        rows.append((region, m.group("code"), m.group("name").strip()))
vol = pd.DataFrame(rows, columns=["nss_region", "district", "asuse_name"]).drop_duplicates(["nss_region", "district"])
vol["dkey"] = vol["nss_region"] + "_" + vol["district"]

# ---------------------------------------------------------------- 2. data codes, state names
f2 = [f for f in os.listdir(os.path.join(BASE, "ASUSE_DATA_2023_24_CSV")) if f.startswith("LEVEL - 02")][0]
d = pd.read_csv(os.path.join(BASE, "ASUSE_DATA_2023_24_CSV", f2), dtype=str,
                usecols=["nss_region", "district"]).drop_duplicates()
data_keys = set(d["nss_region"] + "_" + d["district"])
assert data_keys <= set(vol["dkey"]), f"codes missing from Vol I parse: {sorted(data_keys - set(vol['dkey']))}"
vol = vol[vol["dkey"].isin(data_keys)].reset_index(drop=True)
vol["state_code"] = vol["nss_region"].str[:2]
wb = openpyxl.load_workbook(os.path.join(BASE, "NSS_ASUSE_23_24_Layout_mult_post.xlsx"), read_only=True)
state_name = {code: name for name, code in list(wb["State Code"].iter_rows(values_only=True))[2:] if code}
vol["state_name"] = vol["state_code"].map(state_name)

# ---------------------------------------------------------------- 3. map and matching
g = json.load(open(os.path.join(BASE, "geoBoundaries-IND-ADM2.geojson"), encoding="utf-8"))
geoms = [shape(f["geometry"]) for f in g["features"]]
mnames = [f["properties"]["shapeName"].strip() for f in g["features"]]
shape_ids = [f["properties"]["shapeID"] for f in g["features"]]
P = len(geoms)
rep = np.array([[gm.representative_point().x, gm.representative_point().y] for gm in geoms])


def norm(s):
    s = s.lower().replace("&", "and")
    s = re.sub(r"\(.*?\)", " ", s)
    for a, b in [("twenty four", "24"), ("paraganas", "parganas"), ("north", "n"), ("south", "s"),
                 ("east", "e"), ("west", "w"), ("district", ""), ("dist", "")]:
        s = s.replace(a, b)
    return re.sub(r"[^a-z0-9]", "", s)


by_norm = collections.defaultdict(list)
for i, n in enumerate(mnames):
    by_norm[norm(n)].append(i)
idx_of_name = collections.defaultdict(list)
for i, n in enumerate(mnames):
    idx_of_name[n].append(i)

# (map target, kind, note). kind: spelling = same district, different name on the map; renamed = officially
# renamed, same territory; parent = district created after the map, uses the shape it was carved from.
ALIASES = {
    "151_03": ("Aizawl", "spelling", "Spelling: Aizwal / Aizawl."),
    "233_52": ("Agar", "spelling", "Agar Malwa (created 2013 from Shajapur) is on the map as 'Agar'."),
    "194_09": ("Barddhaman", "spelling", "Bardhaman split in 2017; map's 'Barddhaman' is the eastern (Purba) part."),
    "071_11": ("South East", "spelling", "Delhi's South East district."),
    "283_10": ("Kadapa(YSR)", "spelling", "Y.S.R. district = Kadapa."),
    "361_21": ("Medchal", "spelling", "Medchal-Malkajgiri."),
    "362_11": ("Warangal (R)", "spelling", "Warangal Rural (renamed Warangal in 2021)."),
    "362_12": ("Warangal (U)", "spelling", "Warangal Urban (renamed Hanumakonda in 2021)."),
    "362_14": ("Rajanna Sircilla", "spelling", "Rajanna Sircilla."),
    "362_20": ("Yadadri Bhongiri", "spelling", "Yadadri Bhuvanagiri."),
    "183_15": ("Karbi Anglong East", "spelling",
               "Remainder of Karbi Anglong after West Karbi Anglong was carved out (2016); map labels it East."),
    "183_29": ("Karbi Anglong West", "spelling", "West Karbi Anglong."),
    "245_28": ("Batod", "spelling", "Botad (map spells 'Batod')."),
    "161_07": ("Sipahijula", "spelling", "Sepahijala (map spells 'Sipahijula')."),
    # geoBoundaries has these two labels swapped: its 'Kancheepuram' shape is the coastal one around Chengalpattu
    # and Mamallapuram, its 'Chengalputtu' shape contains Kanchipuram town (12.83N 79.70E). Confirmed against
    # India Post office coordinates (2026-11-23).
    "331_03": ("Chengalputtu", "spelling", "geoBoundaries labels Kancheepuram/Chengalpattu swapped; uses the shape labelled 'Chengalputtu'."),
    "331_33": ("Kancheepuram", "spelling", "geoBoundaries labels Kancheepuram/Chengalpattu swapped; uses the shape labelled 'Kancheepuram'."),
    "111_05": ("North District", "renamed", "Sikkim 2021: North District renamed Mangan."),
    "111_06": ("West District", "renamed", "Sikkim 2021: West District renamed Gyalshing (Soreng carved out)."),
    "111_08": ("South District", "renamed", "Sikkim 2021: South District renamed Namchi."),
    "111_09": ("East District", "renamed", "Sikkim 2021: East District renamed Gangtok (Pakyong carved out)."),
    "111_07": ("West District", "parent", "New 2021 district carved from West District (Gyalshing)."),
    "111_10": ("East District", "parent", "New 2021 district carved from East District (Gangtok)."),
    "281_20": ("Visakhapatnam", "parent", "New 2022 district (HQ Paderu) from Visakhapatnam and East Godavari agency areas."),
    "281_21": ("Visakhapatnam", "parent", "New 2022 district carved from Visakhapatnam."),
    "281_22": ("East Godavari", "parent", "New 2022 district (Konaseema) carved from East Godavari."),
    "281_24": ("East Godavari", "parent", "New 2022 district carved from East Godavari."),
    "281_23": ("West Godavari", "parent", "New 2022 district from West Godavari and parts of Krishna (Nuzvid, Kaikaluru)."),
    "282_23": ("West Godavari", "parent", "New 2022 district from West Godavari and parts of Krishna (Nuzvid, Kaikaluru)."),
    "281_25": ("Vizianagaram", "parent", "New 2022 district from Vizianagaram and Srikakulam (Palakonda)."),
    "282_14": ("Guntur", "parent", "New 2022 district (Palnadu) carved from Guntur."),
    "282_15": ("Guntur", "parent", "New 2022 district from Guntur and Prakasam (Chirala, Addanki)."),
    "282_16": ("Chittoor", "parent", "New 2022 district from Chittoor (Tirupati, Srikalahasti) and Nellore (Gudur, Sullurpeta)."),
    "283_16": ("Chittoor", "parent", "New 2022 district from Chittoor (Tirupati, Srikalahasti) and Nellore (Gudur, Sullurpeta)."),
    "282_26": ("Krishna", "parent", "New 2022 district (Vijayawada) carved from Krishna."),
    "283_17": ("Kadapa(YSR)", "parent", "New 2022 district (HQ Rayachoti) from Kadapa and Chittoor (Madanapalle)."),
    "283_18": ("Kurnool", "parent", "New 2022 district carved from Kurnool."),
    "283_19": ("Anantapur", "parent", "New 2022 district (HQ Puttaparthi) carved from Anantapur."),
    "062_22": ("Bhiwani", "parent", "New 2016 district carved from Bhiwani."),
    "294_31": ("Bellary", "parent", "New 2021 district carved from Ballari (Bellary)."),
    "171_13": ("West Khasi Hills", "parent", "New 2021 district carved from West Khasi Hills."),
    "131_12": ("Dimapur", "parent", "New 2021 district carved from Dimapur."),
    "131_13": ("Dimapur", "parent", "New 2021 district carved from Dimapur."),
}
# second parent for new districts formed from two districts (their shape still uses the first)
EXTRA_PARENTS = {"281_20": ["East Godavari"], "281_23": ["Krishna"], "282_23": ["Krishna"],
                 "281_25": ["Srikakulam"], "282_15": ["Prakasam"], "282_16": ["Sri Potti Sriramulu Nellore"],
                 "283_16": ["Sri Potti Sriramulu Nellore"], "283_17": ["Chittoor"]}
# map polygons for districts newer than ASUSE's list: ASUSE still counts them inside these districts,
# so they are merged into the host's shape
ORPHANS = {"Hnahthial": "151_06", "Khawzawl": "151_04", "Saitual": "151_03", "Kamjong": "142_08",
           "Noney": "142_02", "Pherzawl": "142_03", "Kamle": "121_11", "Kra Daadi": "121_12",
           "Pakke Kessang": "121_03", "Gaurella Pendra Marwahi": "222_07"}
OLD_CODES = {"171_07": "Pre-2012 code for Jaintia Hills; ASUSE also has West (11) and East (12) Jaintia Hills. "
                       "Placed on West Jaintia Hills; may cover both."}

bad = [v[0] for v in ALIASES.values() if v[0] not in idx_of_name]
bad += [p for ps in EXTRA_PARENTS.values() for p in ps if p not in idx_of_name] + [o for o in ORPHANS if o not in idx_of_name]
assert not bad, f"names not on the map: {bad}"

match, mtype, note = {}, {}, {}
for r in vol.itertuples():
    n = norm(r.asuse_name)
    if r.dkey in ALIASES:
        tgt, kind, nt = ALIASES[r.dkey]
        match[r.dkey], mtype[r.dkey], note[r.dkey] = idx_of_name[tgt], kind, nt
    elif n in by_norm:
        match[r.dkey], mtype[r.dkey] = by_norm[n], "exact"
    else:
        close = difflib.get_close_matches(n, list(by_norm), n=1, cutoff=0.85)
        assert close, f"no match for {r.dkey} {r.asuse_name}"
        match[r.dkey], mtype[r.dkey] = by_norm[close[0]], "fuzzy"
        note[r.dkey] = f"Spelling: {r.asuse_name} / {mnames[by_norm[close[0]][0]]}."

# same name in two states: take the polygon nearest the state's unambiguous districts
state_of = dict(zip(vol["dkey"], vol["state_code"]))
sc = collections.defaultdict(list)
for k, c in match.items():
    if len(c) == 1:
        sc[state_of[k]].append(rep[c[0]])
sc = {s: np.median(np.array(v), 0) for s, v in sc.items()}
poly_of = {}
for k, c in match.items():
    if len(c) == 1:
        poly_of[k] = c[0]
    else:
        poly_of[k] = min(c, key=lambda i: np.linalg.norm(rep[i] - sc[state_of[k]]))
        if mtype[k] == "exact":
            mtype[k] = "exact_state_resolved"
            note[k] = "Name exists in two states; resolved to the polygon among this state's districts."
for k in OLD_CODES:
    mtype[k], note[k] = "old_code", OLD_CODES[k]

# ---------------------------------------------------------------- 4. shapes (units) with orphans merged
unit_geom = {i: geoms[i] for i in set(poly_of.values())}
merged_into = collections.defaultdict(list)
for orphan, host in ORPHANS.items():
    i = poly_of[host]
    unit_geom[i] = unary_union([unit_geom[i], geoms[idx_of_name[orphan][0]]])
    merged_into[host].append(orphan)

extra_units = {k: [idx_of_name[p][0] for p in ps] for k, ps in EXTRA_PARENTS.items()}
parent_polys = {poly_of[k] for k in poly_of if mtype[k] == "parent"} | {i for v in extra_units.values() for i in v}
borrowers = collections.defaultdict(list)       # polygon -> new districts using or partly taken from it
for k in poly_of:
    if mtype[k] == "parent":
        borrowers[poly_of[k]].append(k)
for k, us in extra_units.items():
    for u in us:
        borrowers[u].append(k)
name_of_key = dict(zip(vol["dkey"], vol["asuse_name"]))

for k in poly_of:
    if mtype[k] == "parent" and k in EXTRA_PARENTS:
        mtype[k] = "parent_multi"
    elif mtype[k] not in ("parent", "old_code") and poly_of[k] in parent_polys:
        new = sorted({name_of_key[b] for b in borrowers[poly_of[k]]})
        prev = note.get(k, "")
        mtype[k] = "outdated_shape"
        note[k] = (prev + " " if prev else "") + ("Map shape predates later splits; still includes territory now in: "
                                                  + ", ".join(new) + ".")
    if k in merged_into:
        if mtype[k] == "exact":
            mtype[k] = "exact_orphan_merged"
        prev = note.get(k, "")
        note[k] = (prev + " " if prev else "") + ("Map has newer districts ASUSE still counts here ("
                                                  + ", ".join(merged_into[k]) + "); their shapes are merged in.")

CONFIDENCE = {"exact": 1.00, "exact_state_resolved": 0.95, "exact_orphan_merged": 0.95, "fuzzy": 0.90,
              "spelling": 0.90, "renamed": 0.90, "outdated_shape": 0.75, "old_code": 0.60, "parent": 0.50,
              "parent_multi": 0.35}

# ---------------------------------------------------------------- 5. adjacency between units
units = sorted(unit_geom)
tree = STRtree([unit_geom[u] for u in units])
touch = collections.defaultdict(set)
for u in units:
    for j in tree.query(unit_geom[u].buffer(1e-4), predicate="intersects"):
        if units[j] != u:
            touch[u].add(units[j])
units_of = {k: [poly_of[k]] + extra_units.get(k, []) for k in poly_of}
keys = list(poly_of)
edges = []
for a_i, a in enumerate(keys):
    for b in keys[a_i + 1:]:
        ua, ub = set(units_of[a]), set(units_of[b])
        if ua & ub:
            kind = "shared_shape"
        elif any(y in touch[x] for x in ua for y in ub):
            kind = "border"
        else:
            continue
        edges.append((a, b, kind, min(CONFIDENCE[mtype[a]], CONFIDENCE[mtype[b]])))
adj = pd.DataFrame(edges, columns=["key_a", "key_b", "edge_type", "edge_confidence"])

# ---------------------------------------------------------------- 6. assemble crosswalk
nb_same = collections.Counter()
nb_all = collections.Counter()
for a, b, kind, _ in edges:
    if kind == "border":
        for x, y in [(a, b), (b, a)]:
            nb_all[x] += 1
            nb_same[x] += state_of[x] == state_of[y]


def area_km2(gm):
    lat = gm.representative_point().y
    return gm.area * 111.32 ** 2 * math.cos(math.radians(lat))


vol["map_name"] = vol["dkey"].map(lambda k: mnames[poly_of[k]])
vol["map_shape_id"] = vol["dkey"].map(lambda k: shape_ids[poly_of[k]])
vol["match_type"] = vol["dkey"].map(mtype)
vol["confidence"] = vol["match_type"].map(CONFIDENCE)
vol["note"] = vol["dkey"].map(lambda k: note.get(k, ""))
vol["extra_parents"] = vol["dkey"].map(lambda k: "; ".join(EXTRA_PARENTS.get(k, [])))
vol["shape_shared_with"] = vol["dkey"].map(
    lambda k: "; ".join(f"{o} {name_of_key[o]}" for o in keys if o != k and poly_of[o] == poly_of[k]))
def centre(gm):
    """Centroid (the right point for distance-based models). For concave shapes whose centroid falls outside
    (e.g. crescent-shaped Kamrup Metropolitan), the point of the shape nearest the centroid."""
    c = gm.centroid
    return c if gm.contains(c) else nearest_points(gm, c)[0]


centres = {u: centre(gm) for u, gm in unit_geom.items()}
vol["lat"] = vol["dkey"].map(lambda k: round(centres[poly_of[k]].y, 5))
vol["lon"] = vol["dkey"].map(lambda k: round(centres[poly_of[k]].x, 5))
vol["coord_source"] = np.where(vol["match_type"].isin(["parent", "parent_multi"]), "parent_shape", "own_shape")
vol["shape_area_km2"] = vol["dkey"].map(lambda k: round(area_km2(unit_geom[poly_of[k]])))
vol["n_border_neighbours"] = vol["dkey"].map(lambda k: nb_all[k])
vol["n_same_state_neighbours"] = vol["dkey"].map(lambda k: nb_same[k])
vol["island_or_enclave"] = vol["n_same_state_neighbours"] == 0
cols = ["dkey", "nss_region", "district", "state_code", "state_name", "asuse_name", "map_name", "map_shape_id",
        "match_type", "confidence", "note", "extra_parents", "shape_shared_with", "lat", "lon", "coord_source",
        "shape_area_km2", "n_border_neighbours", "n_same_state_neighbours", "island_or_enclave"]
cw = vol[cols].sort_values(["state_code", "dkey"]).reset_index(drop=True)
cw.to_csv(os.path.join(OUT, "district_crosswalk.csv"), index=False)
adj.to_csv(os.path.join(OUT, "district_adjacency.csv"), index=False)

# ---------------------------------------------------------------- 7. GeoJSON (one feature per shape)
feats = []
unit_conf = {}
for u in units:
    ks = [k for k in keys if poly_of[k] == u]
    unit_conf[u] = min(CONFIDENCE[mtype[k]] for k in ks)
    feats.append({"type": "Feature",
                  "properties": {"map_name": mnames[u], "map_shape_id": shape_ids[u],
                                 "asuse_dkeys": "; ".join(ks),
                                 "asuse_names": "; ".join(name_of_key[k] for k in ks),
                                 "min_confidence": unit_conf[u],
                                 "match_types": "; ".join(sorted({mtype[k] for k in ks}))},
                  "geometry": mapping(unit_geom[u].simplify(0.003, preserve_topology=True))})
json.dump({"type": "FeatureCollection", "features": feats},
          open(os.path.join(OUT, "district_crosswalk.geojson"), "w", encoding="utf-8"))

# ---------------------------------------------------------------- 8. map
TIERS = [(1.00, "#86b6ef", "Exact name match (1.00)"),
         (0.95, "#5598e7", "Exact, state-resolved or newer split merged in (0.95)"),
         (0.90, "#2a78d6", "Same district, different spelling or renamed (0.90)"),
         (0.75, "#1c5cab", "Right district, outdated shape (0.75)"),
         (0.60, "#0d366b", "Borrowed parent shape or old code (0.35-0.60)")]


def tier(c):
    for th, col, _ in TIERS:
        if c >= th:
            return col
    return TIERS[-1][1]


multi_units = {poly_of[k] for k in keys if mtype[k] == "parent_multi"}
fig, ax = plt.subplots(figsize=(9, 10.5), facecolor="#fcfcfb")
ax.set_facecolor("#fcfcfb")
merged_orphan_ids = {idx_of_name[o][0] for o in ORPHANS}
for i, gm in enumerate(geoms):
    if i in unit_geom or i in merged_orphan_ids:
        continue
    for poly in getattr(gm.simplify(0.01), "geoms", [gm.simplify(0.01)]):
        ax.fill(*poly.exterior.xy, facecolor="#e4e3df", edgecolor="#fcfcfb", linewidth=0.3)
for u in units:
    gm = unit_geom[u].simplify(0.01, preserve_topology=True)
    for poly in getattr(gm, "geoms", [gm]):
        ax.fill(*poly.exterior.xy, facecolor=tier(unit_conf[u]), edgecolor="#fcfcfb", linewidth=0.3,
                hatch="////" if u in multi_units else None)
counts = cw["confidence"].map(lambda c: next(lbl for th, _, lbl in TIERS if c >= th) if c >= 0.6 else TIERS[-1][2])
handles = [Patch(facecolor=col, edgecolor="none", label=f"{lbl}: {int((counts == lbl).sum())} codes")
           for _, col, lbl in TIERS]
handles.append(Patch(facecolor=TIERS[-1][1], edgecolor="#fcfcfb", hatch="////",
                     label=f"   hatched: formed from two parents ({int((cw.match_type == 'parent_multi').sum())} codes)"))
handles.append(Patch(facecolor="#e4e3df", edgecolor="none", label="No ASUSE district (Mumbai, Mahe, placeholder)"))
ax.legend(handles=handles, loc="lower left", fontsize=7.5, frameon=False, labelcolor="#0b0b0b")
ax.set_title("ASUSE 2023-24 districts on geoBoundaries ADM2: match confidence\n"
             "Darker = less certain shape. Shape colour = least certain ASUSE code using it.",
             fontsize=10, color="#0b0b0b", loc="left")
ax.set_aspect(1 / math.cos(math.radians(22)))
ax.axis("off")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "district_crosswalk_map.png"), dpi=170, facecolor="#fcfcfb")

print(f"codes {len(cw)} | shapes used {len(units)} | border pairs {(adj.edge_type == 'border').sum()} | "
      f"shared-shape pairs {(adj.edge_type == 'shared_shape').sum()}")
print(cw["match_type"].value_counts().to_string())
print("mainland districts with no same-state neighbour:",
      cw[cw.island_or_enclave & (cw.n_border_neighbours > 0)][["dkey", "asuse_name"]].values.tolist())
