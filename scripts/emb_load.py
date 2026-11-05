"""Element vector sets from ElementEmbeddings 0.8.0 and the paper's ten descriptors, per site of the Castelli grid."""
from __future__ import annotations
import json, os, re, sys
import numpy as np, pandas as pd
W = os.path.dirname(os.path.abspath(__file__))
SETS = {"chgnet": "chgnet.csv", "mace_mp0": "mace_mp0.csv", "orb_v2": "orb_v2.csv", "sevennet": "sevennet.csv",
        "mat2vec": "mat2vec.csv", "skipatom": "skipatom_20201009_induced.csv", "megnet16": "megnet16.json",
        "magpie": "magpie.csv", "random200": "random_200_new.csv"}

def table(name):
    p = f"{os.path.dirname(W)}/data/raw/element_embeddings/{SETS[name]}"
    if p.endswith(".json"):
        j = json.load(open(p)); return pd.DataFrame({k: v for k, v in j.items()}).T.astype(float)
    t = pd.read_csv(p, index_col=0); t.index = t.index.astype(str); return t.astype(float)

def parse(label):
    out = {}
    for el, n in re.findall(r"([A-Z][a-z]?)(\d*)", label):
        out[el] = out.get(el, 0) + (int(n) if n else 1)
    return out

def site_matrix(name, labels):
    t = table(name)
    rows = []
    for l in labels:
        comp = parse(l); tot = sum(comp.values())
        rows.append(sum(t.loc[e].to_numpy(float) * c for e, c in comp.items()) / tot)
    M = np.array(rows)
    return np.nan_to_num(M)
