"""Build run_real_data-format inputs for GSE267097 pre-treatment libraries (amendment v9 and addendum).
Usage: python make_external_v9_inputs.py --libs <dir with one sub-directory per library> --labels gse267097_labels_raw.csv --out <dir>
Each library directory holds *_matrix.mtx.gz, *_features.tsv.gz, *_barcodes.tsv.gz and *_cell2patient.txt.gz.
Writes ext9_cells.csv.gz, ext9_labels.csv (patient, y = LTR==1), ext9_types.json, ext9_subgroup.csv, ext9_inventory.csv."""
import argparse
import glob
import gzip
import json
import os

import numpy as np
import pandas as pd
import scipy.io
import scipy.sparse as sp

from make_external_inputs import PANEL, LIN, EXTRA, annotate

ap = argparse.ArgumentParser()
ap.add_argument("--libs", required=True)
ap.add_argument("--labels", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
lab = pd.read_csv(a.labels).dropna(subset=["LTR"])
labelled = set(lab.sample_name)
keep_genes = list(dict.fromkeys(PANEL + EXTRA))
parts, inv = [], []
for libdir in sorted(glob.glob(os.path.join(a.libs, "*"))):
    one = lambda pat: glob.glob(os.path.join(libdir, pat))[0]
    lib = os.path.basename(libdir)
    X = scipy.io.mmread(one("*_matrix.mtx.gz")).tocsc()          # genes x cells
    feats = pd.read_csv(one("*_features.tsv.gz"), sep="\t", header=None)
    bcs = pd.read_csv(one("*_barcodes.tsv.gz"), sep="\t", header=None)[0].values
    c2p = pd.read_csv(one("*_cell2patient.txt.gz"), sep="\t")
    sym = feats[1].values
    if len(feats.columns) > 2:                                      # keep gene expression rows only
        gex = feats[2].values == "Gene Expression"
    else:
        gex = np.ones(len(feats), bool)
    Xg = X[np.where(gex)[0], :]
    tot = np.asarray(Xg.sum(0)).ravel()
    m = c2p.set_index("BARCODE").Patient.reindex(bcs)
    sel = np.where(m.isin(labelled).values)[0]
    cols = {}
    for g in keep_genes:
        r = np.where((sym == g) & gex)[0]
        cols[g] = np.asarray(X[r[0], :][:, sel].todense()).ravel() if len(r) else np.zeros(len(sel))
    d = pd.DataFrame(cols)
    d.insert(0, "nCount_RNA", tot[sel])
    d.insert(0, "cell_id", [f"{lib}_{b}" for b in bcs[sel]])
    d.insert(0, "patient", m.values[sel])
    d.insert(0, "library", lib)
    d["cell_type"] = annotate(d)
    parts.append(d)
    for p, n in d.patient.value_counts().items():
        inv.append(dict(library=lib, patient=p, cells=int(n)))
    print(lib, X.shape, "labelled cells", len(sel), dict(d.patient.value_counts()), flush=True)
D = pd.concat(parts)
I = pd.DataFrame(inv)
# addendum rule: a patient in two libraries -> keep the library with more assigned cells
best = I.sort_values("cells", ascending=False).drop_duplicates("patient").set_index("patient").library
D = D[D.library == D.patient.map(best)]
I["used"] = I.library == I.patient.map(best)
D.drop(columns="library")[["patient", "cell_id", "cell_type", "nCount_RNA"] + PANEL].to_csv(os.path.join(a.out, "ext9_cells.csv.gz"), index=False)
L = lab[lab.sample_name.isin(D.patient.unique())]
pd.DataFrame(dict(patient=L.sample_name, response=np.where(L.LTR == 1, "LtR", "NR_or_R"))).to_csv(os.path.join(a.out, "ext9_labels_text.csv"), index=False)
I.to_csv(os.path.join(a.out, "ext9_inventory.csv"), index=False)
pd.DataFrame(dict(patient=L.sample_name, in_subgroup=L.sample_name.str.startswith("Axi-"))).to_csv(os.path.join(a.out, "ext9_subgroup.csv"), index=False)
json.dump({k: k for k in ("CD8", "CD4", "NK", "Mono", "B")}, open(os.path.join(a.out, "ext9_types.json"), "w"))
print("patients", D.patient.nunique(), "cells", len(D))
