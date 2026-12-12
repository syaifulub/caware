"""Outcome-free rule-based cell annotation from marker counts (used only if the deposited annotations are unavailable;
a deviation from the analysis plan, reported as such). Lineage = argmax of mean log-normalized marker scores:
T (CD3D, CD3E, TRAC), NK (KLRD1, NCAM1, GNLY, NKG7), Mono (CD14, LYZ, CST3, FCGR3A, CD68), B (MS4A1, CD79A, CD19);
cells with all scores 0 -> Other; cells with >= 2 of the three T markers detected are T. Within T: CD8 if CD8A or CD8B detected, otherwise CD4 (CD4 mRNA drops out often).
Writes <markers>/P{k}_annot.csv.gz and a per-patient count table."""
import argparse, glob, os, re
import numpy as np, pandas as pd

LIN = {"T": ["CD3D", "CD3E", "TRAC"], "NK": ["KLRD1", "NCAM1", "GNLY", "NKG7"],
       "Mono": ["CD14", "LYZ", "CST3", "FCGR3A", "CD68"], "B": ["MS4A1", "CD79A", "CD19"]}
ap = argparse.ArgumentParser()
ap.add_argument("--markers", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
rows = []
for f in sorted(glob.glob(os.path.join(a.markers, "P*_markers.csv.gz")), key=lambda s: int(re.search(r"P(\d+)_", s).group(1))):
    k = re.search(r"P(\d+)_", f).group(1)
    d = pd.read_csv(f)
    L = d.nCount_RNA.clip(lower=1).to_numpy()[:, None]
    ln = lambda gs: np.log1p(1e4 * d[gs].to_numpy() / L)
    S = np.column_stack([ln(g).mean(1) for g in LIN.values()])
    lin = np.array(list(LIN))[S.argmax(1)]
    lin[S.max(1) <= 0] = "Other"
    # T-cell identity takes precedence: cytotoxic T cells also express NKG7/GNLY
    lin[(d[LIN["T"]].to_numpy() > 0).sum(1) >= 2] = "T"
    ct = lin.astype(object)
    t = lin == "T"
    cd8 = (d.CD8A.to_numpy() > 0) | (d.CD8B.to_numpy() > 0)
    ct[t & cd8] = "CD8"
    ct[t & ~cd8] = "CD4"
    pd.DataFrame({"cell_id": d.cell_id, "cell_type": ct}).to_csv(os.path.join(a.markers, f"P{k}_annot.csv.gz"), index=False)
    vc = pd.Series(ct).value_counts()
    rows.append({"patient": f"P{k}", **{c: int(vc.get(c, 0)) for c in ("CD8", "CD4", "NK", "Mono", "B", "Other")}})
pd.DataFrame(rows).to_csv(a.out, index=False)
print(pd.DataFrame(rows).to_string())
