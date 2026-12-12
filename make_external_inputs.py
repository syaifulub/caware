"""Build run_qc / run_real_data inputs for the GSE273170 baseline samples (amendment v7).
Usage: python make_external_inputs.py --raw <dir with GSM*_baseline_*.txt.gz> --out <dir>
Writes ext_cells.csv.gz (patient, cell_id, cell_type, nCount_RNA, panel genes), ext_tcr.csv.gz (patient, clonotype),
ext_types.json (identity map), ext_annotation_check.csv (RNA rule vs CD3 CITE-seq)."""
import argparse
import glob
import gzip
import json
import os
import re

import numpy as np
import pandas as pd

PANEL = ["CD3D", "CD3E", "CD4", "CD8A", "NKG7", "GNLY", "MS4A1", "GZMB", "PRF1", "IFNG", "PDCD1", "LAG3", "TIGIT",
         "HAVCR2", "TOX", "TCF7", "IL7R", "CCR7", "CXCR3", "CXCR4"]
LIN = {"T": ["CD3D", "CD3E", "TRAC"], "NK": ["KLRD1", "NCAM1", "GNLY", "NKG7"],
       "Mono": ["CD14", "LYZ", "CST3", "FCGR3A", "CD68"], "B": ["MS4A1", "CD79A", "CD19"]}
EXTRA = sorted({g for v in LIN.values() for g in v} | {"CD8B"})


def read_matrix(fn, keep):
    with gzip.open(fn, "rt") as fh:
        cells = [c.strip('"') for c in fh.readline().split()]
        tot = np.zeros(len(cells))
        rows = {}
        for line in fh:
            g, rest = line.split(" ", 1)
            v = np.array(rest.split(), dtype=float)
            tot += v
            g = g.strip('"')
            if g in keep:
                rows[g] = v
    return cells, tot, rows


def annotate(d):
    L = d.nCount_RNA.clip(lower=1).to_numpy()[:, None]
    S = np.column_stack([np.log1p(1e4 * d[gs].to_numpy() / L).mean(1) for gs in LIN.values()])
    lin = np.array(list(LIN))[S.argmax(1)].astype(object)
    lin[S.max(1) <= 0] = "Other"
    lin[(d[LIN["T"]].to_numpy() > 0).sum(1) >= 2] = "T"
    cd8 = (d.CD8A.to_numpy() > 0) | (d.CD8B.to_numpy() > 0)
    lin[(lin == "T") & cd8] = "CD8"
    lin[(lin == "T") & ~cd8] = "CD4"
    return lin


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    keep = set(PANEL) | set(EXTRA)
    cells_all, tcr_all, chk = [], [], []
    for fn in sorted(glob.glob(os.path.join(a.raw, "GSM*_baseline_rna.txt.gz"))):
        pat = re.search(r"_(CAR\d+)_baseline", fn).group(1)
        cells, tot, rows = read_matrix(fn, keep)
        d = pd.DataFrame({g: rows.get(g, np.zeros(len(cells))) for g in sorted(keep)})
        d.insert(0, "nCount_RNA", tot)
        d.insert(0, "cell_id", cells)
        d.insert(0, "patient", pat)
        d["cell_type"] = annotate(d)
        # CITE-seq check of T vs non-T
        pf = fn.replace("_rna.txt.gz", "_protein.txt.gz").replace(re.search(r"GSM\d+", fn).group(0), "*")
        pfs = glob.glob(pf)
        agree = np.nan
        if pfs:
            p = pd.read_csv(pfs[0], sep=r"\s+", index_col=0, quotechar='"', compression="gzip")
            cd3 = p.loc["CD3_CITEseq"].reindex(cells).to_numpy(float)
            clr = np.log1p(cd3) - np.mean(np.log1p(cd3))
            t_rna = d.cell_type.isin(["CD8", "CD4"]).to_numpy()
            agree = float(np.mean(t_rna == (clr > 0)))
        counts = d.cell_type.value_counts()
        chk.append(dict(patient=pat, cells=len(d), T_RNA=int(counts.get("CD8", 0) + counts.get("CD4", 0)),
                        CD8=int(counts.get("CD8", 0)), CD4=int(counts.get("CD4", 0)), NK=int(counts.get("NK", 0)),
                        Mono=int(counts.get("Mono", 0)), B=int(counts.get("B", 0)), Other=int(counts.get("Other", 0)),
                        T_call_agreement_with_CD3_ADT=agree))
        cells_all.append(d[["patient", "cell_id", "cell_type", "nCount_RNA"] + PANEL])
        tf = glob.glob(os.path.join(a.raw, f"GSM*_{pat}_baseline_tcr.txt.gz"))
        if tf:
            t = pd.read_csv(tf[0], sep=r"\s+", quotechar='"', compression="gzip")
            ok = (t.is_cell.astype(str) == "True") & (t.high_confidence.astype(str) == "True") & (t.productive.astype(str) == "True")
            t = t[ok & t.raw_clonotype_id.notna()].drop_duplicates("barcode")
            tcr_all.append(pd.DataFrame({"patient": pat, "clonotype": t.raw_clonotype_id.astype(str).values}))
            chk[-1]["TCR_cells"] = len(t)
            chk[-1]["TCR_cells_in_RNA"] = int(t.barcode.str.replace("-", ".").isin(cells).sum())
        print(chk[-1], flush=True)
    pd.concat(cells_all).to_csv(os.path.join(a.out, "ext_cells.csv.gz"), index=False)
    pd.concat(tcr_all).to_csv(os.path.join(a.out, "ext_tcr.csv.gz"), index=False)
    json.dump({k: k for k in ("CD8", "CD4", "NK", "Mono", "B")}, open(os.path.join(a.out, "ext_types.json"), "w"))
    pd.DataFrame(chk).to_csv(os.path.join(a.out, "ext_annotation_check.csv"), index=False)


if __name__ == "__main__":
    main()
