"""Stream the GSE290722 per-sample RNA matrices (genes x cells, gene symbol in the last column) and write, per patient,
the counts of a fixed marker list for every cell plus each cell's total count (nCount_RNA over all 36,601 genes).
Output: <out>/P{k}_markers.csv.gz with columns cell_id, nCount_RNA, <markers>. No outcomes are read."""
import argparse, glob, gzip, os, re
import numpy as np, pandas as pd

PANEL = ["CD3D", "CD3E", "CD4", "CD8A", "NKG7", "GNLY", "MS4A1", "GZMB", "PRF1", "IFNG", "PDCD1", "LAG3", "TIGIT",
         "HAVCR2", "TOX", "TCF7", "IL7R", "CCR7", "CXCR3", "CXCR4"]
EXTRA = ["CD8B", "CD79A", "CD14", "LYZ", "FCGR3A", "NCAM1", "KLRD1", "CD19", "PPBP", "HBB", "PTPRC", "TRAC", "TRDC",
         "FOXP3", "IL2RA", "CST3", "FCER1A", "LILRA4", "MKI67", "CD68"]
ap = argparse.ArgumentParser()
ap.add_argument("--raw", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--patients", default="1-32")
a = ap.parse_args()
lo, hi = map(int, a.patients.split("-"))
os.makedirs(a.out, exist_ok=True)
want = set(PANEL + EXTRA)
pid = lambda s: int(re.search(r"_P(\d+)_", s).group(1))
for f in sorted(glob.glob(os.path.join(a.raw, "*_Leukapheresis_rna.csv.gz")), key=pid):
    k = pid(f)
    if not lo <= k <= hi or os.path.exists(os.path.join(a.out, f"P{k}_markers.csv.gz")):
        continue
    with gzip.open(f, "rt") as fh:
        hdr = [h.strip().strip('"') for h in fh.readline().split(",")]
        cells = hdr[:-1]
        tot = np.zeros(len(cells), np.int64)
        rows = {}
        for line in fh:
            i = line.rfind(",")
            g = line[i + 1:].strip().strip('"')
            v = np.fromstring(line[:i], sep=",", dtype=np.int64) if hasattr(np, "fromstring") else np.array(line[:i].split(","), int)
            tot += v
            if g in want:
                rows[g] = v
    df = pd.DataFrame({"cell_id": cells, "nCount_RNA": tot})
    for g in PANEL + EXTRA:
        df[g] = rows.get(g, np.full(len(cells), -1))
    df.to_csv(os.path.join(a.out, f"P{k}_markers.csv.gz"), index=False)
    print(f"P{k}", len(cells), "missing:", [g for g in PANEL + EXTRA if g not in rows], flush=True)
