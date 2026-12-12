"""Per-patient inventory of the GSE290722 pre-treatment leukapheresis files. RNA files: genes x cells count matrices
whose LAST column ("Gene") holds the gene symbol, so the number of cells is the number of header fields minus one."""
import argparse, glob, gzip, os, re
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--raw", required=True)
ap.add_argument("--out", default="results_real/inventory.csv")
a = ap.parse_args()
pid = lambda s: int(re.search(r"_P(\d+)_", s).group(1))
tcrf = {pid(f): f for f in glob.glob(os.path.join(a.raw, "*_Leukapheresis_tcr.csv.gz"))}
rows = []
for f in sorted(glob.glob(os.path.join(a.raw, "*_Leukapheresis_rna.csv.gz")), key=pid):
    with gzip.open(f, "rt") as fh:
        hdr = [h.strip().strip('"') for h in fh.readline().split(",")]
    assert hdr[-1] == "Gene", f
    cells = set(hdr[:-1])
    t = pd.read_csv(tcrf[pid(f)])
    has = t.clonotype_id.notna()
    rows.append(dict(patient=f"P{pid(f)}", rna_cells=len(hdr) - 1, tcr_rows=len(t), tcr_with_clonotype=int(has.sum()),
                     tcr_in_rna=int(t["Cell.id"].isin(cells).sum()), n_clonotypes=t.loc[has, "clonotype_id"].nunique()))
pd.DataFrame(rows).to_csv(a.out, index=False)
print(pd.DataFrame(rows).head())
