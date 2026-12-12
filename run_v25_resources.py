"""v25 (post hoc, descriptive, outcome-free): share of samples that would meet the simulated depth specification.
Thresholds from the cell-level simulation (main text Fig. 4B): a conventional (naive) model met slope >= 0.9 and
AUROC loss <= 0.02 down to 50% of the training depth, K1+K2 down to the lowest depth tested (10%). Applied here,
for illustration only, relative to the development median depth (cells and TCRs; RNA cells only for GSE267097)."""
import json
import os
import pandas as pd

pp = pd.read_csv("results_real/v25_runtime/per_patient_features.csv")
mc, mt = float(pp.cells.median()), float(pp.tcrs.median())
ext = pd.read_csv(os.path.join(os.environ.get("CAWARE_DATA", "data"), "ext9/ext9_cells.csv.gz"), usecols=["patient"]).groupby("patient").size()
out = dict(dev_median_cells=mc, dev_median_tcrs=mt, dev_n=len(pp), ext_n=int(len(ext)), ext_median_cells=float(ext.median()))
for name, f in (("naive_50pct", 0.5), ("k1k2_10pct", 0.1)):
    out[f"dev_short_{name}"] = int(((pp.cells < f * mc) | (pp.tcrs < f * mt)).sum())
    out[f"ext_short_{name}"] = int((ext < f * mc).sum())
json.dump(out, open("results_real/v25_runtime/depth_spec_illustration.json", "w"), indent=2)
print(out)
