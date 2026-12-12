"""Pre-specified coverage-only control P2 (TCR per RNA cell version) and unadjusted H4 tests from the GEO per-sample
files of GSE290722 (pre-treatment leukapheresis), before cell-type annotations are available. Uses the frozen
run_real_data.py machinery (nested LOPO, repeated stratified 4-fold, stratified bootstrap CI).
Usage: python run_P2_from_geo.py --raw DIR --labels labels.csv --out results_real
"""
import argparse, glob, gzip, json, os, re, sys
import numpy as np, pandas as pd
from scipy.stats import mannwhitneyu
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_real_data as R  # noqa: E402
from caware.evaluation import metrics, stratified_bootstrap_ci  # noqa: E402
from caware.features import clone_counts, tcr_naive, tcr_depth_invariant, coverage_observed  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--raw", required=True)
ap.add_argument("--labels", required=True)
ap.add_argument("--out", default="results_real")
ap.add_argument("--repeats", type=int, default=20)
a = ap.parse_args()
pid = lambda s: int(re.search(r"_P(\d+)_", s).group(1))
lab = pd.read_csv(a.labels).set_index("patient").response
tcrf = {pid(f): f for f in glob.glob(os.path.join(a.raw, "*_Leukapheresis_tcr.csv.gz"))}
data = []
for f in sorted(glob.glob(os.path.join(a.raw, "*_Leukapheresis_rna.csv.gz")), key=pid):
    p = f"P{pid(f)}"
    if p not in lab.index:
        continue
    with gzip.open(f, "rt") as fh:
        hdr = fh.readline().strip().split(",")
    assert hdr[-1].strip('"') == "Gene"  # last column holds gene symbols
    n_cells = len(hdr) - 1
    cl = pd.read_csv(tcrf[pid(f)]).clonotype_id.dropna().astype(str).to_numpy()
    data.append({"patient": p, "response": lab[p], "y": int(lab[p] == "LtR"), "z": np.zeros((n_cells, 1)),
                 "cell_types": np.array(["Other"] * n_cells), "clonotypes": cl})
y = np.array([d["y"] for d in data])
fc = R.FeatureCache(8, 0)
p_lopo, _ = R.lopo(data, "cov", "plain", fc, 1, ["X"], "fold", seed=0)
m = metrics(y, p_lopo)
lo, hi = stratified_bootstrap_ci(y, p_lopo, B=10000, seed=0)
aucs = []
for sp in R.rskf_splits(y, 4, a.repeats, 0):
    pr, _ = R.cv_predict(data, "cov", "plain", fc, 1, ["X"], "fold", sp, 0)
    aucs.append(metrics(y, pr)["AUROC"])
res = {"n": len(data), "LtR": int(y.sum()), "coverage_only_TCR_per_RNA_cell": {
    "LOPO_AUROC": m["AUROC"], "CI95": [float(lo), float(hi)], "Brier": m["Brier"], "cal_slope": m["cal_slope"],
    "RSKF_AUROC_mean": float(np.mean(aucs)), "RSKF_AUROC_sd": float(np.std(aucs))}}
cs = R.c_star_of(data)
rows = []
names = ["evenness (plug-in)", "Gini-Simpson (plug-in)", "top-clone fraction (plug-in)",
         "Shannon at C* (K1)", "Gini-Simpson unbiased (K1)", "dominance q=3 (K1)"]
X = np.array([np.r_[tcr_naive(clone_counts(d["clonotypes"])), tcr_depth_invariant(clone_counts(d["clonotypes"]), cs)] for d in data])
tech = {"log RNA cells": np.log1p([len(d["z"]) for d in data]), "log TCR": np.log1p([len(d["clonotypes"]) for d in data]),
        "TCR per RNA cell": np.array([len(d["clonotypes"]) / len(d["z"]) for d in data])}
for j, nm in enumerate(names):
    x = X[:, j]; ok = ~np.isnan(x)
    u = mannwhitneyu(x[ok & (y == 1)], x[ok & (y == 0)])
    rows.append({"variable": f"H4 {nm}", "median_LtR": np.nanmedian(x[y == 1]), "median_other": np.nanmedian(x[y == 0]),
                 "AUROC": u.statistic / ((ok & (y == 1)).sum() * (ok & (y == 0)).sum()), "p": u.pvalue})
for nm, x in tech.items():
    u = mannwhitneyu(x[y == 1], x[y == 0])
    rows.append({"variable": f"A2 {nm}", "median_LtR": np.median(x[y == 1]), "median_other": np.median(x[y == 0]),
                 "AUROC": u.statistic / ((y == 1).sum() * (y == 0).sum()), "p": u.pvalue})
df = pd.DataFrame(rows)
df.to_csv(os.path.join(a.out, "P2_H4_A2_unadjusted.csv"), index=False)
pd.DataFrame({"patient": [d["patient"] for d in data], "y": y, "p_coverage_only": p_lopo}).to_csv(
    os.path.join(a.out, "P2_coverage_only_LOPO_predictions.csv"), index=False)
json.dump(res, open(os.path.join(a.out, "P2_summary.json"), "w"), indent=2)
print(json.dumps(res, indent=2)); print(df.round(4).to_string())
