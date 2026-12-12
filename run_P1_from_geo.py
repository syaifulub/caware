"""Outcome-free analyses P1 and A0 directly from the GEO per-sample TCR files of GSE290722 (pre-treatment
leukapheresis only). Needs no outcomes and no gene names. Usage:
  python run_P1_from_geo.py --raw DIR_WITH_GSM_FILES --out results_real [--patients 1-29]
"""
import argparse, glob, json, os, re, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from caware.biology import descriptor_depth_check  # noqa: E402
from caware.features import coverage_observed, clone_counts, tcr_naive, tcr_depth_invariant  # noqa: E402
from run_amendment_v5 import a0_gatekeeper  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--raw", required=True)
ap.add_argument("--out", default="results_real")
ap.add_argument("--patients", default="1-29")
ap.add_argument("--clonotype", default="clonotype_id", choices=["clonotype_id", "cdr3s_aa"])
a = ap.parse_args()
lo, hi = map(int, a.patients.split("-"))
os.makedirs(a.out, exist_ok=True)
pid = lambda s: int(re.search(r"_P(\d+)_", s).group(1))
data = []
for f in sorted(glob.glob(os.path.join(a.raw, "*_Leukapheresis_tcr.csv.gz")), key=pid):
    k = pid(f)
    if not lo <= k <= hi:
        continue
    t = pd.read_csv(f)
    cl = t[a.clonotype].dropna().astype(str)
    data.append({"patient": f"P{k}", "clonotypes": cl.to_numpy()})
cov = np.array([coverage_observed(clone_counts(p["clonotypes"])) for p in data])
c_star = float(np.percentile(cov, 5))
tag = f"P{lo}-P{hi}_{a.clonotype}"
dd = descriptor_depth_check(data, c_star)
dd.to_csv(os.path.join(a.out, f"P1_descriptor_depth_check_{tag}.csv"), index=False)
a0 = a0_gatekeeper(data, c_star)
desc = pd.DataFrame([{"patient": p["patient"], "n_TCR": len(p["clonotypes"]), "coverage": c,
                      **dict(zip(["evenness", "GS_plugin", "top_clone", "H_at_Cstar", "GS_unbiased", "dominance_q3"],
                                 np.r_[tcr_naive(clone_counts(p["clonotypes"])), tcr_depth_invariant(clone_counts(p["clonotypes"]), c_star)]))}
                     for p, c in zip(data, cov)])
desc.to_csv(os.path.join(a.out, f"P1_patient_descriptors_{tag}.csv"), index=False)
summ = {"patients": len(data), "C_star": c_star, "A0": a0}
json.dump(summ, open(os.path.join(a.out, f"P1_A0_summary_{tag}.json"), "w"), indent=2)
print(json.dumps(summ, indent=2))
print(dd.pivot_table(index="descriptor", columns=["metric", "fraction"], values="value").round(3).to_string())
print(dd[dd.metric == "spearman_logTCR"][["descriptor", "value", "p"]].round(4).to_string())
