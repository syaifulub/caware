"""Table S34 and Supplementary Section S41 numbers for amendment v12 (from results_real/amend_v12)."""
import json
import os
import pandas as pd

R = "results_real/amend_v12"
TAB = os.environ.get("TABOUT", "../ov/tables")
v1 = pd.read_csv(f"{R}/V12_1_calibration_uncertainty.csv").set_index(["cohort", "metric"])
sm = json.load(open(f"{R}/V12_summary.json"))


def cell(c, m, d=2):
    r = v1.loc[(c, m)]
    return f"{r.estimate:.{d}f} ({r.lo:.{d}f} to {r.hi:.{d}f})".replace("-", "$-$")


L = [r"\begin{table}[H]",
     r"\caption{Amendment v12 (post hoc). (A) Calibration of the naive pipeline and K1+K2 with 95\% stratified bootstrap "
     r"intervals (2,000 resamples) and paired differences (K1+K2 minus naive); development: nested LOPO predictions, "
     r"29 patients; GSE267097: no-TCR sub-model, 40 patients. CITL: calibration-in-the-large. (B) Prediction stability "
     r"over 200 bootstrap refits of the full pipeline (development). (C) Permutation null and P1 effect size.}"
     r"\label{tab:v12}",
     r"\centering\scriptsize\setlength{\tabcolsep}{3pt}",
     r"\begin{tabular}{@{}lll@{}}", r"\toprule",
     r"\multicolumn{3}{@{}l}{(A) Calibration} \\",
     r"Metric & Development & GSE267097\\", r"\midrule"]
for m, lab in [("naive_slope", "Slope, naive"), ("k1k2_slope", "Slope, K1+K2"), ("d_slope", "Slope difference"),
               ("naive_citl", "CITL, naive"), ("k1k2_citl", "CITL, K1+K2"),
               ("naive_brier", "Brier, naive"), ("k1k2_brier", "Brier, K1+K2"), ("d_brier", "Brier difference")]:
    d = 3 if "brier" in m else 2
    L.append(f"{lab} & {cell('development', m, d)} & {cell('GSE267097', m, d)}\\\\")
s2 = sm["V12_2_stability"]
L += [r"\midrule", r"\multicolumn{3}{@{}l}{(B) Prediction stability (development)} \\",
      r"Model & Mean absolute change (max) & Median 95\% range width\\", r"\midrule"]
for k, lab in (("naive", "Naive"), ("k1k2", "K1+K2")):
    L.append(f"{lab} & {s2[k]['MAPE']:.3f} ({s2[k]['MAPE_max']:.3f}) & {s2[k]['median_range_width']:.2f}\\\\")
p3, p4 = sm["V12_3_permutation_null"], sm["V12_4_P1_effect"]
L += [r"\midrule", r"\multicolumn{3}{@{}l}{(C) Leakage check and P1 effect size} \\", r"\midrule",
      f"Permuted LOPO AUROC, K1+K2 (199) & mean {p3['mean']:.2f} & 95\\% range {p3['lo']:.2f}--{p3['hi']:.2f}\\\\"]
for k, lab in (("development", "P1 Hodges--Lehmann (SD), development"), ("replication", "P1 Hodges--Lehmann (SD), GSE273170")):
    lo, hi = p4[k]["ci"]
    L.append(f"{lab} & {p4[k]['HL']:.3f} & 95\\% CI {lo:.3f} to {hi:.3f}\\\\".replace("-0", "$-$0"))
L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
open(f"{TAB}/tab_v12.tex", "w").write("\n".join(L) + "\n")
print("ok")
