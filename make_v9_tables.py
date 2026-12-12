"""Table S26: external validation of the RNA + composition sub-model in GSE267097 (amendment v9; Section S34)."""
import json
import os

import pandas as pd

OV = os.environ.get("OV", "../ov")
D = "results_real/amend_v9"
M = pd.read_csv(f"{D}/v9_external_metrics.csv").set_index("model")
R = pd.read_csv(f"{D}/v9_dev_lopo_submodels.csv").set_index("model")
P = pd.read_csv(f"{D}/v9_P4_labelfree.csv").set_index(["features", "cond"])
J = json.load(open(f"{D}/v9_summary.json"))
LAB = {"naive plain": "Naive (plain)", "k1 plain": "K1 (plain)", "k1 k2": "K1 + K2"}
L = [r"\begin{table}[H]",
     r"\caption{External validation in GSE267097 (amendment v9; Section S34): RNA + composition sub-model (no TCR block) "
     f"trained once on the 29 development patients and applied unchanged to {J['n_ext']} external patients "
     f"({J['n_pos']} long-term responders). Development: nested LOPO of the same sub-models. AUROC with stratified "
     r"bootstrap 95\% CI; CITL, calibration-in-the-large. Bottom: label-free predicted versus observed calibration slope "
     r"of the plain models when external samples are subsampled to 25\% of cells (three seeds).}\label{tab:ext267}",
     r"\centering\footnotesize\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{@{}lccccc@{}}", r"\toprule",
     r"Sub-model & Development AUROC & External AUROC (95\% CI) & Brier & Slope & CITL\\", r"\midrule"]
for m, name in LAB.items():
    r = M.loc[m]
    L.append(f"{name} & {R.loc[m, 'AUROC']:.3f} & {r.AUROC:.3f} ({r.lo:.2f}--{r.hi:.2f}) & {r.Brier:.3f} & {r.cal_slope:.2f} & {r.CITL:+.2f}\\\\")
d = J["paired_diff"]
L += [r"\midrule", f"\\multicolumn{{6}}{{@{{}}l}}{{Paired AUROC difference, K1+K2 minus naive: {d['dAUROC']:+.3f} ({d['lo']:.2f} to {d['hi']:.2f})}}\\\\",
      r"\midrule", r"P4 (25\% of cells) & \multicolumn{2}{c}{Observed slope, full $\to$ 25\%} & \multicolumn{3}{c}{Label-free predicted, full $\to$ 25\%}\\", r"\midrule"]
for f, name in (("naive", "Naive (plain)"), ("k1", "K1 (plain)")):
    o0, o1 = P.loc[(f, "full"), "observed_slope"], P.loc[(f, "25%"), "observed_slope"]
    p0, p1 = P.loc[(f, "full"), "predicted_slope"], P.loc[(f, "25%"), "predicted_slope"]
    L.append(f"{name} & \\multicolumn{{2}}{{c}}{{{o0:.2f} $\\to$ {o1:.2f} (ratio {o1 / o0:.2f})}} & \\multicolumn{{3}}{{c}}{{{p0:.2f} $\\to$ {p1:.2f} (ratio {p1 / p0:.2f})}}\\\\")
L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
open(os.path.join(OV, "tables/tab_ext267.tex"), "w").write("\n".join(L) + "\n")
print("\n".join(L[7:]))
