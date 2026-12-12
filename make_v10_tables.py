"""Table S27 (amendment v10, post hoc): P1 replication in GSE273170 and annotation sensitivity in GSE267097."""
import json
import os

import pandas as pd

OV = os.environ.get("OV", "../ov")
D = "results_real/amend_v10"
J = json.load(open(f"{D}/V10_summary.json"))["V10_1"]
R = pd.read_csv(f"{D}/V10_1_repertoires.csv")
E2 = pd.read_csv(f"{D}/v10_2/v9_external_metrics.csv").set_index("model")
D2 = pd.read_csv(f"{D}/v10_2/v9_dev_lopo_submodels.csv").set_index("model")
E1 = pd.read_csv("results_real/amend_v9/v9_external_metrics.csv").set_index("model")
D1 = pd.read_csv("results_real/amend_v9/v9_dev_lopo_submodels.csv").set_index("model")
A3 = pd.read_csv(f"{D}/V10_3_annotation_free.csv").set_index("model")
r, d = J["replication"], J["development"]
L = [r"\begin{table}[H]",
     r"\caption{Post hoc analyses of amendment v10 (Section S35). (A) Replication of the confirmatory measurement test P1 "
     r"(frozen procedure: 25\% TCR retention, seed 120, plug-in versus unbiased Gini--Simpson, one-sided Wilcoxon). "
     r"(B) Annotation sensitivity of the RNA sub-model in GSE267097: development cells annotated as deposited (v9 primary) "
     r"or by the same marker rule as the external cohort, and an annotation-free sub-model (20 all-cell gene means).}\label{tab:v10}",
     r"\centering\footnotesize\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{@{}lcccc@{}}", r"\toprule",
     r"\multicolumn{5}{@{}l}{\textit{(A) P1: median absolute standardized change (SD)}}\\",
     r"Cohort & $n$ & Plug-in & Unbiased (K1) & One-sided $p$ (seed median)\\", r"\midrule",
     f"GSE290722 (development) & {d['n']} & 0.057 & 0.026 & {d['p']:.3f} (0.005)\\\\",
     f"GSE273170 (replication) & {r['n']} & {r['median_change_plugin']:.3f} & {r['median_change_K1']:.3f} & {r['wilcoxon_p_one_sided']:.3f} ({J['seeds_median_p']:.3f})\\\\",
     f"Combined (weighted Stouffer) & {d['n'] + r['n']} & & & {J['stouffer_p']:.3f}\\\\",
     r"\midrule", r"\multicolumn{5}{@{}l}{\textit{(B) GSE267097, 40 patients: development LOPO AUROC; external AUROC (95\% CI), slope}}\\",
     r"Sub-model & Development & External AUROC & Slope & CITL\\", r"\midrule"]
for tag, Dm, Em in (("deposited annotation", D1, E1), ("common marker rule", D2, E2)):
    for m, nm in (("naive plain", "naive"), ("k1 plain", "K1"), ("k1 k2", "K1+K2")):
        e = Em.loc[m]
        L.append(f"{nm}, {tag} & {Dm.loc[m, 'AUROC']:.3f} & {e.AUROC:.3f} ({e.lo:.2f}--{e.hi:.2f}) & {e.cal_slope:.2f} & {e.CITL:+.2f}\\\\")
for m, nm in (("all-cell genes plain", "annotation-free, plain"), ("all-cell genes k2", "annotation-free, K2")):
    e = A3.loc[m]
    L.append(f"{nm} & {e.dev_AUROC:.3f} & {e.ext_AUROC:.3f} ({e.ext_lo:.2f}--{e.ext_hi:.2f}) & {e.ext_slope:.2f} & {e.ext_CITL:+.2f}\\\\")
L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
open(os.path.join(OV, "tables/tab_v10.tex"), "w").write("\n".join(L) + "\n")
print("\n".join(L[9:]))
