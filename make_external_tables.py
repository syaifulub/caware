"""Table S21: GSE273170 baseline samples (amendment v7): coverage profile (E1), QC report (E2), external-matched shift (E3)."""
import json
import os

import numpy as np
import pandas as pd

OV = os.environ.get("OV", "../ov")
D = "results_real/amend_v7"
E = pd.read_csv(f"{D}/E1_ext_profile.csv")
Q = pd.read_csv(f"{D}/E2_qc/qc_per_sample.csv").set_index("sample")
S = pd.read_csv(f"{D}/E3_summary.csv")
A = pd.read_csv(f"{D}/ext_annotation_check.csv").set_index("patient") if os.path.exists(f"{D}/ext_annotation_check.csv") else None
info = json.load(open(f"{D}/E_summary.json"))
oof = pd.read_csv("results_real/full/oof_predictions.csv")
sdev, pdev = oof["k1_k2(proposed)_reliability"], oof["k1_k2(proposed)"]
f = lambda v, d=2: "--" if pd.isna(v) else f"{v:.{d}f}"
L = [r"\begin{table}[H]",
     r"\caption{External cohort GSE273170, baseline samples (amendment v7; Section S29). Top: coverage profile (E1) with the "
     r"percentile among the 29 development patients in parentheses, and the QC report (E2): K1+K2 reliability score $s$ "
     f"(development LOPO median {sdev.median():.2f}, maximum {sdev.max():.2f}) and probability (development minimum {pdev.min():.3f}). "
     r"Bottom: external-matched coverage shift in the development cohort (E3): held-out samples subsampled to "
     f"{100 * info['f_R']:.0f}\\% of RNA cells and {100 * info['f_T']:.0f}\\% of TCRs (external/development medians), nested LOPO, three seeds; "
     r"relative slope = slope at external depth / slope at full depth.}\label{tab:external}",
     r"\centering\footnotesize\setlength{\tabcolsep}{3pt}",
     r"\begin{tabular}{@{}lccccccc@{}}", r"\toprule",
     r"Sample & RNA cells & TCR cells & TCR/RNA & TCR/T cell & $\hat C$ & $s$ & $\hat p$ (K1+K2)\\", r"\midrule"]
for r in E.itertuples():
    q = Q.loc[r.patient] if r.patient in Q.index else None
    L.append(f"{r.patient} & {r.rna_cells:,} ({r.rna_cells_dev_pct:.0f}) & "
             + ("--" if r.TCR_cells == 0 else f"{r.TCR_cells} ({r.TCR_cells_dev_pct:.0f})") + " & "
             + ("--" if pd.isna(r.TCR_per_RNA_cell) else f"{r.TCR_per_RNA_cell:.2f} ({r.TCR_per_RNA_cell_dev_pct:.0f})") + " & "
             + ("--" if pd.isna(r.TCR_per_T_cell) else f"{r.TCR_per_T_cell:.2f} ({r.TCR_per_T_cell_dev_pct:.0f})") + " & "
             + ("--" if pd.isna(r.coverage) else f"{r.coverage:.2f} ({r.coverage_dev_pct:.0f})") + " & "
             + ("--" if q is None else f"{q.reliability_s:.2f}") + " & "
             + ("--" if q is None else (f"{q.p_K1K2:.3f}" if q.p_K1K2 >= 0.001 else r"$<$0.001")) + r"\\")
L += [r"\midrule", r"Model (development cohort) & \multicolumn{2}{c}{Slope full / external} & Relative slope & \multicolumn{2}{c}{Label-free predicted} & \multicolumn{2}{c}{AUROC full / change}\\", r"\midrule"]
lab = {("naive", "plain"): "Naive (plain)", ("k1", "plain"): "K1 (plain)", ("k1", "k2"): "K1 + K2"}
for (fe, es), name in lab.items():
    g = S[(S.features == fe) & (S.estimator == es)].set_index("cond")
    L.append(f"{name} & \\multicolumn{{2}}{{c}}{{{g.loc['full','cal_slope']:.2f} / {g.loc['external-matched','cal_slope']:.2f}}} & "
             f"{g.loc['external-matched','observed_relative_slope']:.2f} & \\multicolumn{{2}}{{c}}{{"
             + ("--" if es == "k2" else f"{g.loc['external-matched','predicted_relative_slope']:.2f}") + "} & "
             f"\\multicolumn{{2}}{{c}}{{{g.loc['full','AUROC']:.3f} / {g.loc['external-matched','AUROC_change']:+.3f}}}\\\\")
L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
open(os.path.join(OV, "tables/tab_external.tex"), "w").write("\n".join(L) + "\n")
print("\n".join(L))
