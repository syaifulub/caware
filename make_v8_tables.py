"""Table S22 (amendment v8, post hoc): asymmetric coverage shift in simulation and real-data checks."""
import json
import os

import numpy as np
import pandas as pd

OV = os.environ.get("OV", "../ov")
d = pd.read_csv("results_sim/sim_v8_asymmetric_long.csv")
g = d.groupby(["scenario", "n_train", "model", "rna", "tcr"]).agg(slope=("cal_slope", "median"), pred=("predicted_slope", "median")).reset_index()
base = g[(g.rna == 1) & (g.tcr == 1)].set_index(["scenario", "n_train", "model"])
g["rel"] = [r.slope / base.loc[(r.scenario, r.n_train, r.model), "slope"] for r in g.itertuples()]
g["prel"] = [r.pred / base.loc[(r.scenario, r.n_train, r.model), "pred"] for r in g.itertuples()]
g.to_csv("results_sim/sim_v8_asymmetric_summary.csv", index=False)
V3 = pd.read_csv("results_real/amend_v8/V8_3_slope_drop_ci.csv")
V5 = pd.read_csv("results_real/amend_v8/V8_5_annotation_sensitivity.csv")
J = json.load(open("results_real/amend_v8/V8_summary.json"))
V2 = pd.DataFrame(J["V8_2"]).set_index("descriptor")
COND = [(0.25, 0.25), (0.74, 0.17), (1.0, 0.17), (0.17, 1.0)]
LAB = {"naive plain": "Naive (plain)", "k1 plain": "K1 (plain)", "k1 K2": "K1 + K2"}
L = [r"\begin{table}[H]",
     r"\caption{Post hoc checks of the external-matched result (amendment v8; Section S30). Top: simulation with the same "
     r"asymmetric shift (median calibration slope relative to full coverage; label-free predicted value in parentheses for "
     r"plain models; 100 and 50 replicates). Bottom: real cohort, calibration-slope drop (full minus shifted, mean of three "
     r"seeds) with paired patient-bootstrap 95\% intervals, and performance with development cells re-annotated by the "
     r"external marker rule.}\label{tab:v8}",
     r"\centering\footnotesize\setlength{\tabcolsep}{3pt}",
     r"\begin{tabular}{@{}lllcccc@{}}", r"\toprule",
     r" & & & \multicolumn{4}{c}{Retained (RNA / TCR)}\\", r"\cmidrule(l){4-7}",
     r"Scenario & $n$ & Model & 25 / 25\% & 74 / 17\% & 100 / 17\% & 17 / 100\%\\", r"\midrule"]
for sc in ("B", "C"):
    for n in (24, 96):
        for i, m in enumerate(("naive plain", "k1 plain", "k1 K2")):
            cells = []
            for c in COND:
                r = g[(g.scenario == sc) & (g.n_train == n) & (g.model == m) & (g.rna == c[0]) & (g.tcr == c[1])].iloc[0]
                cells.append(f"{r.rel:.2f}" + (f" ({r.prel:.2f})" if m.endswith("plain") else ""))
            L.append(f"{sc if (i == 0 and n == 24) else ''} & {n if i == 0 else ''} & {LAB[m]} & " + " & ".join(cells) + r"\\")
    L.append(r"\midrule")
L += [r"\multicolumn{3}{@{}l}{Real cohort: slope drop (95\% CI)} & \multicolumn{2}{c}{external-matched} & \multicolumn{2}{c}{25 / 25\% (P5)}\\"]
lab2 = {"naive plain": "Naive (plain)", "k1 plain": "K1 (plain)", "k1 k2": "K1 + K2"}
for m in ("naive plain", "k1 plain", "k1 k2"):
    e = V3[(V3.model == m) & (V3["shift"] == "ext")].iloc[0]
    p = V3[(V3.model == m) & (V3["shift"] == "p25")].iloc[0]
    L.append(f"\\multicolumn{{3}}{{@{{}}l}}{{\\quad {lab2[m]}}} & \\multicolumn{{2}}{{c}}{{{e["drop"]:.2f} ({e.lo:.2f} to {e.hi:.2f})}} & "
             f"\\multicolumn{{2}}{{c}}{{{p["drop"]:.2f} ({p.lo:.2f} to {p.hi:.2f})}}\\\\")
L += [r"\midrule", r"\multicolumn{3}{@{}l}{Re-annotated development cells} & AUROC & Slope & \multicolumn{2}{c}{Relative slope, external-matched}\\"]
for m in ("naive plain", "k1 plain", "k1 k2"):
    r = V5[V5.model == m].iloc[0]
    L.append(f"\\multicolumn{{3}}{{@{{}}l}}{{\\quad {lab2[m]}}} & {r.AUROC_full:.3f} & {r.slope_full:.2f} & \\multicolumn{{2}}{{c}}{{{r.rel_slope_ext:.2f}}}\\\\")
L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
open(os.path.join(OV, "tables/tab_v8.tex"), "w").write("\n".join(L) + "\n")
print("\n".join(L[9:]))
print(V2.round(3))
