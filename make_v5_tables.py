"""Tables and figure for the fifth round: development sample size (tab_samplesize), calibration and clinical utility
(tab_clinical, fig09_decision_curves) and the TRIPOD+AI checklist (tab_tripod). Inputs: results_sim/sample_size_development.csv,
results_sim/sim_clinical_long.csv."""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

TAB, FIG = "tables", "figures"
os.makedirs(TAB, exist_ok=True)
os.makedirs(FIG, exist_ok=True)
C1, C2, GREY, INK = "#257de0", "#f47230", "#9a9a9a", "#191919"

# ---------------------------------------------------------------- sample size
s = pd.read_csv("results_sim/sample_size_development.csv")
L = [r"\begin{table}[!h]",
     r"\caption{Minimum development sample size~\cite{riley2020} at the development prevalence (13/29): criterion (i) expected shrinkage $\ge0.9$, (ii) optimism in Nagelkerke $R^2\le0.05$, (iii) overall risk within $\pm0.05$; $R^2_{\mathrm{CS}}$ derived from the anticipated AUROC~\cite{riley2021c}. Last column: parameters that 29 patients support under (i).}\label{tab:samplesize}",
     r"\centering\footnotesize\setlength{\tabcolsep}{4pt}",
     r"\begin{tabular}{@{}cc l c rrr r c@{}}", r"\toprule",
     r"AUROC & $R^2_{\mathrm{CS}}$ & Model & Param. & (i) & (ii) & (iii) & $n$ required & Param.\ at $n{=}29$\\", r"\midrule"]
short = {"single feature (CD8 share or CD8A)": "single feature", "coverage-only control": "coverage only",
         "K1+K2 or naive, 20-marker panel (2x20 RNA + 3 TCR + 4 CLR)": "K1+K2 / naive (20 markers)"}
for auc, g in s.groupby("anticipated_AUROC"):
    for i, (_, r) in enumerate(g.iterrows()):
        a = f"{auc:.2f} & {r.R2_CS:.3f}" if i == 0 else " & "
        last = f"{r.parameters_supported_n29:.2f}" if i == 0 else ""
        L.append(f"{a} & {short[r.model]} & {r.parameters} & {r.n_crit_i:,} & {r.n_crit_ii:,} & {r.n_crit_iii:,} & {r.n_required:,} & {last}" + r"\\")
L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
open(f"{TAB}/tab_samplesize.tex", "w").write("\n".join(L) + "\n")

# ---------------------------------------------------------------- clinical utility
d = pd.read_csv("results_sim/sim_clinical_long.csv")
order = ["Naive (previous)", "K1+K2", "K1+K2 compact", "Coverage only"]
L = [r"\begin{table}[!h]",
     r"\caption{Calibration and clinical utility (scenarios B and C; 400 test patients; 100 training replicates for $n=24$, 50 for $n=96$). AUROC and net benefit (NB) are means, calibration slope medians; ICI: integrated calibration index (0 ideal). NB at risk thresholds 0.3/0.5; treat-all NB in the last row of each block. Largest MCSE: AUROC 0.006, ICI 0.007, NB 0.009.}\label{tab:clinical}",
     r"\centering\footnotesize\setlength{\tabcolsep}{3pt}",
     r"\begin{tabular}{@{}lll cc cc cc cc@{}}", r"\toprule",
     r" & & & \multicolumn{2}{c}{AUROC} & \multicolumn{2}{c}{Slope} & \multicolumn{2}{c}{ICI} & \multicolumn{2}{c}{NB 0.3\,/\,0.5}\\",
     r"\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}\cmidrule(lr){10-11}",
     r"Sc. & $n$ & Model & 100\% & 10\% & 100\% & 10\% & 100\% & 10\% & 100\% & 10\%\\", r"\midrule"]
for (sc, n), g in d.groupby(["scenario", "n_train"]):
    for i, mdl in enumerate(order):
        h = g[g.model == mdl]
        a, b = h[h["shift"] == 1.0], h[h["shift"] == 0.1]
        lead = f"{sc} & {n}" if i == 0 else " & "
        L.append(f"{lead} & {mdl} & {a.AUROC.mean():.3f} & {b.AUROC.mean():.3f} & {a.cal_slope.median():.2f} & {b.cal_slope.median():.2f} & "
                 f"{a.ICI.mean():.3f} & {b.ICI.mean():.3f} & {a['NB_0.3'].mean():.3f}\\,/\\,{a['NB_0.5'].mean():.3f} & "
                 f"{b['NB_0.3'].mean():.3f}\\,/\\,{b['NB_0.5'].mean():.3f}" + r"\\")
    L.append(r" & & Treat all & & & & & & & " + f"{g['NB_all_0.3'].iloc[0]:.3f}\\,/\\,{g['NB_all_0.5'].iloc[0]:.3f} & " +
             f"{g['NB_all_0.3'].iloc[0]:.3f}\\,/\\,{g['NB_all_0.5'].iloc[0]:.3f}" + r"\\")
    L.append(r"\addlinespace")
L[-1] = r"\bottomrule"
L = [l.replace("-0.", "$-$0.") if not l.startswith("\\") else l for l in L]
L += [r"\end{tabular}", r"\end{table}"]
open(f"{TAB}/tab_clinical.tex", "w").write("\n".join(L) + "\n")

# ---------------------------------------------------------------- decision curves (scenario B)
thr = [0.2, 0.3, 0.4, 0.5, 0.6]
fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.6), sharey=True)
for ax, f in zip(axs, (1.0, 0.1)):
    g = d[(d.scenario == "B") & (d.n_train == 96) & (d["shift"] == f)]
    for mdl, col, ls, lab in (("Naive (previous)", C2, "-", "Naive (previous)"), ("K1+K2", C1, "-", "K1+K2")):
        h = g[g.model == mdl]
        ax.plot(thr, [h[f"NB_{t}"].mean() for t in thr], color=col, lw=2, ls=ls, marker="o", ms=4, label=lab)
    ax.plot(thr, [g[f"NB_all_{t}"].iloc[0] for t in thr], color=GREY, lw=1.4, ls="--", label="Treat all")
    ax.axhline(0, color=INK, lw=0.8, label="Treat none")
    ax.set_ylim(-0.12, 0.24)
    ax.set_title(f"Test coverage {int(f * 100)}%", fontsize=9)
    ax.set_xlabel("Risk threshold", fontsize=8)
    ax.tick_params(labelsize=7)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
axs[0].set_ylabel("Net benefit", fontsize=8)
axs[1].legend(fontsize=7, frameon=False, loc="upper right")
fig.tight_layout()
fig.savefig(f"{FIG}/fig09_decision_curves.pdf")
fig.savefig(f"{FIG}/fig09_decision_curves.png", dpi=300)

# ---------------------------------------------------------------- TRIPOD+AI
T = [("Title, abstract", "1--2", "Title; Abstract", "R"),
     ("Background, objectives", "3a--c, 4", "Sec. 1", "R"),
     ("Data source, participants", "5a--b, 6a--c", "Sec. 2.1, 2.7; S12; S21", "R/P"),
     ("Data preparation", "7", "Sec. 2.1, 2.3; \\texttt{run\\_real\\_data.py}", "R"),
     ("Outcome", "8a--c", "Sec. 2.1, 2.7; S21 (estimand)", "R"),
     ("Predictors", "9a--c", "Table 1; Sec. 2.2--2.4", "R"),
     ("Sample size", "10", "Sec. 2.7, 3.8; Tables S8, S9", "R"),
     ("Missing data", "11", "S21", "R"),
     ("Analytical methods", "12a--g", "Sec. 2.3--2.7; S11--S12", "R"),
     ("Class imbalance", "13", "Sec. 2.7 (stratified folds; no resampling)", "R"),
     ("Fairness", "14", "not assessable: no sociodemographic data in GEO", "NA"),
     ("Model output", "15", "probabilities (K2), Sec. 2.4", "R"),
     ("Training vs evaluation", "16", "Sec. 2.7; S21 (GSE273170 differences)", "R"),
     ("Ethics", "17", "Declarations", "R"),
     ("Open science", "18a--f", "Declarations; SAP S12, S21; code", "R/T"),
     ("Patient and public involvement", "19", "none (secondary analysis)", "R"),
     ("Participants, development", "20a--c", "Table 1; real-data flow", "P"),
     ("Model specification, performance", "21--23", "Tables 2--4, S1--S11; real data", "R/P"),
     ("Model updating", "24", "recalibration not planned; S21", "R"),
     ("Interpretation, limitations", "25--26", "Sec. 4.1, 4.2, 4.5", "R"),
     ("Usability", "27a--c", "Sec. 4.3; S20 (QC tool)", "R")]
L = [r"\begin{table}[!h]",
     r"\caption{TRIPOD+AI checklist~\cite{collins2024} by item group. R: reported; P: planned, to be completed with the real-data results; T: to be completed by the author (code URL); NA: not applicable or not assessable.}\label{tab:tripod}",
     r"\centering\footnotesize\setlength{\tabcolsep}{3pt}",
     r"\begin{tabular}{@{}>{\raggedright\arraybackslash}p{4.2cm} l >{\raggedright\arraybackslash}p{7.2cm} c@{}}", r"\toprule",
     r"Topic & Items & Where & Status\\", r"\midrule"]
for t in T:
    L.append(" & ".join(t) + r"\\")
L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
open(f"{TAB}/tab_tripod.tex", "w").write("\n".join(L) + "\n")
print("ok")
