"""Tables S23 (annotation error in simulation), S24 (fitted development model) and S25 (analysis history)."""
import os

import pandas as pd

OV = os.environ.get("OV", "../ov")
d = pd.read_csv("results_sim/sim_annotation_long.csv")
g = d.groupby(["setting", "n_train", "model", "q"]).agg(AUROC=("AUROC", "mean"), slope=("cal_slope", "median")).reset_index()
g.to_csv("results_sim/sim_annotation_summary.csv", index=False)
LAB = {"naive plain": "Naive (plain)", "k1 plain": "K1 (plain)", "k1 k2": "K1 + K2"}
L = [r"\begin{table}[H]",
     r"\caption{Random cell-annotation error in simulation (scenario B, full coverage; Section S31). A fraction $q$ of cells "
     r"receive a label drawn at random from the five types, in both cohorts (matched) or only in the test cohort (shifted). "
     r"Mean AUROC (median calibration slope); 100 ($n=24$) and 50 ($n=96$) replicates.}\label{tab:annot_sim}",
     r"\centering\footnotesize\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{@{}lllcccc@{}}", r"\toprule",
     r"Setting & $n$ & Model & $q=0$ & 0.1 & 0.2 & 0.3\\", r"\midrule"]
for s in ("matched", "shifted"):
    for n in (24, 96):
        for i, m in enumerate(("naive plain", "k1 plain", "k1 k2")):
            c = [f"{r.AUROC:.3f} ({r.slope:.2f})" for r in g[(g.setting == s) & (g.n_train == n) & (g.model == m)].sort_values("q").itertuples()]
            L.append(f"{s if (i == 0 and n == 24) else ''} & {n if i == 0 else ''} & {LAB[m]} & " + " & ".join(c) + r"\\")
    if s == "matched":
        L.append(r"\midrule")
L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
open(os.path.join(OV, "tables/tab_annot_sim.tex"), "w").write("\n".join(L) + "\n")

c = pd.read_csv("results_real/full/model_coefficients.csv").sort_values("abs_rank").head(15)
L = [r"\begin{table}[H]",
     r"\caption{Fitted K1+K2 model, all 29 development patients (Section S32): the 15 largest of 47 coefficients on the "
     r"standardized, group-weighted scale (positive = higher probability of long-term response), and the share of 1,000 "
     r"stratified bootstrap refits (same $C$) with the same sign. Descriptive; coefficients of correlated features are "
     r"conditional and not causal. Full list: \texttt{results\_real/full/model\_coefficients.csv}.}\label{tab:coef}",
     r"\centering\footnotesize\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{@{}llrcc@{}}", r"\toprule",
     r"Feature & Block & Coefficient & Bootstrap 5--95\% & Same sign\\", r"\midrule"]
for r in c.itertuples():
    L.append(f"{r.feature.replace('_', ' ')} & {r.block} & {r.coef:+.2f} & {r.boot_q05:+.2f} to {r.boot_q95:+.2f} & {100 * r.sign_stability:.0f}\\%\\\\")
L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
open(os.path.join(OV, "tables/tab_coef.tex"), "w").write("\n".join(L) + "\n")

H = [("Earlier analysis (v3)", "Before this study", "24 patients; eight configurations (S0--S8)", "Exploratory; not reused for inference"),
     ("SAP v4 and frozen code", "Before any real-data analysis", "Theory, K1--K3, simulations, real-data plan P1--P6 (S12)", "Pre-specified"),
     ("Amendment v5", "Before any real-data analysis", "Estimand, confirmatory family (P1), controls, H5, M8 (S21)", "Pre-specified"),
     ("Amendment v6", "Before the run on real data", "Other learners, MC-K2 (S28)", "Exploratory"),
     ("Amendment v7", "Before analysing GSE273170", "External validation infeasible; outcome-free replacement (S29)", "Deviation, pre-specified replacement"),
     ("Amendment v8", "Before the runs, after v7 results", "Precision, variances, covariate shift, annotation (S30)", "Post hoc"),
     ("Amendment v9 (+ addendum)", "Before any GSE267097 file; addendum before any expression matrix", "Secondary external cohort GSE267097, RNA + composition sub-model (S34)", "Pre-specified"),
     ("Amendment v10", "Before the runs, after v9 results", "Replication of P1 (GSE273170); annotation sensitivity (S35)", "Post hoc"),
     ("Amendment v11", "Before the runs, after v10 results", "Marker reliability, expanded-clone phenotype, cross-cohort direction (S39)", "Post hoc, exploratory"),
     ("Amendment v12", "Before the runs, after v11 results", "Calibration intervals, prediction stability, leakage check, P1 effect size (S41)", "Post hoc"),
     ("Resource analyses (v25)", "After all analyses", "Computational cost; share of samples meeting the depth specification (S40)", "Post hoc, descriptive, outcome-free"),
     ("Simulation additions", "After the main simulation", "Learner benchmark, asymmetric shift, annotation error (S28, S30, S31)", "Post hoc, simulation only"),
     ("Model report", "After all analyses", "Coefficients of the fitted model (S32)", "Descriptive (TRIPOD+AI)")]
L = [r"\begin{table}[H]",
     r"\caption{Analysis history (Section S33): every plan, amendment and addition in order, with its timing relative to "
     r"the data and its status. Amendment files and SHA-256 fingerprints are in the code repository.}\label{tab:history}",
     r"\centering\footnotesize\setlength{\tabcolsep}{3pt}", r"\begin{tabularx}{\textwidth}{@{}lXXl@{}}", r"\toprule",
     r"Step & Written & Content & Status\\", r"\midrule"]
for h in H:
    L.append(" & ".join(h) + r"\\")
L += [r"\bottomrule", r"\end{tabularx}", r"\end{table}"]
open(os.path.join(OV, "tables/tab_history.tex"), "w").write("\n".join(L) + "\n")
print(open(os.path.join(OV, "tables/tab_coef.tex")).read())
