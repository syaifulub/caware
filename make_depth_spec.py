"""Depth specification table (main text): Corollary 3 requirements and simulated deployment depth.

Panel A: cells (or TCR observations) a new sample needs so that a model trained with n0 units per sample keeps
calibration slope >= gamma* (Corollary 3, b = 1; results_sim/prop3_min_cells.csv from run_theory_check.py).
Panel B: lowest tested depth at which each deployed model met slope >= 0.9 and AUROC loss <= 0.02 relative to
full depth in scenario B (results_sim/sim_metrics_long.csv; medians of the 400 test patients' cells and TCRs).
Writes tables/tab_depthspec.tex and results_sim/depth_spec.csv.
"""
import os
import numpy as np
import pandas as pd
from caware.simulate import simulate_cohort

TAB = "tables"
os.makedirs(TAB, exist_ok=True)
GAMMA, LOSS = 0.9, 0.02

p3 = pd.read_csv("results_sim/prop3_min_cells.csv")
p3 = p3[p3.b == 1.0]

# test-set depth (same generator and seed family as the test patients' depth distribution)
rng = np.random.default_rng(5)
coh = simulate_cohort(rng, 400, "B", False)
med_cells = float(np.median([len(p["z"]) for p in coh]))
med_tcr = float(np.median([len(p["clonotypes"]) for p in coh]))

m = pd.read_csv("results_sim/sim_metrics_long.csv")
m = m[m.scenario == "B"]
g = m.groupby(["n_train", "features", "method", "shift"]).agg(auc=("AUROC", "mean"), slope=("cal_slope", "median")).reset_index()
rows = []
for (fe, me, lab) in (("naive", "plain", "Naive"), ("naive", "k2", "Naive+K2"), ("k1", "plain", "K1"), ("k1", "k2", "K1+K2")):
    for n in (24, 96):
        s = g[(g.n_train == n) & (g.features == fe) & (g.method == me)].set_index("shift")
        ok = [f for f in sorted(s.index) if s.loc[f, "slope"] >= GAMMA and s.loc[f, "auc"] - s.loc[1.0, "auc"] >= -LOSS]
        # smallest f such that every depth >= f meets the targets
        fs = 1.0
        for f in sorted(s.index, reverse=True):
            if f in ok:
                fs = f
            else:
                break
        met = fs in ok
        rows.append({"model": lab, "n_train": n, "slope_f0.5": s.loc[0.5, "slope"], "slope_f0.25": s.loc[0.25, "slope"],
                     "slope_f0.1": s.loc[0.1, "slope"], "auc_change_f0.1": s.loc[0.1, "auc"] - s.loc[1.0, "auc"],
                     "min_fraction": fs if met else np.nan,
                     "cells": fs * med_cells if met else np.nan, "tcr": fs * med_tcr if met else np.nan})
d = pd.DataFrame(rows)
d.to_csv("results_sim/depth_spec.csv", index=False)

L = [r"\begin{table}[t]",
     r"\caption{Depth specification. (A) Cells (or TCR observations) a new sample needs for a model trained with $n_0$ per sample to keep calibration slope $\ge\gamma^\ast$ (Corollary~3; per-unit reliability ratio $\rho=\tau^2/\sigma^2$, $b=1$; entries $\gamma^\ast=0.9$\,/\,$0.8$). (B) Scenario B: median calibration slope of each deployed model at retained fraction $f$, AUROC change at $f=0.1$, and the lowest tested depth meeting slope $\ge0.9$ and AUROC loss $\le0.02$ at that and all higher depths, as median cells\,/\,TCRs per test sample (full depth "
     + f"{med_cells:,.0f}\\,/\\,{med_tcr:,.0f}" + r"). $\le$: met at the lowest depth tested.}\label{tab:depthspec}",
     r"\centering\footnotesize\setlength{\tabcolsep}{3.5pt}",
     r"\begin{tabularx}{\textwidth}{@{}l*{3}{>{\centering\arraybackslash}X}@{}}", r"\toprule",
     r"\multicolumn{4}{@{}l}{(A) Corollary 3: units needed, $\gamma^\ast=0.9$\,/\,$0.8$}\\",
     r"$\rho$ per unit & $n_0=500$ & $n_0=1{,}000$ & $n_0=4{,}000$\\", r"\midrule"]
for rho in (0.001, 0.003, 0.01, 0.03):
    cells = []
    for n0 in (500, 1000, 4000):
        r = p3[(p3.rho == rho) & (p3.n0 == n0)].set_index("gamma_star").n1_exact
        cells.append(f"{r.loc[0.9]:,.0f}\\,/\\,{r.loc[0.8]:,.0f}")
    L.append(f"{rho:g} & " + " & ".join(cells) + r"\\")
L += [r"\bottomrule", r"\end{tabularx}", r"\par\medskip",
      r"\begin{tabularx}{\textwidth}{@{}l*{5}{>{\centering\arraybackslash}X}@{}}", r"\toprule",
      r"\multicolumn{6}{@{}l}{(B) Simulated deployment (scenario B, trained at full depth; entries $n=24$\,/\,$96$)}\\",
      r"Model & slope $f{=}0.5$ & $f{=}0.25$ & $f{=}0.1$ & $\Delta$AUROC $f{=}0.1$ & Cells\,/\,TCRs needed\\", r"\midrule"]
for lab in ("Naive", "Naive+K2", "K1", "K1+K2"):
    a, b = d[(d.model == lab) & (d.n_train == 24)].iloc[0], d[(d.model == lab) & (d.n_train == 96)].iloc[0]
    def need(r):
        if np.isnan(r.min_fraction):
            return "not met"
        pre = r"$\le$" if r.min_fraction == 0.1 else ""
        return f"{pre}{r.cells:,.0f}\\,/\\,{r.tcr:,.0f}"
    na, nb = need(a), need(b)
    nd = na if na == nb else f"{na}; {nb}"
    L.append(f"{lab} & {a['slope_f0.5']:.3f}\\,/\\,{b['slope_f0.5']:.3f} & {a['slope_f0.25']:.3f}\\,/\\,{b['slope_f0.25']:.3f} & "
             f"{a['slope_f0.1']:.3f}\\,/\\,{b['slope_f0.1']:.3f} & ${a['auc_change_f0.1']:+.3f}$\\,/\\,${b['auc_change_f0.1']:+.3f}$ & {nd}" + r"\\")
L += [r"\bottomrule", r"\end{tabularx}", r"\end{table}"]
open(f"{TAB}/tab_depthspec.tex", "w").write("\n".join(L) + "\n")
print(d.to_string())
