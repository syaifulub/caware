"""Tables S31-S32 and Supplementary Fig. S4 for amendment v11 (from results_real/amend_v11)."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

R = "results_real/amend_v11"
TAB = os.environ.get("TABOUT", "../ov/tables")
FIG = os.environ.get("FIGOUT", "../ov/figures")
rel = pd.read_csv(f"{R}/V11_1_reliability.csv")
within = pd.read_csv(f"{R}/V11_2_within_patient.csv")
outc = pd.read_csv(f"{R}/V11_2_outcome.csv")
conc = pd.read_csv(f"{R}/V11_3_concordance.csv")
ex = pd.read_csv(f"{R}/V11_2_expanded_clones.csv")

SHORT = {"M1": "CD8 share", "M2": "Monocyte share", "M3": "B-cell share", "M5": "Memory/stem-like",
         "M6": "Exhaustion-like", "M7": "Cytotoxic", "M8": "TCR Gini--Simpson"}
NAME = {"M1": "CD8 share of T cells", "M2": "Monocyte share", "M3": "B-cell share",
        "M5": "Memory/stem-like CD8", "M6": "Exhaustion-like CD8", "M7": "Cytotoxic CD8",
        "M8": "TCR Gini--Simpson (unbiased)"}
UNIT = {"M1": "T cells", "M2": "cells", "M3": "cells", "M5": "CD8", "M6": "CD8", "M7": "CD8", "M8": "TCRs"}
DEEP10 = 324  # total cells per sample at 10% of the simulated training depth (main text, Fig. 4B)


def fmt(x, d=0):
    if not np.isfinite(x):
        return "--"
    return f"{x:,.{d}f}"


# ------------------------------------------------------------------ Table S31 reliability
rel["lambda_10pct"] = [
    (DEEP10 * r.denominator_share * r.rho) / (1 + DEEP10 * r.denominator_share * r.rho) for r in rel.itertuples()]
rel.to_csv(f"{R}/V11_1_reliability_with_lambda10.csv", index=False)
lines = [r"\begin{table}[H]",
         r"\caption{Amendment v11, V11-1 (post hoc, outcome-free): reliability of biological markers. "
         r"$\rho=\tau^2/\sigma^2$ per unit of the marker's denominator (95\% CI over patients); units and total cells "
         r"needed for reliability $\lambda=n\rho/(1+n\rho)\ge0.8$ and $0.9$; median $\lambda$ at the observed depth; "
         r"share of patients with $\lambda\ge0.8$; $\lambda$ for a sample of 324 cells (10\% of the simulated training "
         r"depth). Development: source annotation, 32 patients; external (GSE267097): marker annotation, 40 patients.}"
         r"\label{tab:v11rel}",
         r"\centering\scriptsize\setlength{\tabcolsep}{3pt}",
         r"\begin{tabular}{@{}llrrrrrrr@{}}", r"\toprule",
         r" & & & \multicolumn{2}{c}{Units for} & Cells for & Median & Share & $\lambda$ at\\",
         r"Cohort & Marker (unit) & $\rho$ (95\% CI) & $\lambda{\ge}0.8$ & $\lambda{\ge}0.9$ & $\lambda{\ge}0.9$ & $\lambda$ & $\lambda{\ge}0.8$ & 324 cells\\",
         r"\midrule"]
for r in rel.itertuples():
    coh = "Dev." if r.cohort == "development" else "Ext."
    lines.append(
        f"{coh} & {SHORT[r.marker]} ({UNIT[r.marker]}) & {r.rho:.3f} ({r.rho_lo:.3f}--{r.rho_hi:.3f}) & "
        f"{fmt(r.units_lambda80)} & {fmt(r.units_lambda90)} & {fmt(r.total_cells_lambda90)} & {r.median_lambda:.3f} & "
        f"{r.share_patients_lambda80:.2f} & {r.lambda_10pct:.2f}\\\\")
lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
open(f"{TAB}/tab_v11_rel.tex", "w").write("\n".join(lines) + "\n")

# ------------------------------------------------------------------ Table S32 clones and concordance
L = [r"\begin{table}[H]",
     r"\caption{Amendment v11, V11-2 and V11-3 (post hoc, exploratory). (A) CD8 T cells in expanded versus non-expanded "
     r"clones (depth-standardized: 123 CD8 TCR cells per patient, 50 subsamples; 26 patients); Wilcoxon signed-rank, "
     r"BH-FDR. (B) Expanded-clone metrics, LtR versus non-LtR (23 labelled patients, 12 LtR); AUROC with bootstrap 95\% "
     r"CI, Mann--Whitney, BH-FDR. (C) AUROC of each RNA marker for LtR in the development and external cohorts.}"
     r"\label{tab:v11clone}",
     r"\centering\scriptsize",
     r"\begin{tabular}{@{}lrrrrr@{}}", r"\toprule",
     r"\multicolumn{6}{@{}l}{(A) Phenotype, expanded vs non-expanded clones}\\",
     r"Program & Expanded & Non-expanded & Median $\Delta$ & Patients $\Delta>0$ & $q$\\", r"\midrule"]
for r in within.itertuples():
    q = "$<$0.001" if r.q < 0.001 else f"{r.q:.2f}"
    L.append(f"{NAME[r.marker]} & {r.median_Ex:.3f} & {r.median_NonEx:.3f} & {r.median_delta:+.3f} & "
             f"{int(round(r.share_positive * r.patients))}/{r.patients} & {q}\\\\")
L += [r"\midrule", r"\multicolumn{6}{@{}l}{(B) Outcome association}\\",
      r"Metric & Median LtR & Median non-LtR & AUROC (95\% CI) & $p$ & $q$\\", r"\midrule"]
MN = {"E1": "Expanded fraction", "Ex_M5": "Memory/stem-like (expanded)", "Ex_M6": "Exhaustion-like (expanded)",
      "Ex_M7": "Cytotoxic (expanded)"}
for r in outc.itertuples():
    L.append(f"{MN[r.metric]} & {r.median_LtR:.3f} & {r.median_nonLtR:.3f} & {r.auroc:.2f} ({r.lo:.2f}--{r.hi:.2f}) & "
             f"{r.p:.2f} & {r.q:.2f}\\\\")
L += [r"\midrule", r"\multicolumn{6}{@{}l}{(C) Cross-cohort direction (AUROC for LtR)}\\",
      r"Marker & Development & $p$ & External & $p$ & Same sign\\", r"\midrule"]
w = conc.pivot(index="marker", columns="cohort", values=["auroc", "p"])
for mk in ["M1", "M2", "M3", "M5", "M6", "M7"]:
    a, b = w.loc[mk, ("auroc", "development")], w.loc[mk, ("auroc", "external")]
    L.append(f"{NAME[mk]} & {a:.2f} & {w.loc[mk, ('p', 'development')]:.2f} & {b:.2f} & "
             f"{w.loc[mk, ('p', 'external')]:.2f} & {'yes' if (a - .5) * (b - .5) > 0 else 'no'}\\\\")
L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
open(f"{TAB}/tab_v11_clone.tex", "w").write("\n".join(L) + "\n")

# ------------------------------------------------------------------ Supplementary Fig. S4
plt.rcParams.update({"font.size": 7.5, "axes.spines.top": False, "axes.spines.right": False,
                     "legend.fontsize": 6.4, "font.family": "DejaVu Sans"})
C1, C2, C3, GREY = "#257de0", "#f47230", "#00b894", "#5c5c5c"
fig, axs = plt.subplots(1, 2, figsize=(5.15, 2.2), gridspec_kw=dict(width_ratios=[1.25, 1]))
ax = axs[0]
n = np.geomspace(5, 3000, 200)
dev = rel[rel.cohort == "development"].set_index("marker")
styles = {"M1": (C1, "-"), "M5": (C3, "-"), "M7": (C2, "-"), "M6": (GREY, "-"), "M8": (C1, "--")}
for mk, (col, ls) in styles.items():
    r = dev.loc[mk]
    cells = n * r.denominator_share  # units of the marker's denominator in a sample of n cells
    ax.plot(n, cells * r.rho / (1 + cells * r.rho), color=col, ls=ls, lw=1.4, label=NAME[mk].replace("--", "–"))
ax.axhline(0.8, color="#999999", lw=0.7, ls=":")
ax.axvline(DEEP10, color="#999999", lw=0.7, ls=":")
ax.text(DEEP10 * 1.1, 0.55, "324\ncells", fontsize=6.2, color=GREY)
ax.set_xscale("log"); ax.set_ylim(0, 1.02)
ax.set_xlabel("Cells per sample"); ax.set_ylabel(r"Reliability $\lambda$")
ax.set_title("A  Marker reliability (development)", loc="left", fontsize=7.5)
ax.legend(frameon=False, loc="lower right", handlelength=1.4, labelspacing=0.2, fontsize=6.0, borderaxespad=0.1)
ax = axs[1]
for i, (mk, col) in enumerate([("M5", C3), ("M6", GREY), ("M7", C2)]):
    a, b = ex[f"NonEx_{mk}"].values, ex[f"Ex_{mk}"].values
    for x0, x1 in zip(a, b):
        ax.plot([i - 0.17, i + 0.17], [x0, x1], color=col, lw=0.5, alpha=0.6)
    ax.scatter(np.full(len(a), i - 0.17), a, s=6, color=col, alpha=0.8, lw=0)
    ax.scatter(np.full(len(b), i + 0.17), b, s=6, color=col, alpha=0.8, lw=0)
ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["Memory/\nstem-like", "Exhaustion-\nlike", "Cytotoxic"])
ax.set_ylabel("Fraction of CD8 T cells")
ax.set_title("B  Clone phenotype", loc="left", fontsize=7.5)
fig.tight_layout(w_pad=1.2)
fig.savefig(f"{FIG}/figS4_v11_biology.pdf"); fig.savefig(f"{FIG}/figS4_v11_biology.png", dpi=200)
print("v11 outputs ok")
