"""Table 1: pre-treatment coverage by outcome group for the 29 labelled GSE290722 patients, from the GEO per-sample
files (results_real/inventory.csv, P1_patient_descriptors_*.csv). CD8 counts need the cell annotation and are shown
for P1-P24 from the previous analysis (deposited annotations) until the metadata are merged."""
import pandas as pd

inv = pd.read_csv("results_real/inventory.csv")
lab = pd.read_csv("results_real/labels_P1_P29.csv")
cov = pd.read_csv("results_real/P1_patient_descriptors_P1-P29_clonotype_id.csv")[["patient", "coverage"]]
d = lab.merge(inv, on="patient").merge(cov, on="patient")
d["ratio"] = d.tcr_with_clonotype / d.rna_cells
cv = pd.read_csv("results_real/full/coverage_by_patient.csv")[["patient", "n_CD8"]]
tc = pd.read_csv("results_real/full/technical_coverage_by_patient.csv")[["patient", "TCR_per_T_cell"]]
d = d.merge(cv, on="patient").merge(tc, on="patient")
d.to_csv("results_real/table1_patients.csv", index=False)


def q(s, fmt="{:.0f}"):
    return f"{fmt.format(s.median())} ({fmt.format(s.quantile(.25))}--{fmt.format(s.quantile(.75))})"


L = [r"\begin{table}[t]",
     r"\caption{Pre-treatment coverage by outcome group in the 29 labelled patients: medians (IQR). TCR/RNA: TCR observations per RNA cell; TCR/T cell: per annotated CD8 or CD4 T cell; $\hat C$: repertoire sample coverage. Cell types from the deposited annotations (Zenodo 10.5281/zenodo.15007741).}\label{tab:res_cohort}",
     r"\centering\footnotesize\setlength{\tabcolsep}{3pt}",
     r"\begin{tabularx}{\linewidth}{@{}l r X X X c c c@{}}", r"\toprule",
     r"Group & $n$ & RNA cells & TCR observations & CD8 cells & TCR/RNA & TCR/T cell & $\hat C$\\", r"\midrule"]
for g in ("NR", "R", "LtR", "All"):
    s = d if g == "All" else d[d.response == g]
    L.append(f"{g} & {len(s)} & {q(s.rna_cells)} & {q(s.tcr_with_clonotype)} & {q(s.n_CD8)} & {s.ratio.median():.3f} & {s.TCR_per_T_cell.median():.3f} & {s.coverage.median():.2f}" + r"\\")
L += [r"\bottomrule", r"\end{tabularx}", r"\end{table}"]
open("tables/tab_cohort.tex", "w").write("\n".join(L) + "\n")
print("\n".join(L))
print("IQR all RNA", d.rna_cells.quantile([.25, .75]).tolist(), "n<200:", (d.rna_cells < 200).sum(),
      "ratio NR,R,LtR", d.groupby("response").ratio.median().round(3).to_dict())
