"""LaTeX tables for the real-data analyses completed so far (results_real/): P1 depth check, A0 confirmatory test,
P2 coverage-only control, unadjusted H4 and A2 tests. Writes tables/tab_real_P1.tex and tables/tab_real_P2.tex."""
import json
import pandas as pd

R = "results_real"
dd = pd.read_csv(f"{R}/full/P1_descriptor_depth_check.csv")
sens = json.load(open(f"{R}/amend_v5/A0_seed_sensitivity.json"))
a0 = {"pre": sens["prespecified_seed120_load_order"], "num": sens["seed120_numeric_order"],
      "aa": json.load(open(f"{R}/P1_A0_summary_P1-P29_cdr3s_aa.json"))["A0"],
      "p32": json.load(open(f"{R}/P1_A0_summary_P1-P32_clonotype_id.json"))["A0"]}
order = ["evenness (plug-in)", "Gini-Simpson (plug-in)", "top-clone fraction (plug-in)",
         "Shannon at C* (K1)", "Gini-Simpson unbiased (K1)", "dominance q=3 (K1)"]
L = [r"\begin{table}[H]",
     r"\caption{Real data, GSE290722 pre-treatment leukapheresis (29 labelled patients; no outcomes used). Drift: mean change after random TCR subsampling, in between-patient SD (three seeds, frozen pipeline). $\rho$: Spearman correlation with log TCR count. Bottom: confirmatory test A0 (absolute standardized Gini--Simpson change at 25\%, plug-in vs K1; one-sided Wilcoxon signed-rank). Its single subsample depends on the seed and on the order in which patients are processed; rows below the first are sensitivity analyses added after the pre-specified result.}\label{tab:real_p1}",
     r"\centering\footnotesize", r"\begin{tabular}{@{}lcccc@{}}", r"\toprule",
     r"Descriptor & Drift 25\% & Drift 10\% & $\rho$ (log TCR) & $p$\\", r"\midrule"]
for nm in order:
    g = dd[dd.descriptor == nm]
    d25 = g[(g.metric == "drift_SD") & (g.fraction == 0.25)].value.iloc[0]
    d10 = g[(g.metric == "drift_SD") & (g.fraction == 0.1)].value.iloc[0]
    sp = g[g.metric == "spearman_logTCR"].iloc[0]
    L.append(f"{nm} & ${d25:+.3f}$ & ${d10:+.3f}$ & ${sp.value:+.2f}$ & {sp.p:.3f}" + r"\\")
L += [r"\midrule", r"A0 test & \multicolumn{2}{c}{median change plug-in / K1} & $n$ & $p$\\"]
lab = {"pre": "Pre-specified (frozen loader order, seed 120)", "num": "Numeric patient order, seed 120",
       "aa": "Numeric order, amino-acid CDR3", "p32": "Numeric order, 32 patients"}
for k, v in a0.items():
    L.append(f"{lab[k]} & \\multicolumn{{2}}{{c}}{{{v['median_change_plugin']:.3f} / {v['median_change_K1']:.3f}}} & {v['n']} & {v['wilcoxon_p_one_sided']:.4f}" + r"\\")
q = sens["seeds_1000_1099"]
L.append(f"100 further seeds & \\multicolumn{{2}}{{c}}{{median $p$ {q['median_p']:.3f} (IQR {q['q25']:.3f}--{q['q75']:.3f})}} & 29 & {100*q['share_p_below_0.05']:.0f}\\% $<0.05$" + r"\\")
L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
open("tables/tab_real_P1.tex", "w").write("\n".join(L) + "\n")

bio = pd.read_csv(f"{R}/full/P6_biological_associations.csv")
a2 = pd.read_csv(f"{R}/amend_v5/A2_negative_controls.csv")
h5 = json.load(open(f"{R}/amend_v5/amendment_v5_summary.json"))["H5_two_factor_rule"]
L = [r"\begin{table}[H]",
     r"\caption{Real data, 29 labelled patients (13 LtR): pre-specified biological hypotheses (P6, H5) and technical negative-control exposures (A2). Adjusted log-odds ratio per SD from a logistic model with log RNA cells and TCR per T cell, stratified bootstrap 95\% interval; $q$: Benjamini--Hochberg within P6.}\label{tab:real_p2}",
     r"\centering\footnotesize\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{@{}lccccc@{}}", r"\toprule",
     r"Hypothesis & Median LtR & Median NR+R & $p$ (MW) & Adjusted log-OR [95\% CI] & $q$\\", r"\midrule"]
for _, r in bio.iterrows():
    L.append(f"{r.hypothesis} & {r.median_LtR:.3g} & {r.median_other:.3g} & {r.mannwhitney_p:.3f} & ${r.adj_logOR_perSD:+.2f}$ [{r.adj_lo:.2f}, {r.adj_hi:.2f}] & {r.BH_q:.2f}" + r"\\")
L.append(f"H5 two-factor rule met & {h5['table_meets_LtR_other'][0][0]}/13 & {h5['table_meets_LtR_other'][0][1]}/16 & {h5['fisher_p_one_sided']:.3f} & OR {h5['OR']:.2f} [{h5['OR_lo']:.2f}, {h5['OR_hi']:.1f}] & --" + r"\\")
L += [r"\midrule", r"Negative control (A2) & Median LtR & Median NR+R & $p$ (MW) & AUROC & \\", r"\midrule"]
for _, r in a2.iterrows():
    L.append(f"{r.control} & {r.median_LtR:.3g} & {r.median_other:.3g} & {r.mannwhitney_p:.3f} & {r.AUROC:.3f} &" + r"\\")
L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
open("tables/tab_real_P2.tex", "w").write("\n".join(L) + "\n")

# ---- main text Table 4
mm = pd.read_csv(f"{R}/full/main_metrics.csv").set_index("model")
rk = pd.read_csv(f"{R}/full/rskf_metrics_long.csv").groupby("model").AUROC.agg(["mean", "std"])
perm = json.load(open(f"{R}/full/permutation_summary.json"))
names = [("naive_plain(V3E-like)", "Naive, group-balanced (V3E-like)"), ("naive_v3f(V3F-like)", "V3F-like"),
         ("naive_k2", "Naive + K2"), ("k1_plain", "K1"), ("k1_k2(proposed)", "K1 + K2 (proposed)"),
         ("k1_k2simex", "K1 + K2 + SIMEX"), ("coverage_only", "Coverage only (TCR per RNA cell)"),
         ("coverage_only_Tcell", "Coverage only (TCR per T cell)"), ("single_CD8share", "Single feature: CD8 share"),
         ("single_CD8A_inCD8", "Single feature: CD8-specific \\textit{CD8A}")]
L = [r"\begin{table}[t]",
     f"\\caption{{Development cohort (GSE290722, 29 patients, 13 LtR): nested LOPO with 95\\% stratified bootstrap intervals (2,000 resamples), repeated stratified fourfold AUROC (20 repeats, mean (SD)) and calibration slope. Label-permutation test of K1+K2 (199 permutations of the full nested pipeline): $p={perm['p']:.3f}$. AP: average precision.}}\\label{{tab:real}}",
     r"\centering\footnotesize\setlength{\tabcolsep}{3pt}",
     r"\begin{tabularx}{\textwidth}{@{}X c c c c c@{}}", r"\toprule",
     r"Model & LOPO AUROC [95\% CI] & AP & Brier & Slope & Fourfold AUROC\\", r"\midrule"]
for k, lab in names:
    r = mm.loc[k]
    L.append(f"{lab} & {r.AUROC:.3f} [{r.AUROC_lo:.2f}, {r.AUROC_hi:.2f}] & {r.AP:.3f} & {r.Brier:.3f} & {r.cal_slope:.2f} & {rk.loc[k,'mean']:.3f} ({rk.loc[k,'std']:.3f})" + r"\\")
L += [r"\bottomrule", r"\end{tabularx}", r"\end{table}"]
open("tables/tab_real_main.tex", "w").write("\n".join(L) + "\n")

# ---- S18: coverage shift and label-free check on real data
sh = pd.read_csv(f"{R}/full/coverage_shift_metrics.csv").groupby(["model", "retained"])[["AUROC", "cal_slope"]].mean()
lf = pd.read_csv(f"{R}/full/labelfree_check.csv").set_index(["features", "retained"])
L = [r"\begin{table}[H]",
     r"\caption{Real coverage shift (P5): models trained on all training patients at full depth, held-out patients' RNA cells and TCR observations subsampled to 50\% or 25\% (three seeds), nested LOPO. Right: calibration slope of the plain models relative to full depth, observed and predicted without outcomes (least-squares slope of the K2 logit on the plain logit; Section 2.5).}\label{tab:real_shift}",
     r"\centering\footnotesize\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{@{}lcccccc@{}}", r"\toprule",
     r" & \multicolumn{3}{c}{AUROC at 100/50/25\%} & \multicolumn{3}{c}{Slope at 100/50/25\%}\\", r"\midrule"]
for k, lab in names[:6]:
    a = [mm.loc[k, "AUROC"], sh.loc[(k, 0.5), "AUROC"], sh.loc[(k, 0.25), "AUROC"]]
    b = [mm.loc[k, "cal_slope"], sh.loc[(k, 0.5), "cal_slope"], sh.loc[(k, 0.25), "cal_slope"]]
    L.append(f"{lab} & " + " & ".join(f"{v:.3f}" for v in a) + " & " + " & ".join(f"{v:.2f}" for v in b) + r"\\")
L += [r"\midrule", r"Relative slope (plain models) & \multicolumn{3}{c}{observed 50/25\%} & \multicolumn{3}{c}{predicted label-free 50/25\%}\\", r"\midrule"]
for f, lab in (("naive", "Naive descriptors"), ("k1", "K1 descriptors")):
    L.append(f"{lab} & \\multicolumn{{3}}{{c}}{{{lf.loc[(f,0.5),'observed_relative']:.2f} / {lf.loc[(f,0.25),'observed_relative']:.2f}}} & \\multicolumn{{3}}{{c}}{{{lf.loc[(f,0.5),'predicted_relative']:.2f} / {lf.loc[(f,0.25),'predicted_relative']:.2f}}}" + r"\\")
L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
open("tables/tab_real_shift.tex", "w").write("\n".join(L) + "\n")

# ---- bootstrap-variance calibration on real repertoires and exploratory TCR-only models
vc = pd.read_csv(f"{R}/real_bootstrap_variance_check.csv")
g = vc.groupby(["descriptor", "depth"]).ratio
L = [r"\begin{table}[H]",
     r"\caption{Real repertoires (GSE290722, 27 patients with $\ge100$ TCRs; 24 for the entropy, which needs coverage above $C^\ast$): ratio of the K2 bootstrap variance ($B=64$, mean of 20 samples) to the true sampling variance (300 independent samples of the same size drawn from the patient's observed clone frequencies). Median (IQR) over patients; 1 = calibrated.}\label{tab:real_var}",
     r"\centering\footnotesize", r"\begin{tabular}{@{}lcc@{}}", r"\toprule", r"Descriptor & Own depth & 25\% depth\\", r"\midrule"]
for nm in ["evenness (plug-in)", "Gini-Simpson (plug-in)", "top-clone fraction (plug-in)",
           "Shannon at C* (K1)", "Gini-Simpson unbiased (K1)", "dominance q=3 (K1)"]:
    cells = []
    for dep in ("own depth", "25%"):
        s = g.get_group((nm, dep))
        cells.append(f"{s.median():.2f} ({s.quantile(.25):.2f}--{s.quantile(.75):.2f})")
    L.append(f"{nm} & {cells[0]} & {cells[1]}" + r"\\")
L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
open("tables/tab_real_var.tex", "w").write("\n".join(L) + "\n")

tm = pd.read_csv(f"{R}/real_tcr_only_models.csv")
ex = json.load(open(f"{R}/real_tcr_extras_summary.json"))
L = [r"\begin{table}[H]",
     r"\caption{Exploratory TCR-only models (not pre-specified; 29 patients). Repeated stratified fourfold AUROC (20 repeats) is the primary estimate here, because LOPO gives degenerate AUROC (0.00) for models whose predictions stay near the training prevalence. Coverage shift: held-out repertoires subsampled to 25\% and 10\% (three seeds), LOPO. $\rho$: Spearman correlation of LOPO predictions with log TCR count. n.e.: not estimable (near-constant predictions).}\label{tab:real_tcr}",
     r"\centering\footnotesize\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{@{}lcccccc@{}}", r"\toprule",
     r"Model & Fourfold AUROC (SD) & \multicolumn{3}{c}{LOPO AUROC at 100/25/10\%} & Slope 100\% & $\rho$\\", r"\midrule"]
for lab in ("Plug-in TCR (plain)", "K1 TCR (plain)", "K1+K2 TCR"):
    t = tm[tm.model == lab].set_index("fraction")
    m, sd = ex["RSKF"][lab]
    L.append(f"{lab} & {m:.2f} ({sd:.2f}) & {t.loc[1.0,'AUROC']:.2f} & {t.loc[0.25,'AUROC']:.2f} & {t.loc[0.1,'AUROC']:.2f} & {(f"{t.loc[1.0,'cal_slope']:.2f}" if abs(t.loc[1.0,'cal_slope']) < 10 else "n.e.")} & ${t.loc[1.0,'spearman_pred_logTCR_full']:+.2f}$" + r"\\")
L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
open("tables/tab_real_tcr.tex", "w").write("\n".join(L) + "\n")
print("ok2")
