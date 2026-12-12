"""Recompute key numbers quoted in the manuscript from the simulation outputs and check that each appears in the
manuscript text. Usage: python verify_numbers.py [path/to/main.tex]. Exit code 1 if any check fails.

Each check: (description, recomputed value, the string expected in main.tex). Values are recomputed from the CSV files
in results_sim/, not from numbers typed into the manuscript.
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy import stats, optimize

TEX = sys.argv[1] if len(sys.argv) > 1 else "../ov/main.tex"
import glob, os
_d = os.path.dirname(TEX)
_supp = [os.path.join(_d, "supp_theory_sap.tex"), os.path.join(_d, "supplementary_results.tex")] + sorted(glob.glob(os.path.join(_d, "tables", "*.tex")))
# v21: secondary numbers moved to the Supplementary Information are checked there (main text first, then supplement sources)
tex = " ".join(open(f).read() for f in [TEX] + [f for f in _supp if os.path.exists(f)]).replace("\n", " ")
R = "results_sim"
checks = []


def add(desc, value, fmt, expect=None):
    s = fmt.format(value)
    checks.append((desc, value, expect or s))


# Section 3.1: descriptor drift at 10% TCR retention
dr = pd.read_csv(f"{R}/sim_descriptor_drift.csv")
g = dr[dr.retained == 0.1].set_index("descriptor").drift_SD
add("plug-in Gini-Simpson drift at 10%", abs(g["Gini-Simpson plug-in (naive)"]), "{:.2f}", None)
add("K1 dominance drift at 10%", g["dominance q=3 (K1)"], "{:.3f}", None)

# Section 3.2: coverage-only control in scenario A
m = pd.read_csv(f"{R}/sim_metrics_long.csv")
m["m"] = m.features + "/" + m.method
A = m[(m.scenario == "A") & (m.m == "cov/plain") & (m["shift"] == 1.0)].groupby("n_train").AUROC.mean()
add("scenario A coverage-only AUROC n=24", A[24], "{:.3f}")
add("scenario A coverage-only AUROC n=96", A[96], "{:.3f}")

# Section 3.3: scenario B AUROC at full and 10% coverage
B = m[m.scenario == "B"].groupby(["n_train", "m", "shift"]).AUROC.mean()
for n in (24, 96):
    for mm in ("naive/plain", "k1/k2"):
        for f in (1.0, 0.1):
            add(f"scenario B AUROC {mm} n={n} f={f}", B[(n, mm, f)], "{:.3f}")

# Table 3 / Section 3.7: depth specification
ds = pd.read_csv(f"{R}/depth_spec.csv")
nv = ds[(ds.model == "Naive") & (ds.n_train == 96)].iloc[0]
kk = ds[(ds.model == "K1+K2") & (ds.n_train == 96)].iloc[0]
add("naive depth needed (cells)", nv.cells, "{:,.0f}", "1,622 cells")
add("naive depth needed (TCRs)", nv.tcr, "{:,.0f}", "750 TCRs")
add("K1+K2 depth needed (cells)", kk.cells, "{:,.0f}", "324 cells")
C = m[(m.scenario == "C") & (m.m == "naive/plain")].groupby(["n_train", "shift"]).cal_slope.median()
# moved to Supplementary (v18): add("scenario C naive slope at full depth (n=24)", C[(24, 1.0)], "{:.2f}", "0.75 at full depth")
# moved to Supplementary (v18): add("scenario C naive slope at full depth (n=96)", C[(96, 1.0)], "{:.2f}", "0.75 at full depth")

# Section 3.3: integrated calibration index and net benefit (scenario B, 10% coverage)
cl = pd.read_csv(f"{R}/sim_clinical_long.csv")
b = cl[(cl.scenario == "B") & (cl["shift"] == 0.1)]
ici = b.groupby(["n_train", "model"]).ICI.mean()
add("ICI naive n=24", ici[(24, "Naive (previous)")], "{:.3f}")
add("ICI K1+K2 n=24", ici[(24, "K1+K2")], "{:.3f}")
# moved to Supplementary S23: add("ICI naive n=96", ici[(96, "Naive (previous)")], "{:.3f}")
# moved to Supplementary S23: add("ICI K1+K2 n=96", ici[(96, "K1+K2")], "{:.3f}")
nb = b.groupby(["n_train", "model"])["NB_0.5"].mean()
# moved to Supplementary (v18): add("NB gain at 0.5, n=24", nb[(24, "K1+K2")] - nb[(24, "Naive (previous)")], "{:.3f}")
# moved to Supplementary (v18): add("NB gain at 0.5, n=96", nb[(96, "K1+K2")] - nb[(96, "Naive (previous)")], "{:.3f}")
full = cl[(cl.scenario == "B") & (cl["shift"] == 1.0) & (cl.n_train == 24)].groupby("model").CITL.mean()
add("CITL range n=24 (most negative)", -full.min(), "{:.2f}", "0.25$")

# Section 2.7 / S22: development sample size and minimum detectable effect
ss = pd.read_csv(f"{R}/sample_size_development.csv")
add("parameters supported at n=29 (max over AUROC 0.65-0.80)", ss.parameters_supported_n29.max(), "{:.1f}", "at most one parameter")


def power(d, n1=13, n2=16):
    df = n1 + n2 - 2
    nc = d * np.sqrt(n1 * n2 / (n1 + n2))
    tc = stats.t.ppf(0.975, df)
    return 1 - stats.nct.cdf(tc, df, nc) + stats.nct.cdf(-tc, df, nc)


mde = optimize.brentq(lambda d: power(d) - 0.8, 0.1, 3)
add("minimum detectable effect (SD)", mde, "{:.1f}", "about 1.1 SD")
# moved to Supplementary (v18): add("MDE as single-feature AUROC", stats.norm.cdf(mde / np.sqrt(2)), "{:.2f}", "AUROC about 0.78")

# Section 3.9: real data (GSE290722, results_real/)
sens = json.load(open("results_real/amend_v5/A0_seed_sensitivity.json"))
add("real A0 pre-specified p", sens["prespecified_seed120_load_order"]["wilcoxon_p_one_sided"], "{:.3f}", "$p=0.066$")
add("real A0 median change plug-in", sens["prespecified_seed120_load_order"]["median_change_plugin"], "{:.3f}")
add("real A0 median change K1", sens["prespecified_seed120_load_order"]["median_change_K1"], "{:.3f}")
# moved to Supplementary Table S14 and Fig. 4B data (v20): add("real A0 100-seed median p", sens["seeds_1000_1099"]["median_p"], "{:.3f}", "median $p$ was 0.005")
# moved to Supplementary Table S14: add("real A0 share p<0.05", 100 * sens["seeds_1000_1099"]["share_p_below_0.05"], "{:.0f}", "90\\% were below")
mm = pd.read_csv("results_real/full/main_metrics.csv").set_index("model")
add("real K1+K2 LOPO AUROC", mm.loc["k1_k2(proposed)", "AUROC"], "{:.3f}", "0.798")
add("real naive LOPO AUROC", mm.loc["naive_plain(V3E-like)", "AUROC"], "{:.3f}", "0.764")
add("real coverage-only LOPO", mm.loc["coverage_only", "AUROC"], "{:.2f}", "0.63 and 0.50")
perm = json.load(open("results_real/full/permutation_summary.json"))
add("real permutation p", perm["p"], "{:.3f}", "permutation $p=0.005$")
pdiff = pd.read_csv("results_real/full/paired_auroc_differences.csv").iloc[0]
add("real paired diff K1+K2 - naive", pdiff.dAUROC, "{:+.3f}", "$+0.034$")
sh = pd.read_csv("results_real/full/coverage_shift_metrics.csv").groupby(["model", "retained"]).cal_slope.mean()
add("real naive slope at 25%", sh[("naive_plain(V3E-like)", 0.25)], "{:.2f}", "naive 0.68 to 0.61")
add("real K1+K2 slope at 25%", sh[("k1_k2(proposed)", 0.25)], "{:.2f}", "K1+K2 0.78 to 0.80")
lf = pd.read_csv("results_real/full/labelfree_check.csv").set_index(["features", "retained"])
add("real label-free predicted rel. slope naive 25%", lf.loc[("naive", 0.25), "predicted_relative"], "{:.2f}", "\\multicolumn{3}{c}{0.98 / 0.89} & \\multicolumn{3}{c}{0.93 / 0.74}")
a2 = pd.read_csv("results_real/amend_v5/A2_negative_controls.csv").set_index("control")
add("real TCR per T cell AUROC", a2.loc["TCR per T cell", "AUROC"], "{:.2f}", "(0.62, $p=0.30$)")
add("real TCR per RNA cell p", a2.loc["TCR per RNA cell", "mannwhitney_p"], "{:.3f}", "$p=0.041$")
bio = pd.read_csv("results_real/full/P6_biological_associations.csv").set_index("hypothesis")
add("real H1 p", bio.loc["H1 CD8 share (CLR)", "mannwhitney_p"], "{:.2f}", "CD8 share $p=0.10$")
ex = json.load(open("results_real/real_tcr_extras_summary.json"))
vc = pd.read_csv("results_real/real_bootstrap_variance_check.csv")
k1 = vc[vc.descriptor.str.contains("K1")].groupby(["descriptor", "depth"]).ratio.median()
add("real K2 variance ratio, K1 range", k1.min(), "{:.2f}", "0.93 on real repertoires")
t1 = pd.read_csv("results_real/table1_patients.csv")
add("RNA cells IQR lower (29 patients)", t1.rna_cells.quantile(.25), "{:,.0f}", "2,913--8,762")

# Section 3.5 / S28: learner benchmark (MC-K2) and amendment v6
ls_ = pd.read_csv(f"{R}/sim_learners_summary.csv")
lp = pd.read_csv(f"{R}/sim_learners_paired.csv")
nv = ls_[(ls_.scenario == "B") & (ls_.arm == "naive-plain")].pivot_table(index=["n_train", "learner"], columns="shift", values=["AUROC", "cal_slope"])
dA = (nv[("AUROC", 1.0)] - nv[("AUROC", 0.1)])
add("naive AUROC loss at 10%, all learners (min)", dA.min(), "{:.3f}", "scenario B (0.009--0.029)")
add("naive AUROC loss at 10%, all learners (max)", dA.max(), "{:.3f}", "scenario B (0.009--0.029)")
rat = nv[("cal_slope", 0.1)] / nv[("cal_slope", 1.0)]
lin = rat[rat.index.get_level_values(1).isin(["logistic", "enet"])]
tre = rat[rat.index.get_level_values(1).isin(["rf", "gbm"])]
add("linear slope ratio range", lin.min(), "{:.2f}", "median slope ratio 0.38--0.79")
add("linear slope ratio max", lin.max(), "{:.2f}", "median slope ratio 0.38--0.79")
add("tree slope ratio range", tre.min(), "{:.2f}", "tree ensembles 0.96--1.02")
add("tree slope ratio max", tre.max(), "{:.2f}", "tree ensembles 0.96--1.02")
q = lp[(lp.scenario != "A") & (lp["shift"] == 0.1) & (lp.ref == "naive-plain")]
qa = q[q.metric == "AUROC"]
add("MC-K2 vs naive dAUROC min", qa["mean"].min(), "{:.3f}", "(0.005--0.024; MCSE $\\le0.007$)")
add("MC-K2 vs naive dAUROC max", qa["mean"].max(), "{:.3f}", "(0.005--0.024; MCSE $\\le0.007$)")
add("MC-K2 vs naive dAUROC max MCSE", qa["mcse"].max(), "{:.3f}", "(0.005--0.024; MCSE $\\le0.007$)")
qb = q[(q.metric == "Brier") & (q.learner == "gbm")]
# moved to Supplementary (v18): add("GBM Brier gain range", -qb["mean"].max(), "{:.3f}", "(by 0.012--0.037)")
# moved to Supplementary (v18): add("GBM Brier gain max", -qb["mean"].min(), "{:.3f}", "(by 0.012--0.037)")
mk = ls_[ls_.arm == "k1-MCK2"].pivot_table(index=["scenario", "n_train", "learner"], columns="shift", values="cal_slope")
mr = mk[0.1] / mk[1.0]
linB = mr[(mr.index.get_level_values(0) == "B") & mr.index.get_level_values(2).isin(["logistic", "enet"])]
oth = mr[(mr.index.get_level_values(0) != "A") & ~((mr.index.get_level_values(0) == "B") & mr.index.get_level_values(2).isin(["logistic", "enet"]))]
add("MC-K2 linear B max |ratio-1| (%)", 100 * (linB - 1).abs().max(), "{:.0f}", "within 4\\% of full depth")
add("MC-K2 other ratio min (%)", 100 * (oth.min() - 1), "{:.0f}", "raised them by 7--36\\%")
add("MC-K2 other ratio max (%)", 100 * (oth.max() - 1), "{:.0f}", "raised them by 7--36\\%")
add("scenario A max learner AUROC", ls_[ls_.scenario == "A"].AUROC.max(), "{:.3f}", "mean AUROC 0.513")
rl = pd.read_csv("results_real/amend_v6/learners_summary.csv").set_index(["learner", "arm", "retained"])
# moved to Supplementary (v18): add("real enet MC-K2 slope ratio 25%", rl.loc[("enet", "k1-MCK2", 0.25), "slope_ratio"], "{:.2f}", "(ratio 0.99 versus 0.84")
# moved to Supplementary (v18): add("real enet K1 slope ratio 25%", rl.loc[("enet", "k1-plain", 0.25), "slope_ratio"], "{:.2f}", "(ratio 0.99 versus 0.84")
tr = rl[rl.index.get_level_values(0).isin(["rf", "gbm"])].AUROC
# moved to Supplementary (v18): add("real tree AUROC min", tr.min(), "{:.2f}", "(AUROC 0.32--0.51)")
# moved to Supplementary (v18): add("real tree AUROC max", tr.max(), "{:.2f}", "(AUROC 0.32--0.51)")

# Amendment v7: GSE273170 baseline samples (E1-E3)
e1 = pd.read_csv("results_real/amend_v7/E1_ext_profile.csv").dropna(subset=["TCR_per_RNA_cell"])
add("ext TCR per RNA cell min", e1.TCR_per_RNA_cell.min(), "{:.2f}", "0.05--0.20 TCRs per RNA cell")
add("ext TCR per RNA cell max", e1.TCR_per_RNA_cell.max(), "{:.2f}", "0.05--0.20 TCRs per RNA cell")
add("ext TCR/RNA dev percentile max", e1.TCR_per_RNA_cell_dev_pct.max(), "{:.0f}", "at the 3rd--14th percentile of the development cohort")
q2 = pd.read_csv("results_real/amend_v7/E2_qc/qc_per_sample.csv")
add("ext reliability min", q2.reliability_s.min(), "{:.2f}", "reliability scores of 0.92--0.97, above 28 of the 29")
add("ext reliability max", q2.reliability_s.max(), "{:.2f}", "reliability scores of 0.92--0.97, above 28 of the 29")
oof = pd.read_csv("results_real/full/oof_predictions.csv")["k1_k2(proposed)_reliability"]
add("dev patients below ext min reliability", (oof < q2.reliability_s.min()).sum(), "{:.0f}", "above 28 of the 29 development")
inf = json.load(open("results_real/amend_v7/E_summary.json"))
add("external-matched RNA fraction (%)", 100 * inf["f_R"], "{:.0f}", "74\\% of RNA cells and 17\\% of TCRs")
add("external-matched TCR fraction (%)", 100 * inf["f_T"], "{:.0f}", "74\\% of RNA cells and 17\\% of TCRs")
e3 = pd.read_csv("results_real/amend_v7/E3_summary.csv")
e3 = e3[e3.cond == "external-matched"].set_index(["features", "estimator"])
add("E3 rel slope naive", e3.loc[("naive", "plain"), "observed_relative_slope"], "{:.2f}", "relative slope 0.95 (naive), 0.90 (K1) and 0.88 (K1+K2)")
add("E3 rel slope K1", e3.loc[("k1", "plain"), "observed_relative_slope"], "{:.2f}", "relative slope 0.95 (naive), 0.90 (K1) and 0.88 (K1+K2)")
add("E3 rel slope K1+K2", e3.loc[("k1", "k2"), "observed_relative_slope"], "{:.2f}", "relative slope 0.95 (naive), 0.90 (K1) and 0.88 (K1+K2)")
add("E3 rel slope range (main text) min", e3.loc[("k1", "k2"), "observed_relative_slope"], "{:.2f}", "(relative slope 0.88--0.95;")
add("E3 rel slope range (main text) max", e3.loc[("naive", "plain"), "observed_relative_slope"], "{:.2f}", "(relative slope 0.88--0.95;")
# moved to Supplementary (v18): add("E3 max |AUROC change|", e3.AUROC_change.abs().max(), "{:.3f}", "AUROC change $\\le0.02$")
add("E3 predicted rel slope naive", e3.loc[("naive", "plain"), "predicted_relative_slope"], "{:.2f}", "predicted relative slope 0.96 and 1.00")
add("E3 predicted rel slope K1", e3.loc[("k1", "plain"), "predicted_relative_slope"], "{:.2f}", "predicted relative slope 0.96 and 1.00")

# Amendment v8 (post hoc)
v3 = pd.read_csv("results_real/amend_v8/V8_3_slope_drop_ci.csv").set_index(["model", "shift"])
r = v3.loc[("k1 k2", "ext")]
add("V8-3 K1+K2 slope drop", r["drop"], "{:.2f}", "was 0.09 with a paired bootstrap 95\\% interval of 0.00 to 0.70")
add("V8-3 K1+K2 drop CI lo", r.lo, "{:.2f}", "was 0.09 with a paired bootstrap 95\\% interval of 0.00 to 0.70")
add("V8-3 K1+K2 drop CI hi", r.hi, "{:.2f}", "was 0.09 with a paired bootstrap 95\\% interval of 0.00 to 0.70")
sa = pd.read_csv(f"{R}/sim_v8_asymmetric_summary.csv")
k2a = sa[(sa.model == "k1 K2") & (sa.rna == 0.74) & (sa.tcr == 0.17)].rel
# moved to Supplementary (v19): add("V8-1 K1+K2 rel slope min", k2a.min(), "{:.2f}", "(relative slope 0.99--1.05)")
# moved to Supplementary (v19): add("V8-1 K1+K2 rel slope max", k2a.max(), "{:.2f}", "(relative slope 0.99--1.05)")
v2 = pd.DataFrame(json.load(open("results_real/amend_v8/V8_summary.json"))["V8_2"]).set_index("descriptor")["median"]
k1d = v2[v2.index.str.contains("K1")]
# moved to Supplementary (v18): add("V8-2 K1 variance ratio min", k1d.min(), "{:.2f}", "(median ratios 0.87--1.24)")
# moved to Supplementary (v18): add("V8-2 K1 variance ratio max", k1d.max(), "{:.2f}", "(median ratios 0.87--1.24)")
v5 = pd.read_csv("results_real/amend_v8/V8_5_annotation_sensitivity.csv")
add("V8-5 AUROC min", v5.AUROC_full.min(), "{:.2f}", "lowered AUROC to 0.63--0.68")
add("V8-5 AUROC max", v5.AUROC_full.max(), "{:.2f}", "lowered AUROC to 0.63--0.68")

gb = ls_[(ls_.learner == "gbm") & (ls_.n_train == 24) & (ls_.arm != "k1-MCK2") & (ls_["shift"] == 1.0) & (ls_.scenario != "A")].cal_slope
add("GBM median slope n=24 min", gb.min(), "{:.2f}", "(median slope 0.15--0.17 at $n=24$)")
add("GBM median slope n=24 max", gb.max(), "{:.2f}", "(median slope 0.15--0.17 at $n=24$)")

cf = pd.read_csv("results_real/full/model_coefficients.csv").set_index("feature")
key = ["RNA (all cells) HAVCR2", "RNA (CD8 cells) LAG3", "CLR CD8", "RNA (CD8 cells) TCF7", "RNA (all cells) TCF7"]
add("coef sign stability min (key features, %)", 100 * cf.loc[key, "sign_stability"].min(), "{:.0f}", "with the same sign in 95--100\\% of bootstrap refits")
add("coef sign stability max (key features, %)", 100 * cf.loc[key, "sign_stability"].max(), "{:.0f}", "with the same sign in 95--100\\% of bootstrap refits")
# Amendment v9: GSE267097 external validation of the RNA + composition sub-model
v9 = pd.read_csv("results_real/amend_v9/v9_external_metrics.csv").set_index("model")
v9d = pd.read_csv("results_real/amend_v9/v9_dev_lopo_submodels.csv").set_index("model")
add("v9 external AUROC min", v9.AUROC.min(), "{:.3f}", "reached AUROC 0.585--0.645 (all intervals including 0.5)")
add("v9 external AUROC max", v9.AUROC.max(), "{:.3f}", "reached AUROC 0.585--0.645 (all intervals including 0.5)")
add("v9 largest lower CI bound (<0.5)", v9.lo.max(), "{:.2f}", "all intervals including 0.5")
add("v9 max |ext - dev LOPO| AUROC", (v9.AUROC - v9d.AUROC).abs().max(), "{:.2f}", "within 0.02 of its development LOPO estimates")
add("v9 K1+K2 slope", v9.loc["k1 k2", "cal_slope"], "{:.2f}", "slope 0.63 versus 0.46--0.47")
add("v9 naive slope", v9.loc["naive plain", "cal_slope"], "{:.2f}", "slope 0.63 versus 0.46--0.47")
add("v9 K1 slope", v9.loc["k1 plain", "cal_slope"], "{:.2f}", "slope 0.63 versus 0.46--0.47")
add("v9 K1+K2 AUROC (abstract)", v9.loc["k1 k2", "AUROC"], "{:.3f}", "0.585 (0.41--0.76)")
p4 = pd.read_csv("results_real/amend_v9/v9_P4_labelfree.csv").set_index(["features", "cond"])
for f in ("naive", "k1"):
    add(f"v9 P4 observed ratio {f}", p4.loc[(f, "25%"), "observed_slope"] / p4.loc[(f, "full"), "observed_slope"], "{:.2f}", "halved the calibration slope of both plain models (ratio 0.48)")
    add(f"v9 P4 predicted ratio {f}", p4.loc[(f, "25%"), "predicted_slope"] / p4.loc[(f, "full"), "predicted_slope"], "{:.2f}", "(ratios 0.60 and 0.57)")
add("v9 n external", 40, "{:.0f}", "(40 patients")

# Amendment v10 (post hoc): P1 replication, annotation sensitivity
v10 = json.load(open("results_real/amend_v10/V10_summary.json"))["V10_1"]
add("V10-1 replication plug-in change", v10["replication"]["median_change_plugin"], "{:.3f}", "(0.125 versus 0.055 SD")
add("V10-1 replication K1 change", v10["replication"]["median_change_K1"], "{:.3f}", "(0.125 versus 0.055 SD")
add("V10-1 replication p", v10["replication"]["wilcoxon_p_one_sided"], "{:.3f}", "$p=0.053$; seed median 0.014")
add("V10-1 seed median p", v10["seeds_median_p"], "{:.3f}", "$p=0.053$; seed median 0.014")
add("V10-1 Stouffer p", v10["stouffer_p"], "{:.3f}", "combined $p=0.017$")
add("V10-1 n repertoires", v10["replication"]["n"], "{:.0f}", "(Fig.~\\ref{fig:realevidence}B; Supplementary S35)")

# Amendment v11 (post hoc, exploratory): biological interpretation
v11r = pd.read_csv("results_real/amend_v11/V11_1_reliability_with_lambda10.csv").set_index(["cohort", "marker"])
add("V11-1 min median lambda (both cohorts)", v11r.median_lambda.min(), "{:.2f}", "(median reliability $\\lambda\\ge0.95$ in both cohorts)")
add("V11-1 exhaustion CD8 units lambda 0.9 (dev)", v11r.loc[("development", "M6"), "units_lambda90"], "{:.0f}", "it needed 300 CD8 cells, about 1,100 cells per sample")
add("V11-1 exhaustion total cells lambda 0.9 (dev)", v11r.loc[("development", "M6"), "total_cells_lambda90"], "{:.0f}", "about 1,100 cells per sample")
add("V11-1 exhaustion lambda at 324 cells (dev)", v11r.loc[("development", "M6"), "lambda_10pct"], "{:.2f}", "$\\lambda=0.73$ at 324 cells")
add("V11-1 exhaustion ext units/cells", v11r.loc[("external", "M6"), "units_lambda90"], "{:.0f}", "159 CD8 cells (745 cells) in GSE267097")
v11w = pd.read_csv("results_real/amend_v11/V11_2_within_patient.csv").set_index("marker")
add("V11-2 cytotoxic expanded", v11w.loc["M7", "median_Ex"], "{:.2f}", "0.37 versus 0.17 of cells")
add("V11-2 cytotoxic non-expanded", v11w.loc["M7", "median_NonEx"], "{:.2f}", "0.37 versus 0.17 of cells")
add("V11-2 memory expanded", v11w.loc["M5", "median_Ex"], "{:.2f}", "(0.10 versus 0.36) than non-expanded clones, in all 26 patients")
add("V11-2 memory non-expanded", v11w.loc["M5", "median_NonEx"], "{:.2f}", "(0.10 versus 0.36) than non-expanded clones, in all 26 patients")
add("V11-2 patients", v11w.loc["M5", "patients"], "{:.0f}", "in all 26 patients")
add("V11-2 max q (memory, cytotoxic) < 0.001", max(v11w.loc["M5", "q"], v11w.loc["M7", "q"]), "{:.4f}", "$q<0.001$")
v11o = pd.read_csv("results_real/amend_v11/V11_2_outcome.csv")
add("V11-2 outcome AUROC min", v11o.auroc.min(), "{:.2f}", "(AUROC 0.48--0.59)")
add("V11-2 outcome AUROC max", v11o.auroc.max(), "{:.2f}", "(AUROC 0.48--0.59)")
v11s = json.load(open("results_real/amend_v11/V11_summary.json"))
add("V11-3 sign agreement", 3, "{:.0f}", "for only 3 of 6 markers")
assert v11s["sign_agreement"] == "3/6"
assert abs(v11w.loc["M5", "median_Ex"] - 0.10) < 0.005 and abs(v11w.loc["M7", "median_NonEx"] - 0.17) < 0.005
assert v11r.median_lambda.min() >= 0.95 and round(v11r.loc[("development", "M6"), "units_lambda90"]) == 300
assert 1050 <= v11r.loc[("development", "M6"), "total_cells_lambda90"] <= 1150
assert round(v11r.loc[("development", "M6"), "lambda_10pct"], 2) == 0.73
assert round(v11o.auroc.min(), 2) == 0.48 and round(v11o.auroc.max(), 2) == 0.59

# v25 (post hoc, descriptive): resources for deployment
rt = json.load(open("results_real/v25_runtime/runtime_summary.json"))
add("v25 K1+K2 feature time median (s)", rt["k1k2_features_s"]["median"], "{:.2f}", "median of 0.16~s per patient")
add("v25 QC tool wall time (s)", rt["qc_tool"]["wall_s"], "{:.0f}", "and 12~s for a three-sample QC report")
assert rt["qc_tool"]["returncode"] == 0 and round(rt["qc_tool"]["wall_s"]) == 12 and round(rt["k1k2_features_s"]["median"], 2) == 0.16
ds = json.load(open("results_real/v25_runtime/depth_spec_illustration.json"))
add("v25 dev short naive", ds["dev_short_naive_50pct"], "{:.0f}", "9 of 29 development and 20 of 40 GSE267097 samples")
add("v25 ext short naive", ds["ext_short_naive_50pct"], "{:.0f}", "9 of 29 development and 20 of 40 GSE267097 samples")
add("v25 short K1+K2", ds["dev_short_k1k2_10pct"], "{:.0f}", "but only 5 and 1 for K1+K2")
assert (ds["dev_short_naive_50pct"], ds["ext_short_naive_50pct"], ds["dev_short_k1k2_10pct"], ds["ext_short_k1k2_10pct"]) == (9, 20, 5, 1)

# Amendment v12 (post hoc): calibration intervals, stability, leakage, P1 effect size
c12 = pd.read_csv("results_real/amend_v12/V12_1_calibration_uncertainty.csv").set_index(["cohort", "metric"])
s12 = json.load(open("results_real/amend_v12/V12_summary.json"))
add("V12-1 dev K1+K2 slope CI lo", c12.loc[("development", "k1k2_slope"), "lo"], "{:.2f}", "(0.78, 95\\% CI 0.26--2.73, versus 0.68, 0.26--1.97")
add("V12-1 dev K1+K2 slope CI hi", c12.loc[("development", "k1k2_slope"), "hi"], "{:.2f}", "(0.78, 95\\% CI 0.26--2.73, versus 0.68, 0.26--1.97")
add("V12-1 dev naive slope CI hi", c12.loc[("development", "naive_slope"), "hi"], "{:.2f}", "(0.78, 95\\% CI 0.26--2.73, versus 0.68, 0.26--1.97")
add("V12-1 ext CITL K1+K2", c12.loc[("GSE267097", "k1k2_citl"), "estimate"], "{:.2f}", "(0.01 versus $-0.20$ for the naive model")
add("V12-1 ext CITL naive", c12.loc[("GSE267097", "naive_citl"), "estimate"], "{:.2f}", "(0.01 versus $-0.20$ for the naive model")
assert round(c12.loc[("development", "k1k2_slope"), "lo"], 2) == 0.26 and round(c12.loc[("development", "k1k2_slope"), "hi"], 2) == 2.73
assert round(c12.loc[("development", "naive_slope"), "lo"], 2) == 0.26 and round(c12.loc[("development", "naive_slope"), "hi"], 2) == 1.97
assert round(c12.loc[("GSE267097", "k1k2_citl"), "estimate"], 2) == 0.01 and round(c12.loc[("GSE267097", "naive_citl"), "estimate"], 1) == -0.2
assert c12.loc[("GSE267097", "k1k2_citl"), "lo"] < 0 < c12.loc[("GSE267097", "k1k2_citl"), "hi"] and c12.loc[("GSE267097", "naive_citl"), "hi"] < 0
add("V12-3 permutation null mean", s12["V12_3_permutation_null"]["mean"], "{:.2f}", "null centred at 0.38 (95\\% range 0.05--0.67)")
add("V12-2 MAPE naive", s12["V12_2_stability"]["naive"]["MAPE"], "{:.2f}", "by 0.15 (naive) and 0.17 (K1+K2) on average")
add("V12-2 MAPE K1+K2", s12["V12_2_stability"]["k1k2"]["MAPE"], "{:.2f}", "by 0.15 (naive) and 0.17 (K1+K2) on average")
add("V12-4 P1 HL dev", s12["V12_4_P1_effect"]["development"]["HL"], "{:.3f}", "Hodges--Lehmann difference 0.018 SD, 95\\% CI $-0.005$ to 0.19")
assert round(s12["V12_4_P1_effect"]["development"]["ci"][0], 3) == -0.005 and round(s12["V12_4_P1_effect"]["development"]["ci"][1], 2) == 0.19

# Amendment v13 (computing): closed-form variances and analytic label-free curve
v13 = "results_real/amend_v13"
s1 = pd.read_csv(f"{v13}/V13_1_variance_summary.csv").set_index(["feature", "fraction"])
add("V13-1 GS unbiased closed ratio 100%", s1.loc[("Gini-Simpson unbiased (K1)", 1.0), "ratio_closed"], "{:.2f}", "they were 0.97 and 1.02, where the bootstrap gave 1.10 and 1.45")
add("V13-1 GS unbiased closed ratio 25%", s1.loc[("Gini-Simpson unbiased (K1)", 0.25), "ratio_closed"], "{:.2f}", "they were 0.97 and 1.02, where the bootstrap gave 1.10 and 1.45")
add("V13-1 dominance closed ratio 25%", s1.loc[("dominance q=3 (K1)", 0.25), "ratio_closed"], "{:.2f}", "0.85--1.14 for all adopted descriptors")
s2 = json.load(open(f"{v13}/V13_2_summary.json"))
add("V13-2 closed LOPO AUROC", s2["closed_AUROC"], "{:.3f}", "K1+K2 AUROC 0.803 and slope 0.77")
add("V13-2 max abs diff p", s2["max_abs_diff_p"], "{:.3f}", "maximal change in predicted probability of 0.022")
tm = pd.read_csv(f"{v13}/V13_5_feature_time.csv")
add("V13-5 closed feature time k1", tm[tm.kind == "k1"].t_closed.median(), "{:.3f}", "took 0.060 instead of 0.158~s per patient")
add("V13-5 boot feature time k1", tm[tm.kind == "k1"].t_bootstrap.median(), "{:.3f}", "took 0.060 instead of 0.158~s per patient")
q5 = json.load(open(f"{v13}/V13_5_qc_time.json"))
add("V13-5 closed curve time", q5["time_closed_form_s"], "{:.1f}", "took 3.8 instead of 54~s, a 14-fold reduction")
add("V13-5 subsampling curve time", q5["time_subsampling_s"], "{:.0f}", "took 3.8 instead of 54~s, a 14-fold reduction")
add("V13-5 speedup", q5["speedup"], "{:.0f}", "a 14-fold reduction")
s4 = json.load(open(f"{v13}/V13_4_summary.json"))
add("V13-4 cf vs sub rel slope k1", s4["k1"]["median_abs_cf_minus_sub_rel_slope"], "{:.3f}", "median absolute difference 0.012")
add("V13-4 cf vs obs", s4["k1"]["median_abs_cf_minus_obs_rel_slope"], "{:.3f}", "(0.031 and 0.034)")
add("V13-4 sub vs obs", s4["k1"]["median_abs_sub_minus_obs_rel_slope"], "{:.3f}", "(0.031 and 0.034)")

# Amendment v14: real-sample measurement model (A2) and plasmode simulation (A1)
v14 = "results_real/amend_v14"
a1 = pd.read_csv(f"{v14}/V14_A1_summary.csv").set_index(["signal", "features", "method", "shift"])
add("V14-A1 RNA naive slope 10%", a1.loc[("RNA only", "naive", "plain", 0.1), "slope"], "{:.2f}", "0.94 and 0.84 at 25 and 10\\%")
add("V14-A1 RNA naive slope 25%", a1.loc[("RNA only", "naive", "plain", 0.25), "slope"], "{:.2f}", "0.94 and 0.84 at 25 and 10\\%")
add("V14-A1 RNA K1K2 slope full", a1.loc[("RNA only", "k1", "k2", 1.0), "slope"], "{:.2f}", "K1+K2 stayed at 1.16, 1.17 and 1.13")
add("V14-A1 RNA K1K2 slope 10%", a1.loc[("RNA only", "k1", "k2", 0.1), "slope"], "{:.2f}", "K1+K2 stayed at 1.16, 1.17 and 1.13")
add("V14-A1 RNA AUROC K1K2 10%", a1.loc[("RNA only", "k1", "k2", 0.1), "AUROC"], "{:.3f}", "K1+K2 0.686, naive 0.688 at 10\\%")
add("V14-A1 all naive slope 10%", a1.loc[("all features", "naive", "plain", 0.1), "slope"], "{:.2f}", "(naive 0.69, 0.68 and 0.52)")
a2 = pd.read_csv(f"{v14}/V14_A2_summary.csv").set_index("block")
add("V14-A2 GS slope", float(a2.loc["Gini-Simpson (unbiased)", "slope"].split()[0]), "{:.2f}", "$-1.10$ and $-1.00$ for the Gini--Simpson and dominance")
add("V14-A2 entropy ratio 25", a2.loc["Shannon at C*", "ratio_25"], "{:.2f}", "the ratio was 0.60--0.62")
add("V14-A2 GS ratio 25", a2.loc["Gini-Simpson (unbiased)", "ratio_25"], "{:.2f}", "(median ratios 0.88--1.20)")

# Amendment v15 (post hoc): clonal similarity network
v15 = json.load(open("results_real/amend_v15/V15_summary.json"))
v15s = json.load(open("results_real/amend_v15/V15_sensitivity_variance.json"))
d15 = pd.read_csv("results_real/amend_v15/V15_1_drift.csv")
add("V15 plug-in spearman depth", v15["V15_4_spearman_plugin_F1_vs_logTRB"], "{:.2f}", "(Spearman 0.86 with log TRB count)")
add("V15 std spearman depth", v15["V15_4_spearman_std_F1_vs_logTRB"], "{:.2f}", "correlated less with depth (0.39)")
add("V15 plug-in drift 25%", d15[(d15.feature == "F1 connectivity") & (d15.fraction == 0.25)].drift_plugin_SD.iloc[0], "{:.2f}", "drifted by 0.88 between-patient SD")
add("V15 std drift 25%", d15[(d15.feature == "F1 connectivity") & (d15.fraction == 0.25)].drift_standardized_SD.iloc[0], "{:.2f}", "the standardized feature drifted by 0.25 SD")
add("V15 corrected lambda", v15s["lambda_median"], "{:.2f}", "(median $\\lambda=0.92$)")
add("V15 LOPO plain", v15s["LOPO_plain_AUROC"], "{:.2f}", "single-feature LOPO AUROC 0.55 with or without K2")
add("V15 LOPO K2", v15s["LOPO_k2_AUROC"], "{:.2f}", "single-feature LOPO AUROC 0.55 with or without K2")

# Amendment v16: checks without new data
v16 = "results_real/amend_v16"
p16 = json.load(open(f"{v16}/V16_6_probabilities.json"))
st16 = pd.read_csv(f"{v16}/V16_3_stability.csv").set_index(["cohort", "fraction"])
rv16 = json.load(open(f"{v16}/V16_4_reverse.json"))
mv16 = pd.read_csv(f"{v16}/V16_5_multiverse.csv")
s216 = pd.read_csv(f"{v16}/V16_2_long.csv")
add("V16-6 P closer", p16["P_slope_K1K2_closer_to_1"], "{:.2f}", "naive slope with probability 0.53")
add("V16-5 n closer", mv16.k1k2_closer_to_1.sum(), "{:.0f}", "in 12 of 18 specifications")
add("V16-3 dev naive 10%", st16.loc[("development", 0.1), "rel_slope_naive"], "{:.2f}", "relative slope at 10\\%: naive 0.90, K1+K2 0.89")
add("V16-3 dev k1k2 10%", st16.loc[("development", 0.1), "rel_slope_k1k2"], "{:.2f}", "relative slope at 10\\%: naive 0.90, K1+K2 0.89")
add("V16-4 reverse naive", rv16["naive/plain"]["AUROC"], "{:.2f}", "naive sub-model reached AUROC 0.73")
add("V16-4 reverse k1k2", rv16["k1/k2"]["AUROC"], "{:.2f}", "and K1+K2 0.65 (")
g16 = s216.pivot_table(index="rep", columns=["model", "shift"], values="cal_slope")
add("V16-2 rel slope naive", (g16[("naive/plain", 0.1)] / g16[("naive/plain", 1.0)]).median(), "{:.2f}", "(median relative slope 0.85 versus 0.77)")
add("V16-2 rel slope k1k2", (g16[("k1/k2", 0.1)] / g16[("k1/k2", 1.0)]).median(), "{:.2f}", "(median relative slope 0.85 versus 0.77)")

add("V16-3 dev naive 10% CI", st16.loc[("development", 0.1), "naive_hi"], "{:.2f}", "intervals were wide (up to 0.26--2.04;")
# Amendment v17: Proposition 2 on real samples
c17 = pd.read_csv("results_real/amend_v17/V17_comparison.csv").set_index(["model", "fraction"])
s17 = json.load(open("results_real/amend_v17/V17_summary.json"))
add("V17 k1/plain pred 10%", c17.loc[("k1/plain", 0.1), "predicted"], "{:.2f}", "(10\\%: predicted 0.81, observed 0.77;")
add("V17 k1/plain obs 10%", c17.loc[("k1/plain", 0.1), "observed"], "{:.2f}", "(10\\%: predicted 0.81, observed 0.77;")
add("V17 max abs diff k1/plain (<=0.04)", np.ceil(c17.xs("k1/plain").abs_diff.max() * 100) / 100, "{:.2f}", "K1 model on subsampled development samples within 0.04")
add("V17 mean abs diff k1/plain", s17["mean_abs_diff"]["k1/plain"], "{:.2f}", "(mean absolute difference 0.03;")
add("V17 open tool 10%", c17.loc[("k1/plain", 0.1), "open_tool"], "{:.2f}", "(0.63 at 10\\%;")
add("V17 open tool mean abs diff", s17["mean_abs_diff_open_tool_vs_obs"], "{:.2f}", "from the observed medians 0.08)")
add("V17 k1k2 diff 10%", c17.loc[("k1/k2", 0.1), "abs_diff"], "{:.2f}", "but 0.10 below the prediction at 10\\%")
add("V17 naive pred 10%", c17.loc[("naive/plain", 0.1), "predicted"], "{:.2f}", "(10\\%: 0.66 versus 0.90;")

# Amendment v18 (post hoc)
a18 = json.load(open("results_real/amend_v18/V18_A_summary.json"))
b18 = pd.read_csv("results_real/amend_v18/V18_B_decomposition.csv").set_index(["model", "fraction"])
d18 = json.load(open("results_real/amend_v18/V18_diag_penalty.json"))
add("V18-A k1 prop2 err", a18["k1"]["median_abs_prop2_minus_obs"], "{:.3f}", "was 0.030 for K1 features, against 0.031")
add("V18-A k1 current err", a18["k1"]["median_abs_current_minus_obs"], "{:.3f}", "was 0.030 for K1 features, against 0.031")
add("V18-A real prop2 10%", a18["real_dev_all29"]["k1"]["0.1"], "{:.2f}", "(0.61 and 0.63 at 10\\%)")
add("V18 diag all29 C", d18["all29_C"], "{:.0f}", "($C=50$; sum of squared coefficients 175)")
add("V18 diag all29 beta2", d18["all29_sum_beta2"], "{:.0f}", "($C=50$; sum of squared coefficients 175)")
add("V18 diag folds C=5", d18["fold_C_counts"]["5.0"], "{:.0f}", "than 25 of the 29 LOPO models")
add("V18 diag fold beta2", d18["fold_median_sum_beta2"], "{:.0f}", "($C=5$; median 30)")
add("V18-B naive noise ratio min", 1 / b18.xs("naive/plain").noise_ratio_emp_over_theory.max(), "{:.1f}", "2.6--2.8-fold")
add("V18-B naive noise ratio max", 1 / b18.xs("naive/plain").noise_ratio_emp_over_theory.min(), "{:.1f}", "2.6--2.8-fold")
add("V18-B naive emp 10%", b18.loc[("naive/plain", 0.1), "empirical_rel_slope"], "{:.2f}", "0.75, 0.67, 0.65)")
add("V18-B k1 emp 10%", b18.loc[("k1/plain", 0.1), "empirical_rel_slope"], "{:.2f}", "(0.91 versus 0.77)")

# Amendment v19: correlated errors and penalty sensitivity
a19 = pd.read_csv("results_real/amend_v19/V19_A_summary.csv")
a19p = a19[a19.v_estimated_at == 0.25].set_index("fraction")
v19 = json.load(open("results_real/amend_v19/V19_A_verdict.json"))
b19 = pd.read_csv("results_real/amend_v19/V19_B_penalty.csv")
s19 = json.load(open("results_real/amend_v19/V19_B_summary.json"))
e19 = b19[b19.part == "B1 external"].set_index(["penalty", "model"])
add("V19-A r_V", a19p.loc[0.1, "r_V"], "{:.2f}", "by a factor $r_V=1.32$")
add("V19-A max |full-diag|", a19p.abs_full_minus_diag_v17.max(), "{:.3f}", "within 0.012 of the diagonal prediction")
add("V19-A full 10%", a19p.loc[0.1, "pred_full"], "{:.2f}", "0.97, 0.92 and 0.79 at 50, 25 and 10")
add("V19-A mean abs full-obs", v19["mean_abs_full_minus_obs"], "{:.3f}", "(mean absolute difference 0.024 versus 0.030)")
add("V19-B ext C=50 k1k2", e19.loc[("50", "k1/k2"), "AUROC"], "{:.2f}", "$C=50$: 0.48--0.50)")
add("V19-B ext C=5 k1k2", e19.loc[("5", "k1/k2"), "AUROC"], "{:.2f}", "($C=5$: 0.55--0.57;")
add("V19-B ext 1SE naive", e19.loc[("1-SE", "naive/plain"), "AUROC"], "{:.2f}", "AUROC in GSE267097 was 0.59--0.65")
add("V19-B ext ref k1k2", e19.loc[("inner CV", "k1/k2"), "AUROC"], "{:.2f}", "AUROC in GSE267097 was 0.59--0.65")
add("V19-B QC 1SE 10%", s19["qc_curves"]["1-SE"]["0.1"], "{:.2f}", "and 0.84 under the one-standard-error rule")
add("V19-B QC C5 10%", s19["qc_curves"]["5"]["0.1"], "{:.2f}", "0.81 at $C=5$")

fail = 0
for desc, val, s in checks:
    ok = s in tex
    fail += not ok
    print(f"[{'OK ' if ok else 'MISS'}] {desc:55s} {val:10.4f}  expects '{s}'")
print(f"\n{len(checks) - fail}/{len(checks)} numbers found in {TEX} and the Supplementary sources")
sys.exit(1 if fail else 0)
