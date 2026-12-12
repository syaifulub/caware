"""Tables S19 (simulation learner benchmark) and S20 (exploratory real-data learners, amendment v6).
Also writes results_sim/sim_learners_summary.csv and results_sim/sim_learners_paired.csv."""
import os
import numpy as np
import pandas as pd

OV = os.environ.get("OV", "../ov")
LAB = {"logistic": "Logistic (L2)", "enet": "Elastic net", "rf": "Random forest", "gbm": "Gradient boosting"}
ARM = {"naive-plain": "naive", "k1-plain": "K1", "k1-MCK2": "K1 + MC-K2", "k1-K2analytic": "K1 + K2 (analytic)"}
ORDER = [(lr, a) for lr in LAB for a in ("naive-plain", "k1-plain", "k1-MCK2")]


def sim():
    d = pd.read_csv("results_sim/sim_learners_long.csv")
    s = d.groupby(["scenario", "n_train", "learner", "arm", "shift"])[["AUROC", "Brier"]].mean()
    s["cal_slope"] = d.groupby(["scenario", "n_train", "learner", "arm", "shift"]).cal_slope.median()  # median, as Table 2
    s = s.reset_index()
    s.to_csv("results_sim/sim_learners_summary.csv", index=False)
    # paired differences per replicate at 10% coverage: MC-K2 minus naive-plain and minus K1-plain
    w = d.pivot_table(index=["scenario", "n_train", "rep", "learner", "shift"], columns="arm", values=["AUROC", "Brier"])
    rows = []
    for (sc, n, lr, f), g in w.groupby(level=["scenario", "n_train", "learner", "shift"]):
        if lr == "logistic":
            pass
        for ref in ("naive-plain", "k1-plain"):
            for m in ("AUROC", "Brier"):
                x = (g[(m, "k1-MCK2")] - g[(m, ref)]).values
                rows.append(dict(scenario=sc, n_train=n, learner=lr, shift=f, ref=ref, metric=m, mean=x.mean(),
                                 mcse=x.std(ddof=1) / np.sqrt(len(x)), frac_better=np.mean(x > 0 if m == "AUROC" else x < 0)))
    pr = pd.DataFrame(rows)
    pr.to_csv("results_sim/sim_learners_paired.csv", index=False)
    # analytic K2 vs MC-K2 agreement (logistic)
    lg = s[s.learner == "logistic"].pivot_table(index=["scenario", "n_train", "shift"], columns="arm", values=["AUROC", "cal_slope"])
    agree = dict(dAUROC=float((lg[("AUROC", "k1-MCK2")] - lg[("AUROC", "k1-K2analytic")]).abs().max()),
                 dslope=float((lg[("cal_slope", "k1-MCK2")] - lg[("cal_slope", "k1-K2analytic")]).abs().max()))
    se = d[d.scenario != "A"].groupby(["scenario", "n_train", "learner", "arm", "shift"])[["AUROC", "Brier"]].agg(
        lambda x: x.std(ddof=1) / np.sqrt(x.count()))
    rng = np.random.default_rng(0)

    def boot_med(x):
        x = x.dropna().values
        return np.std([np.median(rng.choice(x, len(x))) for _ in range(200)], ddof=1)
    mc = se.max()
    bm = d[d.scenario != "A"].groupby(["scenario", "n_train", "learner", "arm", "shift"]).cal_slope.agg(boot_med)
    mc["cal_slope"] = bm.max()
    en24 = (bm.index.get_level_values("learner") == "enet") & (bm.index.get_level_values("n_train") == 24)
    mc["slope_other"] = bm[~en24].max()
    e = d[(d.learner == "enet") & (d.scenario != "A")]
    z24, z96 = [100 * (e[e.n_train == n].AUROC == 0.5).mean() for n in (24, 96)]
    A = s[s.scenario == "A"]
    print("MC vs analytic", agree, "scenario A max AUROC", A.AUROC.max().round(3))

    def cell(sc, n, lr, a, f, m):
        return s[(s.scenario == sc) & (s.n_train == n) & (s.learner == lr) & (s.arm == a) & (s["shift"] == f)][m].iloc[0]

    L = [r"\begin{table}[H]",
         r"\caption{Learner benchmark (simulation, Section S28): four learners, each with naive descriptors, K1 descriptors, "
         r"and K1 descriptors with Monte Carlo error propagation (MC-K2). Mean AUROC and Brier score and median calibration slope (as in Table 2) over 100 ($n=24$) and 50 ($n=96$) "
         r"training replicates, 400 test patients at 100\% and 10\% coverage. For the logistic learner MC-K2 reproduced "
         f"the analytic K2 (largest difference in mean AUROC {agree['dAUROC']:.3f}, in median slope {agree['dslope']:.3f}). "
         f"Largest MCSE: {mc['AUROC']:.3f} (AUROC), {mc['cal_slope']:.2f} (median slope, bootstrap; elastic net at $n=24$, otherwise {mc['slope_other']:.2f}), {mc['Brier']:.3f} (Brier). The elastic net set all coefficients to zero (constant predictions, AUROC 0.5) in {z24:.0f}\\% ($n=24$) and {z96:.0f}\\% ($n=96$) of replicates. Gradient boosting: scikit-learn histogram implementation of the LightGBM algorithm~\\cite{{ke2017}}. Slope $<1$: over-confident; $>1$: under-confident.}}\\label{{tab:sim_learners}}",
         r"\centering\footnotesize\setlength{\tabcolsep}{2.5pt}",
         r"\begin{tabular}{@{}llcccccccccc@{}}", r"\toprule",
         r" & & \multicolumn{5}{c}{$n=24$} & \multicolumn{5}{c}{$n=96$}\\",
         r"\cmidrule(lr){3-7}\cmidrule(l){8-12}",
         r" & & \multicolumn{2}{c}{AUROC} & \multicolumn{2}{c}{Slope} & Brier & \multicolumn{2}{c}{AUROC} & \multicolumn{2}{c}{Slope} & Brier\\",
         r"Learner & Arm & 100\% & 10\% & 100\% & 10\% & 10\% & 100\% & 10\% & 100\% & 10\% & 10\%\\", r"\midrule"]
    for sc, title in (("B", "Scenario B (signal, no depth association)"), ("C", "Scenario C (depth associated with outcome in training)")):
        L.append(r"\multicolumn{12}{@{}l}{\textit{" + title + r"}}\\")
        prev = None
        for lr, a in ORDER:
            vals = []
            for n in (24, 96):
                vals += [f"{cell(sc, n, lr, a, 1.0, 'AUROC'):.3f}", f"{cell(sc, n, lr, a, 0.1, 'AUROC'):.3f}",
                         f"{cell(sc, n, lr, a, 1.0, 'cal_slope'):.2f}", f"{cell(sc, n, lr, a, 0.1, 'cal_slope'):.2f}",
                         f"{cell(sc, n, lr, a, 0.1, 'Brier'):.3f}"]
            L.append(f"{LAB[lr] if lr != prev else ''} & {ARM[a]} & " + " & ".join(vals) + r"\\")
            prev = lr
        if sc == "B":
            L.append(r"\midrule")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(os.path.join(OV, "tables/tab_sim_learners.tex"), "w").write("\n".join(L) + "\n")
    return s, pr, agree


def real():
    fn = "results_real/amend_v6/learners_summary.csv"
    if not os.path.exists(fn):
        return None
    g = pd.read_csv(fn)

    def c(lr, a, f, m):
        return g[(g.learner == lr) & (g.arm == a) & (g.retained == f)][m].iloc[0]

    L = [r"\begin{table}[H]",
         r"\caption{Exploratory learner extension in GSE290722 (amendment v6, fingerprinted before the run; Section S28). "
         r"Nested LOPO over 29 patients; held-out patients at 100, 50 and 25\% retention (three seeds, means). "
         r"Pre-specified exploratory endpoint: calibration slope under shift and its ratio to full depth; AUROC differences "
         r"between learners are not interpreted. n.i., not interpretable (full-depth slope $\le0.1$: no usable discrimination). The logistic rows reproduce the frozen analysis (Table S16).}\label{tab:real_learners}",
         r"\centering\footnotesize\setlength{\tabcolsep}{3pt}",
         r"\begin{tabular}{@{}llccccccc@{}}", r"\toprule",
         r"Learner & Arm & \multicolumn{3}{c}{AUROC 100/50/25\%} & \multicolumn{3}{c}{Slope 100/50/25\%} & Ratio 25\%\\",
         r"\midrule"]
    prev = None
    for lr, a in ORDER + [("logistic", "k1-K2analytic")]:
        v = [f"{c(lr, a, f, 'AUROC'):.3f}" for f in (1.0, 0.5, 0.25)] + [f"{c(lr, a, f, 'cal_slope'):.2f}" for f in (1.0, 0.5, 0.25)]
        full = c(lr, a, 1.0, 'cal_slope')
        v.append(f"{c(lr, a, 0.25, 'slope_ratio'):.2f}" if full > 0.1 else "n.i.")
        L.append(f"{LAB[lr] if lr != prev else ''} & {ARM[a]} & " + " & ".join(v) + r"\\")
        prev = lr
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(os.path.join(OV, "tables/tab_real_learners.tex"), "w").write("\n".join(L) + "\n")
    return g


if __name__ == "__main__":
    s, pr, agree = sim()
    print(pr[(pr["shift"] == 0.1) & (pr.scenario != "A")].round(3).to_string())
    g = real()
    if g is not None:
        print(g.round(3).to_string())
