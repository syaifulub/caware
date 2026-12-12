"""Figures and LaTeX tables for the manuscript, generated only from results_sim/*.csv."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

R = "results_sim"
FIG = "figures"
TAB = "tables"
os.makedirs(FIG, exist_ok=True)
os.makedirs(TAB, exist_ok=True)

# Reference palette, slots 1-3 (validated all-pairs); grays are neutral reference lines only.
C1, C2, C3 = "#257de0", "#f47230", "#00b894"
GREY_D, GREY_L = "#5c5c5c", "#9c9c9c"
INK, INK2 = "#191919", "#666666"
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7.5,
                     "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "pdf.fonttype": 42})
STY = {
    "k1/k2": dict(color=C1, marker="o", ls="-", label="K1 + K2 (proposed)"),
    "naive/plain": dict(color=C2, marker="s", ls="-", label="Naive descriptors (V3E-like)"),
    "k1/plain": dict(color=C3, marker="^", ls="-", label="K1 descriptors only"),
    "naive/v3f": dict(color=GREY_D, marker="D", ls="--", label="V3F-like (shrinkage + augmentation)"),
    "oracle/plain": dict(color=GREY_L, marker=None, ls=":", label="Oracle (true latent biology)"),
}
SHIFT_X = [0.1, 0.25, 0.5, 1.0]
stats = {}

# ------------------------------------------------------------------------------------------------
# Fig. 5  descriptor drift
dr = pd.read_csv(f"{R}/sim_descriptor_drift.csv")
pairs = [("Shannon family", "evenness H/logS (naive)", "Shannon at C* (K1)"),
         ("Simpson family (q = 2)", "Gini-Simpson plug-in (naive)", "Gini-Simpson unbiased (K1)"),
         ("Dominance (q = 3 / top clone)", "top-clone fraction (naive)", "dominance q=3 (K1)")]
fig, axs = plt.subplots(1, 3, figsize=(6.6, 2.3), sharey=True)
for ax, (title, nv, k1) in zip(axs, pairs):
    for name, col, mk, lab in ((nv, C2, "s", "Naive (v3) descriptor"), (k1, C1, "o", "Depth-invariant (K1)")):
        d = dr[dr.descriptor == name].sort_values("retained")
        ax.plot(d.retained * 100, d.drift_SD, color=col, marker=mk, lw=2, ms=5, label=lab)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xscale("log")
    ax.set_xticks([10, 25, 50, 100])
    ax.set_xticklabels(["10", "25", "50", "100"])
    ax.set_title(title)
    ax.set_xlabel("TCR observations retained (%)")
axs[0].set_ylabel("Mean drift (between-patient SD)")
axs[0].legend(frameon=False, loc="lower left")
fig.tight_layout()
fig.savefig(f"{FIG}/fig05_descriptor_drift.pdf")
fig.savefig(f"{FIG}/fig05_descriptor_drift.png", dpi=300)
plt.close(fig)
stats["drift"] = {r.descriptor + "@" + str(r.retained): round(r.drift_SD, 3) for r in dr.itertuples()}
stats["drift_corr"] = {r.descriptor + "@" + str(r.retained): round(r.corr_kap, 3) for r in dr.itertuples()}

# ------------------------------------------------------------------------------------------------
# Fig. 6  coverage shift (scenario B)
d = pd.read_csv(f"{R}/sim_metrics_long.csv")
d["m"] = d.features + "/" + d.method
B = d[d.scenario == "B"]
fig, axs = plt.subplots(2, 2, figsize=(6.6, 4.4), sharex=True)
for j, n in enumerate((24, 96)):
    for i, met in enumerate(("AUROC", "Brier")):
        ax = axs[i, j]
        g = B[B.n_train == n].groupby(["m", "shift"])[met].mean()
        for m in ("naive/v3f", "naive/plain", "k1/plain", "k1/k2"):
            s = STY[m]
            ys = [g.loc[(m, f)] for f in SHIFT_X]
            ax.plot([f * 100 for f in SHIFT_X], ys, color=s["color"], marker=s["marker"], ls=s["ls"],
                    lw=2 if s["color"] in (C1, C2, C3) else 1.4, ms=5, label=s["label"])
        ax.set_xscale("log")
        ax.set_xticks([10, 25, 50, 100])
        ax.set_xticklabels(["10", "25", "50", "100"])
        if i == 0:
            ax.set_title(f"Training patients n = {n} ({n // 3} positive)")
        if i == 1:
            ax.set_xlabel("Retained in test patients (%)")
        if j == 0:
            ax.set_ylabel("Mean AUROC" if met == "AUROC" else "Mean Brier score (lower is better)")
h, l = axs[0, 0].get_legend_handles_labels()
fig.legend(h[::-1], l[::-1], loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.005))
fig.tight_layout(rect=(0, 0.09, 1, 1))
fig.savefig(f"{FIG}/fig06_coverage_shift.pdf")
fig.savefig(f"{FIG}/fig06_coverage_shift.png", dpi=300)
plt.close(fig)

# ------------------------------------------------------------------------------------------------
# Fig. 7  selective prediction under heterogeneous coverage failure (post hoc)
rc = pd.read_csv(f"{R}/sim_mixed_shift_risk_coverage.csv")
k = rc[rc.model == "k1/k2"]
fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.5), sharey=False)
RSTY = {"margin": (C1, "o", "-", "Probability margin"), "reliability": (C2, "s", "-", "K2 reliability score"),
        "combined": (C3, "^", "-", "Margin + reliability (rank sum)"),
        "qc_ntcr": (GREY_D, "D", "--", "QC: number of TCR observations")}
for ax, n in zip(axs, (24, 96)):
    g = k[k.n_train == n].groupby(["rule", "retained"])["Brier"].mean()
    for rule, (col, mk, ls, lab) in RSTY.items():
        xs = sorted(k.retained.unique())
        ax.plot([x * 100 for x in xs], [g.loc[(rule, x)] for x in xs], color=col, marker=mk, ls=ls,
                lw=2 if col != GREY_D else 1.4, ms=5, label=lab)
    ax.invert_xaxis()
    ax.set_title(f"Training patients n = {n}")
    ax.set_xlabel("Test patients retained for prediction (%)")
axs[0].set_ylabel("Mean Brier score among retained")
axs[1].legend(frameon=False, loc="lower left")
fig.tight_layout()
fig.savefig(f"{FIG}/fig07_selective_prediction.pdf")
fig.savefig(f"{FIG}/fig07_selective_prediction.png", dpi=300)
plt.close(fig)


# ------------------------------------------------------------------------------------------------
def f3(x):
    return f"{x:.3f}".replace("-", "$-$")


# Table: main simulation summary (mean AUROC; the AUROC (Brier) version goes to the supplement)
NAMES = {"naive/plain": "Naive (V3E-like)", "naive/v3f": "V3F-like", "naive/k2": "Naive + K2",
         "k1/plain": "K1", "k1/k2": "K1 + K2", "cov/plain": "Coverage only", "oracle/plain": "Oracle"}
SHORT = {"naive/plain": "Naive", "naive/v3f": "V3F-like", "naive/k2": "Naive+K2", "k1/plain": "K1",
         "k1/k2": "K1+K2", "cov/plain": "Cov. only", "oracle/plain": "Oracle"}
ORDER = list(NAMES)
g = d.groupby(["scenario", "n_train", "m", "shift"])[["AUROC", "Brier"]].mean()
CAP = (r"Scenario A: no biological signal, capture depth associated with outcome in training and test. "
       r"Scenario B: biological signal, no depth association. Scenario C: biological signal; depth associated "
       r"with outcome in training only. Shift: fraction of cells and TCR observations retained in test patients "
       r"of models trained at full coverage. Naive: group-balanced descriptors of the previous pipeline (V3E-like).")
for kind in ("auroc", "full"):
    lab = "tab:sim_main" if kind == "auroc" else "tab:sim_main_full"
    what = "mean test AUROC" if kind == "auroc" else "mean test AUROC (Brier score)"
    lines = [r"\begin{table}[t]",
             r"\caption{Simulation study: " + what + r" over training replicates (200 for $n=24$, 100 for $n=96$; "
             r"400 independent test patients per scenario). " + CAP + "}" + r"\label{" + lab + "}",
             r"\centering" + (r"\footnotesize\setlength{\tabcolsep}{4pt}" if kind == "auroc" else r"\scriptsize\setlength{\tabcolsep}{1.2pt}"),
             r"\begin{tabular}{@{}l l " + "c" * 7 + r"@{}}", r"\toprule",
             "Scen. & $n$, shift & " + " & ".join(SHORT[m] for m in ORDER) + r"\\", r"\midrule"]
    for sc, shifts in (("A", (1.0,)), ("B", (1.0, 0.25, 0.1)), ("C", (1.0, 0.1))):
        for n in (24, 96):
            for f in shifts:
                cells = []
                for m in ORDER:
                    a, b = g.loc[(sc, n, m, f)]
                    cells.append(f"{a:.3f}" if kind == "auroc" else f"{a:.3f} ({b:.3f})")
                lines.append(f"{sc} & {n}, {int(f*100)}\\% & " + " & ".join(cells) + r"\\")
        lines.append(r"\addlinespace")
    lines[-1] = r"\bottomrule"
    lines += [r"\end{tabular}", r"\end{table}"]
    open(f"{TAB}/tab_sim_main{'' if kind == 'auroc' else '_full'}.tex", "w").write("\n".join(lines) + "\n")

# paired differences (recomputed from the current long results; MCSE = SD / sqrt(replicates))
_w = d.pivot_table(index=["scenario", "n_train", "rep", "shift"], columns="m", values=["AUROC", "Brier"])
_rows = []
for comp in ("k1/k2", "k1/plain", "naive/k2", "naive/v3f", "k1/k2_simex"):
    for met in ("AUROC", "Brier"):
        diff = (_w[(met, comp)] - _w[(met, "naive/plain")]).rename("d").reset_index()
        for (sc, n, f), g_ in diff.groupby(["scenario", "n_train", "shift"])["d"]:
            _rows.append({"scenario": sc, "n_train": n, "shift": f, "comp": comp, "metric": met,
                          "mean": g_.mean(), "mcse": g_.std(ddof=1) / np.sqrt(len(g_)),
                          "lo": g_.quantile(.025), "hi": g_.quantile(.975),
                          "win": (g_ > 0).mean() if met == "AUROC" else (g_ < 0).mean(), "R": len(g_)})
pd.DataFrame(_rows).to_csv(f"{R}/sim_paired_vs_naive.csv", index=False)
p = pd.read_csv(f"{R}/sim_paired_vs_naive.csv")
pl = [r"\begin{table}[t]",
      r"\caption{Paired differences from the naive (V3E-like) pipeline across training replicates (same "
      r"training patients, same test set): mean difference with its Monte Carlo standard error (MCSE), 2.5th--97.5th "
      r"percentile across replicates, and the share of replicates favouring the comparator. Negative Brier differences "
      r"favour the comparator.}"
      r"\label{tab:sim_paired}",
      r"\centering\footnotesize\setlength{\tabcolsep}{3pt}",
      r"\begin{tabular}{@{}l l l c c c c@{}}", r"\toprule",
      r"Comparator & Scen. & $n$ & Shift & $\Delta$AUROC (MCSE) [range] & Win & $\Delta$Brier (MCSE) [range] \\", r"\midrule"]
for comp in ("k1/k2", "naive/k2", "naive/v3f"):
    for sc in ("B", "C"):
        for n in (24, 96):
            for f in (1.0, 0.1):
                a = p[(p.comp == comp) & (p.metric == "AUROC") & (p.scenario == sc) & (p.n_train == n) & (p["shift"] == f)].iloc[0]
                b = p[(p.comp == comp) & (p.metric == "Brier") & (p.scenario == sc) & (p.n_train == n) & (p["shift"] == f)].iloc[0]
                pl.append(f"{NAMES[comp]} & {sc} & {n} & {int(f*100)}\\% & {f3(a['mean'])} ({a.mcse:.3f}) [{f3(a.lo)}, {f3(a.hi)}] & "
                          f"{a.win*100:.0f}\\% & {f3(b['mean'])} ({b.mcse:.3f}) [{f3(b.lo)}, {f3(b.hi)}]\\\\")
    pl.append(r"\addlinespace")
pl[-1] = r"\bottomrule"
pl += [r"\end{tabular}", r"\end{table}"]
open(f"{TAB}/tab_sim_paired.tex", "w").write("\n".join(pl) + "\n")

# mixed shift table
mx = pd.read_csv(f"{R}/sim_mixed_shift_metrics.csv")
gm = mx.groupby(["n_train", "model"])[["AUROC_all", "Brier_all", "AUROC_degraded", "Brier_degraded"]].mean()
ml = [r"\begin{table}[t]",
      r"\caption{Heterogeneous coverage failure (post hoc scenario): 28.5\% of 400 test patients degraded to 10\% "
      r"of cells and TCR observations; models trained at full coverage. Mean over training replicates.}"
      r"\label{tab:sim_mixed}", r"\centering\footnotesize",
      r"\begin{tabular}{@{}l l c c c c@{}}", r"\toprule",
      r"$n$ & Model & AUROC (all) & Brier (all) & AUROC (degraded) & Brier (degraded)\\", r"\midrule"]
for n in (24, 96):
    for m in ("naive/plain", "naive/v3f", "naive/k2", "k1/plain", "k1/k2"):
        r_ = gm.loc[(n, m)]
        ml.append(f"{n} & {NAMES[m]} & {r_.AUROC_all:.3f} & {r_.Brier_all:.3f} & {r_.AUROC_degraded:.3f} & {r_.Brier_degraded:.3f}\\\\")
    ml.append(r"\addlinespace")
ml[-1] = r"\bottomrule"
ml += [r"\end{tabular}", r"\end{table}"]
open(f"{TAB}/tab_sim_mixed.tex", "w").write("\n".join(ml) + "\n")

# numbers quoted in the text
for sc in ("A", "B", "C"):
    for n in (24, 96):
        for m in ORDER:
            for f in SHIFT_X:
                a, b = g.loc[(sc, n, m, f)]
                stats[f"{sc}|{n}|{m}|{f}"] = {"AUROC": round(a, 3), "Brier": round(b, 3)}
rcs = rc.groupby(["n_train", "model", "rule", "retained"])["Brier"].mean()
stats["mixed_rc"] = {f"{a}|{b}|{c}|{e}": round(v, 3) for (a, b, c, e), v in rcs.items()}
stats["mixed"] = {f"{a}|{b}": {k: round(v, 3) for k, v in r_.items()} for (a, b), r_ in gm.iterrows()}
stats["C_hist"] = {"|".join(map(str, k)): v for k, v in d.groupby(["scenario", "n_train", "m"])["C"].agg(lambda s: {str(a): round(b, 3) for a, b in s.value_counts(normalize=True).items()}).to_dict().items()}
meta = json.load(open(f"{R}/sim_meta.json"))
stats["meta"] = {k: v for k, v in meta.items() if k != "design"}
json.dump(stats, open(f"{R}/numbers_for_text.json", "w"), indent=1, default=str)
print("ok")

# ------------------------------------------------------------------------------------------------
# Second-round analyses: K2 ablation, coefficient bias, bootstrap-variance calibration
ab_methods = [("naive/plain", "Naive (previous pipeline)"), ("naive/simex_only", "Naive, SIMEX coefficients"),
              ("naive/k2", "Naive + K2"), ("k1/plain", "K1"),
              ("k1/k2", "K1 + K2 (proposed)"), ("k1/k2_simex", "K1 + K2 + SIMEX")]
Bd = d[d.scenario == "B"]
gA = Bd.groupby(["n_train", "m", "shift"])[["AUROC", "Brier"]].mean()
gS = Bd.groupby(["n_train", "m", "shift"])["cal_slope"].median()
al = [r"\begin{table}[t]",
      r"\caption{Ablation of K2 in scenario B (same patients and training replicates as Supplementary Table S1): "
      r"mean AUROC, mean Brier score and median calibration slope at full and 10\% test coverage. "
      r"K2: error-propagated prediction with naive coefficients; SIMEX: simulation--extrapolation-corrected coefficients.}"
      r"\label{tab:ablation}", r"\centering\footnotesize\setlength{\tabcolsep}{3pt}",
      r"\begin{tabular}{@{}l l c c c c c c@{}}", r"\toprule",
      r" & & \multicolumn{3}{c}{Full coverage} & \multicolumn{3}{c}{10\% coverage}\\",
      r"\cmidrule(lr){3-5}\cmidrule(l){6-8}",
      r"$n$ & Model & AUROC & Brier & Slope & AUROC & Brier & Slope\\", r"\midrule"]
for n in (24, 96):
    for m, lab in ab_methods:
        a1, b1 = gA.loc[(n, m, 1.0)]
        a2, b2 = gA.loc[(n, m, 0.1)]
        al.append(f"{n} & {lab} & {a1:.3f} & {b1:.3f} & {gS.loc[(n, m, 1.0)]:.2f} & {a2:.3f} & {b2:.3f} & {gS.loc[(n, m, 0.1)]:.2f}\\\\")
    al.append(r"\addlinespace")
al[-1] = r"\bottomrule"
al += [r"\end{tabular}", r"\end{table}"]
open(f"{TAB}/tab_ablation.tex", "w").write("\n".join(al) + "\n")
stats["ablation"] = {f"{n}|{m}|{f}": {"AUROC": round(gA.loc[(n, m, f)].AUROC, 3), "Brier": round(gA.loc[(n, m, f)].Brier, 3),
                                      "slope": round(gS.loc[(n, m, f)], 2)}
                     for n in (24, 96) for m, _ in ab_methods for f in (1.0, 0.25, 0.1)}

bias = pd.read_csv(f"{R}/sim_coefficient_bias_long.csv")
bb = bias[bias.features == "k1"].groupby(["coverage", "n_train", "C", "estimator"])[["attenuation", "rel_error"]].median()
bl = [r"\begin{table}[t]",
      r"\caption{Coefficient recovery with K1 descriptors (800 simulated patients; 100 training sets of $n=96$, "
      r"50 of $n=300$; fixed penalty $C$). Target: coefficients of the same penalized model fitted on the patients' "
      r"true features (40,000-cell measurement). Attenuation $=\hat\beta^\top\beta/\|\beta\|^2$ (1 = unbiased in "
      r"scale); error $=\|\hat\beta-\beta\|/\|\beta\|$. Medians over training sets.}\label{tab:bias}",
      r"\centering\footnotesize", r"\begin{tabular}{@{}l c c c c c c@{}}", r"\toprule",
      r" & & & \multicolumn{2}{c}{Attenuation} & \multicolumn{2}{c}{Relative error}\\",
      r"\cmidrule(lr){4-5}\cmidrule(l){6-7}",
      r"Coverage & $n$ & $C$ & Naive & SIMEX & Naive & SIMEX\\", r"\midrule"]
for cov, lab in (("obs", "Own depth"), ("low", "25\\% of depth")):
    for n in (96, 300):
        for C in (0.5, 5.0):
            a_n, e_n = bb.loc[(cov, n, C, "naive")]
            a_s, e_s = bb.loc[(cov, n, C, "SIMEX")]
            bl.append(f"{lab} & {n} & {C:g} & {a_n:.3f} & {a_s:.3f} & {e_n:.3f} & {e_s:.3f}\\\\")
    bl.append(r"\addlinespace")
bl[-1] = r"\bottomrule"
bl += [r"\end{tabular}", r"\end{table}"]
open(f"{TAB}/tab_bias.tex", "w").write("\n".join(bl) + "\n")
stats["bias"] = {f"{c}|{n}|{C}|{e}": {k: round(v, 3) for k, v in r_.items()} for (c, n, C, e), r_ in bb.iterrows()}

vv = pd.read_csv(f"{R}/sim_bootstrap_variance_long.csv")


def grp(f):
    if f.startswith("RNA global"):
        return "RNA means, all cells (6 genes)"
    if f.startswith("RNA CD8"):
        return "RNA means, CD8 cells (6 genes)"
    if f.startswith("comp"):
        return "Composition proportions (naive)"
    if f.startswith("CLR"):
        return "Composition CLR (K1)"
    return f


vv["group"] = vv.feature.map(grp)
order = ["RNA means, all cells (6 genes)", "RNA means, CD8 cells (6 genes)", "Composition proportions (naive)",
         "Composition CLR (K1)", "evenness (naive)", "Gini-Simpson plug-in (naive)", "top-clone fraction (naive)",
         "Shannon at C* (K1)", "Gini-Simpson unbiased (K1)", "dominance q=3 (K1)"]
vl = [r"\begin{table}[t]",
      r"\caption{Calibration of the within-patient bootstrap variance (64 resamples): ratio of the bootstrap variance "
      r"to the true sampling variance from 60 independent measurements of the same patient at fixed depth "
      r"(40 simulated patients; median and IQR over patients and genes). For the coverage-standardized entropy, the "
      r"ratio for the ordinary observation bootstrap is given in brackets; K1 uses an assemblage bootstrap for this "
      r"descriptor.}\label{tab:variance}",
      r"\centering\footnotesize", r"\begin{tabular}{@{}l c c@{}}", r"\toprule",
      r"Descriptor & Own depth & 25\% of depth\\", r"\midrule"]
for gname in order:
    cells = []
    for f in (1.0, 0.25):
        s = vv[(vv.group == gname) & (vv.fraction == f)]
        txt = f"{s.ratio.median():.2f} ({s.ratio.quantile(.25):.2f}--{s.ratio.quantile(.75):.2f})"
        if gname == "Shannon at C* (K1)":
            txt += f" [{s.ratio_obs_bootstrap.median():.2f}]"
        cells.append(txt)
        stats[f"var|{gname}|{f}"] = round(s.ratio.median(), 2)
        if gname == "Shannon at C* (K1)":
            stats[f"var_obs|{gname}|{f}"] = round(s.ratio_obs_bootstrap.median(), 2)
    nm = gname.replace("Shannon at C*", "Shannon entropy at $C^\\ast$").replace("q=3", "($q=3$)")
    vl.append(f"{nm} & {cells[0]} & {cells[1]}\\\\")
vl += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
open(f"{TAB}/tab_variance.tex", "w").write("\n".join(vl) + "\n")
json.dump(stats, open(f"{R}/numbers_for_text.json", "w"), indent=1, default=str)
print("round-2 tables ok")

# ------------------------------------------------------------------------------------------------
# Third round: theory check figure, robustness table
gc = pd.read_csv(f"{R}/theory_gaussian_check.csv")
dg = pd.read_csv(f"{R}/theory_diagnostic_check.csv")
b1 = dg[dg["shift"] == 1.0].set_index(["features", "n_train", "rep"])
dg = dg.join(b1[["observed_slope_naive", "predicted_slope_naive"]], on=["features", "n_train", "rep"], rsuffix="_f1")
dg["obs_rel"] = dg.observed_slope_naive / dg.observed_slope_naive_f1
dg["pred_rel"] = dg.predicted_slope_naive / dg.predicted_slope_naive_f1
med = dg.groupby(["features", "n_train", "shift"])[["obs_rel", "pred_rel", "observed_slope_naive", "predicted_slope_naive", "observed_slope_k2"]].median()
dc = pd.read_csv(f"{R}/depth_curve_check.csv")
b1c = dc[dc["shift"] == 1.0].set_index(["features", "n_train", "rep"])
dc = dc.join(b1c[["pred_auc_k2", "obs_auc_k2", "pred_auc_plain", "obs_auc_plain"]], on=["features", "n_train", "rep"], rsuffix="_1")
for c in ("k2", "plain"):
    dc["pd_" + c] = dc["pred_auc_" + c] - dc["pred_auc_" + c + "_1"]
    dc["od_" + c] = dc["obs_auc_" + c] - dc["obs_auc_" + c + "_1"]
dcm = dc.groupby(["features", "n_train", "shift"])[["pd_k2", "od_k2", "pd_plain", "od_plain", "pred_auc_k2", "obs_auc_k2", "pred_auc_plain", "obs_auc_plain"]].mean()
fig, axs = plt.subplots(1, 3, figsize=(6.6, 2.45))
ax = axs[0]
ax.plot([0, 1.1], [0, 1.1], color=INK2, lw=0.8)
ax.scatter(gc.theory_naive, gc.observed_naive, color=C1, marker="o", s=22, label="Trained at training coverage", zorder=3, edgecolor="white", linewidth=0.7)
ax.scatter(gc.theory_corrected, gc.observed_corrected, color=C2, marker="s", s=22, label="Error-free coefficients", zorder=3, edgecolor="white", linewidth=0.7)
ax.scatter([1.0] * len(gc), gc.observed_propagated, color=C3, marker="^", s=22, label="Error-propagated (K2)", zorder=3, edgecolor="white", linewidth=0.7)
ax.set_xlabel("Slope predicted by theory")
ax.set_ylabel("Observed calibration slope")
ax.set_title("A. Gaussian check")
ax.set_ylim(0, 1.32)
ax.legend(frameon=False, loc="upper left", fontsize=5.8)
ax = axs[1]
ax.plot([0.45, 1.05], [0.45, 1.05], color=INK2, lw=0.8)
for (feat, n), col, mk in ((("naive", 24), C2, "s"), (("naive", 96), C2, "D"), (("k1", 24), C1, "o"), (("k1", 96), C1, "^")):
    s_ = med.loc[(feat, n)]
    ax.scatter(s_.pred_rel, s_.obs_rel, color=col, marker=mk, s=24, edgecolor="white", linewidth=0.7, zorder=3,
               label=f"{'Naive' if feat == 'naive' else 'K1'}, n = {n}")
ax.set_xlabel("Label-free predicted slope")
ax.set_ylabel("Observed slope (relative)")
ax.set_title("B. Calibration, cell-level")
ax.legend(frameon=False, loc="upper left", fontsize=5.8)
ax = axs[2]
ax.plot([-0.04, 0.005], [-0.04, 0.005], color=INK2, lw=0.8)
for (feat, col_), col, mk, lab in ((("naive", "plain"), C2, "s", "Naive model"), (("k1", "k2"), C1, "o", "K1 + K2")):
    for n, mk2 in ((24, mk), (96, "D" if mk == "s" else "^")):
        s_ = dcm.loc[(feat, n)]
        s_ = s_[s_.index < 1.0]
        ax.scatter(s_["pd_" + col_], s_["od_" + col_], color=col, marker=mk2, s=24, edgecolor="white", linewidth=0.7, zorder=3,
                   label=f"{lab}, n = {n}")
ax.set_xlabel("Predicted AUROC change")
ax.set_ylabel("Observed AUROC change")
ax.set_title("C. Discrimination, cell-level")
ax.set_ylim(-0.04, 0.016)
ax.legend(frameon=False, loc="upper left", fontsize=5.8)
fig.tight_layout()
fig.savefig(f"{FIG}/fig08_theory_check.pdf")
fig.savefig(f"{FIG}/fig08_theory_check.png", dpi=300)
plt.close(fig)
stats["depth_curve"] = {f"{a}|{b}|{c}": {k: round(v, 3) for k, v in r_.items()} for (a, b, c), r_ in dcm.iterrows()}
xx = dc[dc["shift"] < 1]
stats["depth_curve_corr_plain"] = {n: round(float(np.corrcoef(xx[(xx.n_train == n) & (xx.features == "naive")].pd_plain, xx[(xx.n_train == n) & (xx.features == "naive")].od_plain)[0, 1]), 2) for n in (24, 96)}
p3 = pd.read_csv(f"{R}/prop3_min_cells.csv")
stats["prop3"] = {f"{r.rho}|{r.n0}|{r.b}|{r.gamma_star}": [round(r.n1_exact), round(r.n1_closed_form)] for r in p3.itertuples()}
stats["theory_gauss_maxabs_naive"] = round(float((gc.observed_naive - gc.theory_naive).abs().max()), 3)
stats["theory_gauss_maxabs_corr"] = round(float((gc.observed_corrected - gc.theory_corrected).abs().max()), 3)
stats["theory_gauss_prop_range"] = [round(float(gc.observed_propagated.min()), 3), round(float(gc.observed_propagated.max()), 3)]
stats["theory_diag"] = {f"{a}|{b}|{c}": {k: round(v, 3) for k, v in r_.items()} for (a, b, c), r_ in med.iterrows()}
stats["theory_diag_spearman"] = {n: round(float(dg[dg.n_train == n][["observed_slope_naive", "predicted_slope_naive"]].corr("spearman").iloc[0, 1]), 3) for n in (24, 96)}

rb = pd.read_csv(f"{R}/sim_robustness_long.csv")
rdr = pd.read_csv(f"{R}/sim_robustness_drift.csv")
wv = rb.pivot_table(index=["variant", "n_train", "rep", "shift"], columns="model", values="AUROC")
VN = {"genes20": "20 genes", "negbin": "Negative binomial counts", "lognormal": "Log-normal repertoire",
      "misannot": "10\\% misannotated cells", "combined": "All four combined"}
rl = [r"\begin{table}[!h]",
      r"\caption{Robustness of the scenario-B conclusions to the generative model (800-patient pool, 300 test "
      r"patients; 100 training replicates for $n=24$, 50 for $n=96$). Mean test AUROC of the naive pipeline and "
      r"K1+K2 at full and 10\% test coverage, mean paired difference at 10\% with the share of replicates favouring "
      r"K1+K2, and mean descriptor drift at 10\% TCR retention (between-patient SD): plug-in Gini--Simpson and the "
      r"largest absolute drift among the three K1 descriptors.}\label{tab:robust}",
      r"\centering\footnotesize\setlength{\tabcolsep}{3pt}",
      r"\begin{tabular}{@{}l c c c c c c c c@{}}", r"\toprule",
      r" & & \multicolumn{2}{c}{Full coverage} & \multicolumn{2}{c}{10\% coverage} & & \multicolumn{2}{c}{Drift}\\",
      r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(l){8-9}",
      r"Variant & $n$ & Naive & K1+K2 & Naive & K1+K2 & $\Delta$ (win) & Plug-in GS & K1 max\\", r"\midrule"]
for v in ("genes20", "negbin", "lognormal", "misannot", "combined"):
    dv = rdr[rdr.variant == v].set_index("descriptor").drift_SD_10pct
    k1max = dv[[c for c in dv.index if "K1" in c]].abs().max()
    for n in (24, 96):
        s1 = wv.loc[(v, n, slice(None), 1.0)]
        s0 = wv.loc[(v, n, slice(None), 0.1)]
        dd = s0["k1/k2"] - s0["naive/plain"]
        lab = VN[v] if n == 24 else ""
        rl.append(f"{lab} & {n} & {s1['naive/plain'].mean():.3f} & {s1['k1/k2'].mean():.3f} & {s0['naive/plain'].mean():.3f} & "
                  f"{s0['k1/k2'].mean():.3f} & {f3(dd.mean())} ({(dd > 0).mean()*100:.0f}\\%) & "
                  + (f"{f3(dv['Gini-Simpson plug-in (naive)'])} & {k1max:.2f}" if n == 24 else "&") + r"\\")
        stats[f"robust|{v}|{n}"] = {"naive_full": round(s1['naive/plain'].mean(), 3), "k1k2_full": round(s1['k1/k2'].mean(), 3),
                                    "naive_10": round(s0['naive/plain'].mean(), 3), "k1k2_10": round(s0['k1/k2'].mean(), 3),
                                    "delta10": round(dd.mean(), 3), "win10": round((dd > 0).mean(), 3)}
    stats[f"robust_drift|{v}"] = {"GS_plugin": round(dv['Gini-Simpson plug-in (naive)'], 2), "K1max": round(k1max, 2)}
rl += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
open(f"{TAB}/tab_robust.tex", "w").write("\n".join(rl) + "\n")
json.dump(stats, open(f"{R}/numbers_for_text.json", "w"), indent=1, default=str)
print("round-3 ok")
