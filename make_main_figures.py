"""All main-text figures at their printed width (5.15 in = sn-jnl text width) so that fonts print at 7-8 pt.
Fig. 1 framework; Fig. 2 descriptor drift; Fig. 3 theory check; Fig. 4 real-data evidence (discrimination, P1,
calibration); Fig. 5 depth specification. Reads only stored results (results_sim/, results_real/) except Fig. 4,
which recomputes the development LOPO predictions of the no-TCR sub-models for bootstrap intervals (asserted equal
to the stored point estimates)."""
import json
import os
import sys
import tempfile
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from caware.theory import min_cells_for_slope  # noqa: E402

warnings.filterwarnings("ignore")
OUT = os.environ.get("FIGOUT", "../ov/figures")
W = 5.15
C1, C2, C3 = "#257de0", "#f47230", "#00b894"
GREY_D, GREY_L, INK, INK2 = "#5c5c5c", "#9c9c9c", "#191919", "#666666"
plt.rcParams.update({"font.size": 7.5, "axes.titlesize": 7.5, "axes.labelsize": 7.5, "legend.fontsize": 6.6,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
                     "pdf.fonttype": 42, "axes.titleweight": "bold", "axes.titlelocation": "left"})


def save(fig, name):
    for e in ("pdf", "png"):
        fig.savefig(f"{OUT}/{name}.{e}", dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


# ---------------- Fig. 1 framework ----------------
T1, T2, T3, T0 = "#dbe9fa", "#d6f3ec", "#fde3d6", "#f2f2f2"
E1, E2, E3, E0 = "#257de0", "#00a383", "#f47230", "#9c9c9c"
fig, ax = plt.subplots(figsize=(W, 3.0))
ax.set_xlim(0, 100); ax.set_ylim(0, 64); ax.axis("off")


def box(x, y, w, h, title, body, fc, ec, body_dy=10.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2", fc=fc, ec=ec, lw=1.0))
    ax.text(x + w / 2, y + h - 1.3, title, ha="center", va="top", fontsize=7.2, weight="bold", color=INK, linespacing=1.1)
    ax.text(x + w / 2, y + h - body_dy, body, ha="center", va="top", fontsize=6.6, color=INK, linespacing=1.3)


def arrow(x0, y0, x1, y1, ls="-"):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=8, lw=1.0, color=INK2, ls=ls))


box(0.5, 31, 17, 32, "Sample", "leukapheresis\nscRNA +\nscTCR\n\nunequal\ncells, TCRs", T0, E0, body_dy=6.5)
box(20.5, 31, 26.5, 32, "K1  depth-\ninvariant", "cell-type means\nCLR composition\nShannon at $C^\\ast$\nunbiased Simpson\n$q{=}3$ dominance", T1, E1)
box(50, 31, 30, 32, "K2  error-\npropagated", "bootstrap variance $\\hat v_{ij}$\nshrinkage $\\hat x = r\\,w$\n$\\hat p=\\mathrm{logit}^{-1}\\!\\left(\\frac{\\eta}{\\sqrt{1+\\pi s^2/8}}\\right)$", T2, E2)
box(83, 31, 16.5, 32, "Output", "calibrated\nprobability\n\n+ reliability\n$s_i$", T0, E0, body_dy=6.5)
arrow(18.2, 47, 20.1, 47); arrow(47.5, 47, 49.6, 47); arrow(80.5, 47, 82.6, 47)
box(0.5, 1, 17, 25, "Negative\ncontrol", "coverage-\nonly model", T0, E0)
box(20.5, 1, 37.5, 25, "Theory", "slope under coverage shift\n$\\gamma=(\\lambda_1/\\lambda_0)(s_0/s_1)$\ncorrection cannot fix it\ndepth specification", T3, E3, body_dy=6.0)
box(61, 1, 38.5, 25, "Label-free QC, K3", "in-silico subsampling\nexpected slope, AUROC\nK3: train full, test degraded", T3, E3, body_dy=6.0)
arrow(55, 26.6, 55, 30.4, ls="--"); arrow(58.5, 13, 60.6, 13); arrow(72, 30.4, 72, 26.6, ls="--")
save(fig, "fig01_framework")

# ---------------- Fig. 2 descriptor drift ----------------
dr = pd.read_csv("results_sim/sim_descriptor_drift.csv")
pairs = [("Shannon family", "evenness H/logS (naive)", "Shannon at C* (K1)"),
         ("Simpson (q = 2)", "Gini-Simpson plug-in (naive)", "Gini-Simpson unbiased (K1)"),
         ("Dominance (q = 3)", "top-clone fraction (naive)", "dominance q=3 (K1)")]
fig, axs = plt.subplots(1, 3, figsize=(W, 1.95), sharey=True)
for ax, (title, nv, k1) in zip(axs, pairs):
    for name, col, mk, lab in ((nv, C2, "s", "Plug-in (naive)"), (k1, C1, "o", "Depth-invariant (K1)")):
        d = dr[dr.descriptor == name].sort_values("retained")
        ax.plot(d.retained * 100, d.drift_SD, color=col, marker=mk, lw=1.6, ms=4, label=lab)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xscale("log"); ax.set_xticks([10, 25, 50, 100]); ax.set_xticklabels(["10", "25", "50", "100"])
    ax.minorticks_off(); ax.set_title(title)
axs[1].set_xlabel("TCR observations retained (%)")
axs[0].set_ylabel("Mean drift (SD)")
axs[0].legend(frameon=False, loc="lower left", handlelength=1.4)
fig.tight_layout(w_pad=0.6)
save(fig, "fig05_descriptor_drift")

# ---------------- Fig. 3 theory check ----------------
gc = pd.read_csv("results_sim/theory_gaussian_check.csv")
dg = pd.read_csv("results_sim/theory_diagnostic_check.csv")
b1 = dg[dg["shift"] == 1.0].set_index(["features", "n_train", "rep"])
dg = dg.join(b1[["observed_slope_naive", "predicted_slope_naive"]], on=["features", "n_train", "rep"], rsuffix="_f1")
dg["obs_rel"] = dg.observed_slope_naive / dg.observed_slope_naive_f1
dg["pred_rel"] = dg.predicted_slope_naive / dg.predicted_slope_naive_f1
med = dg.groupby(["features", "n_train", "shift"])[["obs_rel", "pred_rel"]].median()
dc = pd.read_csv("results_sim/depth_curve_check.csv")
b1c = dc[dc["shift"] == 1.0].set_index(["features", "n_train", "rep"])
dc = dc.join(b1c[["pred_auc_k2", "obs_auc_k2", "pred_auc_plain", "obs_auc_plain"]], on=["features", "n_train", "rep"], rsuffix="_1")
for c in ("k2", "plain"):
    dc["pd_" + c] = dc["pred_auc_" + c] - dc["pred_auc_" + c + "_1"]
    dc["od_" + c] = dc["obs_auc_" + c] - dc["obs_auc_" + c + "_1"]
dcm = dc.groupby(["features", "n_train", "shift"])[["pd_k2", "od_k2", "pd_plain", "od_plain"]].mean()
fig, axs = plt.subplots(1, 3, figsize=(W, 2.05))
ax = axs[0]
ax.plot([0, 1.1], [0, 1.1], color=INK2, lw=0.8)
ax.scatter(gc.theory_naive, gc.observed_naive, color=C1, marker="o", s=16, label="Trained at training depth", zorder=3, edgecolor="white", linewidth=0.5)
ax.scatter(gc.theory_corrected, gc.observed_corrected, color=C2, marker="s", s=16, label="Error-free coefficients", zorder=3, edgecolor="white", linewidth=0.5)
ax.scatter([1.0] * len(gc), gc.observed_propagated, color=C3, marker="^", s=18, label="Error-propagated (K2)", zorder=3, edgecolor="white", linewidth=0.5)
ax.set_xlabel("Slope predicted by theory"); ax.set_ylabel("Observed slope")
ax.set_title("A  Gaussian check"); ax.set_ylim(0, 1.25)
ax.legend(frameon=False, loc="upper left", handletextpad=0.2, fontsize=6.3, labelspacing=0.25, borderaxespad=0.2, markerscale=1.2)
ax = axs[1]
ax.plot([0.45, 1.05], [0.45, 1.05], color=INK2, lw=0.8)
for (feat, n), col, mk in ((("naive", 24), C2, "s"), (("naive", 96), C2, "D"), (("k1", 24), C1, "o"), (("k1", 96), C1, "^")):
    s_ = med.loc[(feat, n)]
    ax.scatter(s_.pred_rel, s_.obs_rel, color=col, marker=mk, s=18, edgecolor="white", linewidth=0.5, zorder=3,
               label=f"{'Naive' if feat == 'naive' else 'K1'}, n = {n}")
ax.set_xlabel("Label-free predicted slope"); ax.set_ylabel("Observed (relative)")
ax.set_title("B  Calibration"); ax.legend(frameon=False, loc="upper left", handletextpad=0.2, fontsize=6.3, labelspacing=0.25, borderaxespad=0.2, markerscale=1.2)
ax = axs[2]
ax.plot([-0.04, 0.005], [-0.04, 0.005], color=INK2, lw=0.8)
for (feat, col_), col, mk, lab in ((("naive", "plain"), C2, "s", "Naive"), (("k1", "k2"), C1, "o", "K1 + K2")):
    for n, mk2 in ((24, mk), (96, "D" if mk == "s" else "^")):
        s_ = dcm.loc[(feat, n)]
        s_ = s_[s_.index < 1.0]
        ax.scatter(s_["pd_" + col_], s_["od_" + col_], color=col, marker=mk2, s=18, edgecolor="white", linewidth=0.5, zorder=3,
                   label=f"{lab}, n = {n}")
ax.set_xlabel("Predicted AUROC change"); ax.set_ylabel("Observed change")
ax.set_title("C  Discrimination"); ax.set_ylim(-0.04, 0.025)
ax.legend(frameon=False, loc="upper left", handletextpad=0.2, fontsize=6.3, labelspacing=0.25, borderaxespad=0.2, markerscale=1.2)
fig.tight_layout(w_pad=0.5)
save(fig, "fig08_theory_check")

# ---------------- Fig. 5 depth specification ----------------
dsp = pd.read_csv("results_sim/depth_spec.csv")
fig, axs = plt.subplots(1, 2, figsize=(W, 2.0))
ax = axs[0]
n0s = np.geomspace(200, 10000, 60)
for rho, col, ls in ((0.001, C2, "-"), (0.003, GREY_D, "--"), (0.01, C1, "-"), (0.03, C3, "-")):
    n1 = [min_cells_for_slope(0.9, rho, n0, 1.0) for n0 in n0s]
    ax.plot(n0s, n1, color=col, ls=ls, lw=1.6, label=f"$\\rho$ = {rho:g}")
ax.plot(n0s, n0s, color=INK2, lw=0.8, ls=":")
ax.text(5200, 6500, "same depth", fontsize=6.5, color=INK2, rotation=33)
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("Training depth (cells or TCRs per sample)"); ax.set_ylabel("Depth needed at deployment")
ax.set_title("A  Theory: slope $\\geq$ 0.9")
ax.legend(frameon=False, loc="upper left", handlelength=1.6)
ax = axs[1]
FULL = 3245
for m, col, mk in (("Naive", C2, "s"), ("K1", C3, "^"), ("K1+K2", C1, "o")):
    g = dsp[(dsp.model == m) & (dsp.n_train == 96)]
    xs = [0.1, 0.25, 0.5, 1.0]
    ys = [g[f"slope_f{f}"].iloc[0] if f < 1 else np.nan for f in xs]
    ys[-1] = 1.0 if m != "Naive" else np.nan
    ax.plot([x * FULL for x in xs[:3]], ys[:3], color=col, marker=mk, lw=1.6, ms=4, label=m)
ax.axhline(0.9, color=INK2, lw=0.8, ls="--")
ax.text(340, 0.905, "target 0.9", fontsize=6.5, color=INK2, va="bottom")
ax.set_xscale("log")
ax.set_xticks([325, 811, 1622]); ax.set_xticklabels(["324", "811", "1,622"]); ax.minorticks_off()
ax.set_xlabel("Cells per test sample (trained at 3,245)"); ax.set_ylabel("Median calibration slope")
ax.set_title("B  Simulated deployment")
ax.legend(frameon=False, loc="lower right")
fig.tight_layout(w_pad=1.0)
save(fig, "fig11_depth_spec")

# ---------------- Fig. 4 real-data evidence ----------------
import run_real_data as R  # noqa: E402
from caware.models import PatientClassifier  # noqa: E402
DATA = os.environ.get("CAWARE_DATA", "data")
dev, genes, _ = R.load_inputs(f"{DATA}/gse290722_cells.csv.gz", f"{DATA}/gse290722_tcr.csv.gz",
                              f"{DATA}/gse290722_labels.csv", f"{DATA}/gse290722_types.json")
empty = os.path.join(tempfile.mkdtemp(), "t.csv")
pd.DataFrame(columns=["patient", "clonotype"]).to_csv(empty, index=False)
ext, g_ext, _ = R.load_inputs(f"{DATA}/ext9/ext9_cells.csv.gz", empty, f"{DATA}/ext9/ext9_labels_text.csv", f"{DATA}/ext9/ext9_types.json")
gl = [g for g in genes if g in g_ext]
for p in dev:
    p["z"] = p["z"][:, [genes.index(g) for g in gl]]
G = len(gl)
fc = R.FeatureCache(64, 0)
y = np.array([p["y"] for p in dev])
SUB = np.r_[np.arange(2 * G), np.arange(2 * G + 3, 2 * G + 7)]
GR = np.array([0] * G + [1] * G + [3] * 4)
SPEC = {"naive": ("naive", "plain", SUB, GR), "k1k2": ("k1", "k2", SUB, GR), "free": ("k1", "plain", np.arange(G), np.zeros(G, int))}


def lopo(rep, est, keep, groups):
    pr = np.full(len(dev), np.nan)
    for i in range(len(dev)):
        tr = [j for j in range(len(dev)) if j != i]
        c = R.c_star_of([dev[j] for j in tr])
        X, V, _ = R.design([dev[j] for j in tr], [dev[j]["patient"] for j in tr], rep, c, fc, G, gl)
        clf = PatientClassifier(groups, est, seed=0).fit(X[:, keep], y[tr], V[:, keep])
        Xt, Vt, _ = R.design([dev[i]], [dev[i]["patient"]], rep, c, fc, G, gl)
        pr[i] = clf.predict(Xt[:, keep], Vt[:, keep] if est != "plain" else None)[0][0]
    return pr


def boot(yy, p, seed=2026):
    rng = np.random.default_rng(seed)
    pos, neg = np.where(yy == 1)[0], np.where(yy == 0)[0]
    b = [roc_auc_score(yy[k], p[k]) for k in (np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))] for _ in range(2000))]
    return roc_auc_score(yy, p), np.percentile(b, 2.5), np.percentile(b, 97.5)


devsub = {k: boot(y, lopo(*v)) for k, v in SPEC.items()}
ref = pd.read_csv("results_real/amend_v9/v9_dev_lopo_submodels.csv").set_index("model").AUROC
fr = pd.read_csv("results_real/amend_v10/V10_3_annotation_free.csv").set_index("model")
assert abs(devsub["naive"][0] - ref["naive plain"]) < 1e-9 and abs(devsub["k1k2"][0] - ref["k1 k2"]) < 1e-9
assert abs(devsub["free"][0] - fr.loc["all-cell genes plain", "dev_AUROC"]) < 1e-9
E = pd.read_csv("results_real/amend_v9/v9_external_metrics.csv").set_index("model")
rows = [("Full model, naive", "dev", C2, 0.764, 0.56, 0.92), ("Full model, K1+K2", "dev", C1, 0.798, 0.60, 0.96),
        ("Coverage only (TCR/RNA cell)", "dev", GREY_D, 0.630, 0.41, 0.82),
        ("No-TCR sub-model, naive", "dev", C2, *devsub["naive"]), ("No-TCR sub-model, K1+K2", "dev", C1, *devsub["k1k2"]),
        ("Annotation-free sub-model", "dev", C3, *devsub["free"]),
        ("No-TCR sub-model, naive", "ext", C2, *E.loc["naive plain", ["AUROC", "lo", "hi"]]),
        ("No-TCR sub-model, K1+K2", "ext", C1, *E.loc["k1 k2", ["AUROC", "lo", "hi"]]),
        ("Annotation-free sub-model", "ext", C3, *fr.loc["all-cell genes plain", ["ext_AUROC", "ext_lo", "ext_hi"]])]
pd.DataFrame(rows, columns=["label", "cohort", "colour", "AUROC", "lo", "hi"]).drop(columns="colour").to_csv("results_real/fig_real_evidence_values.csv", index=False)
fig = plt.figure(figsize=(W, 3.55))
gs = fig.add_gridspec(2, 3, height_ratios=[1.45, 1], hspace=0.55, wspace=0.75)
a = fig.add_subplot(gs[0, :])
ypos = [9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 2.0, 1.0, 0.0]
for (lab, coh, col, auc, lo, hi), yy in zip(rows, ypos):
    a.plot([lo, hi], [yy, yy], color=col, lw=1.5, solid_capstyle="round")
    a.scatter([auc], [yy], s=22, color=col if coh == "dev" else "white", edgecolor=col, linewidth=1.4, zorder=3)
    a.text(1.005, yy, f"{auc:.3f}", va="center", ha="left", fontsize=6.8)
a.axvline(0.5, color=INK2, lw=0.8, ls=":")
a.set_yticks(ypos); a.set_yticklabels([r[0] for r in rows]); a.set_xlim(0.2, 1.0); a.set_ylim(-0.7, 10.4)
a.set_xlabel("AUROC (95% bootstrap interval)"); a.grid(axis="y", visible=False)
a.text(0.21, 9.75, "Development GSE290722, 29 patients, nested LOPO (filled)", fontsize=6.8, weight="bold")
a.text(0.21, 2.75, "External GSE267097, 40 patients, no TCR (open)", fontsize=6.8, weight="bold")
a.set_title("A  Discrimination")
# B P1
b = fig.add_subplot(gs[1, 0])
v5 = json.load(open("results_real/amend_v5/amendment_v5_summary.json"))["A0_P1_gatekeeper"]
V10 = json.load(open("results_real/amend_v10/V10_summary.json"))["V10_1"]
v10 = V10["replication"]
pl = [v5["median_change_plugin"], v10["median_change_plugin"]]
k1 = [v5["median_change_K1"], v10["median_change_K1"]]
for x, p_, k_ in zip([0, 1], pl, k1):
    b.plot([x, x], [k_, p_], color="#cccccc", lw=1.1, zorder=1)
b.scatter([0, 1], pl, s=22, color=C2, zorder=3, label="Plug-in")
b.scatter([0, 1], k1, s=22, color=C1, marker="s", zorder=3, label="Unbiased (K1)")
pv = [v5["wilcoxon_p_one_sided"], v10["wilcoxon_p_one_sided"]]
for x, p_, top in zip([0, 1], pv, pl):
    b.text(x, top + 0.024, f"p = {p_:.3f}", ha="center", va="bottom", fontsize=6.3)
b.set_xticks([0, 1]); b.set_xticklabels([f"Dev.\nn = {v5['n']}", f"Repl.\nn = {v10['n']}"])
b.set_xlim(-0.6, 1.6); b.set_ylim(0, 0.32); b.set_yticks([0, 0.1, 0.2, 0.3]); b.set_ylabel("Median |change| (SD)")
b.legend(frameon=False, loc="upper left", handletextpad=0.2, borderaxespad=0.1, fontsize=6.0, labelspacing=0.2)
b.grid(axis="x", visible=False)
b.set_title(f"B  P1 (combined p = {V10['stouffer_p']:.3f})", loc="left", x=-0.35)
# C, D calibration


def calib(ax, yy, preds, title):
    ax.plot([0, 1], [0, 1], color=INK2, lw=0.8)
    grid = np.linspace(0.02, 0.98, 50)
    for name, p, col, mk in preds:
        lp = np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))
        m = LogisticRegression(penalty=None).fit(lp[:, None], yy)
        lg = np.log(grid / (1 - grid))
        ax.plot(grid, m.predict_proba(lg[:, None])[:, 1], color=col, lw=1.5,
                label=f"{name} ({m.coef_[0][0]:.2f})")
        q = pd.qcut(p, 3, labels=False, duplicates="drop")
        for k in np.unique(q):
            ax.scatter(p[q == k].mean(), yy[q == k].mean(), color=col, marker=mk, s=18, zorder=3, edgecolor="white", linewidth=0.5)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_yticks([0, 0.5, 1]); ax.set_xticks([0, 0.5, 1])
    ax.set_xlabel("Predicted probability"); ax.set_ylabel("Observed proportion")
    ax.set_title(title)
    ax.legend(frameon=False, loc="upper left", handlelength=0.9, handletextpad=0.3, borderaxespad=0.0, fontsize=6.0, labelspacing=0.2)


oof = pd.read_csv("results_real/full/oof_predictions.csv")
calib(fig.add_subplot(gs[1, 1]), oof.y.values, [("Naive", oof["naive_plain(V3E-like)"].values, C2, "s"),
                                               ("K1+K2", oof["k1_k2(proposed)"].values, C1, "o")], "C  Development")
pe = pd.read_csv("results_real/amend_v9/v9_external_predictions.csv")
calib(fig.add_subplot(gs[1, 2]), pe.y.values, [("Naive", pe["naive plain"].values, C2, "s"),
                                               ("K1+K2", pe["k1 k2"].values, C1, "o")], "D  External, no TCR")
save(fig, "fig10_real_evidence")
print("figures ok")
