"""Main-text figure 'Closed-form computation' (v36): variance accuracy at 25% depth and computing time.
Reads results_real/amend_v13/. Usage: FIGOUT=<manuscript>/figures python make_fig_closed.py"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

OUT = os.environ.get("FIGOUT", "figures")
R = "results_real/amend_v13"
plt.rcParams.update({"font.size": 7.5, "axes.titlesize": 7.5, "axes.labelsize": 7.5, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "axes.titlelocation": "left", "savefig.bbox": "tight", "savefig.dpi": 400})
BLUE, GREY = "#257de0", "#6B6B6B"
NAMES = {"Gini-Simpson unbiased (K1)": "Gini–Simpson, unbiased", "dominance q=3 (K1)": "Dominance (q = 3)",
         "Shannon at C* (K1)": "Entropy at C*"}


def block(f):
    if f.startswith("RNA global"):
        return "RNA means, all cells"
    if f.startswith("RNA CD8"):
        return "RNA means, CD8 cells"
    if f.startswith("CLR"):
        return "Composition (CLR)"
    return NAMES.get(f)


s = pd.read_csv(f"{R}/V13_1_variance_summary.csv")
s["block"] = s.feature.map(block)
order = ["RNA means, all cells", "RNA means, CD8 cells", "Composition (CLR)", "Gini–Simpson, unbiased",
         "Dominance (q = 3)", "Entropy at C*"]
g = s.dropna(subset=["block"])
g = g[g.fraction == 0.25].groupby("block")[["ratio_closed", "ratio_boot"]].median().loc[order]
tm = pd.read_csv(f"{R}/V13_5_feature_time.csv")
q5 = json.load(open(f"{R}/V13_5_qc_time.json"))
t_feat = (tm[tm.kind == "k1"].t_bootstrap.median(), tm[tm.kind == "k1"].t_closed.median())
t_qc = (q5["time_subsampling_s"], q5["time_closed_form_s"])
floor = 0.2
fig, (a, b) = plt.subplots(1, 2, figsize=(5.15, 2.4), gridspec_kw=dict(width_ratios=[1.55, 1]))
y = np.arange(len(order))[::-1]
a.axvspan(0.8, 1.25, color="#e8eef8", zorder=0, lw=0)
a.axvline(1.0, color=GREY, lw=0.8, ls=":", zorder=1)
for yi, (bl, r) in zip(y, g.iterrows()):
    xc = max(r.ratio_closed, floor)
    a.plot([r.ratio_boot, xc], [yi, yi], color="#cccccc", lw=1, zorder=2)
    a.scatter(r.ratio_boot, yi, s=26, facecolor="white", edgecolor=GREY, lw=1.2, zorder=3, label="Bootstrap" if yi == y[0] else None)
    a.scatter(xc, yi, s=26, marker="s", color=BLUE, zorder=4, label="Closed form" if yi == y[0] else None)
    if r.ratio_closed < floor:
        a.text(0.25, yi - 0.55, "closed form failed (0.01); bootstrap kept", fontsize=7, va="center", color=GREY)
a.set_yticks(y); a.set_yticklabels(order)
a.set_xlim(0.15, 1.75); a.set_ylim(-1.1, len(order) + 0.6); a.set_xticks([0.5, 1.0, 1.5])
a.set_xlabel("Estimated / true variance (25% depth)"); a.set_title("Variance accuracy")
a.legend(loc="upper left", frameon=False, handletextpad=0.2, borderaxespad=0.0, ncol=2, columnspacing=0.8)
a.text(-0.62, 1.02, "A", transform=a.transAxes, fontweight="bold", fontsize=8.5)
for yi, (tb, tc) in zip([1, 0], [t_feat, t_qc]):
    b.plot([tc, tb], [yi, yi], color="#cccccc", lw=1, zorder=1)
    b.scatter(tb, yi, s=26, facecolor="white", edgecolor=GREY, lw=1.2, zorder=3)
    b.scatter(tc, yi, s=26, marker="s", color=BLUE, zorder=4)
    b.text(tb, yi + 0.18, f"{tb:.2g} s", va="bottom", ha="center", fontsize=7, color=GREY)
    b.text(tc, yi - 0.18, f"{tc:.2g} s", va="top", ha="center", fontsize=7, color=BLUE)
b.set_xscale("log"); b.set_xlim(0.01, 300); b.set_xticks([0.1, 1, 10, 100]); b.set_xticklabels(["0.1", "1", "10", "100"])
b.minorticks_off()
b.set_yticks([1, 0]); b.set_yticklabels(["Features,\nper patient", "Label-free curve,\n29 samples"]); b.set_ylim(-0.6, 1.6)
b.set_xlabel("Wall-clock time (s, log scale)"); b.set_title("Computing time")
b.text(-0.62, 1.02, "B", transform=b.transAxes, fontweight="bold", fontsize=8.5)
fig.tight_layout(w_pad=2.0)
fig.savefig(os.path.join(OUT, "fig12_closed.pdf"))
print("saved", os.path.join(OUT, "fig12_closed.pdf"))
