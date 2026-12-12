"""Power of the outcome-free analysis P1 with 29 patients (fourth round).

100 simulated 29-patient cohorts (scenario B). For each cohort: (i) Spearman correlation of each
repertoire descriptor with log TCR count (rate of p < 0.05); (ii) per patient, absolute standardized
change after retaining 25% of TCR observations (one seed); Wilcoxon signed-rank test of plug-in versus
K1 absolute change for the Gini-Simpson pair (rate of p < 0.05, with K1 change smaller).
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from caware.simulate import simulate_cohort  # noqa: E402
from caware.features import tcr_naive, tcr_depth_invariant, clone_counts, coverage_observed  # noqa: E402

warnings.filterwarnings("ignore")
NAMES = ["evenness (plug-in)", "Gini-Simpson (plug-in)", "top-clone (plug-in)",
         "Shannon at C* (K1)", "Gini-Simpson unbiased (K1)", "dominance q=3 (K1)"]

if __name__ == "__main__":
    rows = []
    for r in range(100):
        rng = np.random.default_rng(9000 + r)
        coh = simulate_cohort(rng, 29, "signal", False)
        cs = float(np.percentile([coverage_observed(clone_counts(p["clonotypes"])) for p in coh], 5))
        full, sub, ntcr = [], [], []
        for p in coh:
            cl = np.asarray(p["clonotypes"])
            x = clone_counts(cl)
            full.append(np.r_[tcr_naive(x), tcr_depth_invariant(x, cs)])
            k = max(3, int(round(0.25 * len(cl))))
            xs = clone_counts(cl[rng.choice(len(cl), size=k, replace=False)])
            sub.append(np.r_[tcr_naive(xs), tcr_depth_invariant(xs, cs)])
            ntcr.append(len(cl))
        full, sub, ntcr = np.array(full), np.array(sub), np.array(ntcr, float)
        sd = np.nanstd(full, axis=0, ddof=1)
        chg = np.abs(sub - full) / sd
        for j, nm in enumerate(NAMES):
            rho, pv = spearmanr(np.log1p(ntcr), full[:, j], nan_policy="omit")
            rows.append({"rep": r, "descriptor": nm, "spearman": rho, "spearman_p": pv,
                         "mean_abs_change": np.nanmean(chg[:, j])})
        ok = ~np.isnan(chg[:, 1]) & ~np.isnan(chg[:, 4])
        w = wilcoxon(chg[ok, 1], chg[ok, 4])
        rows.append({"rep": r, "descriptor": "paired GS plug-in vs K1", "spearman": np.nan,
                     "spearman_p": w.pvalue, "mean_abs_change": np.nanmean(chg[ok, 1] - chg[ok, 4])})
    pd.DataFrame(rows).to_csv("results_sim/design_C_P1_power.csv", index=False)
    print("done")
