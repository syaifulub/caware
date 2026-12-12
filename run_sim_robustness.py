"""Robustness of the scenario-B conclusions to the generative model (third round).

For each variant in caware/simulate_variants.py: 800-patient training pool, 300 test patients at full
and 10% coverage, training sets n = 24 (100 replicates) and n = 96 (50 replicates); models naive/plain,
naive/v3f, naive/k2, k1/plain, k1/k2, coverage-only and oracle. Descriptor drift at 10% TCR retention
is also recorded for each variant (300 patients).
"""
import os
import sys
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from caware.simulate_variants import simulate_cohort_variant, n_genes, VARIANTS  # noqa: E402
from caware.features import (patient_features, coverage_observed, clone_counts, coverage_covariates,  # noqa: E402
                             tcr_naive, tcr_depth_invariant)
from caware.models import PatientClassifier  # noqa: E402
from caware.evaluation import metrics, subsample_patient  # noqa: E402

warnings.filterwarnings("ignore")
OUT = "results_sim"
METHODS = [("naive", "plain"), ("naive", "v3f"), ("naive", "k2"), ("k1", "plain"), ("k1", "k2"),
           ("cov", "plain"), ("oracle", "plain")]


def _feat(args):
    p, c_star, seed = args
    out = {"y": p["y"], "cov": coverage_covariates(len(p["z"]), len(p["clonotypes"]))}
    for kind in ("naive", "k1"):
        out[kind] = patient_features(p["z"], p["cell_types"], p["clonotypes"], kind, c_star=c_star,
                                     n_boot=32, rng=seed, analytic_rna_var=True)
    t = p["truth"]
    out["oracle"] = np.array([np.log(t["cd8_share"] / (1 - t["cd8_share"])), t["zeta"], t["kap"]])
    return out


def stack(F, key):
    if key in ("naive", "k1"):
        return np.vstack([f[key][0] for f in F]), np.vstack([f[key][1] for f in F])
    return np.vstack([f[key] for f in F]), None


def run_variant(variant, k):
    seed = 3000 + 100 * k
    rng = np.random.default_rng(seed)
    pool = simulate_cohort_variant(rng, 800, "signal", False, variant)
    test = simulate_cohort_variant(rng, 300, "signal", False, variant)
    c_star = float(np.percentile([coverage_observed(clone_counts(p["clonotypes"])) for p in pool], 5))
    G = n_genes(variant)
    groups = np.array([0] * G + [1] * G + [2] * 3 + [3] * 4)
    with Pool(2) as pw:
        fpool = pw.map(_feat, [(p, c_star, seed + i) for i, p in enumerate(pool)], chunksize=20)
        ftest = {}
        for f in (1.0, 0.1):
            pats = []
            for i, p in enumerate(test):
                if f < 1:
                    z, ct, cl = subsample_patient(p["z"], p["cell_types"], p["clonotypes"], f, f, rng=seed + 7 * i)
                    p = dict(p, z=z, cell_types=ct, clonotypes=cl)
                pats.append(p)
            ftest[f] = pw.map(_feat, [(p, c_star, seed + 5000 + i) for i, p in enumerate(pats)], chunksize=20)
    # descriptor drift (TCR only) on the test patients
    drift = []
    full = np.array([np.r_[tcr_naive(clone_counts(p["clonotypes"])), tcr_depth_invariant(clone_counts(p["clonotypes"]), c_star)] for p in test])
    sub = np.array([np.r_[tcr_naive(clone_counts(c)), tcr_depth_invariant(clone_counts(c), c_star)]
                    for c in (subsample_patient(p["z"], p["cell_types"], p["clonotypes"], 1.0, 0.1, rng=seed + 9 * i)[2]
                              for i, p in enumerate(test))])
    names = ["evenness (naive)", "Gini-Simpson plug-in (naive)", "top-clone fraction (naive)",
             "Shannon at C* (K1)", "Gini-Simpson unbiased (K1)", "dominance q=3 (K1)"]
    sd = np.nanstd(full, axis=0, ddof=1)
    for j, nm in enumerate(names):
        drift.append({"variant": variant, "descriptor": nm, "drift_SD_10pct": (np.nanmean(sub[:, j]) - np.nanmean(full[:, j])) / sd[j]})
    ypool = np.array([f["y"] for f in fpool])
    ytest = np.array([f["y"] for f in ftest[1.0]])
    pos, neg = np.where(ypool == 1)[0], np.where(ypool == 0)[0]
    P = {k: stack(fpool, k) for k in ("naive", "k1", "cov", "oracle")}
    Tt = {f: {k: stack(ftest[f], k) for k in ("naive", "k1", "cov", "oracle")} for f in (1.0, 0.1)}
    rows = []
    for n_train, reps in ((24, 100), (96, 50)):
        r_rng = np.random.default_rng(seed + n_train)
        for r in range(reps):
            idx = np.r_[r_rng.choice(pos, n_train // 3, replace=False),
                        r_rng.choice(neg, n_train - n_train // 3, replace=False)]
            for feat, meth in METHODS:
                X, V = P[feat]
                g = groups if feat in ("naive", "k1") else np.zeros(X.shape[1], int)
                clf = PatientClassifier(g, method=meth, seed=r).fit(X[idx], ypool[idx], None if V is None else V[idx])
                for f in (1.0, 0.1):
                    Xt, Vt = Tt[f][feat]
                    p, _ = clf.predict(Xt, Vt if meth != "plain" else None)
                    rows.append({"variant": variant, "n_train": n_train, "rep": r, "model": f"{feat}/{meth}",
                                 "shift": f, **metrics(ytest, p)})
    print(variant, "done", flush=True)
    return rows, drift


if __name__ == "__main__":
    rows, drifts = [], []
    for k, v in enumerate(VARIANTS):
        r, d = run_variant(v, k)
        rows += r
        drifts += d
        pd.DataFrame(rows).to_csv(os.path.join(OUT, "sim_robustness_long.csv"), index=False)
        pd.DataFrame(drifts).to_csv(os.path.join(OUT, "sim_robustness_drift.csv"), index=False)
