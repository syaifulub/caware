"""Additional simulation analyses.

(1) Descriptor drift (pre-specified with the main study): for 300 scenario-B patients, each TCR
    descriptor is recomputed after retaining 50/25/10% of TCR observations; drift is the mean change
    in units of the full-coverage between-patient SD, and fidelity is the correlation with the
    latent clonality kap.
(2) Heterogeneous coverage failure (POST HOC, added after the uniform-shift analysis showed that
    reliability-based abstention gave little risk reduction): 30% of test patients are degraded to
    10% of RNA cells and TCR observations, the rest are left at full coverage (cf. P12/P13).
    Abstention rules: probability margin, K2 reliability, their rank average, and TCR-count QC.
"""
from __future__ import annotations

import os
import sys
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.stats import rankdata

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from caware.simulate import simulate_cohort  # noqa: E402
from caware.features import (tcr_naive, tcr_depth_invariant, clone_counts, coverage_observed)  # noqa: E402
from caware.evaluation import subsample_patient, metrics, risk_coverage  # noqa: E402
from caware.models import PatientClassifier  # noqa: E402
import run_simulation as RS  # noqa: E402

warnings.filterwarnings("ignore")
OUT = "results_sim"


def drift():
    rng = np.random.default_rng(42)
    coh = simulate_cohort(rng, 300, "signal", False)
    kap = np.array([p["truth"]["kap"] for p in coh])
    cs = float(np.percentile([coverage_observed(clone_counts(p["clonotypes"])) for p in coh], 5))
    names = ["evenness H/logS (naive)", "Gini-Simpson plug-in (naive)", "top-clone fraction (naive)",
             "Shannon at C* (K1)", "Gini-Simpson unbiased (K1)", "dominance q=3 (K1)"]
    res = {}
    for f in (1.0, 0.5, 0.25, 0.1):
        F = []
        for i, p in enumerate(coh):
            cl = p["clonotypes"] if f == 1.0 else subsample_patient(p["z"], p["cell_types"], p["clonotypes"],
                                                                    1.0, f, rng=900 + i)[2]
            x = clone_counts(cl)
            F.append(np.r_[tcr_naive(x), tcr_depth_invariant(x, cs)])
        res[f] = np.array(F)
    sd = res[1.0].std(axis=0, ddof=1)
    rows = []
    for f in (1.0, 0.5, 0.25, 0.1):
        for j, nm in enumerate(names):
            rows.append({"descriptor": nm, "retained": f,
                         "drift_SD": (np.nanmean(res[f][:, j]) - np.nanmean(res[1.0][:, j])) / sd[j],
                         "corr_kap": np.corrcoef(res[f][:, j], kap)[0, 1]})
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "sim_descriptor_drift.csv"), index=False)
    print(pd.DataFrame(rows).pivot(index="descriptor", columns="retained", values="drift_SD").round(3))


def mixed(reps24=200, reps96=100, workers=2, models=None, tag=""):
    models = models or (("naive", "plain"), ("naive", "v3f"), ("naive", "k2"), ("naive", "k2_simex"), ("k1", "plain"), ("k1", "simex_only"), ("k1", "k2"), ("k1", "k2_simex"))
    seed = 2024
    rng = np.random.default_rng(seed)
    pool = simulate_cohort(rng, 1200, "signal", False)
    test = simulate_cohort(rng, 400, "signal", False)
    degraded = rng.random(len(test)) < 0.30
    c_star = float(np.percentile([coverage_observed(clone_counts(p["clonotypes"])) for p in pool], 5))
    pats = []
    for i, p in enumerate(test):
        if degraded[i]:
            z, ct, cl = subsample_patient(p["z"], p["cell_types"], p["clonotypes"], 0.1, 0.1, rng=seed + i)
            p = dict(p, z=z, cell_types=ct, clonotypes=cl)
        pats.append(p)
    with Pool(workers) as pw:
        fpool = pw.map(RS._feat, [(p, c_star, seed + 10 + i) for i, p in enumerate(pool)], chunksize=20)
        ftest = pw.map(RS._feat, [(p, c_star, seed + 5000 + i) for i, p in enumerate(pats)], chunksize=20)
    ypool = np.array([f["y"] for f in fpool])
    ytest = np.array([f["y"] for f in ftest])
    ntcr = np.array([f["ntcr"] for f in ftest], float)
    P = {k: RS.stack(fpool, k) for k in ("naive", "k1")}
    T = {k: RS.stack(ftest, k) for k in ("naive", "k1")}
    pos, neg = np.where(ypool == 1)[0], np.where(ypool == 0)[0]
    rows, rc = [], []
    for n_train, reps in ((24, reps24), (96, reps96)):
        r_rng = np.random.default_rng(seed + n_train)
        for r in range(reps):
            idx = np.r_[r_rng.choice(pos, n_train // 3, replace=False),
                        r_rng.choice(neg, n_train - n_train // 3, replace=False)]
            for feat, meth in models:
                X, V = P[feat]
                clf = PatientClassifier(RS.GROUPS, method=meth, seed=r).fit(X[idx], ypool[idx], V[idx])
                p, s = clf.predict(T[feat][0], T[feat][1] if meth != "plain" else None)
                m_all = metrics(ytest, p)
                m_deg = metrics(ytest[degraded], p[degraded])
                rows.append({"n_train": n_train, "rep": r, "model": f"{feat}/{meth}",
                             **{k + "_all": v for k, v in m_all.items()},
                             **{k + "_degraded": v for k, v in m_deg.items()}})
                if (meth in ("k2", "k2_simex") or (feat, meth) == ("naive", "plain")) and not tag:
                    margin = -np.abs(p - 0.5)
                    rules = {"margin": margin, "qc_ntcr": -ntcr}
                    if meth == "k2":
                        rules["reliability"] = s
                        rules["combined"] = rankdata(margin) + rankdata(s)
                    for rule, score in rules.items():
                        for row in risk_coverage(ytest, p, score):
                            rc.append({"n_train": n_train, "rep": r, "model": f"{feat}/{meth}", "rule": rule, **row})
        print("mixed", n_train, "done", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, f"sim_mixed_shift_metrics{tag}.csv"), index=False)
    pd.DataFrame(rc).to_csv(os.path.join(OUT, f"sim_mixed_shift_risk_coverage{tag}.csv"), index=False)
    with open(os.path.join(OUT, f"sim_mixed_meta{tag}.txt"), "w") as fh:
        fh.write(f"c_star={c_star}\nfraction_degraded={degraded.mean()}\nprevalence_test={ytest.mean()}\n")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    drift()
    mixed()
