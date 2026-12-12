"""Simulation study for the coverage-aware framework (K1-K3).

Pre-specified design (fixed before any run):
  Scenarios
    A  null biology, depth-confounded training and test  -> spurious discrimination from depth
    B  biological signal, no depth confounding           -> efficiency, calibration, coverage shift
    C  biological signal, depth-confounded training, unconfounded test -> transportability
  Training sets: n = 24 (8 positives; 200 replicates) and n = 96 (32 positives; 100 replicates),
    drawn without replacement from a 1,200-patient training pool per scenario.
  Test sets: 400 independent patients per scenario; coverage shift applied to the same test patients
    by retaining 50%, 25% or 10% of RNA cells and TCR observations (models trained at full coverage).
  Methods: naive/plain (V3E-like), naive/v3f (V3F-like), naive/k2, k1/plain, k1/k2,
    coverage-only negative control, oracle (true latent biology).
  Revision (second round): K2 was split into its two parts after an internal review; 'k2' now denotes
    error-propagated prediction with naive coefficients, 'k2_simex' adds SIMEX coefficients (the
    original K2) and 'simex_only' uses SIMEX coefficients without propagation. Seeds are unchanged, so
    all other methods reproduce the first-round values exactly.
  C* = 5th percentile of observed repertoire coverage in the training pool (label-free).
  Within-patient variances: 32 bootstrap resamples (TCR, composition), s^2/n for RNA means.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from caware.simulate import simulate_cohort, GENES  # noqa: E402
from caware.features import (patient_features, coverage_observed, clone_counts,  # noqa: E402
                             coverage_covariates)
from caware.models import PatientClassifier  # noqa: E402
from caware.evaluation import metrics, subsample_patient, risk_coverage  # noqa: E402

warnings.filterwarnings("ignore")
G = len(GENES)
GROUPS = np.array([0] * G + [1] * G + [2] * 3 + [3] * 4)
SCEN = {"A": ("null", True, True), "B": ("signal", False, False), "C": ("signal", True, False)}
SHIFTS = (1.0, 0.5, 0.25, 0.1)


def _feat(args):
    p, c_star, seed = args
    out = {}
    for kind in ("naive", "k1"):
        v, var = patient_features(p["z"], p["cell_types"], p["clonotypes"], kind, c_star=c_star,
                                  n_boot=32, rng=seed, analytic_rna_var=True)
        out[kind] = (v, var)
    out["cov"] = coverage_covariates(len(p["z"]), len(p["clonotypes"]))
    t = p["truth"]
    out["oracle"] = np.array([np.log(t["cd8_share"] / (1 - t["cd8_share"])), t["zeta"], t["kap"]])
    out["y"] = p["y"]
    out["ntcr"] = len(p["clonotypes"])
    return out


def build(scen_key, n_pool, n_test, seed, workers):
    outcome, conf_train, conf_test = SCEN[scen_key]
    rng = np.random.default_rng(seed)
    pool = simulate_cohort(rng, n_pool, outcome, conf_train)
    test = simulate_cohort(rng, n_test, outcome, conf_test)
    c_star = float(np.percentile([coverage_observed(clone_counts(p["clonotypes"])) for p in pool], 5))
    with Pool(workers) as pw:
        fpool = pw.map(_feat, [(p, c_star, seed + 10 + i) for i, p in enumerate(pool)], chunksize=20)
        ftest = {}
        for f in SHIFTS:
            pats = []
            for i, p in enumerate(test):
                if f < 1.0:
                    z, ct, cl = subsample_patient(p["z"], p["cell_types"], p["clonotypes"], f, f,
                                                  rng=seed * 7 + i + int(f * 1000))
                    p = dict(p, z=z, cell_types=ct, clonotypes=cl)
                pats.append(p)
            ftest[f] = pw.map(_feat, [(p, c_star, seed + 5000 + i) for i, p in enumerate(pats)], chunksize=20)
    return fpool, ftest, c_star


def stack(F, key):
    if key in ("naive", "k1"):
        return np.vstack([f[key][0] for f in F]), np.vstack([f[key][1] for f in F])
    return np.vstack([f[key] for f in F]), None


METHODS = [("naive", "plain"), ("naive", "v3f"), ("naive", "simex_only"), ("naive", "k2"), ("naive", "k2_simex"),
           ("k1", "plain"), ("k1", "simex_only"), ("k1", "k2"), ("k1", "k2_simex"),
           ("cov", "plain"), ("oracle", "plain")]


def run_scenario(scen_key, fpool, ftest, n_train, reps, seed):
    ypool = np.array([f["y"] for f in fpool])
    pos, neg = np.where(ypool == 1)[0], np.where(ypool == 0)[0]
    npos = n_train // 3
    rng = np.random.default_rng(seed)
    data_pool = {k: stack(fpool, k) for k in ("naive", "k1", "cov", "oracle")}
    data_test = {f: {k: stack(ftest[f], k) for k in ("naive", "k1", "cov", "oracle")} for f in SHIFTS}
    ytest = np.array([f["y"] for f in ftest[1.0]])
    ntcr_test = {f: np.array([g["ntcr"] for g in ftest[f]]) for f in SHIFTS}
    rows, rc_rows = [], []
    for r in range(reps):
        idx = np.r_[rng.choice(pos, npos, replace=False), rng.choice(neg, n_train - npos, replace=False)]
        y = ypool[idx]
        for feat, meth in METHODS:
            X, V = data_pool[feat]
            groups = GROUPS if feat in ("naive", "k1") else np.zeros(X.shape[1], int)
            clf = PatientClassifier(groups, method=meth, seed=r)
            clf.fit(X[idx], y, None if V is None else V[idx])
            for f in SHIFTS:
                Xt, Vt = data_test[f][feat]
                p, s = clf.predict(Xt, Vt if meth != "plain" else None)
                m = metrics(ytest, p)
                rows.append(dict(scenario=scen_key, n_train=n_train, rep=r, features=feat, method=meth,
                                 shift=f, C=clf.C_, **m))
                if (feat, meth) in (("k1", "k2"), ("naive", "plain"), ("k1", "plain")) and f in (1.0, 0.25):
                    conf = -np.abs(p - 0.5)
                    for rule, score in (("margin", conf), ("reliability", s),
                                        ("qc_ntcr", -ntcr_test[f].astype(float))):
                        if rule == "reliability" and meth == "plain":
                            continue
                        for row in risk_coverage(ytest, p, score):
                            rc_rows.append(dict(scenario=scen_key, n_train=n_train, rep=r, features=feat,
                                                method=meth, shift=f, rule=rule, **row))
    return rows, rc_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results_sim")
    ap.add_argument("--pool", type=int, default=1200)
    ap.add_argument("--test", type=int, default=400)
    ap.add_argument("--reps24", type=int, default=200)
    ap.add_argument("--reps96", type=int, default=100)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--scenarios", default="ABC")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    meta = {"design": __doc__, "args": vars(a)}
    all_rows, all_rc = [], []
    for k, scen in enumerate(a.scenarios):
        t0 = time.time()
        fpool, ftest, c_star = build(scen, a.pool, a.test, seed=1000 * (k + 1), workers=a.workers)
        meta[f"c_star_{scen}"] = c_star
        meta[f"prevalence_pool_{scen}"] = float(np.mean([f["y"] for f in fpool]))
        meta[f"prevalence_test_{scen}"] = float(np.mean([f["y"] for f in ftest[1.0]]))
        print(scen, "features", round(time.time() - t0, 1), "s; C*", round(c_star, 4), flush=True)
        for n_train, reps in ((24, a.reps24), (96, a.reps96)):
            rows, rc = run_scenario(scen, fpool, ftest, n_train, reps, seed=77 + n_train + k)
            all_rows += rows
            all_rc += rc
            print(scen, n_train, "done", round(time.time() - t0, 1), "s", flush=True)
        pd.DataFrame(all_rows).to_csv(os.path.join(a.out, "sim_metrics_long.csv"), index=False)
        pd.DataFrame(all_rc).to_csv(os.path.join(a.out, "sim_risk_coverage_long.csv"), index=False)
    with open(os.path.join(a.out, "sim_meta.json"), "w") as fh:
        json.dump(meta, fh, indent=2)


if __name__ == "__main__":
    main()
