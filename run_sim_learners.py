"""Learner benchmark (added after the frozen plan, as an extension; amendment v6, Section S28).

Question: is the coverage problem specific to the logistic model, and does Monte Carlo error propagation (MC-K2,
caware_ext/mck2.py) carry K2's benefit over to other learners?
Learners: L2 logistic, elastic net, random forest, gradient boosting (fixed hyperparameters, caware_ext.mck2).
Feature/propagation arms per learner: naive descriptors (plain), K1 descriptors (plain), K1 descriptors + MC-K2.
For the logistic learner the analytic K2 (caware.models) is also run as a reference for MC-K2.
Scenarios A (null, confounded train and test), B (signal) and C (signal, confounded training cohort), the same pools
and test sets as run_simulation.py (same seeds). Training n = 24 (100 replicates) and 96 (50 replicates), one-third
responders; test coverage 100%, 25% and 10%. Metrics: AUROC, Brier score, calibration slope, ICI.
Writes results_sim/sim_learners_long.csv.
"""
import os
import pickle
import sys
import time
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_simulation as S  # noqa: E402
from run_sim_clinical import ici as _ici  # noqa: E402
from caware.models import PatientClassifier  # noqa: E402
from caware.evaluation import metrics  # noqa: E402
from caware_ext.mck2 import AnyLearner, LEARNERS  # noqa: E402

warnings.filterwarnings("ignore")
SH = (1.0, 0.25, 0.1)
CACHE = "results_sim/_cache_features_{}.pkl"
REPS = ((24, 100), (96, 50))
_D = {}


def ici(y, p):
    """ICI; undefined (NaN) when predictions are (near) constant, e.g. an elastic net with all coefficients zero."""
    if np.ptp(p) < 1e-8:
        return np.nan
    try:
        return _ici(y, p)
    except ValueError:
        return np.nan


def features(scen, k):
    fn = CACHE.format(scen)
    if os.path.exists(fn):
        return pickle.load(open(fn, "rb"))
    fpool, ftest, _ = S.build(scen, 1200, 400, seed=1000 * (k + 1), workers=2)
    d = dict(ypool=np.array([f["y"] for f in fpool]), ytest=np.array([f["y"] for f in ftest[1.0]]),
             pool={key: S.stack(fpool, key) for key in ("naive", "k1")},
             test={f: {key: S.stack(ftest[f], key) for key in ("naive", "k1")} for f in SH})
    pickle.dump(d, open(fn, "wb"))
    return d


def _init(d):
    _D.update(d)


def one_rep(args):
    scen, n_train, r, idx = args
    d = _D
    y, yt = d["ypool"][idx], d["ytest"]
    rows = []

    def rec(learner, arm, p_by_shift):
        for f, p in p_by_shift.items():
            m = metrics(yt, p)
            rows.append(dict(scenario=scen, n_train=n_train, rep=r, learner=learner, arm=arm, shift=f,
                             AUROC=m["AUROC"], Brier=m["Brier"], cal_slope=m["cal_slope"], ICI=ici(yt, p)))

    for lr in LEARNERS:
        for feat in ("naive", "k1"):
            X, V = d["pool"][feat]
            al = AnyLearner(lr, S.GROUPS, M=40, seed=r).fit(X[idx], y, V[idx] if feat == "k1" else None)
            rec(lr, f"{feat}-plain", {f: al.predict_plain(d["test"][f][feat][0]) for f in SH})
            if feat == "k1":
                rec(lr, "k1-MCK2", {f: al.predict_mck2(*d["test"][f]["k1"]) for f in SH})
    X, V = d["pool"]["k1"]
    clf = PatientClassifier(S.GROUPS, method="k2", seed=r).fit(X[idx], y, V[idx])
    rec("logistic", "k1-K2analytic", {f: clf.predict(*d["test"][f]["k1"])[0] for f in SH})
    return rows


def main():
    out = "results_sim/sim_learners_long.csv"
    rows = []
    for k, scen in ((0, "A"), (1, "B"), (2, "C")):
        t0 = time.time()
        d = features(scen, k)
        print(scen, "features", round(time.time() - t0), "s", flush=True)
        pos, neg = np.where(d["ypool"] == 1)[0], np.where(d["ypool"] == 0)[0]
        tasks = []
        for n_train, reps in REPS:
            rng = np.random.default_rng(700 + n_train + k)
            for r in range(reps):
                idx = np.r_[rng.choice(pos, n_train // 3, replace=False), rng.choice(neg, n_train - n_train // 3, replace=False)]
                tasks.append((scen, n_train, r, idx))
        with Pool(2, initializer=_init, initargs=(d,)) as pw:
            for res in pw.imap_unordered(one_rep, tasks, chunksize=2):
                rows.extend(res)
        print(scen, "done", round(time.time() - t0), "s", flush=True)
        pd.DataFrame(rows).sort_values(["scenario", "n_train", "rep", "learner", "arm", "shift"]).to_csv(out, index=False)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--time":
        d = features("B", 1)
        _init(d)
        pos, neg = np.where(d["ypool"] == 1)[0], np.where(d["ypool"] == 0)[0]
        rng = np.random.default_rng(0)
        for n in (24, 96):
            idx = np.r_[rng.choice(pos, n // 3, replace=False), rng.choice(neg, n - n // 3, replace=False)]
            t = time.time(); rr = one_rep(("B", n, 0, idx)); print(n, round(time.time() - t, 1), "s", len(rr))
        print(pd.DataFrame(rr).groupby(["learner", "arm", "shift"])[["AUROC", "cal_slope"]].mean().round(2))
    else:
        main()
