"""Fifth round (added after an internal review): calibration and clinical utility under coverage shift, and a
parsimonious pre-specified model.

Reuses the scenario B and C pools and test sets of run_simulation.py (same seeds, so features are identical).
Models: naive/plain (previous pipeline), K1+K2 (full: 2x6 RNA + 3 TCR + 4 CLR), K1+K2 compact (TCR + CLR blocks
only, 7 parameters), coverage-only. Training n = 24 (100 replicates) and 96 (50 replicates); test coverage 100% and 10%.
Metrics: AUROC, calibration slope, calibration-in-the-large (CITL, intercept with the logit as offset),
integrated calibration index (ICI; Austin & Steyerberg 2019; smooth calibration curve by logistic regression on a
restricted cubic spline of the logit with knots at the 10th/50th/90th percentiles), and net benefit
(Vickers & Elkin 2006) at risk thresholds 0.2-0.6, compared with treating all.
Writes results_sim/sim_clinical_long.csv.
"""
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_simulation as S  # noqa: E402
from caware.models import PatientClassifier  # noqa: E402
from caware.evaluation import metrics  # noqa: E402

warnings.filterwarnings("ignore")
G = S.G
COMPACT = np.arange(2 * G, 2 * G + 7)  # TCR (3) + CLR composition (4)
THR = (0.2, 0.3, 0.4, 0.5, 0.6)


def rcs_basis(x, knots):
    k = np.asarray(knots)
    def pos3(u):
        return np.clip(u, 0, None) ** 3
    t1, tk1, tk = k[0], k[-2], k[-1]
    cols = [x]
    for j in range(len(k) - 2):
        cols.append(pos3(x - k[j]) - pos3(x - tk1) * (tk - k[j]) / (tk - tk1) + pos3(x - tk) * (tk1 - k[j]) / (tk - tk1))
    return np.column_stack(cols)


def ici(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    lp = np.log(p / (1 - p))
    kn = np.percentile(lp, [10, 50, 90])
    B = rcs_basis(lp, kn)
    m = LogisticRegression(C=1e6, max_iter=2000).fit(B, y)
    pc = m.predict_proba(B)[:, 1]
    return float(np.mean(np.abs(pc - p)))


def citl(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    lp = np.log(p / (1 - p))
    def nll(a):
        q = 1 / (1 + np.exp(-(a + lp)))
        return -np.sum(y * np.log(q) + (1 - y) * np.log(1 - q))
    return float(minimize_scalar(nll, bounds=(-5, 5), method="bounded").x)


def net_benefit(y, p, t):
    n = len(y)
    tp = np.sum((p >= t) & (y == 1))
    fp = np.sum((p >= t) & (y == 0))
    return tp / n - fp / n * t / (1 - t)


def main():
    rows = []
    for k, scen in ((1, "B"), (2, "C")):
        t0 = time.time()
        fpool, ftest, _ = S.build(scen, 1200, 400, seed=1000 * (k + 1), workers=2)
        ypool = np.array([f["y"] for f in fpool])
        ytest = np.array([f["y"] for f in ftest[1.0]])
        prev = ytest.mean()
        pos, neg = np.where(ypool == 1)[0], np.where(ypool == 0)[0]
        dp = {key: S.stack(fpool, key) for key in ("naive", "k1", "cov")}
        dt = {f: {key: S.stack(ftest[f], key) for key in ("naive", "k1", "cov")} for f in (1.0, 0.1)}
        print(scen, "features", round(time.time() - t0), "s", flush=True)
        for n_train, reps in ((24, 100), (96, 50)):
            rng = np.random.default_rng(500 + n_train + k)
            for r in range(reps):
                idx = np.r_[rng.choice(pos, n_train // 3, replace=False), rng.choice(neg, n_train - n_train // 3, replace=False)]
                y = ypool[idx]
                specs = (("naive", "plain", "Naive (previous)", None), ("k1", "k2", "K1+K2", None),
                         ("k1", "k2", "K1+K2 compact", COMPACT), ("cov", "plain", "Coverage only", None))
                for feat, meth, lab, cols in specs:
                    X, V = dp[feat]
                    groups = S.GROUPS if feat in ("naive", "k1") else np.zeros(X.shape[1], int)
                    if cols is not None:
                        X, V, groups = X[:, cols], V[:, cols], groups[cols]
                    clf = PatientClassifier(groups, method=meth, seed=r).fit(X[idx], y, None if V is None else V[idx])
                    for f in (1.0, 0.1):
                        Xt, Vt = dt[f][feat]
                        if cols is not None:
                            Xt, Vt = Xt[:, cols], Vt[:, cols]
                        p, _ = clf.predict(Xt, Vt if meth != "plain" else None)
                        m = metrics(ytest, p)
                        row = dict(scenario=scen, n_train=n_train, rep=r, model=lab, shift=f, AUROC=m["AUROC"],
                                   cal_slope=m["cal_slope"], CITL=citl(ytest, p), ICI=ici(ytest, p))
                        for t in THR:
                            row[f"NB_{t}"] = net_benefit(ytest, p, t)
                            row[f"NB_all_{t}"] = prev - (1 - prev) * t / (1 - t)
                        rows.append(row)
            print(scen, n_train, "done", round(time.time() - t0), "s", flush=True)
        pd.DataFrame(rows).to_csv("results_sim/sim_clinical_long.csv", index=False)


if __name__ == "__main__":
    main()
