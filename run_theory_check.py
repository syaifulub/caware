"""Numerical checks of the closed-form results in caware/theory.py (third round).

(1) Scalar Gaussian check: 200,000 training and 200,000 test patients per condition; logistic outcome;
    a logistic model is fitted on w at training variance v0 and its calibration slope is measured at
    test variance v1 = v0 / f for f in {1, 0.5, 0.25, 0.1}; compared with Proposition 2. Also the
    slope of the error-free coefficient applied to w (Corollary) and of the error-propagated predictor.
(2) Label-free diagnostic in the cell-level simulation (scenario B, same patients and training
    replicates as run_simulation.py): for each training set (n = 24, 96) and test coverage, the
    observed calibration slope of the naive model is compared with the label-free predicted slope
    (OLS slope of the error-propagated logit on the naive logit over the test patients).
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from caware import theory as T  # noqa: E402
from caware.evaluation import calibration_slope  # noqa: E402
from caware.models import PatientClassifier, _shrink  # noqa: E402
import run_simulation as RS  # noqa: E402

warnings.filterwarnings("ignore")
OUT = "results_sim"


def gaussian_check():
    rng = np.random.default_rng(2026)
    rows = []
    N = 200_000
    for b in (1.0, 2.0):
        for v0 in (0.1, 0.3):
            a = -0.8
            x = rng.standard_normal(N)
            y = (rng.random(N) < 1 / (1 + np.exp(-(a + b * x)))).astype(int)
            w = x + rng.normal(0, np.sqrt(v0), N)
            m = LogisticRegression(C=1e6, max_iter=1000).fit(w[:, None], y)
            for f in (1.0, 0.5, 0.25, 0.1):
                v1 = v0 / f
                xt = rng.standard_normal(N)
                yt = (rng.random(N) < 1 / (1 + np.exp(-(a + b * xt)))).astype(int)
                wt = xt + rng.normal(0, np.sqrt(v1), N)
                p_naive = m.predict_proba(wt[:, None])[:, 1]
                lam = T.reliability(1.0, v1)
                p_corr = 1 / (1 + np.exp(-(a + b * wt)))
                p_prop = 1 / (1 + np.exp(-(a + b * lam * wt) / T.s_factor(b, 1.0, lam)))
                rows.append({"b": b, "v0": v0, "f": f,
                             "observed_naive": calibration_slope(yt, p_naive),
                             "theory_naive": T.slope_shift(b, 1.0, v0, v1),
                             "observed_corrected": calibration_slope(yt, p_corr),
                             "theory_corrected": T.slope_corrected(b, 1.0, v1),
                             "observed_propagated": calibration_slope(yt, p_prop)})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "theory_gaussian_check.csv"), index=False)
    print(df.round(3).to_string())


def diagnostic_check():
    fpool, ftest, _ = RS.build("B", 1200, 400, seed=2000, workers=2)
    ypool = np.array([f["y"] for f in fpool])
    ytest = np.array([f["y"] for f in ftest[1.0]])
    pos, neg = np.where(ypool == 1)[0], np.where(ypool == 0)[0]
    rows = []
    for n_train, reps in ((24, 200), (96, 100)):
        rng = np.random.default_rng(77 + n_train + 1)  # same training sets as run_simulation.py
        for r in range(reps):
            idx = np.r_[rng.choice(pos, n_train // 3, replace=False),
                        rng.choice(neg, n_train - n_train // 3, replace=False)]
            for feat in ("naive", "k1"):
                X, V = RS.stack(fpool, feat)
                clf = PatientClassifier(RS.GROUPS, method="k2", seed=r).fit(X[idx], ypool[idx], V[idx])
                for f in RS.SHIFTS:
                    Xt, Vt = RS.stack(ftest[f], feat)
                    U, Vu = clf.pre.transform(Xt, Vt)
                    eta_naive = clf.intercept_ + U @ clf.coef_
                    p_naive = 1 / (1 + np.exp(-eta_naive))
                    p_k2, s = clf.predict(Xt, Vt)
                    eta_k2 = np.log(p_k2 / (1 - p_k2))
                    rows.append({"n_train": n_train, "rep": r, "features": feat, "shift": f,
                                 "observed_slope_naive": calibration_slope(ytest, p_naive),
                                 "predicted_slope_naive": T.predicted_slope_from_model(eta_naive, eta_k2),
                                 "observed_slope_k2": calibration_slope(ytest, p_k2)})
        print("diagnostic", n_train, "done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "theory_diagnostic_check.csv"), index=False)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    gaussian_check()
    diagnostic_check()
