"""Label-free depth-performance curves (third round, b).

Same scenario-B patients and training replicates as run_simulation.py. For each training set and each
test coverage f, without using test outcomes:
  predicted AUROC of K2  = model-based concordance of the K2 probabilities under themselves
  predicted AUROC of the naive model = model-based concordance of its scores under the K2 probabilities
  predicted calibration slope of the naive model = label-free diagnostic (Proposition 2)
and, using the outcomes, the observed AUROC and calibration slope. Also tabulates Proposition 3.
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from caware import theory as T  # noqa: E402
from caware.models import PatientClassifier  # noqa: E402
import run_simulation as RS  # noqa: E402

warnings.filterwarnings("ignore")
OUT = "results_sim"

if __name__ == "__main__":
    fpool, ftest, _ = RS.build("B", 1200, 400, seed=2000, workers=2)
    ypool = np.array([f["y"] for f in fpool])
    ytest = np.array([f["y"] for f in ftest[1.0]])
    pos, neg = np.where(ypool == 1)[0], np.where(ypool == 0)[0]
    rows = []
    for n_train, reps in ((24, 200), (96, 100)):
        rng = np.random.default_rng(77 + n_train + 1)
        for r in range(reps):
            idx = np.r_[rng.choice(pos, n_train // 3, replace=False),
                        rng.choice(neg, n_train - n_train // 3, replace=False)]
            for feat in ("naive", "k1"):
                X, V = RS.stack(fpool, feat)
                clf = PatientClassifier(RS.GROUPS, method="k2", seed=r).fit(X[idx], ypool[idx], V[idx])
                for f in RS.SHIFTS:
                    Xt, Vt = RS.stack(ftest[f], feat)
                    U = clf.pre.transform(Xt)
                    eta = clf.intercept_ + U @ clf.coef_
                    pk, _ = clf.predict(Xt, Vt)
                    rows.append({"n_train": n_train, "rep": r, "features": feat, "shift": f,
                                 "pred_auc_k2": T.model_based_auc(pk, pk),
                                 "obs_auc_k2": roc_auc_score(ytest, pk),
                                 "pred_auc_plain": T.model_based_auc(eta, pk),
                                 "obs_auc_plain": roc_auc_score(ytest, eta)})
        print("depth curve", n_train, "done", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "depth_curve_check.csv"), index=False)
    # Proposition 3 table: cells needed to keep slope >= 0.9 / 0.8 relative to n0 training cells
    prow = []
    for rho in (0.001, 0.003, 0.01, 0.03):
        for n0 in (500, 1000, 4000):
            for b in (0.5, 1.0, 2.0):
                for g in (0.9, 0.8):
                    prow.append({"rho": rho, "n0": n0, "b": b, "gamma_star": g,
                                 "n1_exact": T.min_cells_for_slope(g, rho, n0, b),
                                 "n1_closed_form": T.min_cells_closed_form(g, rho, n0)})
    pd.DataFrame(prow).to_csv(os.path.join(OUT, "prop3_min_cells.csv"), index=False)
    print("done")
