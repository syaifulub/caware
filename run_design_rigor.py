"""Design (precision/power) and ML-rigor analyses (fourth round).

All use the scenario-B patients of run_simulation.py (seed 2000), whose effect sizes are an assumption.

Design
  A  development cohort as planned (29 patients: 13 LtR, 16 other; 200 replicates): nested LOPO AUROC of
     the naive pipeline and K1+K2, AUROC 95% bootstrap CI width, and the rate at which the paired
     bootstrap CI of the AUROC difference excludes zero (power for P3).
  B  external validation as planned (frozen model trained on 29 development patients; 50 external
     patients: 20 positive, 30 negative; external coverage 100% or 25%; 200 replicates): AUROC CI width,
     calibration slope and its bootstrap CI, label-free predicted slope, P4 consistency rate (predicted
     slope inside the observed 95% CI) and power to detect over-confidence (CI upper bound < 1).
  D  power of P6 hypotheses at 13 vs 16 (Mann-Whitney, alpha 0.05; 2,000 replicates): H1 CD8 share (CLR)
     and H4 K1 dominance.
ML rigor
  R1 learner: random forest (300 trees, depth 3) on naive vs K1 descriptors.
  R2 penalty: fixed C in {0.05, 0.5, 5} for the naive pipeline and K1+K2.
  Both with the first 100 (n=24) / 50 (n=96) training replicates of run_simulation.py, test coverage
  100% and 10%.
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_simulation as RS  # noqa: E402
from caware.models import PatientClassifier, nested_lopo  # noqa: E402
from caware.evaluation import metrics, calibration_slope, stratified_bootstrap_ci  # noqa: E402
from caware import theory as T  # noqa: E402

warnings.filterwarnings("ignore")
OUT = "results_sim"
G = 6


def paired_ci_excludes_zero(y, pa, pb, B=1000, rng=None):
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    d = []
    for _ in range(B):
        idx = np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]
        d.append(roc_auc_score(y[idx], pa[idx]) - roc_auc_score(y[idx], pb[idx]))
    lo, hi = np.percentile(d, [2.5, 97.5])
    return lo, hi


if __name__ == "__main__":
    fpool, ftest, _ = RS.build("B", 1200, 400, seed=2000, workers=2)
    ypool = np.array([f["y"] for f in fpool])
    ytest = np.array([f["y"] for f in ftest[1.0]])
    pos, neg = np.where(ypool == 1)[0], np.where(ypool == 0)[0]
    tpos, tneg = np.where(ytest == 1)[0], np.where(ytest == 0)[0]
    P = {k: RS.stack(fpool, k) for k in ("naive", "k1")}
    Tt = {f: {k: RS.stack(ftest[f], k) for k in ("naive", "k1")} for f in (1.0, 0.25, 0.1)}

    # ---------------- A: development LOPO, n = 29
    rng = np.random.default_rng(404)
    rowsA = []
    for r in range(200):
        idx = np.r_[rng.choice(pos, 13, replace=False), rng.choice(neg, 16, replace=False)]
        y = ypool[idx]
        pn, _ = nested_lopo(P["naive"][0][idx], y, RS.GROUPS, "plain", seed=r)
        pk, _ = nested_lopo(P["k1"][0][idx], y, RS.GROUPS, "k2", V=P["k1"][1][idx], seed=r)
        lo, hi = paired_ci_excludes_zero(y, pk, pn, rng=rng)
        clo, chi = stratified_bootstrap_ci(y, pk, B=1000, seed=r)
        rowsA.append({"rep": r, "auc_naive": roc_auc_score(y, pn), "auc_k1k2": roc_auc_score(y, pk),
                      "d_lo": lo, "d_hi": hi, "auc_ci_width": chi - clo,
                      "slope_k1k2": calibration_slope(y, pk), "slope_naive": calibration_slope(y, pn)})
    pd.DataFrame(rowsA).to_csv(os.path.join(OUT, "design_A_development.csv"), index=False)
    print("A done", flush=True)

    # ---------------- B: external validation, n = 50
    rowsB = []
    for r in range(200):
        idx = np.r_[rng.choice(pos, 13, replace=False), rng.choice(neg, 16, replace=False)]
        e = np.r_[rng.choice(tpos, 20, replace=False), rng.choice(tneg, 30, replace=False)]
        ye = ytest[e]
        for feat in ("naive", "k1"):
            X, V = P[feat]
            clf = PatientClassifier(RS.GROUPS, method="k2", seed=r).fit(X[idx], ypool[idx], V[idx])
            for f in (1.0, 0.25):
                Xe, Ve = Tt[f][feat][0][e], Tt[f][feat][1][e]
                eta = clf.intercept_ + clf.pre.transform(Xe) @ clf.coef_
                p_plain = 1 / (1 + np.exp(-eta))
                p_k2, _ = clf.predict(Xe, Ve)
                pred = T.predicted_slope_from_model(eta, np.log(p_k2 / (1 - p_k2)))
                obs = calibration_slope(ye, p_plain)
                slo, shi = stratified_bootstrap_ci(ye, p_plain, stat=calibration_slope, B=300, seed=r)
                alo, ahi = stratified_bootstrap_ci(ye, p_k2, B=500, seed=r)
                rowsB.append({"rep": r, "features": feat, "coverage": f, "obs_slope_plain": obs,
                              "slope_lo": slo, "slope_hi": shi, "pred_slope_plain": pred,
                              "consistent": slo <= pred <= shi, "overconf_detected": shi < 1,
                              "auc_k2": roc_auc_score(ye, p_k2), "auc_ci_width_k2": ahi - alo,
                              "slope_k2": calibration_slope(ye, p_k2)})
    pd.DataFrame(rowsB).to_csv(os.path.join(OUT, "design_B_external.csv"), index=False)
    print("B done", flush=True)

    # ---------------- D: P6 power (13 vs 16)
    cd8_clr = P["k1"][0][:, 2 * G + 3]
    dom = P["k1"][0][:, 2 * G + 2]
    rowsD = []
    for r in range(2000):
        idx = np.r_[rng.choice(pos, 13, replace=False), rng.choice(neg, 16, replace=False)]
        y = ypool[idx]
        for nm, x in (("H1 CD8 share (CLR)", cd8_clr), ("H4 dominance q=3 (K1)", dom)):
            rowsD.append({"rep": r, "hypothesis": nm,
                          "p": mannwhitneyu(x[idx][y == 1], x[idx][y == 0]).pvalue})
    pd.DataFrame(rowsD).to_csv(os.path.join(OUT, "design_D_P6_power.csv"), index=False)
    print("D done", flush=True)

    # ---------------- R1, R2: ML rigor
    rowsR = []
    for n_train, reps in ((24, 100), (96, 50)):
        r_rng = np.random.default_rng(77 + n_train + 1)
        for r in range(reps):
            idx = np.r_[r_rng.choice(pos, n_train // 3, replace=False),
                        r_rng.choice(neg, n_train - n_train // 3, replace=False)]
            for feat in ("naive", "k1"):
                X, V = P[feat]
                rf = RandomForestClassifier(n_estimators=300, max_depth=3, min_samples_leaf=2,
                                            random_state=r, n_jobs=2).fit(X[idx], ypool[idx])
                for f in (1.0, 0.1):
                    p = rf.predict_proba(Tt[f][feat][0])[:, 1]
                    rowsR.append({"analysis": "random forest", "n_train": n_train, "rep": r,
                                  "model": f"RF/{feat}", "shift": f, **metrics(ytest, p)})
            for C in (0.05, 0.5, 5.0):
                for feat, meth in (("naive", "plain"), ("k1", "k2")):
                    X, V = P[feat]
                    clf = PatientClassifier(RS.GROUPS, method=meth, C=C, seed=r).fit(X[idx], ypool[idx], V[idx])
                    for f in (1.0, 0.1):
                        Xt, Vt = Tt[f][feat]
                        p, _ = clf.predict(Xt, Vt if meth != "plain" else None)
                        rowsR.append({"analysis": f"fixed C={C:g}", "n_train": n_train, "rep": r,
                                      "model": f"{feat}/{meth}", "shift": f, **metrics(ytest, p)})
        print("R", n_train, "done", flush=True)
    pd.DataFrame(rowsR).to_csv(os.path.join(OUT, "rigor_learner_penalty.csv"), index=False)
    print("all done", flush=True)
