"""Metrics, coverage-shift subsampling and selective prediction (K3)."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from sklearn.linear_model import LogisticRegression


def calibration_slope(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    lp = np.log(p / (1 - p)).reshape(-1, 1)
    m = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000).fit(lp, y)
    return float(m.coef_[0, 0])


def metrics(y, p):
    y = np.asarray(y)
    out = {"AUROC": roc_auc_score(y, p), "AP": average_precision_score(y, p),
           "Brier": brier_score_loss(y, p)}
    try:
        out["cal_slope"] = calibration_slope(y, p)
    except Exception:
        out["cal_slope"] = np.nan
    return out


def subsample_patient(z, cell_types, clonotypes, frac_rna, frac_tcr, rng):
    """Coverage-shift operator: retain a random fraction of RNA cells and of TCR observations."""
    rng = np.random.default_rng(rng)
    n = len(z)
    k = max(1, int(round(frac_rna * n)))
    ic = rng.choice(n, size=k, replace=False)
    t = len(clonotypes)
    kt = max(2, int(round(frac_tcr * t))) if t >= 2 else t
    it = rng.choice(t, size=kt, replace=False) if t else np.array([], int)
    return z[ic], np.asarray(cell_types)[ic], np.asarray(clonotypes)[it]


def risk_coverage(y, p, score, fractions=(1.0, 0.9, 0.8, 0.7, 0.6, 0.5), higher_is_worse=True):
    """Selective prediction: retain the most reliable fraction of patients and report Brier
    score and misclassification rate (0.5 threshold) among those retained."""
    y = np.asarray(y)
    p = np.asarray(p)
    order = np.argsort(score if higher_is_worse else -score, kind="stable")
    rows = []
    for f in fractions:
        k = max(2, int(round(f * len(y))))
        keep = order[:k]
        rows.append({"retained": f, "Brier": brier_score_loss(y[keep], p[keep]),
                     "error": float(np.mean((p[keep] >= 0.5) != y[keep]))})
    return rows


def stratified_bootstrap_ci(y, p, stat=roc_auc_score, B=2000, seed=0):
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    vals = []
    for _ in range(B):
        idx = np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]
        vals.append(stat(y[idx], np.asarray(p)[idx]))
    return np.percentile(vals, [2.5, 97.5])
