"""V15 sensitivity (run-notes deviation): within-patient variance of the standardized F1 with 20 rarefactions per
bootstrap resample (the pre-specified estimator used one, which adds rarefaction noise to v)."""
import json, os, sys
import numpy as np, pandas as pd
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_v15 as V
from caware.models import PatientClassifier
from caware.evaluation import calibration_slope
from sklearn.metrics import roc_auc_score

def _one(args):
    i, p, m = args
    rng = np.random.default_rng(1600 + i)
    obs = p["obs"]
    vb = []
    for _ in range(32):
        b = obs[rng.integers(0, len(obs), len(obs))]
        vb.append(V.standardized(b, m, rng, R=20)[0][0])
    return i, float(np.nanvar(vb, ddof=1))

if __name__ == "__main__":
    pats = V.load()
    f = pd.read_csv(os.path.join(V.OUT, "V15_patient_features.csv"))
    m = json.load(open(os.path.join(V.OUT, "V15_summary.json")))["m_star"]
    with Pool(2) as pw:
        r = dict(pw.map(_one, [(i, p, m) for i, p in enumerate(pats)]))
    v = np.array([r[i] for i in range(len(pats))])
    tau2 = np.nanvar(f.F1_std, ddof=1) - np.nanmean(v)
    lam = tau2 / (tau2 + v)
    out = {"tau2": float(tau2), "between_var": float(np.nanvar(f.F1_std, ddof=1)), "mean_within_var": float(np.nanmean(v)),
           "lambda_median": float(np.nanmedian(lam)), "lambda_IQR": [float(np.nanpercentile(lam, 25)), float(np.nanpercentile(lam, 75))]}
    y = f.y.values; X = f[["F1_std"]].values; Vv = v[:, None]
    p = {k: np.full(len(y), np.nan) for k in ("plain", "k2")}
    for i in range(len(y)):
        tr = np.array([j for j in range(len(y)) if j != i])
        for meth in p:
            clf = PatientClassifier(np.zeros(1, int), method=meth, C=1.0, seed=0).fit(X[tr], y[tr], Vv[tr])
            p[meth][i] = clf.predict(X[[i]], Vv[[i]] if meth == "k2" else None)[0][0]
    for k in p:
        out[f"LOPO_{k}_AUROC"] = float(roc_auc_score(y, p[k])); out[f"LOPO_{k}_slope"] = float(calibration_slope(y, p[k]))
    json.dump(out, open(os.path.join(V.OUT, "V15_sensitivity_variance.json"), "w"), indent=2)
    print(json.dumps(out, indent=2))
