"""Frozen external validation (pre-specified in the analysis plan, Supplementary S11).

Train every model once on the development cohort (all GSE290722 patients with pretreatment RNA+TCR),
then apply it unchanged to an external cohort (primary: GSE273170 apheresis/baseline samples).
Inputs for each cohort use the run_real_data.py format; only marker genes present in both cohorts
are used. C* is taken from the development cohort.

Outputs (in --out):
  external_metrics.csv     AUROC [stratified bootstrap 95% CI], AP, Brier, calibration slope [CI]
  external_predictions.csv per-patient probabilities and reliability scores
  calibration_diagnostic.csv label-free predicted calibration slope (Proposition 2 diagnostic) and
                           model-based AUROC vs observed values for the naive and K1 models (analysis P4)
  coverage_comparison.csv  per-patient cells, TCR observations and repertoire coverage in both cohorts
"""
import argparse
import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_real_data as R  # noqa: E402
from caware.models import PatientClassifier  # noqa: E402
from caware.evaluation import metrics, stratified_bootstrap_ci, calibration_slope  # noqa: E402
from caware.features import coverage_observed, clone_counts  # noqa: E402
from caware import theory as T  # noqa: E402

warnings.filterwarnings("ignore")


def main():
    ap = argparse.ArgumentParser()
    for c in ("dev", "ext"):
        ap.add_argument(f"--{c}-cells", required=True)
        ap.add_argument(f"--{c}-tcr", required=True)
        ap.add_argument(f"--{c}-labels", required=True)
        ap.add_argument(f"--{c}-type-map")
    ap.add_argument("--out", default="results_external")
    ap.add_argument("--n-boot", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev, g_dev, _ = R.load_inputs(a.dev_cells, a.dev_tcr, a.dev_labels, a.dev_type_map)
    ext, g_ext, _ = R.load_inputs(a.ext_cells, a.ext_tcr, a.ext_labels, a.ext_type_map)
    genes = [g for g in g_dev if g in g_ext]
    for d, gl in ((dev, g_dev), (ext, g_ext)):
        idx = [gl.index(g) for g in genes]
        for p in d:
            p["z"] = p["z"][:, idx]
    G = len(genes)
    print(f"development {len(dev)} patients, external {len(ext)} patients, shared genes {G}")
    cs = R.c_star_of(dev)
    fc = R.FeatureCache(a.n_boot, a.seed)
    ydev = np.array([p["y"] for p in dev])
    yext = np.array([p["y"] for p in ext])
    preds = pd.DataFrame({"patient": [p["patient"] for p in ext], "y": yext})
    rows, diag = [], []
    for name, rep, est in R.SPECS:
        if rep == "cd8a" and "CD8A" not in genes:
            continue
        Xd, Vd, groups = R.design(dev, [("dev", p["patient"]) for p in dev], rep, cs, fc, G, genes)
        Xe, Ve, _ = R.design(ext, [("ext", p["patient"]) for p in ext], rep, cs, fc, G, genes)
        clf = PatientClassifier(groups, method=est, seed=a.seed).fit(Xd, ydev, Vd)
        p, s = clf.predict(Xe, Ve if est != "plain" else None)
        preds[name], preds[name + "_reliability"] = p, s
        lo, hi = stratified_bootstrap_ci(yext, p, B=2000, seed=a.seed)
        slo, shi = stratified_bootstrap_ci(yext, p, stat=calibration_slope, B=500, seed=a.seed)
        rows.append({"model": name, **metrics(yext, p), "AUROC_lo": lo, "AUROC_hi": hi,
                     "cal_slope_lo": slo, "cal_slope_hi": shi})
        if rep in ("naive", "k1") and est == "plain":
            k2 = PatientClassifier(groups, method="k2", seed=a.seed).fit(Xd, ydev, Vd)
            U = k2.pre.transform(Xe)
            eta = k2.intercept_ + U @ k2.coef_
            pk, _ = k2.predict(Xe, Ve)
            from sklearn.metrics import roc_auc_score
            diag.append({"model": name, "predicted_slope": T.predicted_slope_from_model(eta, np.log(pk / (1 - pk))),
                         "observed_slope": calibration_slope(yext, 1 / (1 + np.exp(-eta))),
                         "predicted_auc_model": T.model_based_auc(eta, pk), "observed_auc_model": roc_auc_score(yext, eta),
                         "predicted_auc_k2": T.model_based_auc(pk, pk), "observed_auc_k2": roc_auc_score(yext, pk)})
        print(name, {k: round(v, 3) for k, v in rows[-1].items() if k != "model"})
    pd.DataFrame(rows).to_csv(os.path.join(a.out, "external_metrics.csv"), index=False)
    preds.to_csv(os.path.join(a.out, "external_predictions.csv"), index=False)
    pd.DataFrame(diag).to_csv(os.path.join(a.out, "calibration_diagnostic.csv"), index=False)
    cov = [{"cohort": c, "patient": p["patient"], "y": p["y"], "n_cells": len(p["z"]), "n_TCR": len(p["clonotypes"]),
            "coverage": coverage_observed(clone_counts(p["clonotypes"]))} for c, d in (("dev", dev), ("ext", ext)) for p in d]
    pd.DataFrame(cov).to_csv(os.path.join(a.out, "coverage_comparison.csv"), index=False)


if __name__ == "__main__":
    main()
