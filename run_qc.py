"""Label-free quality control of new single-cell samples for a deployed response model.

Given a development cohort (with outcomes) and a batch of new samples (no outcomes), the tool:
  1. trains the naive (previous) model and the coverage-aware K1+K2 model on the development cohort;
  2. reports, per new sample, cells, TCR observations, TCR recovery per T cell, repertoire coverage,
     whether the sample must be extrapolated to reach C*, the K1+K2 probability and reliability score;
  3. computes the label-free depth-performance curve of the batch: the new samples are subsampled in
     silico to fractions f of their cells and TCRs, and the expected calibration slope (Proposition 2
     diagnostic) and expected AUROC (model-based concordance) are computed relative to full depth;
  4. recommends the smallest fraction f* (and the corresponding median cells and TCRs per sample) at
     which the naive model keeps expected relative slope >= gamma* and expected AUROC loss <= delta, and
     the smallest fraction at which K1+K2 (calibrated by construction) keeps AUROC loss <= delta;
  5. estimates each model feature's per-cell reliability ratio rho = tau^2 / sigma^2 and the Corollary 3
     cell requirement for the ten features with the largest coefficients.

Usage:
  python run_qc.py --dev-cells dev/cells.csv.gz --dev-tcr dev/tcr.csv.gz --dev-labels dev/labels.csv \
                   --new-cells new/cells.csv.gz --new-tcr new/tcr.csv.gz --out qc_report
"""
import argparse
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_real_data as R  # noqa: E402
from caware.models import PatientClassifier  # noqa: E402
from caware.features import coverage_observed, clone_counts  # noqa: E402
from caware.evaluation import subsample_patient  # noqa: E402
from caware import theory as T  # noqa: E402

warnings.filterwarnings("ignore")


def load_unlabelled(cells_path, tcr_path, type_map=None):
    cells = pd.read_csv(cells_path)
    lab = pd.DataFrame({"patient": cells["patient"].unique(), "response": "NA"})
    tmp = cells_path + ".labels_tmp.csv"
    lab.to_csv(tmp, index=False)
    try:
        data, genes, _ = R.load_inputs(cells_path, tcr_path, tmp, type_map)
    finally:
        os.remove(tmp)
    return data, genes


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dev-cells", required=True)
    ap.add_argument("--dev-tcr", required=True)
    ap.add_argument("--dev-labels", required=True)
    ap.add_argument("--dev-type-map")
    ap.add_argument("--new-cells", required=True)
    ap.add_argument("--new-tcr", required=True)
    ap.add_argument("--new-type-map")
    ap.add_argument("--out", default="qc_report")
    ap.add_argument("--gamma-star", type=float, default=0.9)
    ap.add_argument("--auc-loss", type=float, default=0.02)
    ap.add_argument("--fractions", default="1,0.75,0.5,0.25,0.1")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--n-boot", type=int, default=64)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev, g_dev, _ = R.load_inputs(a.dev_cells, a.dev_tcr, a.dev_labels, a.dev_type_map)
    new, g_new = load_unlabelled(a.new_cells, a.new_tcr, a.new_type_map)
    genes = [g for g in g_dev if g in g_new]
    for d, gl in ((dev, g_dev), (new, g_new)):
        idx = [gl.index(g) for g in genes]
        for p in d:
            p["z"] = p["z"][:, idx]
    G = len(genes)
    cs = R.c_star_of(dev)
    fc = R.FeatureCache(a.n_boot, 0)
    ydev = np.array([p["y"] for p in dev])
    models = {}
    for feat in ("naive", "k1"):
        X, V, groups = R.design(dev, [("dev", p["patient"]) for p in dev], feat, cs, fc, G, genes)
        models[feat] = PatientClassifier(groups, method="k2", seed=0).fit(X, ydev, V)

    # per-sample report at full depth
    Xn, Vn, _ = R.design(new, [("new", p["patient"]) for p in new], "k1", cs, fc, G, genes)
    pk, sk = models["k1"].predict(Xn, Vn)
    rows = []
    for i, p in enumerate(new):
        x = clone_counts(p["clonotypes"])
        n_t = int(np.sum(np.isin(p["cell_types"], ["CD8", "CD4"])))
        rows.append({"sample": p["patient"], "n_cells": len(p["z"]), "n_TCR": len(p["clonotypes"]),
                     "TCR_per_T_cell": len(p["clonotypes"]) / max(n_t, 1), "coverage": coverage_observed(x),
                     "below_C_star": coverage_observed(x) < cs, "p_K1K2": pk[i], "reliability_s": sk[i]})
    pd.DataFrame(rows).to_csv(os.path.join(a.out, "qc_per_sample.csv"), index=False)

    # label-free depth-performance curve
    fr = [float(f) for f in a.fractions.split(",")]
    curve = []
    for f in fr:
        for sd in range(a.seeds if f < 1 else 1):
            pats, keys = [], []
            for i, p in enumerate(new):
                if f < 1:
                    z, ct, cl = subsample_patient(p["z"], p["cell_types"], p["clonotypes"], f, f, rng=1000 * sd + i)
                    p = dict(p, z=z, cell_types=ct, clonotypes=cl)
                pats.append(p)
                keys.append(("new", p["patient"], f, sd))
            for feat in ("naive", "k1"):
                X, V, _ = R.design(pats, keys, feat, cs, fc, G, genes)
                clf = models[feat]
                eta = clf.intercept_ + clf.pre.transform(X) @ clf.coef_
                pk_, _ = clf.predict(X, V)
                curve.append({"fraction": f, "seed": sd, "features": feat,
                              "expected_slope_plain": T.predicted_slope_from_model(eta, np.log(pk_ / (1 - pk_))),
                              "expected_auc_plain": T.model_based_auc(eta, pk_),
                              "expected_auc_K2": T.model_based_auc(pk_, pk_),
                              "median_cells": float(np.median([len(q["z"]) for q in pats])),
                              "median_TCR": float(np.median([len(q["clonotypes"]) for q in pats]))})
    cv = pd.DataFrame(curve).groupby(["features", "fraction"]).mean(numeric_only=True).reset_index()
    for feat in ("naive", "k1"):
        base = cv[(cv.features == feat) & (cv.fraction == 1.0)].iloc[0]
        m = cv.features == feat
        cv.loc[m, "relative_slope_plain"] = cv.loc[m, "expected_slope_plain"] / base.expected_slope_plain
        cv.loc[m, "auc_change_plain"] = cv.loc[m, "expected_auc_plain"] - base.expected_auc_plain
        cv.loc[m, "auc_change_K2"] = cv.loc[m, "expected_auc_K2"] - base.expected_auc_K2
    cv.to_csv(os.path.join(a.out, "qc_depth_curve.csv"), index=False)
    # naive model deployed with plug-in probabilities: needs slope and AUROC targets;
    # K1+K2 is calibrated by construction (Proposition 1), so only its AUROC loss is checked.
    ok_n = cv[(cv.features == "naive") & (cv.relative_slope_plain >= a.gamma_star) & (cv.auc_change_plain >= -a.auc_loss)]
    ok_k = cv[(cv.features == "k1") & (cv.auc_change_K2 >= -a.auc_loss)]
    fstar = float(ok_n.fraction.min()) if len(ok_n) else 1.0
    fstar_k = float(ok_k.fraction.min()) if len(ok_k) else 1.0
    rec = cv[(cv.features == "naive") & (cv.fraction == fstar)].iloc[0]
    rec_k = cv[(cv.features == "k1") & (cv.fraction == fstar_k)].iloc[0]

    # per-feature reliability ratio and Corollary 3 requirement (K1 model)
    clf = models["k1"]
    Xd, Vd, _ = R.design(dev, [("dev", p["patient"]) for p in dev], "k1", cs, fc, G, genes)
    _, Vu = clf.pre.transform(Xd, Vd)
    n_cells = np.array([len(p["z"]) for p in dev], float)
    n_cd8 = np.array([np.sum(p["cell_types"] == "CD8") for p in dev], float)
    n_tcr = np.array([len(p["clonotypes"]) for p in dev], float)
    nmat = np.column_stack([np.tile(n_cells[:, None], G), np.tile(n_cd8[:, None], G),
                            np.tile(n_tcr[:, None], 3), np.tile(n_cells[:, None], 4)])
    names = ([f"RNA all {g}" for g in genes] + [f"RNA CD8 {g}" for g in genes] +
             ["TCR Shannon at C*", "TCR Gini-Simpson (unbiased)", "TCR dominance q=3", "CLR CD8", "CLR CD4", "CLR NK", "CLR Mono"])
    feat_rows = []
    for j in np.argsort(-np.abs(clf.coef_))[:10]:
        sigma2 = float(np.nanmedian(Vu[:, j] * nmat[:, j]))
        rho = clf.tau2_[j] / sigma2 if sigma2 > 0 else np.inf
        n0 = float(np.median(nmat[:, j]))
        need = T.min_cells_for_slope(a.gamma_star, rho, n0, abs(clf.coef_[j]), tau2=clf.tau2_[j]) if np.isfinite(rho) else 0.0
        feat_rows.append({"feature": names[j], "coef": clf.coef_[j], "rho_per_cell": rho, "median_units_dev": n0,
                          f"units_needed_gamma_{a.gamma_star}": need})
    pd.DataFrame(feat_rows).to_csv(os.path.join(a.out, "qc_feature_requirements.csv"), index=False)
    summary = {"C_star": cs, "n_new_samples": len(new), "gamma_star": a.gamma_star, "auc_loss": a.auc_loss,
               "naive_min_fraction": fstar, "naive_median_cells": rec.median_cells,
               "naive_median_TCR": rec.median_TCR,
               "K1K2_min_fraction": fstar_k, "K1K2_median_cells": rec_k.median_cells,
               "K1K2_median_TCR": rec_k.median_TCR,
               "naive_expected_slope_full_depth": float(cv[(cv.features == "naive") & (cv.fraction == 1.0)].expected_slope_plain.iloc[0]),
               "naive_gate_pass": bool(cv[(cv.features == "naive") & (cv.fraction == 1.0)].expected_slope_plain.iloc[0] >= a.gamma_star),
               "samples_below_C_star": int(sum(r["below_C_star"] for r in rows))}
    json.dump(summary, open(os.path.join(a.out, "qc_summary.json"), "w"), indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
