"""Coverage-aware analysis of GSE290722 (or any cohort in the same input format).

Inputs (export them once from the existing v5 loader; see README):
  cells.csv(.gz)  : patient, cell_type, nCount_RNA, <one column of RAW counts per marker gene>
  tcr.csv(.gz)    : patient, clonotype            (one row per recovered TCR observation / cell)
  labels.csv      : patient, response             (NR / R / LtR)
Cell types are mapped to CD8 / CD4 / NK / Mono / Other with --type-map (JSON) if needed.

Analyses (all predictive estimates use outer leave-one-patient-out, inner stratified 3-fold C):
  1. Representations x estimators: naive/plain (V3E-like), naive/v3f (V3F-like), naive/k2,
     k1/plain, k1/k2 (proposed); baselines: coverage-only, single-feature CD8 share,
     single-feature CD8A-in-CD8 (when CD8A is present).
  2. Paired stratified bootstrap intervals for AUROC differences (fixed OOF predictions).
  3. Coverage shift: models trained at full coverage, held-out patient subsampled to 50% / 25%
     (seeds 120, 221, 322).
  4. Selective prediction (K3): risk-coverage of OOF predictions under the reliability score
     versus the probability margin.
  5. Optional full-pipeline label permutations (--n-perm).
C* (common repertoire coverage) is the 5th percentile of observed coverage among the TRAINING
patients of each outer fold (--cstar global uses all patients; label-free but transductive).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings
import zlib

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from caware.features import (patient_features, coverage_observed, clone_counts,  # noqa: E402
                             coverage_covariates, COMP_TYPES)
from caware.models import PatientClassifier  # noqa: E402
from caware.evaluation import (metrics, subsample_patient, risk_coverage,  # noqa: E402
                               stratified_bootstrap_ci)
from caware.biology import descriptor_depth_check, biological_associations  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

warnings.filterwarnings("ignore")
CSTAR_Q = 5.0


# ------------------------------------------------------------------------------------------------
def load_inputs(cells_path, tcr_path, labels_path, type_map=None, genes=None):
    cells = pd.read_csv(cells_path)
    tcr = pd.read_csv(tcr_path)
    lab = pd.read_csv(labels_path)
    if type_map:
        with open(type_map) as fh:
            tm = json.load(fh)
        cells["cell_type"] = cells["cell_type"].map(lambda v: tm.get(str(v), "Other"))
    # B cells are kept as their own label (used by the P6 biological analysis); every composition
    # feature still treats them as part of "Other".
    cells["cell_type"] = cells["cell_type"].where(cells["cell_type"].isin(list(COMP_TYPES) + ["B"]), "Other")
    meta_cols = {"patient", "cell_type", "nCount_RNA", "cell_id", "barcode"}
    genes = genes or [c for c in cells.columns if c not in meta_cols]
    lab["y"] = (lab["response"].astype(str) == "LtR").astype(int)
    patients = [p for p in lab["patient"] if p in set(cells["patient"])]
    missing = sorted(set(lab["patient"]) - set(patients))
    data = []
    for p in patients:
        c = cells[cells["patient"] == p]
        L = np.maximum(c["nCount_RNA"].to_numpy(float), 1.0)
        z = np.log1p(1e4 * c[genes].to_numpy(float) / L[:, None])
        cl = tcr.loc[tcr["patient"] == p, "clonotype"].astype(str).to_numpy()
        data.append({"patient": p, "z": z, "cell_types": c["cell_type"].to_numpy(), "clonotypes": cl,
                     "y": int(lab.loc[lab["patient"] == p, "y"].iloc[0]),
                     "response": lab.loc[lab["patient"] == p, "response"].iloc[0]})
    return data, genes, missing


def c_star_of(pats):
    return float(np.percentile([coverage_observed(clone_counts(p["clonotypes"])) for p in pats], CSTAR_Q))


class FeatureCache:
    def __init__(self, n_boot, seed):
        self.n_boot, self.seed, self.cache = n_boot, seed, {}

    def get(self, key, pat, kind, c_star):
        k = (key, kind, None if kind == "naive" else round(c_star, 8))
        if k not in self.cache:
            self.cache[k] = patient_features(pat["z"], pat["cell_types"], pat["clonotypes"], kind,
                                             c_star=c_star, n_boot=self.n_boot,
                                             rng=zlib.crc32(str(key).encode()) + self.seed)
        return self.cache[k]


def groups_for(G):
    return np.array([0] * G + [1] * G + [2] * 3 + [3] * 4)


SPECS = [  # name, representation, estimator
    ("naive_plain(V3E-like)", "naive", "plain"),
    ("naive_v3f(V3F-like)", "naive", "v3f"),
    ("naive_k2", "naive", "k2"),
    ("k1_plain", "k1", "plain"),
    ("k1_k2(proposed)", "k1", "k2"),
    ("k1_k2simex", "k1", "k2_simex"),
    ("coverage_only", "cov", "plain"),
    ("coverage_only_Tcell", "covT", "plain"),
    ("single_CD8share", "cd8share", "plain"),
    ("single_CD8A_inCD8", "cd8a", "plain"),
]


def design(pats, keys, rep, c_star, fc, G, genes):
    if rep in ("naive", "k1"):
        out = [fc.get(k, p, rep, c_star) for k, p in zip(keys, pats)]
        return np.vstack([o[0] for o in out]), np.vstack([o[1] for o in out]), groups_for(G)
    if rep == "cov":
        X = np.vstack([coverage_covariates(len(p["z"]), len(p["clonotypes"])) for p in pats])
        return X, None, np.zeros(3, int)
    if rep == "covT":  # technical coverage: log cells, log TCR, TCR recovery per annotated T cell
        X = np.vstack([[np.log1p(len(p["z"])), np.log1p(len(p["clonotypes"])),
                        len(p["clonotypes"]) / max(1, int(np.sum(np.isin(p["cell_types"], ["CD8", "CD4"]))))]
                       for p in pats])
        return X, None, np.zeros(3, int)
    if rep == "cd8share":
        out = [fc.get(k, p, "naive", c_star) for k, p in zip(keys, pats)]
        return np.vstack([o[0][[2 * G + 3]] for o in out]), None, np.zeros(1, int)  # naive CD8 share
    if rep == "cd8a":
        j = G + genes.index("CD8A")
        out = [fc.get(k, p, "naive", c_star) for k, p in zip(keys, pats)]
        return np.vstack([o[0][[j]] for o in out]), None, np.zeros(1, int)
    raise ValueError(rep)


def cv_predict(data, rep, est, fc, G, genes, cstar_mode, splits, seed=0, shift=None, perm_y=None):
    """Outer cross-validation over patients. `splits` is a list of (train_idx, test_idx).
    shift = (fraction, rng_seed) subsamples only the held-out patients."""
    n = len(data)
    y_all = np.array([d["y"] for d in data]) if perm_y is None else perm_y
    p_out, s_out = np.full(n, np.nan), np.full(n, np.nan)
    c_glob = c_star_of(data)
    for tr, te in splits:
        cs = c_glob if cstar_mode == "global" else c_star_of([data[j] for j in tr])
        Xtr, Vtr, groups = design([data[j] for j in tr], [data[j]["patient"] for j in tr], rep, cs, fc, G, genes)
        tests, tkeys = [], []
        for i in te:
            test, tkey = data[i], data[i]["patient"]
            if shift is not None:
                f, sd = shift
                z, ct, cl = subsample_patient(test["z"], test["cell_types"], test["clonotypes"], f, f, rng=sd + i)
                test = dict(test, z=z, cell_types=ct, clonotypes=cl)
                tkey = f"{tkey}|f{f}|s{sd}"
            tests.append(test)
            tkeys.append(tkey)
        Xte, Vte, _ = design(tests, tkeys, rep, cs, fc, G, genes)
        clf = PatientClassifier(groups, method=est, seed=seed)
        clf.fit(Xtr, y_all[tr], Vtr)
        pr, sc = clf.predict(Xte, Vte if est != "plain" else None)
        p_out[te], s_out[te] = pr, sc
    return p_out, s_out


def lopo_splits(n):
    return [(np.array([j for j in range(n) if j != i]), np.array([i])) for i in range(n)]


def rskf_splits(y, k, repeats, seed):
    from sklearn.model_selection import StratifiedKFold
    out = []
    for r in range(repeats):
        skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed + r)
        out.append(list(skf.split(np.zeros(len(y)), y)))
    return out


def lopo(data, rep, est, fc, G, genes, cstar_mode, seed=0, shift=None, perm_y=None):
    return cv_predict(data, rep, est, fc, G, genes, cstar_mode, lopo_splits(len(data)), seed, shift, perm_y)


# ------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cells", required=True)
    ap.add_argument("--tcr", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--type-map")
    ap.add_argument("--out", default="results_real")
    ap.add_argument("--n-boot", type=int, default=64)
    ap.add_argument("--cstar", choices=["fold", "global"], default="fold")
    ap.add_argument("--n-perm", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rskf-repeats", type=int, default=20,
                    help="repeated stratified 4-fold sensitivity analysis (0 = skip); avoids the "
                         "leave-one-out prevalence-shift artefact for weak predictors")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    data, genes, missing = load_inputs(a.cells, a.tcr, a.labels, a.type_map)
    G = len(genes)
    y = np.array([d["y"] for d in data])
    print(f"{len(data)} patients ({y.sum()} LtR); genes={G}; labeled but missing molecular data: {missing}")
    fc = FeatureCache(a.n_boot, a.seed)
    specs = [s for s in SPECS if not (s[1] == "cd8a" and "CD8A" not in genes)]

    # coverage table
    cov_rows = []
    for d in data:
        x = clone_counts(d["clonotypes"])
        cov_rows.append({"patient": d["patient"], "response": d["response"], "n_cells": len(d["z"]),
                         "n_CD8": int(np.sum(d["cell_types"] == "CD8")), "n_TCR": len(d["clonotypes"]),
                         "n_clonotypes": len(x), "coverage": coverage_observed(x)})
    pd.DataFrame(cov_rows).to_csv(os.path.join(a.out, "coverage_by_patient.csv"), index=False)

    # P1 (outcome-free) and P6 (pre-specified biological hypotheses)
    cg = c_star_of(data)
    descriptor_depth_check(data, cg).to_csv(os.path.join(a.out, "P1_descriptor_depth_check.csv"), index=False)
    bio, tech = biological_associations(data, cg, seed=a.seed)
    bio.to_csv(os.path.join(a.out, "P6_biological_associations.csv"), index=False)
    tech.to_csv(os.path.join(a.out, "technical_coverage_by_patient.csv"), index=False)
    print(f"P1/P6 done ({time.time()-t0:.0f}s)")

    # 1. main comparison
    preds = pd.DataFrame({"patient": [d["patient"] for d in data], "response": [d["response"] for d in data],
                          "y": y})
    rows = []
    for name, rep, est in specs:
        p, s = lopo(data, rep, est, fc, G, genes, a.cstar, seed=a.seed)
        preds[name] = p
        preds[name + "_reliability"] = s
        m = metrics(y, p)
        lo, hi = stratified_bootstrap_ci(y, p, B=2000, seed=a.seed)
        rows.append({"model": name, **m, "AUROC_lo": lo, "AUROC_hi": hi})
        print(f"{name:26s} AUROC {m['AUROC']:.4f} AP {m['AP']:.4f} Brier {m['Brier']:.4f}  ({time.time()-t0:.0f}s)")
    preds.to_csv(os.path.join(a.out, "oof_predictions.csv"), index=False)
    pd.DataFrame(rows).to_csv(os.path.join(a.out, "main_metrics.csv"), index=False)

    # 1b. repeated stratified 4-fold sensitivity analysis (prevalence held constant across folds)
    if a.rskf_repeats > 0:
        rk = []
        for r, splits in enumerate(rskf_splits(y, 4, a.rskf_repeats, a.seed + 500)):
            for name, rep, est in specs:
                p, _ = cv_predict(data, rep, est, fc, G, genes, a.cstar, splits, seed=a.seed)
                rk.append({"repeat": r, "model": name, **metrics(y, p)})
        rk = pd.DataFrame(rk)
        rk.to_csv(os.path.join(a.out, "rskf_metrics_long.csv"), index=False)
        rk.groupby("model")[["AUROC", "AP", "Brier"]].agg(["mean", "std"]).to_csv(
            os.path.join(a.out, "rskf_metrics_summary.csv"))
        print(f"repeated stratified 4-fold done ({time.time()-t0:.0f}s)")

    # 2. paired differences
    rng = np.random.default_rng(a.seed)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    pairs = [("k1_k2(proposed)", "naive_plain(V3E-like)"), ("k1_k2simex", "k1_k2(proposed)"), ("k1_plain", "naive_plain(V3E-like)"),
             ("k1_k2(proposed)", "k1_plain"), ("naive_k2", "naive_plain(V3E-like)"),
             ("k1_k2(proposed)", "naive_v3f(V3F-like)"), ("k1_k2(proposed)", "single_CD8share"),
             ("k1_k2(proposed)", "coverage_only"), ("k1_k2(proposed)", "coverage_only_Tcell")]
    drows = []
    for A, B in pairs:
        if A not in preds or B not in preds:
            continue
        d = []
        for _ in range(10000):
            idx = np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]
            d.append(roc_auc_score(y[idx], preds[A].values[idx]) - roc_auc_score(y[idx], preds[B].values[idx]))
        drows.append({"A": A, "B": B, "dAUROC": roc_auc_score(y, preds[A]) - roc_auc_score(y, preds[B]),
                      "lo": np.percentile(d, 2.5), "hi": np.percentile(d, 97.5)})
    pd.DataFrame(drows).to_csv(os.path.join(a.out, "paired_auroc_differences.csv"), index=False)

    # 3. coverage shift (train full, test degraded)
    srows = []
    for name, rep, est in specs:
        if rep not in ("naive", "k1"):
            continue
        for f in (0.5, 0.25):
            for sd in (120, 221, 322):
                p, _ = lopo(data, rep, est, fc, G, genes, a.cstar, seed=a.seed, shift=(f, sd))
                srows.append({"model": name, "retained": f, "seed": sd, **metrics(y, p)})
        print(f"shift {name} done ({time.time()-t0:.0f}s)")
    pd.DataFrame(srows).to_csv(os.path.join(a.out, "coverage_shift_metrics.csv"), index=False)

    # 4. selective prediction
    rc = []
    for name, rule, score in (
            ("k1_k2(proposed)", "reliability", preds["k1_k2(proposed)_reliability"].values),
            ("k1_k2(proposed)", "margin", -np.abs(preds["k1_k2(proposed)"].values - 0.5)),
            ("naive_plain(V3E-like)", "margin", -np.abs(preds["naive_plain(V3E-like)"].values - 0.5)),
            ("naive_plain(V3E-like)", "qc_ntcr", -pd.DataFrame(cov_rows)["n_TCR"].values.astype(float))):
        for r in risk_coverage(y, preds[name].values, score, fractions=(1.0, 0.9, 0.8, 0.7)):
            rc.append({"model": name, "rule": rule, **r})
    pd.DataFrame(rc).to_csv(os.path.join(a.out, "risk_coverage.csv"), index=False)

    # 5. permutations for the proposed model
    if a.n_perm > 0:
        obs = roc_auc_score(y, preds["k1_k2(proposed)"])
        prng = np.random.default_rng(a.seed + 99)
        null = []
        for b in range(a.n_perm):
            yp = prng.permutation(y)
            p, _ = lopo(data, "k1", "k2", fc, G, genes, a.cstar, seed=a.seed, perm_y=yp)
            null.append(roc_auc_score(yp, p))
        pv = (1 + np.sum(np.array(null) >= obs)) / (a.n_perm + 1)
        pd.DataFrame({"perm_auroc": null}).to_csv(os.path.join(a.out, "permutation_null.csv"), index=False)
        json.dump({"observed": obs, "p": pv, "n_perm": a.n_perm},
                  open(os.path.join(a.out, "permutation_summary.json"), "w"), indent=2)
        print("permutation p =", pv)
    json.dump({"n_patients": len(data), "n_LtR": int(y.sum()), "genes": genes, "missing_labeled": missing,
               "cstar_mode": a.cstar, "cstar_global": c_star_of(data), "n_boot": a.n_boot,
               "runtime_s": time.time() - t0}, open(os.path.join(a.out, "run_info.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
