"""Coefficient bias (SIMEX) and validity of within-patient bootstrap variances.

Added after the first simulation round, in response to an internal review.

(1) Coefficient bias. 800 scenario-B patients are measured (a) at their own depth and (b) at 25% of
    it; their 'true' features are computed from a 40,000-cell / 40,000-TCR measurement of the same
    patient. For training sets of n = 96 and 300, L2 logistic regressions with fixed C (0.5 and 5)
    are fitted on observed features (naive), with SIMEX (K2 coefficients), and on true features,
    all on the scale of the observed-feature scaler. Reported: attenuation factor
    (beta_hat . beta_true) / ||beta_true||^2 and relative error ||beta_hat - beta_true|| / ||beta_true||.
(2) Bootstrap variance. For 40 patients, 60 independent measurements at fixed depth (own depth and 25%)
    give the true sampling variance of every feature; the mean 64-resample bootstrap variance from 10 of
    those measurements is compared with it (ratio bootstrap / true).
"""
from __future__ import annotations

import os
import sys
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from caware.simulate import draw_latents, draw_labels, draw_patient_params, measure_patient, GENES  # noqa: E402
from caware.features import patient_features, coverage_observed, clone_counts  # noqa: E402
from caware.models import PatientClassifier, _lr  # noqa: E402

warnings.filterwarnings("ignore")
OUT = "results_sim"
G = len(GENES)
GROUPS = np.array([0] * G + [1] * G + [2] * 3 + [3] * 4)
FEATNAMES = ([f"RNA global {g}" for g in GENES] + [f"RNA CD8 {g}" for g in GENES] +
             ["TCR 1", "TCR 2", "TCR 3"] + ["comp CD8", "comp CD4", "comp NK", "comp Mono"])
TCR_NAMES = {"naive": ["evenness (naive)", "Gini-Simpson plug-in (naive)", "top-clone fraction (naive)"],
             "k1": ["Shannon at C* (K1)", "Gini-Simpson unbiased (K1)", "dominance q=3 (K1)"]}


def _patients(n, seed):
    rng = np.random.default_rng(seed)
    lat = draw_latents(rng, n)
    y = draw_labels(rng, lat, "signal")
    return [draw_patient_params(rng, lat["a"][i], lat["zeta"][i], lat["kap"][i], y[i], False) for i in range(n)]


def _bias_feat(args):
    par, c_star, seed = args
    rng = np.random.default_rng(seed)
    n_tcr = int(round(par["n_cells"] * par["rho"]))
    out = {"y": par["y"]}
    obs = measure_patient(rng, par, n_cells=par["n_cells"], n_tcr=n_tcr)
    low = measure_patient(rng, par, n_cells=max(10, int(round(0.25 * par["n_cells"]))),
                          n_tcr=max(3, int(round(0.25 * n_tcr))))
    big = measure_patient(rng, par, n_cells=40000, n_tcr=40000)
    for kind in ("naive", "k1"):
        out[("obs", kind)] = patient_features(obs["z"], obs["cell_types"], obs["clonotypes"], kind, c_star,
                                              n_boot=32, rng=seed + 1, analytic_rna_var=True)
        out[("low", kind)] = patient_features(low["z"], low["cell_types"], low["clonotypes"], kind, c_star,
                                              n_boot=32, rng=seed + 2, analytic_rna_var=True)
        out[("true", kind)] = patient_features(big["z"], big["cell_types"], big["clonotypes"], kind, c_star,
                                               n_boot=2, rng=seed + 3, analytic_rna_var=True)[0]
    return out


def bias_study(workers=2):
    pars = _patients(800, 31)
    rng = np.random.default_rng(32)
    pilot = [clone_counts(measure_patient(rng, p, n_tcr=int(round(p["n_cells"] * p["rho"])))["clonotypes"])
             for p in pars[:300]]
    c_star = float(np.percentile([coverage_observed(x) for x in pilot], 5))
    with Pool(workers) as pw:
        F = pw.map(_bias_feat, [(p, c_star, 5000 + i) for i, p in enumerate(pars)], chunksize=10)
    y = np.array([f["y"] for f in F])
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    rows = []
    for kind in ("k1", "naive"):
        Xt = np.vstack([f[("true", kind)] for f in F])
        for cov in ("obs", "low"):
            X = np.vstack([f[(cov, kind)][0] for f in F])
            V = np.vstack([f[(cov, kind)][1] for f in F])
            for n_train, reps in ((96, 100), (300, 50)):
                r_rng = np.random.default_rng(700 + n_train)
                for r in range(reps):
                    idx = np.r_[r_rng.choice(pos, n_train // 3, replace=False),
                                r_rng.choice(neg, n_train - n_train // 3, replace=False)]
                    for C in (0.5, 5.0):
                        plain = PatientClassifier(GROUPS, "plain", C=C, seed=r).fit(X[idx], y[idx])
                        simex = PatientClassifier(GROUPS, "k2_simex", C=C, seed=r).fit(X[idx], y[idx], V[idx])
                        Ut = plain.pre.transform(Xt[idx])
                        bt = _lr(C).fit(Ut, y[idx]).coef_.ravel()
                        for name, b in (("naive", plain.coef_), ("SIMEX", simex.coef_)):
                            rows.append({"features": kind, "coverage": cov, "n_train": n_train, "C": C, "rep": r,
                                         "estimator": name,
                                         "attenuation": float(b @ bt / (bt @ bt)),
                                         "rel_error": float(np.linalg.norm(b - bt) / np.linalg.norm(bt)),
                                         "tcr_attenuation": float(b[2 * G:2 * G + 3] @ bt[2 * G:2 * G + 3] /
                                                                  (bt[2 * G:2 * G + 3] @ bt[2 * G:2 * G + 3])),
                                         "extrapolation": getattr(simex, "extrapolation_", "") if name == "SIMEX" else ""})
            print("bias", kind, cov, "done", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "sim_coefficient_bias_long.csv"), index=False)
    with open(os.path.join(OUT, "sim_coefficient_bias_meta.txt"), "w") as fh:
        fh.write(f"c_star={c_star}\nprevalence={y.mean()}\n")


def _var_patient(args):
    par, c_star, seed, frac = args
    rng = np.random.default_rng(seed)
    nc = max(10, int(round(frac * par["n_cells"])))
    nt = max(3, int(round(frac * par["n_cells"] * par["rho"])))
    reps = {k: [] for k in ("naive", "k1")}
    boots = {k: [] for k in ("naive", "k1")}
    for r in range(60):
        m = measure_patient(rng, par, n_cells=nc, n_tcr=nt)
        for kind in ("naive", "k1"):
            if r < 10:
                v, bv = patient_features(m["z"], m["cell_types"], m["clonotypes"], kind, c_star, n_boot=64,
                                         rng=seed + r, analytic_rna_var=False)
                boots[kind].append(bv)
                if kind == "k1":
                    _, bo = patient_features(m["z"], m["cell_types"], m["clonotypes"], kind, c_star, n_boot=64,
                                             rng=seed + r, analytic_rna_var=True, tcr_boot="obs")
                    boots.setdefault("k1_obs", []).append(bo)
            else:
                v, _ = patient_features(m["z"], m["cell_types"], m["clonotypes"], kind, c_star, n_boot=2,
                                        rng=seed + r, analytic_rna_var=True)
            reps[kind].append(v)
    out = []
    for kind in ("naive", "k1"):
        true_var = np.nanvar(np.vstack(reps[kind]), axis=0, ddof=1)
        bmean = np.nanmean(np.vstack(boots[kind]), axis=0)
        names = FEATNAMES[:2 * G] + TCR_NAMES[kind] + FEATNAMES[2 * G + 3:]
        if kind == "k1":
            names = names[:2 * G + 3] + [n.replace("comp", "CLR") for n in names[2 * G + 3:]]
        for j, nm in enumerate(names):
            if kind == "k1" and j < 2 * G:
                continue  # RNA means are identical in both representations
            row = {"feature": nm, "fraction": frac, "n_cells": nc, "n_tcr": nt,
                   "true_var": true_var[j], "boot_var": bmean[j], "bootstrap": "obs" if kind == "naive" else "hybrid"}
            if kind == "k1" and 2 * G <= j < 2 * G + 3:
                row["boot_var_obs"] = np.nanmean(np.vstack(boots["k1_obs"]), axis=0)[j]
            out.append(row)
    return out


def variance_study(workers=2):
    pars = _patients(40, 41)
    rng = np.random.default_rng(42)
    c_star = float(np.percentile([coverage_observed(clone_counts(measure_patient(
        rng, p, n_tcr=int(round(p["n_cells"] * p["rho"])))["clonotypes"])) for p in _patients(300, 43)], 5))
    jobs = [(p, c_star, 9000 + 100 * i + int(f * 10), f) for i, p in enumerate(pars) for f in (1.0, 0.25)]
    with Pool(workers) as pw:
        res = pw.map(_var_patient, jobs, chunksize=2)
    df = pd.DataFrame([r for rr in res for r in rr])
    df["ratio"] = df.boot_var / df.true_var
    if "boot_var_obs" in df:
        df["ratio_obs_bootstrap"] = df.boot_var_obs / df.true_var
    df.to_csv(os.path.join(OUT, "sim_bootstrap_variance_long.csv"), index=False)
    print("variance done", flush=True)


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "both"
    if which in ("bias", "both"):
        bias_study()
    if which in ("var", "both"):
        variance_study()
