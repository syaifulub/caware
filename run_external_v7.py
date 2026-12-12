"""Amendment v7: outcome-free analyses of the GSE273170 baseline samples (E1, E3); E2 is run_qc.py.
Usage: python run_external_v7.py --dev-cells ... --dev-tcr ... --dev-labels ... --dev-type-map ...
                                 --ext-cells ... --ext-tcr ... --ext-type-map ... --out results_real/amend_v7"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_real_data as R  # noqa: E402
from run_qc import load_unlabelled  # noqa: E402
from caware.features import coverage_observed, clone_counts  # noqa: E402
from caware.evaluation import metrics, subsample_patient  # noqa: E402
from caware.models import PatientClassifier  # noqa: E402
from caware import theory as T  # noqa: E402

ap = argparse.ArgumentParser()
for k in ("dev-cells", "dev-tcr", "dev-labels", "dev-type-map", "ext-cells", "ext-tcr", "ext-type-map", "out"):
    ap.add_argument(f"--{k}", required=True)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
dev, genes, _ = R.load_inputs(a.dev_cells, a.dev_tcr, a.dev_labels, a.dev_type_map)
ext, _ = load_unlabelled(a.ext_cells, a.ext_tcr, a.ext_type_map)
cs = R.c_star_of(dev)


def profile(p):
    x = clone_counts(p["clonotypes"]) if len(p["clonotypes"]) else np.array([])
    nT = int(np.sum(np.isin(p["cell_types"], ["CD8", "CD4"])))
    cov = coverage_observed(x) if len(x) else np.nan
    return dict(patient=p["patient"], rna_cells=len(p["z"]), T_cells=nT, TCR_cells=len(p["clonotypes"]),
                TCR_per_RNA_cell=len(p["clonotypes"]) / len(p["z"]), TCR_per_T_cell=len(p["clonotypes"]) / max(nT, 1),
                coverage=cov, below_C_star=bool(cov < cs) if np.isfinite(cov) else None)


D = pd.DataFrame([profile(p) for p in dev])
E = pd.DataFrame([profile(p) for p in ext])
E.loc[E.TCR_cells == 0, ["TCR_per_RNA_cell", "TCR_per_T_cell"]] = np.nan
for c in ("rna_cells", "T_cells", "TCR_cells", "TCR_per_RNA_cell", "TCR_per_T_cell", "coverage"):
    E[f"{c}_dev_pct"] = [np.nan if not np.isfinite(v) else 100 * np.mean(D[c] < v) for v in E[c]]
D.to_csv(os.path.join(a.out, "E1_dev_profile.csv"), index=False)
E.to_csv(os.path.join(a.out, "E1_ext_profile.csv"), index=False)
Et = E[E.TCR_cells > 0]
fR = min(1.0, float(np.median(E.rna_cells) / np.median(D.rna_cells)))
fT = min(1.0, float(np.median(Et.TCR_cells) / np.median(D.TCR_cells)))
info = dict(C_star_dev=cs, f_R=fR, f_T=fT, dev_median_rna=float(np.median(D.rna_cells)), dev_median_tcr=float(np.median(D.TCR_cells)),
            ext_median_rna=float(np.median(E.rna_cells)), ext_median_tcr=float(np.median(Et.TCR_cells)),
            dev_median_TCR_per_T=float(np.median(D.TCR_per_T_cell)), dev_median_TCR_per_RNA=float(np.median(D.TCR_per_RNA_cell)))
print(E.round(3).to_string(), "\n", info, flush=True)

# E3: external-matched coverage shift in the development cohort (nested LOPO, fold-specific C*)
G = len(genes)
y = np.array([p["y"] for p in dev])
n = len(dev)
fc = R.FeatureCache(64, 0)
specs = [("naive", "plain"), ("k1", "plain"), ("k1", "k2")]
conds = [(None, None)] + [(s, s) for s in (120, 221, 322)]
P = {(r, e, s): np.full(n, np.nan) for r, e in specs for s, _ in conds}
PK = {(r, s): np.full(n, np.nan) for r in ("naive", "k1") for s, _ in conds}
t0 = time.time()
for i in range(n):
    tr = [j for j in range(n) if j != i]
    c = R.c_star_of([dev[j] for j in tr])
    fits = {}
    for rep in ("naive", "k1"):
        X, V, groups = R.design([dev[j] for j in tr], [dev[j]["patient"] for j in tr], rep, c, fc, G, genes)
        fits[(rep, "plain")] = PatientClassifier(groups, "plain", seed=0).fit(X, y[tr], V)
        fits[(rep, "k2")] = PatientClassifier(groups, "k2", seed=0).fit(X, y[tr], V)
    for s, _ in conds:
        test, key = dev[i], dev[i]["patient"]
        if s is not None:
            z, ct, cl = subsample_patient(test["z"], test["cell_types"], test["clonotypes"], fR, fT, rng=s + i)
            test, key = dict(test, z=z, cell_types=ct, clonotypes=cl), f"{key}|ext|s{s}"
        for rep in ("naive", "k1"):
            Xt, Vt, _ = R.design([test], [key], rep, c, fc, G, genes)
            for est in ("plain", "k2"):
                if (rep, est) in specs:
                    P[(rep, est, s)][i] = fits[(rep, est)].predict(Xt, Vt if est != "plain" else None)[0][0]
            PK[(rep, s)][i] = fits[(rep, "k2")].predict(Xt, Vt)[0][0]
    print(f"fold {i + 1}/{n} ({time.time() - t0:.0f}s)", flush=True)

lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
rows = []
for (r, e, s), p in P.items():
    row = dict(features=r, estimator=e, seed=s, **metrics(y, p))
    if e == "plain":
        row["predicted_slope_labelfree"] = T.predicted_slope_from_model(lg(p), lg(PK[(r, s)]))
    rows.append(row)
L = pd.DataFrame(rows)
L.to_csv(os.path.join(a.out, "E3_long.csv"), index=False)
L["cond"] = np.where(L.seed.isna(), "full", "external-matched")
S = L.groupby(["features", "estimator", "cond"]).mean(numeric_only=True).drop(columns="seed").reset_index()
for (r, e), g in S.groupby(["features", "estimator"]):
    base = g[g.cond == "full"].iloc[0]
    m = (S.features == r) & (S.estimator == e)
    S.loc[m, "observed_relative_slope"] = S.loc[m, "cal_slope"] / base.cal_slope
    S.loc[m, "AUROC_change"] = S.loc[m, "AUROC"] - base.AUROC
    if e == "plain":
        S.loc[m, "predicted_relative_slope"] = S.loc[m, "predicted_slope_labelfree"] / base.predicted_slope_labelfree
S.to_csv(os.path.join(a.out, "E3_summary.csv"), index=False)
json.dump(info, open(os.path.join(a.out, "E_info.json"), "w"), indent=2)
print(S.round(3).to_string())
