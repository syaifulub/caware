"""Exploratory learner extension on GSE290722 (amendment v6, results_real/amend_v6/AMENDMENT_v6.md, fingerprinted
before this script was first run). Nested LOPO, fold-specific C*, held-out patient at 100/50/25% retention
(seeds 120, 221, 322). Learners x arms as in caware_ext/mck2.py. Exploratory and descriptive only.
Usage: python run_real_learners.py --cells ... --tcr ... --labels ... --type-map ... --out results_real/amend_v6"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_real_data as R  # noqa: E402
from caware.evaluation import metrics, subsample_patient  # noqa: E402
from caware.models import PatientClassifier  # noqa: E402
from caware_ext.mck2 import AnyLearner, LEARNERS  # noqa: E402

ap = argparse.ArgumentParser()
for k in ("cells", "tcr", "labels", "type-map", "out"):
    ap.add_argument(f"--{k}", required=k != "type-map")
ap.add_argument("--n-boot", type=int, default=64)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
data, genes, _ = R.load_inputs(a.cells, a.tcr, a.labels, a.type_map)
G = len(genes)
y = np.array([d["y"] for d in data])
n = len(data)
fc = R.FeatureCache(a.n_boot, 0)
ARMS = [(lr, arm) for lr in LEARNERS for arm in ("naive-plain", "k1-plain", "k1-MCK2")] + [("logistic", "k1-K2analytic")]
CONDS = [(1.0, None)] + [(f, s) for f in (0.5, 0.25) for s in (120, 221, 322)]
t0 = time.time()
P = {(lr, arm, f, s): np.full(n, np.nan) for lr, arm in ARMS for f, s in CONDS}
for i in range(n):
    tr = [j for j in range(n) if j != i]
    cs = R.c_star_of([data[j] for j in tr])
    fits = {}
    for rep in ("naive", "k1"):
        Xtr, Vtr, groups = R.design([data[j] for j in tr], [data[j]["patient"] for j in tr], rep, cs, fc, G, genes)
        for lr in LEARNERS:
            fits[(lr, rep)] = AnyLearner(lr, groups, M=40, seed=0).fit(Xtr, y[tr], Vtr if rep == "k1" else None)
        if rep == "k1":
            fits[("K2", rep)] = PatientClassifier(groups, method="k2", seed=0).fit(Xtr, y[tr], Vtr)
    for f, s in CONDS:
        test, key = data[i], data[i]["patient"]
        if s is not None:
            z, ct, cl = subsample_patient(test["z"], test["cell_types"], test["clonotypes"], f, f, rng=s + i)
            test, key = dict(test, z=z, cell_types=ct, clonotypes=cl), f"{key}|f{f}|s{s}"
        Xt = {rep: R.design([test], [key], rep, cs, fc, G, genes)[:2] for rep in ("naive", "k1")}
        for lr in LEARNERS:
            P[(lr, "naive-plain", f, s)][i] = fits[(lr, "naive")].predict_plain(Xt["naive"][0])[0]
            P[(lr, "k1-plain", f, s)][i] = fits[(lr, "k1")].predict_plain(Xt["k1"][0])[0]
            P[(lr, "k1-MCK2", f, s)][i] = fits[(lr, "k1")].predict_mck2(*Xt["k1"])[0]
        P[("logistic", "k1-K2analytic", f, s)][i] = fits[("K2", "k1")].predict(*Xt["k1"])[0][0]
    print(f"patient {i + 1}/{n} ({time.time() - t0:.0f}s)", flush=True)

rows, pred = [], []
for (lr, arm, f, s), p in P.items():
    rows.append(dict(learner=lr, arm=arm, retained=f, seed=s, **metrics(y, p)))
    pred.append(pd.DataFrame(dict(patient=[d["patient"] for d in data], y=y, learner=lr, arm=arm, retained=f, seed=s, p=p)))
long = pd.DataFrame(rows)
long.to_csv(os.path.join(a.out, "learners_long.csv"), index=False)
pd.concat(pred).to_csv(os.path.join(a.out, "learners_predictions.csv"), index=False)
g = long.groupby(["learner", "arm", "retained"])[["AUROC", "Brier", "cal_slope"]].mean().reset_index()
full = g[g.retained == 1.0].set_index(["learner", "arm"]).cal_slope
g["slope_ratio"] = [r.cal_slope / full[(r.learner, r.arm)] for r in g.itertuples()]
g.to_csv(os.path.join(a.out, "learners_summary.csv"), index=False)
print(g.round(3).to_string())
