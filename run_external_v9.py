"""Amendment v9: external validation of the RNA + composition sub-model (no TCR block) in GSE267097.
Train once on all development patients, apply unchanged to the external cohort; nested LOPO reference in the
development cohort; P4 with external samples subsampled to 25% of RNA cells.
Usage: python run_external_v9.py --dev-cells ... --dev-tcr ... --dev-labels ... --dev-type-map ...
                                 --ext-cells ... --ext-labels ... --ext-type-map ... [--ext-subgroup file] --out ..."""
import argparse
import json
import os
import sys
import tempfile
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_real_data as R  # noqa: E402
from caware.models import PatientClassifier  # noqa: E402
from caware.evaluation import metrics, subsample_patient  # noqa: E402
from caware import theory as T  # noqa: E402
from run_sim_clinical import citl  # noqa: E402

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
for k in ("dev-cells", "dev-tcr", "dev-labels", "dev-type-map", "ext-cells", "ext-labels", "ext-type-map", "out"):
    ap.add_argument(f"--{k}", required=True)
ap.add_argument("--ext-subgroup", help="csv patient,in_subgroup (axi-cel) for the descriptive subgroup")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
empty = os.path.join(tempfile.mkdtemp(), "tcr.csv")
pd.DataFrame(columns=["patient", "clonotype"]).to_csv(empty, index=False)
dev, g_dev, _ = R.load_inputs(a.dev_cells, a.dev_tcr, a.dev_labels, a.dev_type_map)
ext, g_ext, missing = R.load_inputs(a.ext_cells, empty, a.ext_labels, a.ext_type_map)
genes = [g for g in g_dev if g in g_ext]
for d, gl in ((dev, g_dev), (ext, g_ext)):
    idx = [gl.index(g) for g in genes]
    for p in d:
        p["z"] = p["z"][:, idx]
G = len(genes)
keep = np.r_[np.arange(2 * G), np.arange(2 * G + 3, 2 * G + 7)]  # drop the 3 TCR descriptors
groups = np.array([0] * G + [1] * G + [3] * 4)
fc = R.FeatureCache(64, 0)
cs = R.c_star_of(dev)
SPECS = [("naive", "plain"), ("k1", "plain"), ("k1", "k2")]


def X_of(pats, keys, rep, c):
    X, V, _ = R.design(pats, keys, rep, c, fc, G, genes)
    return X[:, keep], V[:, keep]


ydev = np.array([p["y"] for p in dev])
yext = np.array([p["y"] for p in ext])
models = {}
for rep, est in SPECS:
    X, V = X_of(dev, [("dev", p["patient"]) for p in dev], rep, cs)
    models[(rep, est)] = PatientClassifier(groups, est, seed=0).fit(X, ydev, V)

rng = np.random.default_rng(2026)
rows, preds = [], {"patient": [p["patient"] for p in ext], "y": yext}
for rep, est in SPECS:
    Xe, Ve = X_of(ext, [("ext", p["patient"]) for p in ext], rep, cs)
    p, s = models[(rep, est)].predict(Xe, Ve if est != "plain" else None)
    preds[f"{rep} {est}"] = p
    m = metrics(yext, p)
    bs = []
    pos, neg = np.where(yext == 1)[0], np.where(yext == 0)[0]
    for _ in range(2000):
        i = np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]
        bs.append(roc_auc_score(yext[i], p[i]))
    rows.append(dict(model=f"{rep} {est}", n=len(yext), n_pos=int(yext.sum()), AUROC=m["AUROC"],
                     lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5), Brier=m["Brier"],
                     cal_slope=m["cal_slope"], CITL=citl(yext, p)))
P = pd.DataFrame(preds)
P.to_csv(os.path.join(a.out, "v9_external_predictions.csv"), index=False)
M = pd.DataFrame(rows)
# paired AUROC difference K1+K2 minus naive
d = []
for _ in range(2000):
    i = np.r_[rng.choice(np.where(yext == 1)[0], int(yext.sum())), rng.choice(np.where(yext == 0)[0], int((1 - yext).sum()))]
    d.append(roc_auc_score(yext[i], P["k1 k2"].values[i]) - roc_auc_score(yext[i], P["naive plain"].values[i]))
diff = dict(dAUROC=roc_auc_score(yext, P["k1 k2"]) - roc_auc_score(yext, P["naive plain"]),
            lo=float(np.percentile(d, 2.5)), hi=float(np.percentile(d, 97.5)))

# development LOPO reference for the sub-models
ref = []
n = len(dev)
for rep, est in SPECS:
    pr = np.full(n, np.nan)
    for i in range(n):
        tr = [j for j in range(n) if j != i]
        c = R.c_star_of([dev[j] for j in tr])
        X, V = X_of([dev[j] for j in tr], [dev[j]["patient"] for j in tr], rep, c)
        clf = PatientClassifier(groups, est, seed=0).fit(X, ydev[tr], V)
        Xt, Vt = X_of([dev[i]], [dev[i]["patient"]], rep, c)
        pr[i] = clf.predict(Xt, Vt if est != "plain" else None)[0][0]
    ref.append(dict(model=f"{rep} {est}", **metrics(ydev, pr)))

# P4: external samples subsampled to 25% of RNA cells
p4 = []
lg = lambda q: np.log(np.clip(q, 1e-6, 1 - 1e-6) / (1 - np.clip(q, 1e-6, 1 - 1e-6)))
for rep in ("naive", "k1"):
    for sd in (None, 120, 221, 322):
        pats, keys = [], []
        for i, p in enumerate(ext):
            if sd is not None:
                z, ct, cl = subsample_patient(p["z"], p["cell_types"], p["clonotypes"], 0.25, 1.0, rng=sd + i)
                p = dict(p, z=z, cell_types=ct)
            pats.append(p)
            keys.append(("ext", p["patient"], sd))
        X, V = X_of(pats, keys, rep, cs)
        pp, _ = models[(rep, "plain")].predict(X)
        pk, _ = (models[("k1", "k2")] if rep == "k1" else PatientClassifier(groups, "k2", seed=0).fit(
            *X_of(dev, [("dev", q["patient"]) for q in dev], rep, cs)[:1], ydev,
            X_of(dev, [("dev", q["patient"]) for q in dev], rep, cs)[1])).predict(X, V)
        p4.append(dict(features=rep, seed=sd, observed_slope=metrics(yext, pp)["cal_slope"],
                       predicted_slope=T.predicted_slope_from_model(lg(pp), lg(pk))))
P4 = pd.DataFrame(p4)
P4["cond"] = np.where(P4.seed.isna(), "full", "25%")
S4 = P4.groupby(["features", "cond"])[["observed_slope", "predicted_slope"]].mean().reset_index()
sub = None
if a.ext_subgroup:
    sg = pd.read_csv(a.ext_subgroup).set_index("patient").in_subgroup.reindex(P.patient).fillna(False).astype(bool).values
    if sg.sum() >= 6 and len(set(yext[sg])) == 2:
        sub = {m: float(roc_auc_score(yext[sg], P[m].values[sg])) for m in ("naive plain", "k1 plain", "k1 k2")}
        sub["n"] = int(sg.sum())
cov = pd.DataFrame(dict(cohort=["dev"] * n + ["ext"] * len(ext),
                        cells=[len(p["z"]) for p in dev] + [len(p["z"]) for p in ext]))
M.to_csv(os.path.join(a.out, "v9_external_metrics.csv"), index=False)
pd.DataFrame(ref).to_csv(os.path.join(a.out, "v9_dev_lopo_submodels.csv"), index=False)
S4.to_csv(os.path.join(a.out, "v9_P4_labelfree.csv"), index=False)
json.dump(dict(genes_used=genes, n_ext=len(ext), n_pos=int(yext.sum()), missing_labelled=missing, paired_diff=diff,
               subgroup_axicel=sub, cells_median=cov.groupby("cohort").cells.median().to_dict()),
          open(os.path.join(a.out, "v9_summary.json"), "w"), indent=2, default=float)
print(M.round(3).to_string()); print(pd.DataFrame(ref).round(3).to_string()); print(S4.round(3).to_string()); print(diff, sub)
