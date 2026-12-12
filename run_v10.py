"""Amendment v10 (post hoc): V10-1 replication of P1 in GSE273170; V10-3 annotation-free sub-model.
(V10-2 reuses run_external_v9.py with marker-annotated development cells.)"""
import argparse
import glob
import json
import os
import re
import sys
import tempfile
import warnings

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_real_data as R  # noqa: E402
from run_amendment_v5 import a0_gatekeeper  # noqa: E402
from caware.models import PatientClassifier  # noqa: E402
from caware.evaluation import metrics  # noqa: E402
from run_sim_clinical import citl  # noqa: E402

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
for k in ("dev-cells", "dev-tcr", "dev-labels", "dev-type-map", "ext-tcr-dir", "ext-cells", "ext-labels", "ext-type-map", "out"):
    ap.add_argument(f"--{k}", required=True)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
dev, genes, _ = R.load_inputs(a.dev_cells, a.dev_tcr, a.dev_labels, a.dev_type_map)
cs = R.c_star_of(dev)
out = {}

# ---- V10-1 replication of P1 ----
reps = {}
for f in sorted(glob.glob(os.path.join(a.ext_tcr_dir, "*_tcr.txt.gz"))):
    pat, tp = re.search(r"_(CAR\d+)_([^_]+)_tcr", f).groups()
    t = pd.read_csv(f, sep=r"\s+", quotechar='"', compression="gzip")
    ok = (t.is_cell.astype(str) == "True") & (t.high_confidence.astype(str) == "True") & (t.productive.astype(str) == "True")
    cl = t[ok & t.raw_clonotype_id.notna()].drop_duplicates("barcode").raw_clonotype_id.astype(str).values
    reps.setdefault(pat, []).append((len(cl), tp, cl))
order = {"baseline": 0, "IP": 1, "D7": 2, "D14": 3}
chosen = []
for pat, lst in reps.items():
    n, tp, cl = sorted(lst, key=lambda r: (-r[0], order.get(r[1], 9)))[0]
    chosen.append(dict(patient=pat, timepoint=tp, n_tcr=n, clonotypes=cl))
C = pd.DataFrame([{k: v for k, v in c.items() if k != "clonotypes"} for c in chosen]).sort_values("patient")
C["used"] = C.n_tcr >= 50
C.to_csv(os.path.join(a.out, "V10_1_repertoires.csv"), index=False)
data = [c for c in sorted(chosen, key=lambda c: c["patient"]) if c["n_tcr"] >= 50]
rep = a0_gatekeeper(data, cs, seed=120)
seeds = [a0_gatekeeper(data, cs, seed=s)["wilcoxon_p_one_sided"] for s in range(1, 101)]
dev_p = json.load(open("results_real/amend_v5/amendment_v5_summary.json"))["A0_P1_gatekeeper"] if os.path.exists("results_real/amend_v5/amendment_v5_summary.json") else None
n1 = dev_p["n"] if dev_p else 29
p1 = dev_p["wilcoxon_p_one_sided"] if dev_p else 0.066
z = (np.sqrt(n1) * norm.isf(p1) + np.sqrt(rep["n"]) * norm.isf(rep["wilcoxon_p_one_sided"])) / np.sqrt(n1 + rep["n"])
out["V10_1"] = dict(replication=rep, seeds_median_p=float(np.median(seeds)), seeds_frac_below_005=float(np.mean(np.array(seeds) < 0.05)),
                    development=dict(n=n1, p=p1), stouffer_z=float(z), stouffer_p=float(norm.sf(z)))
print(json.dumps(out["V10_1"], indent=1), flush=True)

# ---- V10-3 annotation-free sub-model (all-cell gene means only) ----
empty = os.path.join(tempfile.mkdtemp(), "tcr.csv")
pd.DataFrame(columns=["patient", "clonotype"]).to_csv(empty, index=False)
ext, g_ext, _ = R.load_inputs(a.ext_cells, empty, a.ext_labels, a.ext_type_map)
gl = [g for g in genes if g in g_ext]
for d, g0 in ((dev, genes), (ext, g_ext)):
    idx = [g0.index(g) for g in gl]
    for p in d:
        p["z"] = p["z"][:, idx]
G = len(gl)
keep = np.arange(G)
groups = np.zeros(G, int)
fc = R.FeatureCache(64, 0)


def X_of(pats, keys, c):
    X, V, _ = R.design(pats, keys, "k1", c, fc, G, gl)
    return X[:, keep], V[:, keep]


ydev = np.array([p["y"] for p in dev])
yext = np.array([p["y"] for p in ext])
rows = []
n = len(dev)
for est in ("plain", "k2"):
    pr = np.full(n, np.nan)
    for i in range(n):
        tr = [j for j in range(n) if j != i]
        c = R.c_star_of([dev[j] for j in tr])
        X, V = X_of([dev[j] for j in tr], [dev[j]["patient"] for j in tr], c)
        clf = PatientClassifier(groups, est, seed=0).fit(X, ydev[tr], V)
        Xt, Vt = X_of([dev[i]], [dev[i]["patient"]], c)
        pr[i] = clf.predict(Xt, Vt if est != "plain" else None)[0][0]
    md = metrics(ydev, pr)
    X, V = X_of(dev, [("dev", p["patient"]) for p in dev], cs)
    clf = PatientClassifier(groups, est, seed=0).fit(X, ydev, V)
    Xe, Ve = X_of(ext, [("ext", p["patient"]) for p in ext], cs)
    pe, _ = clf.predict(Xe, Ve if est != "plain" else None)
    me = metrics(yext, pe)
    rng = np.random.default_rng(2026)
    pos, neg = np.where(yext == 1)[0], np.where(yext == 0)[0]
    bs = [roc_auc_score(yext[k], pe[k]) for k in (np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))] for _ in range(2000))]
    rows.append(dict(model=f"all-cell genes {est}", dev_AUROC=md["AUROC"], dev_slope=md["cal_slope"], ext_AUROC=me["AUROC"],
                     ext_lo=np.percentile(bs, 2.5), ext_hi=np.percentile(bs, 97.5), ext_Brier=me["Brier"],
                     ext_slope=me["cal_slope"], ext_CITL=citl(yext, pe)))
V3 = pd.DataFrame(rows)
V3.to_csv(os.path.join(a.out, "V10_3_annotation_free.csv"), index=False)
print(V3.round(3).to_string())
json.dump(out, open(os.path.join(a.out, "V10_summary.json"), "w"), indent=2, default=float)
