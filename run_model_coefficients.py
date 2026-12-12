"""Model specification for reporting (TRIPOD+AI item 'full model'; Section S32): coefficients of the K1+K2 model
fitted to all 29 development patients (global C*, frozen pipeline), and their stability over 1,000 stratified
bootstrap refits with the selected C (descriptive; no hypothesis is tested).
Usage: python run_model_coefficients.py --cells ... --tcr ... --labels ... --type-map ... --out results_real/full"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_real_data as R  # noqa: E402
from caware.models import PatientClassifier, Preprocessor, _lr  # noqa: E402

ap = argparse.ArgumentParser()
for k in ("cells", "tcr", "labels", "type-map", "out"):
    ap.add_argument(f"--{k}", required=True)
a = ap.parse_args()
data, genes, _ = R.load_inputs(a.cells, a.tcr, a.labels, a.type_map)
G = len(genes)
y = np.array([d["y"] for d in data])
cs = R.c_star_of(data)
fc = R.FeatureCache(64, 0)
X, V, groups = R.design(data, [d["patient"] for d in data], "k1", cs, fc, G, genes)
clf = PatientClassifier(groups, "k2", seed=0).fit(X, y, V)
names = ([f"RNA (all cells) {g}" for g in genes] + [f"RNA (CD8 cells) {g}" for g in genes] +
         ["TCR Shannon at C*", "TCR Gini-Simpson (unbiased)", "TCR dominance q=3", "CLR CD8", "CLR CD4", "CLR NK", "CLR Mono"])
block = ["RNA all"] * G + ["RNA CD8"] * G + ["TCR"] * 3 + ["Composition"] * 4
rng = np.random.default_rng(29)
pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
B = []
for _ in range(1000):
    idx = np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]
    pre = Preprocessor(groups).fit(X[idx])
    m = _lr(clf.C_).fit(pre.transform(X[idx]), y[idx])
    B.append(m.coef_.ravel())
B = np.array(B)
sgn = np.sign(clf.coef_)
out = pd.DataFrame(dict(feature=names, block=block, coef=clf.coef_,
                        sign_stability=[np.mean(np.sign(B[:, j]) == sgn[j]) if sgn[j] != 0 else np.nan for j in range(len(names))],
                        boot_median=np.median(B, 0), boot_q05=np.percentile(B, 5, 0), boot_q95=np.percentile(B, 95, 0)))
out["abs_rank"] = out.coef.abs().rank(ascending=False).astype(int)
out = out.sort_values("abs_rank")
out.to_csv(os.path.join(a.out, "model_coefficients.csv"), index=False)
print("C =", clf.C_, "intercept", round(float(clf.intercept_), 3))
print(out.head(15).round(3).to_string())
