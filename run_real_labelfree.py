"""Real-data check of Proposition 2 and the label-free diagnostic in the development cohort (paired version of P4,
applied to GSE290722 with nested LOPO). For held-out patients at full depth and after retaining 50% and 25% of RNA
cells and TCR observations (seeds 120, 221, 322): observed calibration slope of the plain models, and the label-free
predicted slope = least-squares slope of the K2 logit on the plain logit (same features), relative to full depth.
Usage: python run_real_labelfree.py --cells ... --tcr ... --labels ... --type-map ... --out results_real/full"""
import argparse, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_real_data as R  # noqa: E402
from caware.evaluation import metrics  # noqa: E402
from caware import theory as T  # noqa: E402

ap = argparse.ArgumentParser()
for k in ("cells", "tcr", "labels", "type-map", "out"):
    ap.add_argument(f"--{k}", required=k != "type-map")
ap.add_argument("--n-boot", type=int, default=64)
a = ap.parse_args()
data, genes, _ = R.load_inputs(a.cells, a.tcr, a.labels, a.type_map)
G = len(genes)
y = np.array([d["y"] for d in data])
fc = R.FeatureCache(a.n_boot, 0)
logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
rows = []
for rep in ("naive", "k1"):
    for f, seeds in ((1.0, (None,)), (0.5, (120, 221, 322)), (0.25, (120, 221, 322))):
        for sd in seeds:
            sh = None if sd is None else (f, sd)
            pp, _ = R.lopo(data, rep, "plain", fc, G, genes, "fold", seed=0, shift=sh)
            pk, _ = R.lopo(data, rep, "k2", fc, G, genes, "fold", seed=0, shift=sh)
            rows.append({"features": rep, "retained": f, "seed": sd, "observed_slope_plain": metrics(y, pp)["cal_slope"],
                         "observed_slope_K2": metrics(y, pk)["cal_slope"],
                         "predicted_slope_plain": T.predicted_slope_from_model(logit(pp), logit(pk))})
            print(rows[-1], flush=True)
d = pd.DataFrame(rows)
g = d.groupby(["features", "retained"]).mean(numeric_only=True).reset_index()
for rep in ("naive", "k1"):
    m = g.features == rep
    base = g[m & (g.retained == 1.0)].iloc[0]
    g.loc[m, "observed_relative"] = g.loc[m, "observed_slope_plain"] / base.observed_slope_plain
    g.loc[m, "predicted_relative"] = g.loc[m, "predicted_slope_plain"] / base.predicted_slope_plain
d.to_csv(os.path.join(a.out, "labelfree_check_long.csv"), index=False)
g.to_csv(os.path.join(a.out, "labelfree_check.csv"), index=False)
print(g.round(3).to_string())
