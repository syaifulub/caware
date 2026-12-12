"""v25: computational cost of K1 descriptors with K2 bootstrap variances, of K2/MC-K2 prediction, and wall time of
the label-free QC tool (run_qc.py). Outcome-free benchmark of computation only (no result of the paper depends on
it). Single process on the session machine; times are wall-clock seconds."""
import json
import os
import platform
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_real_data as R  # noqa: E402
from caware.features import patient_features  # noqa: E402
from caware_ext.mck2 import AnyLearner  # noqa: E402

D = os.environ.get("CAWARE_DATA", "data")
OUT = "results_real/v25_runtime"
os.makedirs(OUT, exist_ok=True)
data, genes, _ = R.load_inputs(f"{D}/gse290722_cells.csv.gz", f"{D}/gse290722_tcr.csv.gz",
                               f"{D}/gse290722_labels.csv", f"{D}/gse290722_types.json")
cs = R.c_star_of(data)
rows = []
X, V = [], []
for p in data:
    t0 = time.perf_counter()
    patient_features(p["z"], p["cell_types"], p["clonotypes"], "naive", n_boot=64, rng=1)
    t1 = time.perf_counter()
    v, var = patient_features(p["z"], p["cell_types"], p["clonotypes"], "k1", c_star=cs, n_boot=64, rng=1)
    t2 = time.perf_counter()
    X.append(v); V.append(var)
    rows.append(dict(patient=p["patient"], cells=len(p["z"]), tcrs=len(p["clonotypes"]),
                     naive_s=t1 - t0, k1k2_s=t2 - t1))
X, V = np.nan_to_num(np.vstack(X)), np.nan_to_num(np.vstack(V))
y = np.array([p["y"] for p in data])
groups = R.groups_for(len(genes))
res = {}
for learner in ("logistic", "gbm"):
    m = AnyLearner(learner, groups, M=40, seed=0).fit(X, y, V)
    t0 = time.perf_counter(); m.predict_plain(X); t1 = time.perf_counter(); m.predict_mck2(X, V); t2 = time.perf_counter()
    res[learner] = dict(plain_ms_per_patient=1e3 * (t1 - t0) / len(y), mck2_ms_per_patient=1e3 * (t2 - t1) / len(y))
t0 = time.perf_counter()
cmd = [sys.executable, "run_qc.py", "--dev-cells", f"{D}/gse290722_cells.csv.gz", "--dev-tcr", f"{D}/gse290722_tcr.csv.gz",
       "--dev-labels", f"{D}/gse290722_labels.csv", "--dev-type-map", f"{D}/gse290722_types.json",
       "--new-cells", f"{D}/ext_inputs/ext_cells_tcr3.csv.gz", "--new-tcr", f"{D}/ext_inputs/ext_tcr.csv.gz",
       "--new-type-map", f"{D}/ext_inputs/ext_types.json", "--out", f"{OUT}/qc_run"]
rc = subprocess.run(cmd, capture_output=True, text=True).returncode
qc_s = time.perf_counter() - t0
import pandas as pd  # noqa: E402
df = pd.DataFrame(rows)
df.to_csv(f"{OUT}/per_patient_features.csv", index=False)
summary = dict(
    machine=dict(cpu=platform.processor() or "x86_64", cores=os.cpu_count(), python=platform.python_version()),
    patients=len(df), median_cells=float(df.cells.median()), median_tcrs=float(df.tcrs.median()),
    naive_features_s=dict(median=float(df.naive_s.median()), max=float(df.naive_s.max())),
    k1k2_features_s=dict(median=float(df.k1k2_s.median()), max=float(df.k1k2_s.max()), total=float(df.k1k2_s.sum())),
    prediction=res, qc_tool=dict(returncode=rc, wall_s=qc_s, new_samples=3, dev_patients=len(df)),
)
json.dump(summary, open(f"{OUT}/runtime_summary.json", "w"), indent=2)
print(json.dumps(summary, indent=1))
