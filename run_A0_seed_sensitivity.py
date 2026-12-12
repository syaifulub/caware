"""Sensitivity of the confirmatory test A0 to the single subsampling seed and to patient order (added after the
pre-specified result was obtained; reported as a sensitivity analysis). Pre-specified: run_amendment_v5.py order
(load_inputs order) and seed 120."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_real_data as R  # noqa: E402
from run_amendment_v5 import a0_gatekeeper  # noqa: E402
cells, tcr, labels, tmap, out = sys.argv[1:6]
data, _, _ = R.load_inputs(cells, tcr, labels, tmap)
cs = R.c_star_of(data)
pre = a0_gatekeeper(data, cs, seed=120)
num = a0_gatekeeper(sorted(data, key=lambda d: int(d["patient"][1:])), cs, seed=120)
ps = np.array([a0_gatekeeper(data, cs, seed=s)["wilcoxon_p_one_sided"] for s in range(1000, 1100)])
res = {"prespecified_seed120_load_order": pre, "seed120_numeric_order": num,
       "seeds_1000_1099": {"median_p": float(np.median(ps)), "q25": float(np.percentile(ps, 25)),
                           "q75": float(np.percentile(ps, 75)), "share_p_below_0.05": float((ps < 0.05).mean())}}
json.dump(res, open(out, "w"), indent=2)
print(json.dumps(res, indent=2))
