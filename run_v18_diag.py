"""Amendment v18, unplanned diagnostic (see RUN_NOTES): penalty chosen by the all-29 model versus the LOPO models."""
import collections, json, sys
import numpy as np
sys.path.insert(0, '.')
import run_v16 as V, run_real_data as R
from caware.models import PatientClassifier
dev, ext, genes = V.load_both(); y = np.array([p['y'] for p in dev]); n = len(dev); cache = V.Cache('closed')
cs = V.cstar(dev, 5); X, Vv = V.design(dev, [p['patient'] for p in dev], 'k1', cs, cache)
m = PatientClassifier(R.groups_for(len(genes)), method='plain', seed=0).fit(X, y, Vv)
cnt = collections.Counter(); b2 = []
for i in range(n):
    tr = [j for j in range(n) if j != i]; c = V.cstar([dev[j] for j in tr], 5)
    Xf, Vf = V.design([dev[j] for j in tr], [dev[j]['patient'] for j in tr], 'k1', c, cache)
    mf = PatientClassifier(R.groups_for(len(genes)), method='plain', seed=0).fit(Xf, y[tr], Vf)
    cnt[str(mf.C_)] += 1; b2.append(float(np.sum(mf.coef_ ** 2)))
out = {"all29_C": m.C_, "all29_sum_beta2": float(np.sum(m.coef_ ** 2)), "fold_C_counts": dict(cnt), "fold_median_sum_beta2": float(np.median(b2))}
json.dump(out, open('results_real/amend_v18/V18_diag_penalty.json', 'w'), indent=2); print(out)
