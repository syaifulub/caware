"""Annotation error in simulation (added sensitivity; Section S31). Scenario B (main-simulation seed). Each cell's
type label is replaced, with probability q, by a label drawn at random from the five types (as in the 'misannot'
variant). Two settings: 'matched' (training and test cohorts share the error rate q) and 'shifted' (training
annotation clean, test annotation with error q). q in {0, 0.1, 0.2, 0.3}; full test coverage. Models naive plain,
K1 plain, K1+K2; n = 24 (100 replicates) and 96 (50). Writes results_sim/sim_annotation_long.csv."""
import os
import sys
import time
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_simulation as S  # noqa: E402
from caware.simulate import TYPES  # noqa: E402
from caware.models import PatientClassifier  # noqa: E402
from caware.evaluation import metrics  # noqa: E402

warnings.filterwarnings("ignore")
QS = (0.0, 0.1, 0.2, 0.3)


def relabel(p, q, seed):
    if q == 0:
        return p
    rng = np.random.default_rng(seed)
    ct = np.asarray(p["cell_types"]).copy()
    flip = rng.random(len(ct)) < q
    ct[flip] = np.asarray(TYPES)[rng.integers(0, len(TYPES), flip.sum())]
    return dict(p, cell_types=ct)


def main():
    seed = 2000
    outcome, conf_train, conf_test = S.SCEN["B"]
    rng = np.random.default_rng(seed)
    pool = S.simulate_cohort(rng, 1200, outcome, conf_train)
    test = S.simulate_cohort(rng, 400, outcome, conf_test)
    c_star = float(np.percentile([S.coverage_observed(S.clone_counts(p["clonotypes"])) for p in pool], 5))
    t0 = time.time()
    F = {}
    with Pool(2) as pw:
        for q in QS:
            F[("pool", q)] = pw.map(S._feat, [(relabel(p, q, 77 * i + int(q * 1e4)), c_star, seed + 10 + i) for i, p in enumerate(pool)], chunksize=20)
            F[("test", q)] = pw.map(S._feat, [(relabel(p, q, 99 * i + int(q * 1e4) + 1), c_star, seed + 5000 + i) for i, p in enumerate(test)], chunksize=20)
            print("q", q, round(time.time() - t0), "s", flush=True)
    ypool = np.array([f["y"] for f in F[("pool", 0.0)]])
    yt = np.array([f["y"] for f in F[("test", 0.0)]])
    D = {k: {key: S.stack(v, key) for key in ("naive", "k1")} for k, v in F.items()}
    pos, neg = np.where(ypool == 1)[0], np.where(ypool == 0)[0]
    rows = []
    for n, reps in ((24, 100), (96, 50)):
        r_rng = np.random.default_rng(1100 + n)
        for r in range(reps):
            idx = np.r_[r_rng.choice(pos, n // 3, replace=False), r_rng.choice(neg, n - n // 3, replace=False)]
            for setting in ("matched", "shifted"):
                for q in QS:
                    qtr = q if setting == "matched" else 0.0
                    for feat, est in (("naive", "plain"), ("k1", "plain"), ("k1", "k2")):
                        X, V = D[("pool", qtr)][feat]
                        clf = PatientClassifier(S.GROUPS, est, seed=r).fit(X[idx], ypool[idx], V[idx])
                        Xt, Vt = D[("test", q)][feat]
                        p, _ = clf.predict(Xt, Vt if est != "plain" else None)
                        m = metrics(yt, p)
                        rows.append(dict(n_train=n, rep=r, setting=setting, q=q, model=f"{feat} {est}", AUROC=m["AUROC"],
                                         Brier=m["Brier"], cal_slope=m["cal_slope"]))
    pd.DataFrame(rows).to_csv("results_sim/sim_annotation_long.csv", index=False)
    print("done", round(time.time() - t0), "s")


if __name__ == "__main__":
    main()
