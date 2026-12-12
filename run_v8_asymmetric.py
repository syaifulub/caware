"""Amendment v8, V8-1 (post hoc): asymmetric RNA/TCR coverage shift in simulation.
Scenarios B and C (main-simulation seeds); test retention (RNA, TCR) in CONDS; naive plain, K1 plain, K1+K2;
n = 24 (100 replicates) and 96 (50). Writes results_sim/sim_v8_asymmetric_long.csv."""
import os
import pickle
import sys
import time
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_simulation as S  # noqa: E402
from caware.models import PatientClassifier  # noqa: E402
from caware.evaluation import metrics, subsample_patient  # noqa: E402
from caware import theory as T  # noqa: E402

warnings.filterwarnings("ignore")
CONDS = [(1.0, 1.0), (0.25, 0.25), (0.74, 0.17), (1.0, 0.17), (0.17, 1.0)]
_D = {}


def test_features(scen, k):
    seed = 1000 * (k + 1)
    fn = f"results_sim/_cache_v8_{scen}.pkl"
    if os.path.exists(fn):
        return pickle.load(open(fn, "rb"))
    outcome, conf_train, conf_test = S.SCEN[scen]
    rng = np.random.default_rng(seed)
    pool = S.simulate_cohort(rng, 1200, outcome, conf_train)
    test = S.simulate_cohort(rng, 400, outcome, conf_test)
    c_star = float(np.percentile([S.coverage_observed(S.clone_counts(p["clonotypes"])) for p in pool], 5))
    with Pool(2) as pw:
        fpool = pw.map(S._feat, [(p, c_star, seed + 10 + i) for i, p in enumerate(pool)], chunksize=20)
        ft = {}
        for c, (fr, ftc) in enumerate(CONDS):
            pats = []
            for i, p in enumerate(test):
                if (fr, ftc) != (1.0, 1.0):
                    z, ct, cl = subsample_patient(p["z"], p["cell_types"], p["clonotypes"], fr, ftc, rng=seed * 11 + 97 * c + i)
                    p = dict(p, z=z, cell_types=ct, clonotypes=cl)
                pats.append(p)
            ft[(fr, ftc)] = pw.map(S._feat, [(p, c_star, seed + 5000 + i) for i, p in enumerate(pats)], chunksize=20)
    d = dict(ypool=np.array([f["y"] for f in fpool]), ytest=np.array([f["y"] for f in ft[(1.0, 1.0)]]),
             pool={key: S.stack(fpool, key) for key in ("naive", "k1")},
             test={c: {key: S.stack(ft[c], key) for key in ("naive", "k1")} for c in CONDS}, c_star=c_star)
    pickle.dump(d, open(fn, "wb"))
    return d


def _init(d):
    _D.update(d)


def lg(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def one(args):
    scen, n, r, idx = args
    d = _D
    y, yt = d["ypool"][idx], d["ytest"]
    rows = []
    for feat in ("naive", "k1"):
        X, V = d["pool"][feat]
        cp = PatientClassifier(S.GROUPS, "plain", seed=r).fit(X[idx], y, V[idx])
        ck = PatientClassifier(S.GROUPS, "k2", seed=r).fit(X[idx], y, V[idx])
        for c in CONDS:
            Xt, Vt = d["test"][c][feat]
            pp, _ = cp.predict(Xt)
            pk, _ = ck.predict(Xt, Vt)
            pred = T.predicted_slope_from_model(lg(pp), lg(pk))
            for model, p in ((f"{feat} plain", pp), (f"{feat} K2", pk)):
                m = metrics(yt, p)
                rows.append(dict(scenario=scen, n_train=n, rep=r, model=model, rna=c[0], tcr=c[1], AUROC=m["AUROC"],
                                 cal_slope=m["cal_slope"], predicted_slope=pred if model.endswith("plain") else np.nan))
    return rows


def main():
    rows = []
    for k, scen in ((1, "B"), (2, "C")):
        t0 = time.time()
        d = test_features(scen, k)
        print(scen, "features", round(time.time() - t0), "s", flush=True)
        pos, neg = np.where(d["ypool"] == 1)[0], np.where(d["ypool"] == 0)[0]
        tasks = []
        for n, reps in ((24, 100), (96, 50)):
            rng = np.random.default_rng(900 + n + k)
            for r in range(reps):
                tasks.append((scen, n, r, np.r_[rng.choice(pos, n // 3, replace=False), rng.choice(neg, n - n // 3, replace=False)]))
        with Pool(2, initializer=_init, initargs=(d,)) as pw:
            for res in pw.imap_unordered(one, tasks, chunksize=4):
                rows.extend(res)
        print(scen, "done", round(time.time() - t0), "s", flush=True)
    pd.DataFrame(rows).sort_values(["scenario", "n_train", "rep", "model", "rna", "tcr"]).to_csv(
        "results_sim/sim_v8_asymmetric_long.csv", index=False)


if __name__ == "__main__":
    main()
