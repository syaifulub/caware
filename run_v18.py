"""Amendment v18 (post hoc): Proposition-2 QC curve (Part A, simulation) and the naive gap (Part B, real data).
Plan: results_real/amend_v18/AMENDMENT_v18.md (fingerprinted before this script was written).
Usage: CAWARE_DATA=<data dir> python run_v18.py {a|b}
"""
from __future__ import annotations

import json
import os
import pickle
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from caware.models import PatientClassifier  # noqa: E402
from caware_ext.analytic import prop2_depth_curve, closed_form_depth_curve  # noqa: E402

warnings.filterwarnings("ignore")
OUT = "results_real/amend_v18"


def part_a(reps=50):
    import run_simulation as RS
    d = pickle.load(open("results_sim/_cache_features_B.pkl", "rb"))
    ypool = d["ypool"]
    pos, neg = np.where(ypool == 1)[0], np.where(ypool == 0)[0]
    r_rng = np.random.default_rng(77 + 96 + 1)                      # as V13-4
    v13 = pd.read_csv("results_real/amend_v13/V13_4_curve_long.csv").set_index(["rep", "features", "shift"])
    rows = []
    for r in range(reps):
        idx = np.r_[r_rng.choice(pos, 32, replace=False), r_rng.choice(neg, 64, replace=False)]
        for feat in ("naive", "k1"):
            X, V = d["pool"][feat]
            clf = PatientClassifier(RS.GROUPS, method="k2", seed=r).fit(X[idx], ypool[idx], V[idx])
            Xt, Vt = d["test"][1.0][feat]
            U, Vu = clf.pre.transform(Xt, Vt)
            p2 = {c["fraction"]: c["rel_slope"] for c in prop2_depth_curve(Vu, clf.coef_, clf.tau2_, (1.0, 0.25, 0.1))}
            for f in (0.25, 0.1):
                o = v13.loc[(r, feat, f)]
                rows.append({"rep": r, "features": feat, "shift": f, "prop2": p2[f],
                             "current": o.cf_rel_slope, "observed": o.obs_rel_slope})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "V18_A_sim_long.csv"), index=False)
    summ = {}
    for feat in ("naive", "k1"):
        g = df[df.features == feat]
        summ[feat] = {"median_abs_prop2_minus_obs": float(np.nanmedian(np.abs(g.prop2 - g.observed))),
                      "median_abs_current_minus_obs": float(np.nanmedian(np.abs(g.current - g.observed))),
                      "n_nan_prop2": int(g.prop2.isna().sum()),
                      "by_shift": {str(f): {"prop2_median": float(g[g["shift"] == f].prop2.median()),
                                            "current_median": float(g[g["shift"] == f].current.median()),
                                            "observed_median": float(g[g["shift"] == f].observed.median())}
                                   for f in (0.25, 0.1)}}
    summ["adopt_prop2_as_default"] = bool(summ["k1"]["median_abs_prop2_minus_obs"] <= summ["k1"]["median_abs_current_minus_obs"])

    # real development cohort, model on all 29 patients (as the tool would run)
    import run_v16 as V
    import run_real_data as R
    dev, ext, genes = V.load_both()
    y = np.array([p["y"] for p in dev])
    cache = V.Cache("closed")
    cs = V.cstar(dev, 5)
    real = {}
    for feat in ("naive", "k1"):
        X, Vv = V.design(dev, [p["patient"] for p in dev], feat, cs, cache)
        mk = PatientClassifier(R.groups_for(len(genes)), method="k2", seed=0).fit(X, y, Vv)
        U, Vu = mk.pre.transform(X, Vv)
        real[feat] = {str(c["fraction"]): c["rel_slope"] for c in prop2_depth_curve(Vu, mk.coef_, mk.tau2_, (1.0, 0.5, 0.25, 0.1))}
        cc = closed_form_depth_curve(U, Vu, mk.coef_, mk.intercept_, mk.tau2_, fractions=(1.0, 0.5, 0.25, 0.1))
        real[feat + "_current"] = {str(c["fraction"]): c["expected_slope_plain"] / cc[0]["expected_slope_plain"] for c in cc}
    summ["real_dev_all29"] = real
    json.dump(summ, open(os.path.join(OUT, "V18_A_summary.json"), "w"), indent=2)
    print(json.dumps(summ, indent=2))


def part_b():
    import run_v16 as V
    import run_real_data as R
    from caware.evaluation import subsample_patient
    dev, ext, genes = V.load_both()
    G = len(genes)
    y = np.array([p["y"] for p in dev])
    n = len(dev)
    cache = V.Cache("closed")
    FR = (0.5, 0.25, 0.1)
    rows = []
    for i in range(n):
        tr = [j for j in range(n) if j != i]
        cs = V.cstar([dev[j] for j in tr], 5)
        for kind in ("naive", "k1"):
            X, Vv = V.design([dev[j] for j in tr], [dev[j]["patient"] for j in tr], kind, cs, cache)
            m = PatientClassifier(R.groups_for(G), method="plain", seed=0).fit(X, y[tr], Vv)

            def eta(p, key):
                Xh, Vh = V.design([p], [key], kind, cs, cache)
                pr = np.clip(m.predict(Xh, None)[0][0], 1e-12, 1 - 1e-12)
                U, Vu = m.pre.transform(Xh, Vh)
                return float(np.log(pr / (1 - pr))), Vu[0]

            e1, vu1 = eta(dev[i], dev[i]["patient"])
            th_noise = {f: float(np.sum(m.coef_ ** 2 * vu1 * (1 / f - 1))) for f in FR}
            for f in FR:
                for s in range(20):
                    p = dev[i]
                    z, ct, cl = subsample_patient(p["z"], p["cell_types"], p["clonotypes"], f, f, rng=1630 + 100 * s + i)
                    ef, _ = eta(dict(p, z=z, cell_types=ct, clonotypes=cl), f"{p['patient']}|f{f}|s{s}")
                    rows.append({"patient": i, "model": kind, "fraction": f, "seed": s, "eta1": e1, "etaf": ef,
                                 "theory_noise_var": th_noise[f]})
        print("patient", i, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "V18_B_eta_long.csv"), index=False)
    obs = pd.read_csv("results_real/amend_v17/V17_comparison.csv").set_index(["model", "fraction"])
    out = []
    for kind in ("naive", "k1"):
        for f in FR:
            g = df[(df.model == kind) & (df.fraction == f)]
            per = g.groupby("patient").agg(eta1=("eta1", "first"), mean_f=("etaf", "mean"), var_f=("etaf", "var"),
                                           th=("theory_noise_var", "first"))
            drift = per.mean_f - per.eta1
            c = np.polyfit(per.eta1, per.mean_f, 1)[0]
            emp = np.cov(g.eta1, g.etaf)[0, 1] / np.var(g.etaf, ddof=1)
            base = np.var(per.eta1, ddof=1) / np.var(per.eta1, ddof=1)
            mdl = "naive/plain" if kind == "naive" else "k1/plain"
            out.append({"model": mdl, "fraction": f,
                        "theory_noise_var": float(per.th.mean()), "empirical_noise_var": float(per.var_f.mean()),
                        "noise_ratio_emp_over_theory": float(per.var_f.mean() / per.th.mean()),
                        "drift_mean": float(drift.mean()), "drift_sd": float(drift.std(ddof=1)), "compression_c": float(c),
                        "var_eta1": float(np.var(per.eta1, ddof=1)),
                        "empirical_rel_slope": float(emp / base),
                        "prop2_v17": float(obs.loc[(mdl, f), "predicted"]), "observed_v17": float(obs.loc[(mdl, f), "observed"])})
    res = pd.DataFrame(out)
    res["emp_within_0.10_of_obs"] = (res.empirical_rel_slope - res.observed_v17).abs() <= 0.10
    res.to_csv(os.path.join(OUT, "V18_B_decomposition.csv"), index=False)
    print(res.round(3).to_string())


if __name__ == "__main__":
    {"a": part_a, "b": part_b}[sys.argv[1]]()
