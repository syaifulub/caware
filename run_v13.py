"""Amendment v13 (computing): closed-form variances and closed-form label-free QC curve.
Plan: results_real/amend_v13/AMENDMENT_v13.md (fingerprinted before this script was run).
Usage: python run_v13.py {var|real|sim|curve|time}
"""
from __future__ import annotations

import json
import os
import sys
import time
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from caware.simulate import measure_patient, GENES  # noqa: E402
from caware.features import patient_features, coverage_observed, clone_counts  # noqa: E402
from caware.models import PatientClassifier  # noqa: E402
from caware.evaluation import calibration_slope, subsample_patient  # noqa: E402
from caware import theory as T  # noqa: E402
from caware_ext.analytic import analytic_patient_features, closed_form_depth_curve  # noqa: E402
import run_sim_bias_variance as BV  # noqa: E402

warnings.filterwarnings("ignore")
OUT = "results_real/amend_v13"
G = len(GENES)


# ------------------------------------------------------------------ V13-1
def _var_patient(args):
    par, c_star, seed, frac = args
    rng = np.random.default_rng(seed)
    nc = max(10, int(round(frac * par["n_cells"])))
    nt = max(3, int(round(frac * par["n_cells"] * par["rho"])))
    reps = {k: [] for k in ("naive", "k1")}
    an = {k: [] for k in ("naive", "k1", "k1_delta")}
    for r in range(60):
        m = measure_patient(rng, par, n_cells=nc, n_tcr=nt)
        for kind in ("naive", "k1"):
            v, a = analytic_patient_features(m["z"], m["cell_types"], m["clonotypes"], kind, c_star,
                                             n_boot_h=2, rng=seed + r, entropy="delta")
            reps[kind].append(v)
            if r < 10:
                an[kind if kind == "naive" else "k1_delta"].append(a)
    out = []
    for kind in ("naive", "k1"):
        true_var = np.nanvar(np.vstack(reps[kind]), axis=0, ddof=1)
        amean = np.nanmean(np.vstack(an[kind if kind == "naive" else "k1_delta"]), axis=0)
        names = BV.FEATNAMES[:2 * G] + BV.TCR_NAMES[kind] + BV.FEATNAMES[2 * G + 3:]
        if kind == "k1":
            names = names[:2 * G + 3] + [n.replace("comp", "CLR") for n in names[2 * G + 3:]]
        for j, nm in enumerate(names):
            if kind == "k1" and j < 2 * G:
                continue
            out.append({"feature": nm, "fraction": frac, "n_cells": nc, "n_tcr": nt,
                        "true_var": true_var[j], "closed_var": amean[j]})
    return out


def variance_study(workers=2):
    pars = BV._patients(40, 41)
    rng = np.random.default_rng(42)
    c_star = float(np.percentile([coverage_observed(clone_counts(measure_patient(
        rng, p, n_tcr=int(round(p["n_cells"] * p["rho"])))["clonotypes"])) for p in BV._patients(300, 43)], 5))
    jobs = [(p, c_star, 9000 + 100 * i + int(f * 10), f) for i, p in enumerate(pars) for f in (1.0, 0.25)]
    with Pool(workers) as pw:
        res = pw.map(_var_patient, jobs, chunksize=2)
    df = pd.DataFrame([r for rr in res for r in rr])
    st = pd.read_csv("results_sim/sim_bootstrap_variance_long.csv")
    assert len(st) == len(df) and np.allclose(st.true_var.values, df.true_var.values, rtol=1e-9, equal_nan=True), \
        "true variances differ from the stored bootstrap study"
    df["boot_var"] = st.boot_var.values
    df["ratio_closed"] = df.closed_var / df.true_var
    df["ratio_boot"] = df.boot_var / df.true_var
    df.to_csv(os.path.join(OUT, "V13_1_variance_long.csv"), index=False)
    s = df.groupby(["feature", "fraction"])[["ratio_closed", "ratio_boot"]].median().round(3)
    s.to_csv(os.path.join(OUT, "V13_1_variance_summary.csv"))
    print(s.to_string(), flush=True)


if __name__ == "__main__":
    which = sys.argv[1]
    os.makedirs(OUT, exist_ok=True)
    if which == "var":
        variance_study()


# ------------------------------------------------------------------ V13-2 and V13-5 (real data)
DATA = os.environ.get("CAWARE_DATA", "data")


class AnalyticCache:
    """Drop-in replacement for run_real_data.FeatureCache using closed-form variances."""

    def __init__(self, n_boot_h, seed):
        self.n_boot, self.seed, self.cache = n_boot_h, seed, {}

    def get(self, key, pat, kind, c_star):
        import zlib
        k = (key, kind, None if kind == "naive" else round(c_star, 8))
        if k not in self.cache:
            self.cache[k] = analytic_patient_features(pat["z"], pat["cell_types"], pat["clonotypes"], kind,
                                                      c_star=c_star, n_boot_h=self.n_boot,
                                                      rng=zlib.crc32(str(key).encode()) + self.seed)
        return self.cache[k]


def _load_dev():
    import run_real_data as R
    data, genes, _ = R.load_inputs(f"{DATA}/gse290722_cells.csv.gz", f"{DATA}/gse290722_tcr.csv.gz",
                                   f"{DATA}/gse290722_labels.csv", f"{DATA}/gse290722_types.json")
    return R, data, genes


def real_study():
    R, data, genes = _load_dev()
    G = len(genes)
    y = np.array([d["y"] for d in data])
    cs = R.c_star_of(data)
    names = ([f"RNA all {g}" for g in genes] + [f"RNA CD8 {g}" for g in genes] +
             ["TCR 1", "TCR 2", "TCR 3"] + ["comp 1", "comp 2", "comp 3", "comp 4"])
    rows, tim = [], []
    for kind in ("naive", "k1"):
        tn = {"naive": ["evenness (naive)", "Gini-Simpson plug-in (naive)", "top-clone fraction (naive)"],
              "k1": ["Shannon at C* (K1)", "Gini-Simpson unbiased (K1)", "dominance q=3 (K1)"]}[kind]
        nm = names[:2 * G] + tn + [("CLR " if kind == "k1" else "prop ") + t for t in ("CD8", "CD4", "NK", "Mono")]
        for i, p in enumerate(data):
            t0 = time.perf_counter()
            vb, bb = patient_features(p["z"], p["cell_types"], p["clonotypes"], kind, c_star=cs, n_boot=64, rng=i)
            t1 = time.perf_counter()
            va, aa = analytic_patient_features(p["z"], p["cell_types"], p["clonotypes"], kind, c_star=cs,
                                               n_boot_h=64, rng=i)
            t2 = time.perf_counter()
            assert np.allclose(vb, va, equal_nan=True)
            tim.append({"kind": kind, "patient": p["patient"], "n_cells": len(p["z"]), "n_tcr": len(p["clonotypes"]),
                        "t_bootstrap": t1 - t0, "t_closed": t2 - t1})
            for j, f in enumerate(nm):
                rows.append({"kind": kind, "patient": p["patient"], "feature": f, "boot_var": bb[j], "closed_var": aa[j]})
    df = pd.DataFrame(rows)
    df["ratio"] = df.closed_var / df.boot_var
    df.to_csv(os.path.join(OUT, "V13_2_real_variance_long.csv"), index=False)
    df["block"] = np.where(df.feature.str.startswith("RNA all"), "RNA all cells",
                           np.where(df.feature.str.startswith("RNA CD8"), "RNA CD8 cells", df.feature))
    s = df.groupby(["kind", "block"]).ratio.describe(percentiles=[0.25, 0.5, 0.75])[["count", "25%", "50%", "75%"]]
    s.round(3).to_csv(os.path.join(OUT, "V13_2_real_variance_summary.csv"))
    print(s.round(3).to_string(), flush=True)
    tm = pd.DataFrame(tim)
    tm.to_csv(os.path.join(OUT, "V13_5_feature_time.csv"), index=False)
    print(tm.groupby("kind")[["t_bootstrap", "t_closed"]].median().round(4).to_string(), flush=True)

    # nested LOPO of k1_k2(proposed): bootstrap (stored-pipeline) versus closed-form variances
    out = {}
    for label, cache in (("bootstrap", R.FeatureCache(64, 0)), ("closed", AnalyticCache(64, 0))):
        t0 = time.perf_counter()
        p, s_ = R.lopo(data, "k1", "k2", cache, G, genes, "fold", seed=0)
        out[label] = {"p": p, "time_s": time.perf_counter() - t0,
                      "AUROC": float(roc_auc_score(y, p)), "slope": float(calibration_slope(y, p))}
        print(label, out[label]["AUROC"], out[label]["slope"], round(out[label]["time_s"], 1), flush=True)
    stored = pd.read_csv("results_real/full/oof_predictions.csv").set_index("patient")["k1_k2(proposed)"]
    pid = [d["patient"] for d in data]
    dp = np.abs(out["closed"]["p"] - out["bootstrap"]["p"])
    summ = {"C_star_global": cs,
            "bootstrap_reproduces_stored_max_abs_diff": float(np.max(np.abs(out["bootstrap"]["p"] - stored.loc[pid].values))),
            **{f"{k}_{m}": out[k][m] for k in out for m in ("AUROC", "slope", "time_s")},
            "max_abs_diff_p": float(dp.max()), "mean_abs_diff_p": float(dp.mean()),
            "spearman_p": float(pd.Series(out["closed"]["p"]).corr(pd.Series(out["bootstrap"]["p"]), method="spearman"))}
    pd.DataFrame({"patient": pid, "y": y, "p_bootstrap": out["bootstrap"]["p"], "p_closed": out["closed"]["p"]}).to_csv(
        os.path.join(OUT, "V13_2_lopo_predictions.csv"), index=False)
    json.dump(summ, open(os.path.join(OUT, "V13_2_summary.json"), "w"), indent=2)
    print(json.dumps(summ, indent=2), flush=True)


if __name__ == "__main__" and sys.argv[1] == "real":
    real_study()


# ------------------------------------------------------------------ V13-3 (simulation, downstream)
def _feat_closed(args):
    p, c_star, seed = args
    from caware.features import coverage_covariates
    out = {}
    for kind in ("naive", "k1"):
        out[kind] = analytic_patient_features(p["z"], p["cell_types"], p["clonotypes"], kind, c_star=c_star,
                                              n_boot_h=32, rng=seed)
    out["y"] = p["y"]
    return out


def sim_study(workers=2, reps=100):
    import run_simulation as RS
    from caware.simulate import simulate_cohort
    from caware.evaluation import metrics
    seed = 2000
    outcome, conf_train, conf_test = RS.SCEN["B"]
    rng = np.random.default_rng(seed)
    pool = simulate_cohort(rng, 1200, outcome, conf_train)
    test = simulate_cohort(rng, 400, outcome, conf_test)
    c_star = float(np.percentile([coverage_observed(clone_counts(p["clonotypes"])) for p in pool], 5))
    t0 = time.perf_counter()
    with Pool(workers) as pw:
        fpool = pw.map(_feat_closed, [(p, c_star, seed + 10 + i) for i, p in enumerate(pool)], chunksize=20)
        ftest = {}
        for f in RS.SHIFTS:
            pats = []
            for i, p in enumerate(test):
                if f < 1.0:
                    z, ct, cl = subsample_patient(p["z"], p["cell_types"], p["clonotypes"], f, f,
                                                  rng=seed * 7 + i + int(f * 1000))
                    p = dict(p, z=z, cell_types=ct, clonotypes=cl)
                pats.append(p)
            ftest[f] = pw.map(_feat_closed, [(p, c_star, seed + 5000 + i) for i, p in enumerate(pats)], chunksize=20)
    t_feat = time.perf_counter() - t0
    print("closed-form features", round(t_feat, 1), "s", flush=True)
    pickle_path = os.path.join(".cache_v13_featB.pkl")
    import pickle
    stk = lambda F, k: (np.vstack([q[k][0] for q in F]), np.vstack([q[k][1] for q in F]))
    d = dict(ypool=np.array([q["y"] for q in fpool]), ytest=np.array([q["y"] for q in ftest[1.0]]),
             pool={k: stk(fpool, k) for k in ("naive", "k1")},
             test={f: {k: stk(ftest[f], k) for k in ("naive", "k1")} for f in RS.SHIFTS}, c_star=c_star)
    pickle.dump(d, open(pickle_path, "wb"))
    ypool, ytest = d["ypool"], d["ytest"]
    pos, neg = np.where(ypool == 1)[0], np.where(ypool == 0)[0]
    r_rng = np.random.default_rng(77 + 96 + 1)
    rows = []
    for r in range(reps):
        idx = np.r_[r_rng.choice(pos, 32, replace=False), r_rng.choice(neg, 64, replace=False)]
        for feat in ("naive", "k1"):
            X, V = d["pool"][feat]
            for meth in ("plain", "k2"):
                clf = PatientClassifier(RS.GROUPS, method=meth, seed=r).fit(X[idx], ypool[idx], V[idx])
                for f in RS.SHIFTS:
                    Xt, Vt = d["test"][f][feat]
                    p, _ = clf.predict(Xt, Vt if meth != "plain" else None)
                    rows.append(dict(rep=r, features=feat, method=meth, shift=f, C=clf.C_, **metrics(ytest, p)))
    df = pd.DataFrame(rows)
    st = pd.read_csv("results_sim/sim_metrics_long.csv")
    st = st[(st.scenario == "B") & (st.n_train == 96) & st.method.isin(["plain", "k2"]) & st.features.isin(["naive", "k1"])]
    m = df.merge(st, on=["rep", "features", "method", "shift"], suffixes=("_closed", "_boot"))
    m.to_csv(os.path.join(OUT, "V13_3_sim_paired_long.csv"), index=False)
    chk = m[m.method == "plain"]
    print("plain models reproduce stored AUROC (max abs diff):", float(np.abs(chk.AUROC_closed - chk.AUROC_boot).max()), flush=True)
    res = []
    for (feat, f), g in m[m.method == "k2"].groupby(["features", "shift"]):
        da = g.AUROC_closed - g.AUROC_boot
        db = g.Brier_closed - g.Brier_boot
        res.append({"features": feat, "shift": f, "AUROC_boot": g.AUROC_boot.mean(), "AUROC_closed": g.AUROC_closed.mean(),
                    "dAUROC": da.mean(), "dAUROC_MCSE": da.std(ddof=1) / np.sqrt(len(da)),
                    "slope_boot": g.cal_slope_boot.median(), "slope_closed": g.cal_slope_closed.median(),
                    "Brier_boot": g.Brier_boot.mean(), "Brier_closed": g.Brier_closed.mean(),
                    "dBrier": db.mean(), "dBrier_MCSE": db.std(ddof=1) / np.sqrt(len(db))})
    res = pd.DataFrame(res)
    res.to_csv(os.path.join(OUT, "V13_3_sim_summary.csv"), index=False)
    print(res.round(4).to_string(), flush=True)
    json.dump({"feature_time_s_closed_2workers": t_feat, "c_star": c_star}, open(os.path.join(OUT, "V13_3_meta.json"), "w"), indent=2)


# ------------------------------------------------------------------ V13-4 (closed-form QC curve)
def curve_study(reps=50):
    import pickle
    import run_simulation as RS
    d = pickle.load(open("results_sim/_cache_features_B.pkl", "rb"))   # stored bootstrap features (seed 2000)
    ypool, ytest = d["ypool"], d["ytest"]
    pos, neg = np.where(ypool == 1)[0], np.where(ypool == 0)[0]
    r_rng = np.random.default_rng(77 + 96 + 1)
    dg = pd.read_csv("results_sim/theory_diagnostic_check.csv")
    dg = dg[dg.n_train == 96].set_index(["rep", "features", "shift"])
    dc = pd.read_csv("results_sim/depth_curve_check.csv")
    dc = dc[dc.n_train == 96].set_index(["rep", "features", "shift"])
    rows, t_cf = [], []
    for r in range(reps):
        idx = np.r_[r_rng.choice(pos, 32, replace=False), r_rng.choice(neg, 64, replace=False)]
        for feat in ("naive", "k1"):
            X, V = d["pool"][feat]
            clf = PatientClassifier(RS.GROUPS, method="k2", seed=r).fit(X[idx], ypool[idx], V[idx])
            Xt, Vt = d["test"][1.0][feat]
            U, Vu = clf.pre.transform(Xt, Vt)
            t0 = time.perf_counter()
            cf = closed_form_depth_curve(U, Vu, clf.coef_, clf.intercept_, clf.tau2_, fractions=(1.0, 0.25, 0.1))
            t_cf.append(time.perf_counter() - t0)
            base = cf[0]
            for c in cf[1:]:
                f = c["fraction"]
                rows.append({"rep": r, "features": feat, "shift": f,
                             "cf_rel_slope": c["expected_slope_plain"] / base["expected_slope_plain"],
                             "sub_rel_slope": dg.loc[(r, feat, f), "predicted_slope_naive"] / dg.loc[(r, feat, 1.0), "predicted_slope_naive"],
                             "obs_rel_slope": dg.loc[(r, feat, f), "observed_slope_naive"] / dg.loc[(r, feat, 1.0), "observed_slope_naive"],
                             "cf_dauc_plain": c["expected_auc_plain"] - base["expected_auc_plain"],
                             "sub_dauc_plain": dc.loc[(r, feat, f), "pred_auc_plain"] - dc.loc[(r, feat, 1.0), "pred_auc_plain"],
                             "obs_dauc_plain": dc.loc[(r, feat, f), "obs_auc_plain"] - dc.loc[(r, feat, 1.0), "obs_auc_plain"],
                             "cf_dauc_k2": c["expected_auc_K2"] - base["expected_auc_K2"],
                             "sub_dauc_k2": dc.loc[(r, feat, f), "pred_auc_k2"] - dc.loc[(r, feat, 1.0), "pred_auc_k2"],
                             "obs_dauc_k2": dc.loc[(r, feat, f), "obs_auc_k2"] - dc.loc[(r, feat, 1.0), "obs_auc_k2"]})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "V13_4_curve_long.csv"), index=False)
    agg = df.groupby(["features", "shift"]).median().drop(columns="rep")
    agg.round(4).to_csv(os.path.join(OUT, "V13_4_curve_medians.csv"))
    print(agg.round(3).to_string(), flush=True)
    ad = {}
    for feat in ("naive", "k1"):
        g = df[df.features == feat]
        ad[feat] = {"median_abs_cf_minus_sub_rel_slope": float(np.median(np.abs(g.cf_rel_slope - g.sub_rel_slope))),
                    "median_abs_cf_minus_obs_rel_slope": float(np.median(np.abs(g.cf_rel_slope - g.obs_rel_slope))),
                    "median_abs_sub_minus_obs_rel_slope": float(np.median(np.abs(g.sub_rel_slope - g.obs_rel_slope))),
                    "median_abs_cf_minus_sub_dauc_plain": float(np.median(np.abs(g.cf_dauc_plain - g.sub_dauc_plain))),
                    "median_abs_cf_minus_obs_dauc_plain": float(np.median(np.abs(g.cf_dauc_plain - g.obs_dauc_plain)))}
    ad["closed_form_time_per_model_ms_median"] = float(np.median(t_cf) * 1000)
    json.dump(ad, open(os.path.join(OUT, "V13_4_summary.json"), "w"), indent=2)
    print(json.dumps(ad, indent=2), flush=True)


if __name__ == "__main__" and sys.argv[1] == "sim":
    sim_study()
if __name__ == "__main__" and sys.argv[1] == "curve":
    curve_study()


# ------------------------------------------------------------------ V13-5 (QC curve cost, real batch)
def time_study(fractions=(1.0, 0.75, 0.5, 0.25, 0.1), seeds=3):
    R, data, genes = _load_dev()
    G = len(genes)
    y = np.array([d["y"] for d in data])
    cs = R.c_star_of(data)
    keys = [("dev", p["patient"]) for p in data]
    models = {}
    for feat in ("naive", "k1"):
        X, V, groups = R.design(data, keys, feat, cs, R.FeatureCache(64, 0), G, genes)
        models[feat] = PatientClassifier(groups, method="k2", seed=0).fit(X, y, V)
    # (a) subsampling curve, as run_qc.py (features recomputed with B = 64 bootstrap)
    t0 = time.perf_counter()
    fc = R.FeatureCache(64, 0)
    curve = []
    for f in fractions:
        for sd in range(seeds if f < 1 else 1):
            pats, kk = [], []
            for i, p in enumerate(data):
                if f < 1:
                    z, ct, cl = subsample_patient(p["z"], p["cell_types"], p["clonotypes"], f, f, rng=1000 * sd + i)
                    p = dict(p, z=z, cell_types=ct, clonotypes=cl)
                pats.append(p)
                kk.append(("new", p["patient"], f, sd))
            for feat in ("naive", "k1"):
                X, V, _ = R.design(pats, kk, feat, cs, fc, G, genes)
                clf = models[feat]
                eta = clf.intercept_ + clf.pre.transform(X) @ clf.coef_
                pk, _ = clf.predict(X, V)
                curve.append({"fraction": f, "seed": sd, "features": feat,
                              "slope": T.predicted_slope_from_model(eta, np.log(pk / (1 - pk))),
                              "auc_plain": T.model_based_auc(eta, pk), "auc_k2": T.model_based_auc(pk, pk)})
    t_sub = time.perf_counter() - t0
    cv = pd.DataFrame(curve).groupby(["features", "fraction"]).mean(numeric_only=True).drop(columns="seed")
    # (b) closed form: full-depth features once (closed-form variances), then the curve
    t0 = time.perf_counter()
    ac = AnalyticCache(64, 0)
    cfr = []
    for feat in ("naive", "k1"):
        X, V, _ = R.design(data, [("new", p["patient"]) for p in data], feat, cs, ac, G, genes)
        clf = models[feat]
        U, Vu = clf.pre.transform(X, V)
        for c in closed_form_depth_curve(U, Vu, clf.coef_, clf.intercept_, clf.tau2_, fractions):
            cfr.append({"features": feat, **c})
    t_cf = time.perf_counter() - t0
    cf = pd.DataFrame(cfr).set_index(["features", "fraction"])
    tab = []
    for feat in ("naive", "k1"):
        for f in fractions:
            tab.append({"features": feat, "fraction": f,
                        "rel_slope_subsampling": cv.loc[(feat, f), "slope"] / cv.loc[(feat, 1.0), "slope"],
                        "rel_slope_closed": cf.loc[(feat, f), "expected_slope_plain"] / cf.loc[(feat, 1.0), "expected_slope_plain"],
                        "dauc_k2_subsampling": cv.loc[(feat, f), "auc_k2"] - cv.loc[(feat, 1.0), "auc_k2"],
                        "dauc_k2_closed": cf.loc[(feat, f), "expected_auc_K2"] - cf.loc[(feat, 1.0), "expected_auc_K2"]})
    tab = pd.DataFrame(tab)
    tab.to_csv(os.path.join(OUT, "V13_5_real_curve.csv"), index=False)
    print(tab.round(3).to_string(), flush=True)
    s = {"n_samples": len(data), "fractions": list(fractions), "seeds": seeds,
         "time_subsampling_s": t_sub, "time_closed_form_s": t_cf, "speedup": t_sub / t_cf}
    json.dump(s, open(os.path.join(OUT, "V13_5_qc_time.json"), "w"), indent=2)
    print(json.dumps(s, indent=2), flush=True)


if __name__ == "__main__" and sys.argv[1] == "time":
    time_study()
