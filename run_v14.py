"""Amendment v14: plasmode simulation on real cells (A1) and outcome-free test of the measurement model (A2).
Plan: results_real/amend_v14/AMENDMENT_v14.md (fingerprinted before this script was written).
Usage: CAWARE_DATA=<data dir> python run_v14.py {a2|a1}
"""
from __future__ import annotations

import json
import os
import sys
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from caware.features import rna_means, tcr_depth_invariant, composition_clr, clone_counts  # noqa: E402
from caware.models import PatientClassifier  # noqa: E402
from caware.evaluation import subsample_patient, metrics  # noqa: E402
from caware_ext.analytic import analytic_patient_features  # noqa: E402

warnings.filterwarnings("ignore")
OUT = "results_real/amend_v14"
DATA = os.environ.get("CAWARE_DATA", "data")
_S = {}


def load_dev():
    import run_real_data as R
    data, genes, _ = R.load_inputs(f"{DATA}/gse290722_cells.csv.gz", f"{DATA}/gse290722_tcr.csv.gz",
                                   f"{DATA}/gse290722_labels.csv", f"{DATA}/gse290722_types.json")
    return R, data, genes


def k1_values(z, ct, cl, c_star):
    ct = np.asarray(ct)
    return np.concatenate([rna_means(np.asarray(z, float), ct == "CD8"),
                           tcr_depth_invariant(clone_counts(cl), c_star), composition_clr(ct)])


def blocks(G):
    return np.array(["RNA all cells"] * G + ["RNA CD8 cells"] * G + ["Shannon at C*", "Gini-Simpson (unbiased)",
                     "dominance q=3"] + ["CLR composition"] * 4)


# ------------------------------------------------------------------ A2
def _a2_patient(args):
    i, p, cs = args
    full = k1_values(p["z"], p["cell_types"], p["clonotypes"], cs)
    _, v_full = analytic_patient_features(p["z"], p["cell_types"], p["clonotypes"], "k1", c_star=cs,
                                          n_boot_h=16, rng=1400 + i)
    rows = {}
    for f in (0.75, 0.5, 0.25, 0.1):
        vals = []
        for r in range(20):
            z, ct, cl = subsample_patient(p["z"], p["cell_types"], p["clonotypes"], f, f, rng=1400 + 100 * i + int(f * 1000) + 7 * r)
            vals.append(k1_values(z, ct, cl, cs))
        rows[f] = np.vstack(vals)
    return i, full, v_full, rows


def a2():
    R, data, genes = load_dev()
    G = len(genes)
    cs = R.c_star_of(data)
    with Pool(2) as pw:
        res = pw.map(_a2_patient, [(i, p, cs) for i, p in enumerate(data)], chunksize=1)
    res.sort(key=lambda t: t[0])
    full = np.vstack([r[1] for r in res])
    sd_between = np.nanstd(full, axis=0, ddof=1)
    blk = blocks(G)
    n_cells = np.array([len(p["z"]) for p in data], float)
    n_cd8 = np.array([np.sum(np.asarray(p["cell_types"]) == "CD8") for p in data], float)
    n_tcr = np.array([len(p["clonotypes"]) for p in data], float)
    nunit = np.column_stack([np.tile(n_cells[:, None], G), np.tile(n_cd8[:, None], G),
                             np.tile(n_tcr[:, None], 3), np.tile(n_cells[:, None], 4)])
    fr = np.array([0.75, 0.5, 0.25, 0.1])
    long = []
    for i, (_, fv, vfull, rows) in enumerate(res):
        for j in range(full.shape[1]):
            var_f = np.array([np.nanvar(rows[f][:, j], ddof=1) for f in fr])
            mean_f = np.array([np.nanmean(rows[f][:, j]) for f in fr])
            ok = np.isfinite(var_f) & (var_f > 0)
            slope = np.nan
            if ok.sum() >= 3:
                x = np.log(fr[ok] * nunit[i, j])
                yv = np.log(var_f[ok] / (1 - fr[ok]))
                slope = float(np.polyfit(x, yv, 1)[0])
            pred = vfull[j] * (1 - fr) / fr
            long.append({"patient": data[i]["patient"], "feature": j, "block": blk[j], "slope": slope,
                         "drift_f0.25": abs(mean_f[2] - fv[j]) / sd_between[j],
                         "drift_f0.1": abs(mean_f[3] - fv[j]) / sd_between[j],
                         "ratio_obs_closed_f0.25": var_f[2] / pred[2], "ratio_obs_closed_f0.1": var_f[3] / pred[3]})
    df = pd.DataFrame(long)
    df.to_csv(os.path.join(OUT, "V14_A2_long.csv"), index=False)
    q = lambda s: f"{s.median():.2f} ({s.quantile(.25):.2f} to {s.quantile(.75):.2f})"
    summ = df.groupby("block").agg(slope=("slope", q), drift_25=("drift_f0.25", "median"), drift_10=("drift_f0.1", "median"),
                                   ratio_25=("ratio_obs_closed_f0.25", "median"), ratio_10=("ratio_obs_closed_f0.1", "median"))
    summ.to_csv(os.path.join(OUT, "V14_A2_summary.csv"))
    print(summ.round(3).to_string(), flush=True)
    json.dump({"C_star": cs, "n_patients": len(data)}, open(os.path.join(OUT, "V14_A2_meta.json"), "w"))


# ------------------------------------------------------------------ A1
def _resample(p, g, rng):
    n, nt = len(p["z"]), len(p["clonotypes"])
    ic = rng.integers(0, n, max(10, int(round(g * n))))
    it = rng.integers(0, nt, max(3, int(round(g * nt)))) if nt else np.array([], int)
    return {"z": p["z"][ic], "cell_types": np.asarray(p["cell_types"])[ic],
            "clonotypes": np.asarray(p["clonotypes"])[it]}


def _feat(p, cs, seed):
    out = {}
    for kind in ("naive", "k1"):
        out[kind] = analytic_patient_features(p["z"], p["cell_types"], p["clonotypes"], kind, c_star=cs,
                                              n_boot_h=16, rng=seed)
    return out


def _a1_rep(r):
    data, groups, lp_sig = _S["data"], _S["groups"], _S["lp"]
    rng = np.random.default_rng(1410 + r)
    src = rng.permutation(len(data))
    tr_src, te_src = src[:20], src[20:]
    tr = [(s, _resample(data[s], rng.uniform(0.5, 1.0), rng)) for s in rng.choice(tr_src, 96)]
    te = [(s, _resample(data[s], rng.uniform(0.5, 1.0), rng)) for s in rng.choice(te_src, 150)]
    cs = float(np.percentile([__import__("caware.features", fromlist=["coverage_observed"]).coverage_observed(
        clone_counts(q["clonotypes"])) for _, q in tr], 5))
    Ftr = [_feat(q, cs, 10_000 * r + k) for k, (_, q) in enumerate(tr)]
    Fte = {}
    for f in (1.0, 0.25, 0.1):
        Fte[f] = []
        for k, (_, q) in enumerate(te):
            if f < 1:
                z, ct, cl = subsample_patient(q["z"], q["cell_types"], q["clonotypes"], f, f, rng=20_000 * r + k + int(f * 1000))
                q = {"z": z, "cell_types": ct, "clonotypes": cl}
            Fte[f].append(_feat(q, cs, 30_000 * r + k + int(f * 1000)))
    rows = []
    for sig, (a, lp) in lp_sig.items():
        ytr = (rng.random(96) < expit(a + lp[[s for s, _ in tr]])).astype(int)
        yte = (rng.random(150) < expit(a + lp[[s for s, _ in te]])).astype(int)
        if ytr.min() == ytr.max() or yte.min() == yte.max():
            continue
        for feat in ("naive", "k1"):
            X = np.vstack([F[feat][0] for F in Ftr])
            V = np.vstack([F[feat][1] for F in Ftr])
            for meth in ("plain", "k2"):
                clf = PatientClassifier(groups, method=meth, seed=r).fit(X, ytr, V)
                for f in (1.0, 0.25, 0.1):
                    Xt = np.vstack([F[feat][0] for F in Fte[f]])
                    Vt = np.vstack([F[feat][1] for F in Fte[f]])
                    p, _ = clf.predict(Xt, Vt if meth == "k2" else None)
                    rows.append({"rep": r, "signal": sig, "features": feat, "method": meth, "shift": f, **metrics(yte, p)})
    return rows


def a1(reps=30):
    R, data, genes = load_dev()
    G = len(genes)
    groups = R.groups_for(G)
    cs = R.c_star_of(data)
    y = np.array([d["y"] for d in data])
    keys = [("dev", p["patient"]) for p in data]
    X, V, _ = R.design(data, keys, "k1", cs, R.FeatureCache(64, 0), G, genes)
    clf = PatientClassifier(groups, method="k2", seed=0).fit(X, y, V)
    U = clf.pre.transform(X)
    U = np.where(np.isfinite(U), U, 0.0)
    lp_sig = {}
    for sig in ("all features", "RNA only"):
        b = clf.coef_.copy()
        if sig == "RNA only":
            b[2 * G:] = 0.0
        lp = U @ b
        lp = (lp - lp.mean()) / lp.std(ddof=1) * 1.2
        a = brentq(lambda a_: expit(a_ + lp).mean() - 0.45, -10, 10)
        lp_sig[sig] = (a, lp)
    _S.update(data=data, groups=groups, lp=lp_sig)
    with Pool(2, initializer=_S.update, initargs=(dict(data=data, groups=groups, lp=lp_sig),)) as pw:
        res = pw.map(_a1_rep, range(reps), chunksize=1)
    df = pd.DataFrame([x for rr in res for x in rr])
    df.to_csv(os.path.join(OUT, "V14_A1_long.csv"), index=False)
    summ = df.groupby(["signal", "features", "method", "shift"]).agg(
        AUROC=("AUROC", "mean"), slope=("cal_slope", "median"), Brier=("Brier", "mean"), n=("rep", "nunique"))
    summ.to_csv(os.path.join(OUT, "V14_A1_summary.csv"))
    print(summ.round(3).to_string(), flush=True)
    pr = []
    base = df[(df.features == "naive") & (df.method == "plain")].set_index(["rep", "signal", "shift"])
    for (feat, meth), g in df.groupby(["features", "method"]):
        if (feat, meth) == ("naive", "plain"):
            continue
        g = g.set_index(["rep", "signal", "shift"])
        for (sig, f), gg in g.groupby(level=["signal", "shift"]):
            b = base.loc[gg.index]
            for m in ("AUROC", "Brier"):
                d = gg[m].values - b[m].values
                pr.append({"model": f"{feat}/{meth}", "signal": sig, "shift": f, "metric": m,
                           "mean_diff": d.mean(), "MCSE": d.std(ddof=1) / np.sqrt(len(d)), "share_better":
                           float(np.mean(d > 0)) if m == "AUROC" else float(np.mean(d < 0))})
    pd.DataFrame(pr).to_csv(os.path.join(OUT, "V14_A1_paired.csv"), index=False)
    print(pd.DataFrame(pr).round(4).to_string(), flush=True)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    {"a2": a2, "a1": a1}[sys.argv[1]]()
