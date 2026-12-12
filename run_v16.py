"""Amendment v16: strengthening the evidence without new data.
Plan: results_real/amend_v16/AMENDMENT_v16.md (fingerprinted before this script was written).
Usage: CAWARE_DATA=<data dir> python run_v16.py {v1|v2|v3|v4|v5|v6}
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_real_data as R  # noqa: E402
from caware.features import rna_means, composition_clr, coverage_observed, clone_counts  # noqa: E402
from caware.models import PatientClassifier  # noqa: E402
from caware.evaluation import subsample_patient, metrics, calibration_slope  # noqa: E402
from caware_ext.analytic import analytic_patient_features  # noqa: E402

warnings.filterwarnings("ignore")
OUT = "results_real/amend_v16"
DATA = os.environ.get("CAWARE_DATA", "data")
_S = {}


# ------------------------------------------------------------------ loading
def load_both():
    empty = os.path.join(tempfile.mkdtemp(), "tcr.csv")
    pd.DataFrame(columns=["patient", "clonotype"]).to_csv(empty, index=False)
    dev, g_dev, _ = R.load_inputs(f"{DATA}/gse290722_cells.csv.gz", f"{DATA}/gse290722_tcr.csv.gz",
                                  f"{DATA}/gse290722_labels.csv", f"{DATA}/gse290722_types.json")
    ext, g_ext, _ = R.load_inputs(f"{DATA}/ext9/ext9_cells.csv.gz", empty, f"{DATA}/ext9/ext9_labels_text.csv",
                                  f"{DATA}/ext9/ext9_types.json")
    genes = [g for g in g_dev if g in g_ext]
    for d, gl in ((dev, g_dev), (ext, g_ext)):
        idx = [gl.index(g) for g in genes]
        for p in d:
            p["z"] = p["z"][:, idx]
    return dev, ext, genes


def sub_index(G):
    keep = np.r_[np.arange(2 * G), np.arange(2 * G + 3, 2 * G + 7)]
    groups = np.array([0] * G + [1] * G + [3] * 4)
    return keep, groups


def cstar(pats, q):
    return float(np.percentile([coverage_observed(clone_counts(p["clonotypes"])) for p in pats], q))


class Cache:
    """Feature cache: closed-form (v13) or bootstrap (frozen) variances."""

    def __init__(self, method="closed", n_boot=64, n_boot_h=32):
        self.method, self.n_boot, self.n_boot_h, self.c = method, n_boot, n_boot_h, {}

    def get(self, key, p, kind, cs):
        import zlib
        k = (key, kind, None if kind == "naive" else round(cs, 8))
        if k not in self.c:
            seed = zlib.crc32(str(key).encode())
            if self.method == "closed":
                self.c[k] = analytic_patient_features(p["z"], p["cell_types"], p["clonotypes"], kind, c_star=cs,
                                                      n_boot_h=self.n_boot_h, rng=seed)
            else:
                from caware.features import patient_features
                self.c[k] = patient_features(p["z"], p["cell_types"], p["clonotypes"], kind, c_star=cs,
                                             n_boot=self.n_boot, rng=seed)
        return self.c[k]


def design(pats, keys, kind, cs, cache, keep=None):
    out = [cache.get(k, p, kind, cs) for k, p in zip(keys, pats)]
    X, V = np.vstack([o[0] for o in out]), np.vstack([o[1] for o in out])
    return (X, V) if keep is None else (X[:, keep], V[:, keep])


def boot_idx(y, rng):
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    return np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]


def safe_slope(y, p):
    try:
        return calibration_slope(y, p)
    except Exception:
        return np.nan


# ------------------------------------------------------------------ V16-1
def _rna_comp(z, ct):
    ct = np.asarray(ct)
    return np.concatenate([rna_means(np.asarray(z, float), ct == "CD8"), composition_clr(ct)])


def _v1_patient(args):
    i, p, cs, has_tcr = args
    from caware.features import tcr_depth_invariant
    vals_fn = (lambda z, ct, cl: np.concatenate([rna_means(np.asarray(z, float), np.asarray(ct) == "CD8"),
                                                 tcr_depth_invariant(clone_counts(cl), cs), composition_clr(np.asarray(ct))])) \
        if has_tcr else (lambda z, ct, cl: _rna_comp(z, ct))
    full = vals_fn(p["z"], p["cell_types"], p["clonotypes"])
    _, v = analytic_patient_features(p["z"], p["cell_types"], p["clonotypes"], "k1", c_star=cs, n_boot_h=16, rng=1600 + i)
    if not has_tcr:
        G = p["z"].shape[1]
        v = np.r_[v[:2 * G], v[2 * G + 3:]]
    rows = {}
    for f in (0.75, 0.5, 0.25, 0.1):
        rows[f] = np.vstack([vals_fn(*subsample_patient(p["z"], p["cell_types"], p["clonotypes"], f, f,
                                                        rng=1600 + 100 * i + int(f * 1000) + 7 * r)) for r in range(20)])
    return i, full, v, rows, len(p["z"]), int(np.sum(np.asarray(p["cell_types"]) == "CD8")), len(p["clonotypes"])


def _v1_summ(res, blk):
    full = np.vstack([r[1] for r in res])
    sd = np.nanstd(full, axis=0, ddof=1)
    fr = np.array([0.75, 0.5, 0.25, 0.1])
    out = []
    for (i, fv, v, rows, nc, n8, nt) in res:
        nunit = {"RNA all cells": nc, "RNA CD8 cells": n8, "CLR composition": nc,
                 "Shannon at C*": nt, "Gini-Simpson (unbiased)": nt, "dominance q=3": nt}
        for j, b in enumerate(blk):
            var_f = np.array([np.nanvar(rows[f][:, j], ddof=1) for f in fr])
            mean_f = np.array([np.nanmean(rows[f][:, j]) for f in fr])
            ok = np.isfinite(var_f) & (var_f > 0)
            sl = float(np.polyfit(np.log(fr[ok] * nunit[b]), np.log(var_f[ok] / (1 - fr[ok])), 1)[0]) if ok.sum() >= 3 else np.nan
            pred = v[j] * (1 - fr) / fr
            out.append({"patient": i, "block": b, "slope": sl, "drift_25": abs(mean_f[2] - fv[j]) / sd[j],
                        "drift_10": abs(mean_f[3] - fv[j]) / sd[j], "ratio_25": var_f[2] / pred[2], "ratio_10": var_f[3] / pred[3]})
    df = pd.DataFrame(out)
    q = lambda s: f"{s.median():.2f} ({s.quantile(.25):.2f} to {s.quantile(.75):.2f})"
    return df, df.groupby("block").agg(slope=("slope", q), drift_25=("drift_25", "median"), drift_10=("drift_10", "median"),
                                       ratio_25=("ratio_25", "median"), ratio_10=("ratio_10", "median"), n=("patient", "nunique"))


def v1():
    dev, ext, genes = load_both()
    G = len(genes)
    cs = cstar(dev, 5)
    with Pool(2) as pw:
        res = pw.map(_v1_patient, [(i, p, cs, False) for i, p in enumerate(ext)], chunksize=1)
    res.sort(key=lambda r: r[0])
    blk = ["RNA all cells"] * G + ["RNA CD8 cells"] * G + ["CLR composition"] * 4
    df, s = _v1_summ(res, blk)
    df.to_csv(os.path.join(OUT, "V16_1_ext_long.csv"), index=False)
    s.to_csv(os.path.join(OUT, "V16_1_ext_summary.csv"))
    print("GSE267097\n", s.round(3).to_string(), flush=True)
    # development, all 32 samples (labelled + P30-P32), outcome-free
    import run_qc
    allp, g_all = run_qc.load_unlabelled(f"{DATA}/gse290722_cells.csv.gz", f"{DATA}/gse290722_tcr.csv.gz",
                                         f"{DATA}/gse290722_types.json")
    Ga = len(g_all)
    csa = cstar(allp, 5)
    with Pool(2) as pw:
        res2 = pw.map(_v1_patient, [(i, p, csa, True) for i, p in enumerate(allp)], chunksize=1)
    res2.sort(key=lambda r: r[0])
    blk2 = ["RNA all cells"] * Ga + ["RNA CD8 cells"] * Ga + ["Shannon at C*", "Gini-Simpson (unbiased)", "dominance q=3"] + ["CLR composition"] * 4
    df2, s2 = _v1_summ(res2, blk2)
    df2.to_csv(os.path.join(OUT, "V16_1_dev32_long.csv"), index=False)
    s2.to_csv(os.path.join(OUT, "V16_1_dev32_summary.csv"))
    print("GSE290722, all samples\n", s2.round(3).to_string(), flush=True)


# ------------------------------------------------------------------ V16-2
def _resample(p, g, rng):
    n = len(p["z"])
    ic = rng.integers(0, n, max(10, int(round(g * n))))
    return {"z": p["z"][ic], "cell_types": np.asarray(p["cell_types"])[ic], "clonotypes": np.array([], dtype=object)}


def _v2_rep(r):
    ext, lp, a, keep, groups, cs = (_S[k] for k in ("ext", "lp", "a", "keep", "groups", "cs"))
    rng = np.random.default_rng(1610 + r)
    src = rng.permutation(len(ext))
    trs, tes = src[:28], src[28:]
    tr = [(s, _resample(ext[s], rng.uniform(0.5, 1.0), rng)) for s in rng.choice(trs, 96)]
    te = [(s, _resample(ext[s], rng.uniform(0.5, 1.0), rng)) for s in rng.choice(tes, 150)]
    ytr = (rng.random(96) < expit(a + lp[[s for s, _ in tr]])).astype(int)
    yte = (rng.random(150) < expit(a + lp[[s for s, _ in te]])).astype(int)
    if ytr.min() == ytr.max() or yte.min() == yte.max():
        return []
    feat = lambda q, sd: {k: tuple(x[keep] for x in analytic_patient_features(q["z"], q["cell_types"], q["clonotypes"], k,
                                                                              c_star=cs, n_boot_h=4, rng=sd)) for k in ("naive", "k1")}
    Ftr = [feat(q, 10_000 * r + k) for k, (_, q) in enumerate(tr)]
    rows = []
    Fte = {}
    for f in (1.0, 0.25, 0.1):
        Fte[f] = []
        for k, (_, q) in enumerate(te):
            if f < 1:
                z, ct, cl = subsample_patient(q["z"], q["cell_types"], q["clonotypes"], f, f, rng=20_000 * r + k + int(f * 1000))
                q = {"z": z, "cell_types": ct, "clonotypes": cl}
            Fte[f].append(feat(q, 30_000 * r + k + int(f * 1000)))
    for kind, meth in (("naive", "plain"), ("k1", "k2")):
        X = np.vstack([F[kind][0] for F in Ftr]); V = np.vstack([F[kind][1] for F in Ftr])
        clf = PatientClassifier(groups, method=meth, seed=r).fit(X, ytr, V)
        for f in (1.0, 0.25, 0.1):
            Xt = np.vstack([F[kind][0] for F in Fte[f]]); Vt = np.vstack([F[kind][1] for F in Fte[f]])
            p, _ = clf.predict(Xt, Vt if meth == "k2" else None)
            rows.append({"rep": r, "model": f"{kind}/{meth}", "shift": f, **metrics(yte, p)})
    return rows


def v2(reps=30):
    dev, ext, genes = load_both()
    G = len(genes)
    keep, groups = sub_index(G)
    cs = cstar(dev, 5)
    ydev = np.array([p["y"] for p in dev])
    cache = Cache("bootstrap")
    X, V = design(dev, [("dev", p["patient"]) for p in dev], "k1", cs, cache, keep)
    clf = PatientClassifier(groups, method="k2", seed=0).fit(X, ydev, V)
    Xe, _ = design(ext, [("ext", p["patient"]) for p in ext], "k1", cs, Cache("closed", n_boot_h=4), keep)
    U = clf.pre.transform(Xe)
    U = np.where(np.isfinite(U), U, 0.0)
    b = clf.coef_.copy(); b[2 * G:] = 0.0
    lp = U @ b
    lp = (lp - lp.mean()) / lp.std(ddof=1) * 1.2
    a = brentq(lambda a_: expit(a_ + lp).mean() - 0.45, -10, 10)
    st = dict(ext=ext, lp=lp, a=a, keep=keep, groups=groups, cs=cs)
    with Pool(2, initializer=_S.update, initargs=(st,)) as pw:
        res = pw.map(_v2_rep, range(reps), chunksize=1)
    df = pd.DataFrame([x for rr in res for x in rr])
    df.to_csv(os.path.join(OUT, "V16_2_long.csv"), index=False)
    s = df.groupby(["model", "shift"]).agg(AUROC=("AUROC", "mean"), slope=("cal_slope", "median"), n=("rep", "nunique"))
    s.to_csv(os.path.join(OUT, "V16_2_summary.csv"))
    print(s.round(3).to_string(), flush=True)
    b0 = df[df.model == "naive/plain"].set_index(["rep", "shift"]); b1 = df[df.model == "k1/k2"].set_index(["rep", "shift"])
    d = (b1.AUROC - b0.AUROC).groupby(level="shift")
    print("dAUROC K1+K2 - naive:", d.mean().round(4).to_dict(), "MCSE", (d.std() / np.sqrt(d.count())).round(4).to_dict(), flush=True)


# ------------------------------------------------------------------ V16-3
def rel_slope_boot(y, p_full, p_fs, rng, B=200):
    """p_fs: list over seeds of predictions at fraction f. Returns pooled bootstrap relative slopes."""
    out = []
    for pf in p_fs:
        for _ in range(B):
            i = boot_idx(y, rng)
            s1, sf = safe_slope(y[i], p_full[i]), safe_slope(y[i], pf[i])
            out.append(sf / s1 if s1 and np.isfinite(s1) and abs(s1) > 1e-6 else np.nan)
    return np.array(out)


def v3():
    dev, ext, genes = load_both()
    G = len(genes)
    keep, groups = sub_index(G)
    ydev = np.array([p["y"] for p in dev]); yext = np.array([p["y"] for p in ext])
    cache = Cache("closed")
    n = len(dev)
    # (a) development, full model, nested LOPO; models fitted once per fold
    folds = []
    for i in range(n):
        tr = [j for j in range(n) if j != i]
        cs = cstar([dev[j] for j in tr], 5)
        m = {}
        for kind, meth in (("naive", "plain"), ("k1", "k2")):
            X, V = design([dev[j] for j in tr], [dev[j]["patient"] for j in tr], kind, cs, cache)
            m[kind] = PatientClassifier(R.groups_for(G), method=meth, seed=0).fit(X, ydev[tr], V)
        folds.append((cs, m))
    def predict_dev(f, seed):
        P = {"naive": np.zeros(n), "k1": np.zeros(n)}
        for i in range(n):
            cs, m = folds[i]
            p = dev[i]
            key = p["patient"]
            if f < 1:
                z, ct, cl = subsample_patient(p["z"], p["cell_types"], p["clonotypes"], f, f, rng=1630 + 100 * seed + i)
                p = dict(p, z=z, cell_types=ct, clonotypes=cl); key = f"{key}|f{f}|s{seed}"
            for kind in P:
                X, V = design([p], [key], kind, cs, cache)
                P[kind][i] = m[kind].predict(X, V if kind == "k1" else None)[0][0]
        return P
    full = predict_dev(1.0, 0)
    res = {"development": {"full_slope_naive": safe_slope(ydev, full["naive"]), "full_slope_k1k2": safe_slope(ydev, full["k1"]),
                           "full_AUROC_naive": float(roc_auc_score(ydev, full["naive"])), "full_AUROC_k1k2": float(roc_auc_score(ydev, full["k1"]))}}
    rows = []
    rng = np.random.default_rng(1631)
    for f in (0.5, 0.25, 0.1):
        preds = [predict_dev(f, s) for s in range(20)]
        rel = {}
        for kind in ("naive", "k1"):
            rel[kind] = rel_slope_boot(ydev, full[kind], [P[kind] for P in preds], np.random.default_rng(1631))
        d = rel["k1"] - rel["naive"]
        point = {k: float(np.median([safe_slope(ydev, P[k]) / res["development"][f"full_slope_{'naive' if k == 'naive' else 'k1k2'}"] for P in preds])) for k in ("naive", "k1")}
        rows.append({"cohort": "development", "fraction": f, "rel_slope_naive": point["naive"], "rel_slope_k1k2": point["k1"],
                     "naive_lo": np.nanpercentile(rel["naive"], 2.5), "naive_hi": np.nanpercentile(rel["naive"], 97.5),
                     "k1k2_lo": np.nanpercentile(rel["k1"], 2.5), "k1k2_hi": np.nanpercentile(rel["k1"], 97.5),
                     "diff_median": np.nanmedian(d), "diff_lo": np.nanpercentile(d, 2.5), "diff_hi": np.nanpercentile(d, 97.5),
                     "share_diff_positive": float(np.nanmean(d > 0))})
        print(rows[-1], flush=True)
    # (b) GSE267097, no-TCR sub-model trained on all development patients
    cs = cstar(dev, 5)
    m = {}
    for kind, meth in (("naive", "plain"), ("k1", "k2")):
        X, V = design(dev, [("dev", p["patient"]) for p in dev], kind, cs, cache, keep)
        m[kind] = PatientClassifier(groups, method=meth, seed=0).fit(X, ydev, V)
    def predict_ext(f, seed):
        P = {}
        pats, keys = [], []
        for i, p in enumerate(ext):
            key = ("ext", p["patient"])
            if f < 1:
                z, ct, cl = subsample_patient(p["z"], p["cell_types"], p["clonotypes"], f, f, rng=1640 + 100 * seed + i)
                p = dict(p, z=z, cell_types=ct, clonotypes=cl); key = ("ext", p["patient"], f, seed)
            pats.append(p); keys.append(key)
        for kind in ("naive", "k1"):
            X, V = design(pats, keys, kind, cs, cache, keep)
            P[kind] = m[kind].predict(X, V if kind == "k1" else None)[0]
        return P
    fe = predict_ext(1.0, 0)
    res["GSE267097"] = {"full_slope_naive": safe_slope(yext, fe["naive"]), "full_slope_k1k2": safe_slope(yext, fe["k1"])}
    for f in (0.5, 0.25, 0.1):
        preds = [predict_ext(f, s) for s in range(20)]
        rel = {k: rel_slope_boot(yext, fe[k], [P[k] for P in preds], np.random.default_rng(1641)) for k in ("naive", "k1")}
        d = rel["k1"] - rel["naive"]
        point = {k: float(np.median([safe_slope(yext, P[k]) / res["GSE267097"][f"full_slope_{'naive' if k == 'naive' else 'k1k2'}"] for P in preds])) for k in ("naive", "k1")}
        rows.append({"cohort": "GSE267097", "fraction": f, "rel_slope_naive": point["naive"], "rel_slope_k1k2": point["k1"],
                     "naive_lo": np.nanpercentile(rel["naive"], 2.5), "naive_hi": np.nanpercentile(rel["naive"], 97.5),
                     "k1k2_lo": np.nanpercentile(rel["k1"], 2.5), "k1k2_hi": np.nanpercentile(rel["k1"], 97.5),
                     "diff_median": np.nanmedian(d), "diff_lo": np.nanpercentile(d, 2.5), "diff_hi": np.nanpercentile(d, 97.5),
                     "share_diff_positive": float(np.nanmean(d > 0))})
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "V16_3_stability.csv"), index=False)
    json.dump(res, open(os.path.join(OUT, "V16_3_full_depth.json"), "w"), indent=2)


# ------------------------------------------------------------------ V16-4
def v4():
    dev, ext, genes = load_both()
    G = len(genes)
    keep, groups = sub_index(G)
    ydev = np.array([p["y"] for p in dev]); yext = np.array([p["y"] for p in ext])
    cs = cstar(dev, 5)
    cache = Cache("bootstrap")
    out = {}
    rng = np.random.default_rng(1650)
    for kind, meth in (("naive", "plain"), ("k1", "k2")):
        X, V = design(ext, [("ext", p["patient"]) for p in ext], kind, cs, cache, keep)
        clf = PatientClassifier(groups, method=meth, seed=0).fit(X, yext, V)
        Xd, Vd = design(dev, [("dev", p["patient"]) for p in dev], kind, cs, cache, keep)
        p = clf.predict(Xd, Vd if meth == "k2" else None)[0]
        bs = [roc_auc_score(ydev[i], p[i]) for i in (boot_idx(ydev, rng) for _ in range(2000))]
        out[f"{kind}/{meth}"] = {"AUROC": float(roc_auc_score(ydev, p)), "lo": float(np.percentile(bs, 2.5)),
                                 "hi": float(np.percentile(bs, 97.5)), "slope": safe_slope(ydev, p)}
    json.dump(out, open(os.path.join(OUT, "V16_4_reverse.json"), "w"), indent=2)
    print(json.dumps(out, indent=2), flush=True)


# ------------------------------------------------------------------ V16-5
def _v5_spec(args):
    q, var, C = args
    dev, genes = _S["dev"], _S["genes"]
    G = len(genes)
    y = np.array([p["y"] for p in dev])
    cache = Cache(var)
    n = len(dev)
    P = {"naive": np.zeros(n), "k1": np.zeros(n)}
    for i in range(n):
        tr = [j for j in range(n) if j != i]
        cs = cstar([dev[j] for j in tr], q)
        for kind, meth in (("naive", "plain"), ("k1", "k2")):
            X, V = design([dev[j] for j in tr], [dev[j]["patient"] for j in tr], kind, cs, cache)
            clf = PatientClassifier(R.groups_for(G), method=meth, C=C, seed=0).fit(X, y[tr], V)
            Xt, Vt = design([dev[i]], [dev[i]["patient"]], kind, cs, cache)
            P[kind][i] = clf.predict(Xt, Vt if meth == "k2" else None)[0][0]
    return {"cstar_q": q, "variance": var, "C": "inner CV" if C is None else C,
            "AUROC_naive": float(roc_auc_score(y, P["naive"])), "AUROC_k1k2": float(roc_auc_score(y, P["k1"])),
            "slope_naive": safe_slope(y, P["naive"]), "slope_k1k2": safe_slope(y, P["k1"])}


def v5():
    dev, ext, genes = load_both()
    specs = [(q, v, C) for q in (1, 5, 10) for v in ("bootstrap", "closed") for C in (None, 0.5, 5.0)]
    with Pool(2, initializer=_S.update, initargs=(dict(dev=dev, genes=genes),)) as pw:
        rows = pw.map(_v5_spec, specs, chunksize=1)
    df = pd.DataFrame(rows)
    df["k1k2_closer_to_1"] = (df.slope_k1k2 - 1).abs() < (df.slope_naive - 1).abs()
    df["dAUROC"] = df.AUROC_k1k2 - df.AUROC_naive
    df.to_csv(os.path.join(OUT, "V16_5_multiverse.csv"), index=False)
    print(df.round(3).to_string(), flush=True)
    print("share K1+K2 slope closer to 1:", df.k1k2_closer_to_1.mean(), "; dAUROC range", df.dAUROC.min(), df.dAUROC.max(), flush=True)


# ------------------------------------------------------------------ V16-6
def v6():
    o = pd.read_csv("results_real/full/oof_predictions.csv")
    y = o.y.values; pn = o["naive_plain(V3E-like)"].values; pk = o["k1_k2(proposed)"].values
    rng = np.random.default_rng(21)
    closer, dauc, sk, sn = [], [], [], []
    for _ in range(2000):
        i = boot_idx(y, rng)
        a, b = safe_slope(y[i], pk[i]), safe_slope(y[i], pn[i])
        if np.isfinite(a) and np.isfinite(b):
            closer.append(abs(a - 1) < abs(b - 1))
        dauc.append(roc_auc_score(y[i], pk[i]) - roc_auc_score(y[i], pn[i]))
    dauc = np.array(dauc)
    out = {"P_slope_K1K2_closer_to_1": float(np.mean(closer)), "n_resamples_slope": len(closer),
           "P_AUROC_K1K2_greater": float(np.mean(dauc > 0)), "dAUROC_90CI": [float(np.percentile(dauc, 5)), float(np.percentile(dauc, 95))],
           "equivalence_margin": 0.05,
           "equivalent_within_margin": bool(np.percentile(dauc, 5) > -0.05 and np.percentile(dauc, 95) < 0.05)}
    json.dump(out, open(os.path.join(OUT, "V16_6_probabilities.json"), "w"), indent=2)
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    {"v1": v1, "v2": v2, "v3": v3, "v4": v4, "v5": v5, "v6": v6}[sys.argv[1]]()
