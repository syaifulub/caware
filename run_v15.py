"""Amendment v15 (post hoc): clonal similarity network (TRB CDR3, Levenshtein distance 1) as a graph-derived feature.
Plan: results_real/amend_v15/AMENDMENT_v15.md (fingerprinted before this script was written).
Usage: CAWARE_DATA=<data dir> python run_v15.py
"""
from __future__ import annotations

import glob
import json
import os
import re
import sys
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from caware.models import PatientClassifier  # noqa: E402
from caware.evaluation import calibration_slope  # noqa: E402

warnings.filterwarnings("ignore")
OUT = "results_real/amend_v15"
DATA = os.environ.get("CAWARE_DATA", "data")
FR = (0.75, 0.5, 0.25)


def network_features(seqs):
    """F1 = fraction of unique sequences with >= 1 neighbour at Levenshtein distance 1; F2 = mean degree."""
    u = list(set(seqs))
    n = len(u)
    if n < 2:
        return np.nan, np.nan
    idx = {s: i for i, s in enumerate(u)}
    deg = np.zeros(n)
    sub = {}
    for s in u:
        for i in range(len(s)):
            sub.setdefault((len(s), i, s[:i] + s[i + 1:]), []).append(idx[s])
    for g in sub.values():
        if len(g) > 1:
            deg[g] += len(g) - 1
    for s in u:
        hits = {s[:i] + s[i + 1:] for i in range(len(s))}
        for t in hits:
            j = idx.get(t)
            if j is not None:
                deg[idx[s]] += 1
                deg[j] += 1
    return float(np.mean(deg > 0)), float(deg.mean())


def standardized(obs, m_star, rng, R=20):
    if len(obs) < m_star:
        return np.array(network_features(obs)), True
    v = np.array([network_features(obs[rng.choice(len(obs), m_star, replace=False)]) for _ in range(R)])
    return np.nanmean(v, axis=0), False


def load():
    lab = pd.read_csv(f"{DATA}/labels_P1_P29.csv")
    pats = []
    for _, r in lab.iterrows():
        f = glob.glob(f"{DATA}/raw/*_{r.patient}_Leukapheresis_tcr.csv.gz")
        d = pd.read_csv(f[0])
        trb = d.cdr3s_aa.str.extract(r"TRB:([A-Z]+)")[0].dropna().values
        pats.append({"patient": r.patient, "y": int(r.response == "LtR"), "obs": np.asarray(trb)})
    return pats


def _patient(args):
    i, p, m_star = args
    rng = np.random.default_rng(1500 + i)
    obs = p["obs"]
    plug = np.array(network_features(obs))
    std, flag = standardized(obs, m_star, rng)
    bp, bs = [], []
    for _ in range(32):
        b = obs[rng.integers(0, len(obs), len(obs))]
        bp.append(network_features(b))
        bs.append(network_features(b[rng.choice(len(b), m_star, replace=False)]) if len(b) >= m_star else network_features(b))
    sub = {}
    for f in FR:
        vals_p, vals_s = [], []
        for r in range(20):
            k = max(2, int(round(f * len(obs))))
            o = obs[rng.choice(len(obs), k, replace=False)]
            vals_p.append(network_features(o))
            vals_s.append(standardized(o, m_star, rng, R=5)[0] if k >= m_star else (np.nan, np.nan))
        sub[f] = (np.array(vals_p), np.array(vals_s))
    # held-out sample at 25% for V15-4 (one draw)
    k = max(2, int(round(0.25 * len(obs))))
    o25 = obs[np.random.default_rng(1502 + i).choice(len(obs), k, replace=False)]
    s25, _ = standardized(o25, m_star, rng)
    b25 = []
    for _ in range(32):
        b = o25[rng.integers(0, len(o25), len(o25))]
        b25.append(network_features(b[rng.choice(len(b), m_star, replace=False)]) if len(b) >= m_star else network_features(b))
    return {"i": i, "n": len(obs), "plug": plug, "std": std, "flag": flag,
            "v_plug": np.nanvar(np.array(bp), axis=0, ddof=1), "v_std": np.nanvar(np.array(bs), axis=0, ddof=1),
            "sub": sub, "std25": s25, "v_std25": np.nanvar(np.array(b25), axis=0, ddof=1),
            "plug25": np.array(network_features(o25)), "n25": k}


def main():
    os.makedirs(OUT, exist_ok=True)
    pats = load()
    n_trb = np.array([len(p["obs"]) for p in pats])
    m_star = int(np.percentile(n_trb, 5))
    with Pool(2) as pw:
        res = pw.map(_patient, [(i, p, m_star) for i, p in enumerate(pats)], chunksize=1)
    res.sort(key=lambda r: r["i"])
    y = np.array([p["y"] for p in pats])
    plug = np.vstack([r["plug"] for r in res])
    std = np.vstack([r["std"] for r in res])
    flag = np.array([r["flag"] for r in res])
    out = {"m_star": m_star, "n_below_m_star": int(flag.sum()), "patients_below": [pats[i]["patient"] for i in np.where(flag)[0]],
           "median_TRB": float(np.median(n_trb))}
    rows = []
    sd_p = np.nanstd(plug, axis=0, ddof=1)
    sd_s = np.nanstd(std, axis=0, ddof=1)
    for j, nm in enumerate(["F1 connectivity", "F2 mean degree"]):
        for f in FR:
            dp, ds = [], []
            for i, r in enumerate(res):
                if r["n"] * f < m_star:
                    continue
                vp, vs = r["sub"][f]
                dp.append(abs(np.nanmean(vp[:, j]) - plug[i, j]) / sd_p[j])
                ds.append(abs(np.nanmean(vs[:, j]) - std[i, j]) / sd_s[j])
            dp, ds = np.array(dp), np.array(ds)
            row = {"feature": nm, "fraction": f, "n_patients": len(dp), "drift_plugin_SD": float(np.median(dp)),
                   "drift_standardized_SD": float(np.median(ds))}
            if f == 0.25:
                row["wilcoxon_p_one_sided"] = float(wilcoxon(dp, ds, alternative="greater").pvalue)
            rows.append(row)
    drift = pd.DataFrame(rows)
    drift.to_csv(os.path.join(OUT, "V15_1_drift.csv"), index=False)
    print(drift.round(4).to_string(), flush=True)
    # V15-2 variance scaling of plug-in F1
    slopes = []
    fr = np.array(FR)
    for r in res:
        v = np.array([np.nanvar(r["sub"][f][0][:, 0], ddof=1) for f in FR])
        ok = np.isfinite(v) & (v > 0)
        if ok.sum() >= 3:
            slopes.append(np.polyfit(np.log(fr[ok] * r["n"]), np.log(v[ok] / (1 - fr[ok])), 1)[0])
    out["V15_2_plugin_F1_variance_slope_median"] = float(np.median(slopes))
    out["V15_2_plugin_F1_variance_slope_IQR"] = [float(np.percentile(slopes, 25)), float(np.percentile(slopes, 75))]
    # V15-3 reliability of standardized F1
    v_std = np.array([r["v_std"][0] for r in res])
    tau2 = np.nanvar(std[:, 0], ddof=1) - np.nanmean(v_std)
    lam = tau2 / (tau2 + v_std)
    out["V15_3_tau2_std_F1"] = float(tau2)
    out["V15_3_lambda_median"] = float(np.nanmedian(lam))
    out["V15_3_lambda_IQR"] = [float(np.nanpercentile(lam, 25)), float(np.nanpercentile(lam, 75))]
    # V15-4 exploratory association
    rng = np.random.default_rng(1501)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]

    def auc_ci(x):
        a = roc_auc_score(y, x)
        b = [roc_auc_score(y[k], x[k]) for k in (np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))] for _ in range(2000))]
        return [float(a), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]
    out["V15_4_AUROC_standardized_F1"] = auc_ci(std[:, 0])
    out["V15_4_AUROC_plugin_F1"] = auc_ci(plug[:, 0])
    out["V15_4_spearman_plugin_F1_vs_logTRB"] = float(pd.Series(plug[:, 0]).corr(pd.Series(np.log(n_trb)), method="spearman"))
    out["V15_4_spearman_std_F1_vs_logTRB"] = float(pd.Series(std[:, 0]).corr(pd.Series(np.log(n_trb)), method="spearman"))
    X = std[:, [0]]
    V = v_std[:, None]
    X25 = np.array([r["std25"][0] for r in res])[:, None]
    V25 = np.array([r["v_std25"][0] for r in res])[:, None]
    pr = {k: np.full(len(y), np.nan) for k in ("plain", "k2", "plain25", "k225")}
    for i in range(len(y)):
        tr = np.array([j for j in range(len(y)) if j != i])
        for meth in ("plain", "k2"):
            clf = PatientClassifier(np.zeros(1, int), method=meth, C=1.0, seed=0).fit(X[tr], y[tr], V[tr])
            pr[meth][i] = clf.predict(X[[i]], V[[i]] if meth == "k2" else None)[0][0]
            pr[meth + "25"][i] = clf.predict(X25[[i]], V25[[i]] if meth == "k2" else None)[0][0]
    for k, p in pr.items():
        out[f"V15_4_LOPO_{k}_AUROC"] = float(roc_auc_score(y, p))
        out[f"V15_4_LOPO_{k}_slope"] = float(calibration_slope(y, p))
    pd.DataFrame({"patient": [p["patient"] for p in pats], "y": y, "n_TRB": n_trb, "below_m_star": flag,
                  "F1_plugin": plug[:, 0], "F2_plugin": plug[:, 1], "F1_std": std[:, 0], "F2_std": std[:, 1],
                  "v_F1_std": v_std, "lambda_F1_std": lam}).to_csv(os.path.join(OUT, "V15_patient_features.csv"), index=False)
    json.dump(out, open(os.path.join(OUT, "V15_summary.json"), "w"), indent=2)
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
