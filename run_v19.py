"""Amendment v19: correlated sampling errors (Part A) and penalty-selection sensitivity (Part B).
Plan: results_real/amend_v19/AMENDMENT_v19.md (fingerprinted before this script was written).
Usage: CAWARE_DATA=<data dir> python run_v19.py {a|b}
"""
from __future__ import annotations

import json
import os
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_real_data as R  # noqa: E402
import run_v16 as V  # noqa: E402
from caware.models import PatientClassifier, C_GRID, _lr  # noqa: E402
from caware.evaluation import subsample_patient  # noqa: E402
from caware_ext.analytic import prop2_depth_curve  # noqa: E402

warnings.filterwarnings("ignore")
OUT = "results_real/amend_v19"
FRACS = (0.5, 0.25, 0.1)


# ------------------------------------------------------------------ Part A
def part_a():
    dev, ext, genes = V.load_both()
    G = len(genes)
    y = np.array([p["y"] for p in dev])
    n = len(dev)
    cache = V.Cache("closed")
    cs_all = V.cstar(dev, 5)          # raw subsample vectors once per patient (see RUN_NOTES)
    raw = {}                           # (i, f) -> 20 x d raw vectors
    for i, p in enumerate(dev):
        for f in FRACS:
            vecs = []
            for s in range(20):
                z, ct, cl = subsample_patient(p["z"], p["cell_types"], p["clonotypes"], f, f, rng=1630 + 100 * s + i)
                X, _ = V.design([dict(p, z=z, cell_types=ct, clonotypes=cl)], [f"{p['patient']}|f{f}|s{s}"], "k1", cs_all, cache)
                vecs.append(X[0])
            raw[(i, f)] = np.array(vecs)
        print("patient", i, flush=True)
    v17 = pd.read_csv("results_real/amend_v17/V17_theory_folds.csv")
    v17 = v17[(v17.model == "k1/plain") & (~v17.excluded)]
    rows = []
    for i in range(n):
        tr = [j for j in range(n) if j != i]
        cs = V.cstar([dev[j] for j in tr], 5)
        X, Vv = V.design([dev[j] for j in tr], [dev[j]["patient"] for j in tr], "k1", cs, cache)
        m = PatientClassifier(R.groups_for(G), method="plain", seed=0).fit(X, y[tr], Vv)
        D = m.pre.w / m.pre.sd_
        beta = m.coef_
        U = m.pre.transform(X)
        var_eta = float(np.var(U @ beta, ddof=1))
        for fv in FRACS:                                   # f used to estimate V_i
            Vs = []
            for j in tr:
                Rj = raw[(j, fv)]
                Rj = np.where(np.isnan(Rj), np.nanmean(Rj, axis=0), Rj)
                Rj = np.where(np.isnan(Rj), 0.0, Rj)
                Vs.append(np.cov(Rj, rowvar=False) * fv / (1 - fv))
            Vbar = np.mean(Vs, axis=0) * np.outer(D, D)
            q_full = float(beta @ Vbar @ beta)
            q_diag = float(np.sum(beta ** 2 * np.diag(Vbar)))
            sd = np.sqrt(np.clip(np.diag(Vbar), 1e-30, None))
            corr = Vbar / np.outer(sd, sd)
            off = np.abs(corr[np.triu_indices_from(corr, 1)])
            for f in FRACS:
                t = v17[(v17.fold == i) & (v17.fraction == f)].iloc[0]
                sratio = t.pred_plain / t.attenuation_only
                full = sratio * var_eta / (var_eta + (1 / f - 1) * q_full)
                diag_emp = sratio * var_eta / (var_eta + (1 / f - 1) * q_diag)
                rows.append({"fold": i, "v_estimated_at": fv, "fraction": f, "r_V": q_full / q_diag,
                             "median_abs_offdiag_corr": float(np.median(off)), "pred_full": full,
                             "pred_diag_empirical": diag_emp, "pred_diag_v17": float(t.pred_plain)})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "V19_A_folds.csv"), index=False)
    obs = pd.read_csv("results_real/amend_v17/V17_comparison.csv").set_index(["model", "fraction"])
    agg = df.groupby(["v_estimated_at", "fraction"]).median(numeric_only=True).drop(columns="fold").reset_index()
    agg["observed_v17"] = [float(obs.loc[("k1/plain", f), "observed"]) for f in agg.fraction]
    agg["abs_full_minus_diag_v17"] = (agg.pred_full - agg.pred_diag_v17).abs()
    agg.to_csv(os.path.join(OUT, "V19_A_summary.csv"), index=False)
    prim = agg[agg.v_estimated_at == 0.25]
    verdict = "adequate" if (prim.abs_full_minus_diag_v17 <= 0.05).all() else "not adequate"
    json.dump({"independence_assumption": verdict,
               "mean_abs_full_minus_obs": float((prim.pred_full - prim.observed_v17).abs().mean()),
               "mean_abs_diag_v17_minus_obs": float((prim.pred_diag_v17 - prim.observed_v17).abs().mean())},
              open(os.path.join(OUT, "V19_A_verdict.json"), "w"), indent=2)
    print(agg.round(3).to_string())
    print(verdict)


# ------------------------------------------------------------------ Part B
def c_1se(U, y, seed=0, n_splits=3):
    """One-standard-error rule on the folds, grid and seed of select_C."""
    k = min(n_splits, int(np.bincount(y).min()))
    if k < 2:
        return 0.5
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    res = []
    for C in C_GRID:
        ll = [log_loss(y[va], _lr(C).fit(U[tr], y[tr]).predict_proba(U[va])[:, 1], labels=[0, 1]) for tr, va in skf.split(U, y)]
        res.append((C, np.mean(ll), np.std(ll, ddof=1) / np.sqrt(len(ll))))
    best = min(res, key=lambda r: r[1])
    return min(C for C, mu, _ in res if mu <= best[1] + best[2])


def fit(groups, meth, X, y, Vv, rule):
    if rule == "inner CV":
        return PatientClassifier(groups, method=meth, seed=0).fit(X, y, Vv)
    if rule == "1-SE":
        base = PatientClassifier(groups, method=meth, seed=0).fit(X, y, Vv)
        U = base.pre.transform(X)
        return PatientClassifier(groups, method=meth, C=c_1se(U, y), seed=0).fit(X, y, Vv)
    return PatientClassifier(groups, method=meth, C=float(rule), seed=0).fit(X, y, Vv)


def cal(y, p):
    """Calibration slope and calibration-in-the-large with the project's own functions (no statsmodels here)."""
    from caware.evaluation import calibration_slope
    from run_sim_clinical import citl
    return float(calibration_slope(y, p)), float(citl(y, p))


def part_b():
    dev, ext, genes = V.load_both()
    G = len(genes)
    keep, groups = V.sub_index(G)
    ydev = np.array([p["y"] for p in dev]); yext = np.array([p["y"] for p in ext])
    cache = V.Cache("closed")
    rules = ["inner CV", "5", "50", "1-SE"]
    models = (("naive", "plain"), ("k1", "plain"), ("k1", "k2"))
    # B1 external
    cs = V.cstar(dev, 5)
    rows, chosen = [], {}
    rng = np.random.default_rng(1901)
    pos, neg = np.where(yext == 1)[0], np.where(yext == 0)[0]
    boots = [np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))] for _ in range(2000)]
    for rule in rules:
        for kind, meth in models:
            X, Vv = V.design(dev, [("dev", p["patient"]) for p in dev], kind, cs, cache, keep)
            m = fit(groups, meth, X, ydev, Vv, rule)
            chosen[f"external/{kind}/{meth}/{rule}"] = m.C_
            Xe, Ve = V.design(ext, [("ext", p["patient"]) for p in ext], kind, cs, cache, keep)
            p = m.predict(Xe, Ve if meth == "k2" else None)[0]
            a = roc_auc_score(yext, p)
            bs = [roc_auc_score(yext[b], p[b]) for b in boots]
            sl, ci = cal(yext, p)
            rows.append({"part": "B1 external", "penalty": rule, "model": f"{kind}/{meth}", "C": m.C_, "AUROC": a,
                         "lo": np.percentile(bs, 2.5), "hi": np.percentile(bs, 97.5), "slope": sl, "CITL": ci})
    # B3 QC curve (k1 model on all 29 patients, full feature set)
    curves = {}
    for rule in rules:
        X, Vv = V.design(dev, [p["patient"] for p in dev], "k1", cs, cache)
        m = fit(R.groups_for(G), "k2", X, ydev, Vv, rule)
        U, Vu = m.pre.transform(X, Vv)
        curves[rule] = {"C": m.C_, **{str(c["fraction"]): c["rel_slope"] for c in prop2_depth_curve(Vu, m.coef_, m.tau2_, (1.0,) + FRACS)}}
    # B2 development nested LOPO at C = 50 and 1-SE
    n = len(dev)
    for rule in ("50", "1-SE"):
        P = {k: np.zeros(n) for k in ("naive/plain", "k1/k2")}
        cnt = {}
        for i in range(n):
            tr = [j for j in range(n) if j != i]
            csf = V.cstar([dev[j] for j in tr], 5)
            for kind, meth in (("naive", "plain"), ("k1", "k2")):
                X, Vv = V.design([dev[j] for j in tr], [dev[j]["patient"] for j in tr], kind, csf, cache)
                m = fit(R.groups_for(G), meth, X, ydev[tr], Vv, rule)
                cnt.setdefault(f"{kind}/{meth}", []).append(m.C_)
                Xh, Vh = V.design([dev[i]], [dev[i]["patient"]], kind, csf, cache)
                P[f"{kind}/{meth}"][i] = m.predict(Xh, Vh if meth == "k2" else None)[0][0]
        for k in P:
            sl, ci = cal(ydev, P[k])
            vals, counts = np.unique(cnt[k], return_counts=True)
            rows.append({"part": "B2 development LOPO", "penalty": rule, "model": k, "C": json.dumps({str(v): int(c) for v, c in zip(vals, counts)}),
                         "AUROC": roc_auc_score(ydev, P[k]), "lo": np.nan, "hi": np.nan, "slope": sl, "CITL": ci})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "V19_B_penalty.csv"), index=False)
    ex = df[df.part == "B1 external"].set_index(["penalty", "model"])
    ref = ex.xs("inner CV")
    robust = True
    for rule in rules[1:]:
        e = ex.xs(rule)
        if ((e.AUROC - ref.AUROC).abs() > 0.05).any():
            robust = False
        if np.sign(e.loc["k1/k2", "AUROC"] - e.loc["naive/plain", "AUROC"]) != np.sign(ref.loc["k1/k2", "AUROC"] - ref.loc["naive/plain", "AUROC"]):
            robust = False
    json.dump({"external_robust_to_penalty": robust, "qc_curves": curves, "chosen_C": chosen},
              open(os.path.join(OUT, "V19_B_summary.json"), "w"), indent=2, default=float)
    print(df.round(3).to_string())
    print(json.dumps({"robust": robust, "curves": curves}, indent=2, default=float))


if __name__ == "__main__":
    {"a": part_a, "b": part_b}[sys.argv[1]]()
