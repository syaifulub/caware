"""Amendment v17: quantitative test of Proposition 2 on the real development cohort.
Plan: results_real/amend_v17/AMENDMENT_v17.md (fingerprinted before this script was written).
Usage: CAWARE_DATA=<data dir> python run_v17.py
"""
from __future__ import annotations

import json
import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_real_data as R  # noqa: E402
import run_v16 as V  # noqa: E402
from caware.models import PatientClassifier, _reliability  # noqa: E402
from caware.evaluation import subsample_patient  # noqa: E402
from caware_ext.analytic import closed_form_depth_curve  # noqa: E402

warnings.filterwarnings("ignore")
OUT = "results_real/amend_v17"
KAPPA2 = np.pi / 8
FRACS = (0.5, 0.25, 0.1)
MODELS = {"naive/plain": ("naive", "plain"), "k1/plain": ("k1", "plain"), "k1/k2": ("k1", "k2")}


# ------------------------------------------------------------------ theory (plan: "Theory-based prediction")
def latent(beta, tau2, v0):
    lam0 = tau2 / (tau2 + v0)
    S = lam0 >= 0.5
    A = KAPPA2 * np.sum(beta[S] ** 2 * tau2[S] * (1 - lam0[S]) / lam0[S] ** 2)
    if A >= 1:
        return None
    s0 = np.sqrt(1.0 / (1.0 - A))
    b = np.zeros_like(beta)
    b[S] = beta[S] * s0 / lam0[S]
    return b, S, s0, int((~S).sum())


def gammas(beta, tau2, v0, f, b, S):
    v1 = v0 / f
    lam1 = tau2 / (tau2 + v1)
    s1 = np.sqrt(1 + KAPPA2 * np.sum(b[S] ** 2 * tau2[S] * (1 - lam1[S])))
    varw = tau2 + v1
    # truth L = sum_S b lam1 w / s1 ; Cov(c'w, L) = sum_S c b lam1 varw / s1 = sum_S c b tau2 / s1
    g_plain = np.sum(beta[S] * b[S] * tau2[S]) / s1 / np.sum(beta ** 2 * varw)
    r = lam1
    d = np.sqrt(1 + KAPPA2 * np.sum(beta ** 2 * r * v1))
    c = beta * r / d
    g_k2 = np.sum(c[S] * b[S] * tau2[S]) / s1 / np.sum(c ** 2 * varw)
    att = np.sum(beta ** 2 * (tau2 + v0)) / np.sum(beta ** 2 * varw)
    return g_plain, g_k2, att


def main():
    dev, ext, genes = V.load_both()
    G = len(genes)
    y = np.array([p["y"] for p in dev])
    n = len(dev)
    cache = V.Cache("closed")
    folds, theory_rows = [], []
    for i in range(n):
        tr = [j for j in range(n) if j != i]
        cs = V.cstar([dev[j] for j in tr], 5)
        m = {}
        for name, (kind, meth) in MODELS.items():
            X, Vv = V.design([dev[j] for j in tr], [dev[j]["patient"] for j in tr], kind, cs, cache)
            m[name] = PatientClassifier(R.groups_for(G), method=meth, seed=0).fit(X, y[tr], Vv)
            if meth == "plain":
                U, Vu = m[name].pre.transform(X, Vv)
                tau2 = _reliability(U, Vu)
                v0 = Vu.mean(axis=0)
                beta = m[name].coef_
                lat = latent(beta, tau2, v0)
                if lat is None:
                    theory_rows.append({"fold": i, "model": name, "fraction": np.nan, "excluded": True})
                    continue
                b, S, s0, n_noise = lat
                base = gammas(beta, tau2, v0, 1.0, b, S)
                for f in FRACS:
                    g = gammas(beta, tau2, v0, f, b, S)
                    theory_rows.append({"fold": i, "model": name, "fraction": f, "excluded": False,
                                        "pred_plain": g[0] / base[0], "pred_k2": g[1] / base[1],
                                        "attenuation_only": g[2], "n_noise_features": n_noise,
                                        "median_lambda0": float(np.median(tau2 / (tau2 + v0)))})
        assert np.allclose(m["k1/plain"].coef_, m["k1/k2"].coef_)
        folds.append((cs, m))
    th = pd.DataFrame(theory_rows)
    th.to_csv(os.path.join(OUT, "V17_theory_folds.csv"), index=False)

    def predict(f, seed):
        P = {k: np.zeros(n) for k in MODELS}
        for i in range(n):
            cs, m = folds[i]
            p = dev[i]
            key = p["patient"]
            if f < 1:
                z, ct, cl = subsample_patient(p["z"], p["cell_types"], p["clonotypes"], f, f, rng=1630 + 100 * seed + i)
                p = dict(p, z=z, cell_types=ct, clonotypes=cl)
                key = f"{key}|f{f}|s{seed}"
            for name, (kind, meth) in MODELS.items():
                X, Vv = V.design([p], [key], kind, cs, cache)
                P[name][i] = m[name].predict(X, Vv if meth == "k2" else None)[0][0]
        return P

    full = predict(1.0, 0)
    s_full = {k: V.safe_slope(y, full[k]) for k in MODELS}
    obs = []
    for f in FRACS:
        preds = [predict(f, s) for s in range(20)]
        for k in MODELS:
            rel = V.rel_slope_boot(y, full[k], [P[k] for P in preds], np.random.default_rng(1631))
            obs.append({"model": k, "fraction": f,
                        "obs_median": float(np.median([V.safe_slope(y, P[k]) / s_full[k] for P in preds])),
                        "obs_lo": float(np.nanpercentile(rel, 2.5)), "obs_hi": float(np.nanpercentile(rel, 97.5))})
        print(obs[-3:], flush=True)
    obs = pd.DataFrame(obs)

    # sanity check against stored V16-3
    st = pd.read_csv("results_real/amend_v16/V16_3_stability.csv")
    st = st[st.cohort == "development"].set_index("fraction")
    repro = {}
    for f in FRACS:
        a = obs.set_index(["model", "fraction"])
        repro[f] = (abs(a.loc[("naive/plain", f), "obs_median"] - st.loc[f, "rel_slope_naive"]),
                    abs(a.loc[("k1/k2", f), "obs_median"] - st.loc[f, "rel_slope_k1k2"]))

    # open-tool label-free curve, model fitted on all 29 patients (k1/plain coefficients)
    cs = V.cstar(dev, 5)
    X, Vv = V.design(dev, [p["patient"] for p in dev], "k1", cs, cache)
    mk = PatientClassifier(R.groups_for(G), method="k2", seed=0).fit(X, y, Vv)
    U, Vu = mk.pre.transform(X, Vv)
    curve = closed_form_depth_curve(U, Vu, mk.coef_, mk.intercept_, mk.tau2_, fractions=(1.0,) + FRACS)
    tool = {c["fraction"]: c["expected_slope_plain"] / curve[0]["expected_slope_plain"] for c in curve[1:]}

    # comparison
    rows = []
    thv = th[~th.excluded]
    for f in FRACS:
        for k in MODELS:
            col = "pred_k2" if k == "k1/k2" else "pred_plain"
            src = "k1/plain" if k == "k1/k2" else k
            pred = float(thv[(thv.model == src) & (thv.fraction == f)][col].median())
            o = obs[(obs.model == k) & (obs.fraction == f)].iloc[0]
            att = float(thv[(thv.model == src) & (thv.fraction == f)]["attenuation_only"].median())
            rows.append({"model": k, "fraction": f, "predicted": pred, "attenuation_only": att if k != "k1/k2" else np.nan,
                         "open_tool": tool[f] if k == "k1/plain" else np.nan,
                         "observed": o.obs_median, "obs_lo": o.obs_lo, "obs_hi": o.obs_hi,
                         "C1_inside": bool(o.obs_lo <= pred <= o.obs_hi), "C2_within_0.10": bool(abs(pred - o.obs_median) <= 0.10),
                         "abs_diff": abs(pred - o.obs_median)})
    cmp_ = pd.DataFrame(rows)
    cmp_.to_csv(os.path.join(OUT, "V17_comparison.csv"), index=False)
    verdict = {}
    for k in MODELS:
        c = cmp_[cmp_.model == k]
        verdict[k] = ("quantitative agreement" if c["C2_within_0.10"].all()
                      else "qualitative agreement" if c.C1_inside.all() else "disagreement")
    summ = {"verdict": verdict,
            "mean_abs_diff": {k: float(cmp_[cmp_.model == k].abs_diff.mean()) for k in MODELS},
            "mean_abs_diff_open_tool_vs_obs": float(np.mean([abs(tool[f] - cmp_[(cmp_.model == "k1/plain") & (cmp_.fraction == f)].observed.iloc[0]) for f in FRACS])),
            "excluded_folds": int(th.excluded.sum()) if "excluded" in th else 0,
            "noise_features_median": float(thv.n_noise_features.median()),
            "median_lambda0": {k: float(thv[thv.model == k].median_lambda0.median()) for k in ("naive/plain", "k1/plain")},
            "full_slopes": s_full,
            "repro_vs_V16_3_absdiff": {str(f): repro[f] for f in FRACS}}
    json.dump(summ, open(os.path.join(OUT, "V17_summary.json"), "w"), indent=2, default=float)
    print(cmp_.round(3).to_string())
    print(json.dumps(summ, indent=2, default=float))


if __name__ == "__main__":
    main()
