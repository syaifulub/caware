"""Outcome-free descriptor checks (P1) and pre-specified biological associations (P6).

P1  For every patient, TCR observations are subsampled to 25% and 10% (seeds 120, 221, 322) and the
    naive and K1 repertoire descriptors recomputed. Reported per descriptor: Spearman correlation with
    log TCR count, and mean drift in units of the between-patient SD. Needs no outcomes.
P6  Pre-specified biological hypotheses (directions fixed before analysis):
      H1  CD8 share (CLR) higher in long-term responders                      (+)
      H2  lymphocyte-to-monocyte log-ratio log((T + NK + B + 0.5)/(Mono + 0.5))  (+)   cf. Maurer et al.
      H3  B-cell share (logit, if B cells are annotated) higher in responders  (+)   cf. Maurer et al.
      H4  repertoire clonality (K1 dominance q=3; K1 Shannon at C*) - two-sided; compared with the
          plug-in descriptors to show depth confounding
    Each descriptor: Mann-Whitney test (two-sided) and logistic regression of the outcome on the
    standardized descriptor adjusted for technical coverage (log RNA cells and TCR recovery per T cell),
    with stratified bootstrap 95% intervals for the adjusted log-odds ratio; BH correction within P6.
    Technical coverage uses TCR observations per annotated T cell (CD8 + CD4), not per RNA cell,
    because TCR per RNA cell also rises with the biological T-cell fraction.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr
from sklearn.linear_model import LogisticRegression

from caware.features import tcr_naive, tcr_depth_invariant, clone_counts

TCR_NAMES = ["evenness (plug-in)", "Gini-Simpson (plug-in)", "top-clone fraction (plug-in)",
             "Shannon at C* (K1)", "Gini-Simpson unbiased (K1)", "dominance q=3 (K1)"]


def _tcr_all(x, c_star):
    return np.r_[tcr_naive(x), tcr_depth_invariant(x, c_star)]


def descriptor_depth_check(data, c_star, fractions=(0.25, 0.1), seeds=(120, 221, 322)):
    full = np.array([_tcr_all(clone_counts(p["clonotypes"]), c_star) for p in data])
    ntcr = np.array([len(p["clonotypes"]) for p in data], float)
    sd = np.nanstd(full, axis=0, ddof=1)
    rows = []
    for j, nm in enumerate(TCR_NAMES):
        rho, pval = spearmanr(np.log1p(ntcr), full[:, j], nan_policy="omit")
        rows.append({"descriptor": nm, "metric": "spearman_logTCR", "fraction": 1.0, "value": rho, "p": pval})
    for f in fractions:
        sub = []
        for sd_ in seeds:
            rng = np.random.default_rng(sd_)
            mats = []
            for p in data:
                cl = np.asarray(p["clonotypes"])
                k = max(3, int(round(f * len(cl))))
                mats.append(_tcr_all(clone_counts(cl[rng.choice(len(cl), size=min(k, len(cl)), replace=False)]), c_star))
            sub.append(np.array(mats))
        sub = np.nanmean(sub, axis=0)
        for j, nm in enumerate(TCR_NAMES):
            rows.append({"descriptor": nm, "metric": "drift_SD", "fraction": f,
                         "value": (np.nanmean(sub[:, j]) - np.nanmean(full[:, j])) / sd[j], "p": np.nan})
    return pd.DataFrame(rows)


def _bh(p):
    p = np.asarray(p, float)
    ok = ~np.isnan(p)
    q = np.full_like(p, np.nan)
    m = ok.sum()
    if m == 0:
        return q
    order = np.argsort(p[ok])
    ranked = p[ok][order] * m / np.arange(1, m + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    tmp = np.empty(m)
    tmp[order] = np.minimum(ranked, 1.0)
    q[ok] = tmp
    return q


def _adjusted_logor(y, x, Z, B=1000, seed=0):
    def fit(idx):
        X = np.column_stack([x[idx], Z[idx]])
        X = (X - X.mean(0)) / np.where(X.std(0) > 0, X.std(0), 1)
        return LogisticRegression(C=10.0, max_iter=2000).fit(X, y[idx]).coef_[0, 0]
    allidx = np.arange(len(y))
    est = fit(allidx)
    rng = np.random.default_rng(seed)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    bs = []
    for _ in range(B):
        idx = np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]
        try:
            bs.append(fit(idx))
        except Exception:
            pass
    return est, np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def biological_associations(data, c_star, B=1000, seed=0):
    y = np.array([p["y"] for p in data])
    rows = {}
    ct = [np.asarray(p["cell_types"]) for p in data]
    n_cells = np.array([len(c) for c in ct], float)
    n_t = np.array([np.sum(np.isin(c, ["CD8", "CD4"])) for c in ct], float)
    ntcr = np.array([len(p["clonotypes"]) for p in data], float)
    has_b = any(np.any(c == "B") for c in ct)

    def clr_cd8(c):
        types = ["CD8", "CD4", "NK", "Mono"]
        cnt = np.array([np.sum(c == t) for t in types] + [np.sum(~np.isin(c, types))], float) + 0.5
        lp = np.log(cnt / cnt.sum())
        return lp[0] - lp.mean()
    rows["H1 CD8 share (CLR)"] = np.array([clr_cd8(c) for c in ct])
    rows["H2 lymphocyte/monocyte log-ratio"] = np.array(
        [np.log((np.sum(np.isin(c, ["CD8", "CD4", "NK", "B"])) + 0.5) / (np.sum(c == "Mono") + 0.5)) for c in ct])
    if has_b:
        rows["H3 B-cell share (logit)"] = np.array(
            [np.log((np.sum(c == "B") + 0.5) / (len(c) - np.sum(c == "B") + 0.5)) for c in ct])
    tcr = np.array([_tcr_all(clone_counts(p["clonotypes"]), c_star) for p in data])
    for j, nm in enumerate(TCR_NAMES):
        rows[f"H4 {nm}"] = tcr[:, j]
    Z = np.column_stack([np.log1p(n_cells), ntcr / np.maximum(n_t, 1)])
    out = []
    for nm, x in rows.items():
        ok = ~np.isnan(x)
        p_mw = mannwhitneyu(x[ok & (y == 1)], x[ok & (y == 0)]).pvalue if ok.sum() > 3 else np.nan
        est, lo, hi = _adjusted_logor(y[ok], x[ok], Z[ok], B=B, seed=seed)
        out.append({"hypothesis": nm, "median_LtR": np.nanmedian(x[y == 1]), "median_other": np.nanmedian(x[y == 0]),
                    "mannwhitney_p": p_mw, "adj_logOR_perSD": est, "adj_lo": lo, "adj_hi": hi,
                    "spearman_logTCR": spearmanr(np.log1p(ntcr), x, nan_policy="omit")[0]})
    df = pd.DataFrame(out)
    df["BH_q"] = _bh(df.mannwhitney_p.values)
    tech = pd.DataFrame({"patient": [p["patient"] for p in data], "y": y, "n_cells": n_cells, "n_T": n_t,
                         "n_TCR": ntcr, "TCR_per_RNA_cell": ntcr / np.maximum(n_cells, 1),
                         "TCR_per_T_cell": ntcr / np.maximum(n_t, 1), "T_fraction": n_t / np.maximum(n_cells, 1)})
    return df, tech
