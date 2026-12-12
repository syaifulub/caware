"""SAP amendment version 5 (written 30 November 2026, before any real data were analysed with the coverage-aware
pipeline). Runs the analyses added by the amendment; the frozen analyses stay in run_real_data.py/run_external.py,
whose code fingerprint is unchanged.

  A0  Gatekeeping test for the confirmatory analysis P1 (alpha 0.05, one-sided): per patient, absolute standardized
      change of Gini-Simpson after retaining 25% of TCR observations (seed 120), plug-in vs unbiased (K1);
      Wilcoxon signed-rank test, K1 change smaller. The same test was used in the power analysis (run_design_P1.py).
  A1  Annotation positive control (outcome-free): per patient, log2 ratio of mean expression of lineage markers in
      the expected vs the comparison cell type (CD8A/CD8B: CD8 vs CD4; GZMB/PRF1/NKG7/GNLY: CD8+NK vs CD4;
      CD14/LYZ: Mono vs all others; MS4A1/CD79A: B vs all others), when the gene is on the panel.
      Expected: ratio > 0 in >= 90% of patients.
  A2  Negative-control exposures: technical coverage (log RNA cells, TCR per annotated T cell, TCR per RNA cell)
      tested against the outcome exactly as the biological hypotheses. Interpretive rule: a biological association
      is called "coverage-robust" only if its coverage-adjusted interval excludes zero.
  H5  Published two-factor rule (Maurer et al. 2024): B-cell share >= 0.5% and lymphocyte-to-monocyte ratio >= 1.2;
      meeting >= 1 criterion predicted to raise the probability of long-term response (one-sided Fisher exact test;
      odds ratio with Haldane-corrected Woolf 95% interval). Only if B cells are annotated. Hypothesis-generating;
      the cohort is drawn from ZUMA-1, in which the rule was also examined by the source study, so this is a
      consistency check and not an independent validation.
  S1  Sensitivity of H1-H4: (a) excluding patients with < 500 RNA cells; (b) excluding patients whose repertoire
      coverage is below C* (extrapolated); (c) without coverage adjustment (Mann-Whitney only).
  M8  Parsimonious model: K1+K2 restricted to the TCR (3) and composition (4) blocks (7 parameters), motivated by
      the development sample-size analysis (run_sample_size.py). Nested LOPO and repeated stratified 4-fold;
      estimation only; paired AUROC difference with the full K1+K2 model (stratified bootstrap).

Usage: python run_amendment_v5.py --cells ... --tcr ... --labels ... [--type-map ...] --out results_amend_v5
"""
import argparse
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, mannwhitneyu, wilcoxon, norm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_real_data as R  # noqa: E402
from caware.biology import biological_associations  # noqa: E402
from caware.features import tcr_naive, tcr_depth_invariant, clone_counts, coverage_observed  # noqa: E402
from caware.evaluation import metrics, stratified_bootstrap_ci  # noqa: E402

warnings.filterwarnings("ignore")
MARKERS = {"CD8A": ("CD8", ["CD4"]), "CD8B": ("CD8", ["CD4"]),
           "GZMB": (["CD8", "NK"], ["CD4"]), "PRF1": (["CD8", "NK"], ["CD4"]),
           "NKG7": (["CD8", "NK"], ["CD4"]), "GNLY": (["CD8", "NK"], ["CD4"]),
           "CD14": ("Mono", None), "LYZ": ("Mono", None), "MS4A1": ("B", None), "CD79A": ("B", None)}


def a0_gatekeeper(data, cs, seed=120):
    rng = np.random.default_rng(seed)
    full, sub = [], []
    for p in data:
        cl = np.asarray(p["clonotypes"])
        x = clone_counts(cl)
        full.append(np.r_[tcr_naive(x), tcr_depth_invariant(x, cs)])
        k = max(3, int(round(0.25 * len(cl))))
        xs = clone_counts(cl[rng.choice(len(cl), size=min(k, len(cl)), replace=False)])
        sub.append(np.r_[tcr_naive(xs), tcr_depth_invariant(xs, cs)])
    full, sub = np.array(full), np.array(sub)
    sd = np.nanstd(full, axis=0, ddof=1)
    chg = np.abs(sub - full) / sd
    ok = ~np.isnan(chg[:, 1]) & ~np.isnan(chg[:, 4])
    w = wilcoxon(chg[ok, 1], chg[ok, 4], alternative="greater")
    return {"n": int(ok.sum()), "median_change_plugin": float(np.median(chg[ok, 1])),
            "median_change_K1": float(np.median(chg[ok, 4])), "wilcoxon_p_one_sided": float(w.pvalue),
            "P1_confirmed": bool(w.pvalue < 0.05)}


def a1_annotation(data, genes):
    rows = []
    for g, (pos, neg) in MARKERS.items():
        if g not in genes:
            continue
        j = genes.index(g)
        vals = []
        for p in data:
            ct = np.asarray(p["cell_types"])
            a = np.isin(ct, pos if isinstance(pos, list) else [pos])
            b = np.isin(ct, neg) if neg is not None else ~a
            if a.sum() < 5 or b.sum() < 5:
                continue
            vals.append(np.log2((p["z"][a, j].mean() + 1e-3) / (p["z"][b, j].mean() + 1e-3)))
        if vals:
            v = np.array(vals)
            rows.append({"gene": g, "expected_in": str(pos), "patients": len(v), "median_log2_ratio": float(np.median(v)),
                         "share_expected_direction": float(np.mean(v > 0)), "passes_90pct": bool(np.mean(v > 0) >= 0.9)})
    return pd.DataFrame(rows)


def a2_negative_controls(data):
    y = np.array([p["y"] for p in data])
    rows = []
    for nm, f in (("log RNA cells", lambda p: np.log1p(len(p["z"]))),
                  ("TCR per T cell", lambda p: len(p["clonotypes"]) / max(1, np.sum(np.isin(p["cell_types"], ["CD8", "CD4"])))),
                  ("TCR per RNA cell", lambda p: len(p["clonotypes"]) / max(1, len(p["z"])))):
        x = np.array([f(p) for p in data])
        u = mannwhitneyu(x[y == 1], x[y == 0])
        rows.append({"control": nm, "median_LtR": float(np.median(x[y == 1])), "median_other": float(np.median(x[y == 0])),
                     "AUROC": float(u.statistic / (np.sum(y == 1) * np.sum(y == 0))), "mannwhitney_p": float(u.pvalue)})
    return pd.DataFrame(rows)


def h5_two_factor(data):
    y = np.array([p["y"] for p in data])
    ct = [np.asarray(p["cell_types"]) for p in data]
    if not any(np.any(c == "B") for c in ct):
        return {"status": "not evaluable: B cells not annotated"}
    bshare = np.array([np.mean(c == "B") for c in ct])
    lmr = np.array([np.sum(np.isin(c, ["CD8", "CD4", "NK", "B"])) / max(1, np.sum(c == "Mono")) for c in ct])
    meets = ((bshare >= 0.005) | (lmr >= 1.2)).astype(int)
    tab = np.array([[np.sum((meets == 1) & (y == 1)), np.sum((meets == 1) & (y == 0))],
                    [np.sum((meets == 0) & (y == 1)), np.sum((meets == 0) & (y == 0))]])
    _, p = fisher_exact(tab, alternative="greater")
    t = tab + 0.5
    lor = np.log(t[0, 0] * t[1, 1] / (t[0, 1] * t[1, 0]))
    se = np.sqrt((1 / t).sum())
    return {"table_meets_LtR_other": tab.tolist(), "fisher_p_one_sided": float(p), "OR": float(np.exp(lor)),
            "OR_lo": float(np.exp(lor - 1.96 * se)), "OR_hi": float(np.exp(lor + 1.96 * se)),
            "n_meeting_B_criterion": int(np.sum(bshare >= 0.005)), "n_meeting_LMR_criterion": int(np.sum(lmr >= 1.2))}


def m8_compact(data, fc, G, genes, out, seed, repeats=20):
    orig = R.design

    def design_v5(pats, keys, rep, c_star, fc_, G_, genes_):
        if rep == "k1compact":
            X, V, groups = orig(pats, keys, "k1", c_star, fc_, G_, genes_)
            cols = np.arange(2 * G_, 2 * G_ + 7)
            return X[:, cols], V[:, cols], groups[cols]
        return orig(pats, keys, rep, c_star, fc_, G_, genes_)
    R.design = design_v5
    y = np.array([p["y"] for p in data])
    res, preds = [], {}
    for rep, lab in (("k1", "K1+K2 (full)"), ("k1compact", "K1+K2 compact (TCR+CLR)")):
        p, _ = R.lopo(data, rep, "k2", fc, G, genes, "fold", seed=seed)
        preds[lab] = p
        lo, hi = stratified_bootstrap_ci(y, p, B=2000, seed=seed)
        m = metrics(y, p)
        aucs = []
        for sp in R.rskf_splits(y, 4, repeats, seed):
            pr, _ = R.cv_predict(data, rep, "k2", fc, G, genes, "fold", sp, seed)
            aucs.append(metrics(y, pr)["AUROC"])
        res.append({"model": lab, "LOPO_AUROC": m["AUROC"], "LOPO_lo": lo, "LOPO_hi": hi, "Brier": m["Brier"],
                    "cal_slope": m["cal_slope"], "RSKF_AUROC_mean": float(np.mean(aucs)), "RSKF_AUROC_sd": float(np.std(aucs))})
    R.design = orig
    rng = np.random.default_rng(seed)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    a, b = preds["K1+K2 compact (TCR+CLR)"], preds["K1+K2 (full)"]
    d = []
    for _ in range(2000):
        idx = np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]
        d.append(metrics(y[idx], a[idx])["AUROC"] - metrics(y[idx], b[idx])["AUROC"])
    df = pd.DataFrame(res)
    df.to_csv(os.path.join(out, "M8_compact_model.csv"), index=False)
    return {"AUROC_diff_compact_minus_full": float(metrics(y, a)["AUROC"] - metrics(y, b)["AUROC"]),
            "diff_lo": float(np.percentile(d, 2.5)), "diff_hi": float(np.percentile(d, 97.5))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", required=True)
    ap.add_argument("--tcr", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--type-map")
    ap.add_argument("--out", default="results_amend_v5")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-boot", type=int, default=64)
    ap.add_argument("--repeats", type=int, default=20)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    data, genes, _ = R.load_inputs(a.cells, a.tcr, a.labels, a.type_map)
    G = len(genes)
    cs = R.c_star_of(data)
    summary = {"A0_P1_gatekeeper": a0_gatekeeper(data, cs)}
    a1_annotation(data, genes).to_csv(os.path.join(a.out, "A1_annotation_control.csv"), index=False)
    a2_negative_controls(data).to_csv(os.path.join(a.out, "A2_negative_controls.csv"), index=False)
    summary["H5_two_factor_rule"] = h5_two_factor(data)
    sens = []
    cov = np.array([coverage_observed(clone_counts(p["clonotypes"])) for p in data])
    for nm, keep in (("all", np.ones(len(data), bool)),
                     ("excl <500 cells", np.array([len(p["z"]) >= 500 for p in data])),
                     ("excl coverage < C*", cov >= cs)):
        sub = [p for p, k in zip(data, keep) if k]
        if len(sub) < 10 or len({p["y"] for p in sub}) < 2:
            continue
        df, _ = biological_associations(sub, cs, B=500, seed=a.seed)
        df.insert(0, "subset", nm)
        df.insert(1, "n", len(sub))
        sens.append(df)
    pd.concat(sens).to_csv(os.path.join(a.out, "S1_biology_sensitivity.csv"), index=False)
    fc = R.FeatureCache(a.n_boot, a.seed)
    summary["M8_compact_vs_full"] = m8_compact(data, fc, G, genes, a.out, a.seed, a.repeats)
    json.dump(summary, open(os.path.join(a.out, "amendment_v5_summary.json"), "w"), indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
