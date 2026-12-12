"""Two analyses on the real GSE290722 repertoires that need no cell annotation.

(1) Bootstrap-variance calibration (outcome-free; added after the analysis plan, reported as supplementary).
    Each patient's observed repertoire serves as a parent population (clone frequencies). For sample sizes m equal to
    the patient's TCR count ("own depth") and to 25% of it, the true sampling variance of each descriptor is the
    variance over R independent multinomial samples of size m from the parent; the K2 bootstrap variance (B = 64,
    hybrid for K1, observation bootstrap for plug-in descriptors, as frozen in caware/features.py) is averaged over
    K independent samples. Reported: median ratio bootstrap/true over patients with >= 100 TCRs.

(2) Exploratory TCR-only models (not pre-specified). Plug-in descriptors (plain), K1 descriptors (plain) and K1+K2,
    nested LOPO and repeated stratified fourfold (20 x 4); coverage shift: held-out repertoires subsampled to 25% and
    10% (three seeds) with features recomputed, AUROC and calibration slope, and the label-free predicted relative
    slope (Section 2.5).
Usage: python run_real_tcr_extras.py --raw GSE290722_RAW/ --labels results_real/labels_P1_P29.csv --out results_real
"""
import argparse, glob, json, os, re, sys, warnings
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from caware.features import patient_features, coverage_observed, clone_counts  # noqa: E402
from caware.models import PatientClassifier  # noqa: E402
from caware.evaluation import metrics, stratified_bootstrap_ci  # noqa: E402
from caware import theory as T  # noqa: E402
warnings.filterwarnings("ignore")
NAMES = {"naive": ["evenness (plug-in)", "Gini-Simpson (plug-in)", "top-clone fraction (plug-in)"],
         "k1": ["Shannon at C* (K1)", "Gini-Simpson unbiased (K1)", "dominance q=3 (K1)"]}


def tcr_feat(cl, kind, c_star, n_boot, seed):
    v, var = patient_features(np.zeros((1, 1)), np.array(["Other"]), np.asarray(cl), kind, c_star=c_star,
                              n_boot=n_boot, rng=seed)
    return v[2:5], var[2:5]


def c_star_of(cls):
    return float(np.percentile([coverage_observed(clone_counts(c)) for c in cls], 5))


def variance_check(pats, c_star, R, K, n_boot, seed=0):
    rows = []
    rng = np.random.default_rng(seed)
    for p in pats:
        x = clone_counts(p["clonotypes"])
        n = int(x.sum())
        if n < 100:
            continue
        prob = x / n
        for lab, m in (("own depth", n), ("25%", max(25, int(round(0.25 * n))))):
            for kind in ("naive", "k1"):
                truth = []
                for _ in range(R):
                    s = rng.multinomial(m, prob)
                    cl = np.repeat(np.arange(len(s)), s).astype(str)
                    truth.append(tcr_feat(cl, kind, c_star, 2, int(rng.integers(1e9)))[0])
                tv = np.nanvar(np.array(truth), axis=0, ddof=1)
                bv = []
                for _ in range(K):
                    s = rng.multinomial(m, prob)
                    cl = np.repeat(np.arange(len(s)), s).astype(str)
                    bv.append(tcr_feat(cl, kind, c_star, n_boot, int(rng.integers(1e9)))[1])
                bv = np.nanmean(np.array(bv), axis=0)
                for j, nm in enumerate(NAMES[kind]):
                    rows.append({"patient": p["patient"], "n_TCR": n, "depth": lab, "m": m, "descriptor": nm,
                                 "true_var": tv[j], "boot_var": bv[j], "ratio": bv[j] / tv[j] if tv[j] > 0 else np.nan})
    return pd.DataFrame(rows)


def subsample(cl, f, seed):
    rng = np.random.default_rng(seed)
    k = max(2, int(round(f * len(cl)))) if len(cl) >= 2 else len(cl)
    return np.asarray(cl)[rng.choice(len(cl), size=min(k, len(cl)), replace=False)]


def tcr_models(pats, n_boot, repeats, seed=0):
    y = np.array([p["y"] for p in pats])
    cache = {}

    def feats(i, kind, cs, f=1.0, sd=0):
        key = (i, kind, round(cs, 8), f, sd)
        if key not in cache:
            cl = pats[i]["clonotypes"] if f == 1.0 else subsample(pats[i]["clonotypes"], f, 1000 * sd + i)
            cache[key] = tcr_feat(cl, kind, cs, n_boot, 7 + i + 100 * sd)
        return cache[key]

    def fit_predict(tr, te, kind, meth, f=1.0, sd=0):
        cs = c_star_of([pats[j]["clonotypes"] for j in tr])
        Xtr = np.array([feats(j, kind, cs)[0] for j in tr]); Vtr = np.array([feats(j, kind, cs)[1] for j in tr])
        Xte = np.array([feats(j, kind, cs, f, sd)[0] for j in te]); Vte = np.array([feats(j, kind, cs, f, sd)[1] for j in te])
        clf = PatientClassifier(np.zeros(3, int), method=meth, seed=seed).fit(Xtr, y[tr], Vtr)
        p, _ = clf.predict(Xte, Vte if meth != "plain" else None)
        eta = clf.intercept_ + clf.pre.transform(Xte) @ clf.coef_
        return p, eta

    specs = (("naive", "plain", "Plug-in TCR (plain)"), ("k1", "plain", "K1 TCR (plain)"), ("k1", "k2", "K1+K2 TCR"))
    n = len(pats)
    lopo = [(np.array([j for j in range(n) if j != i]), np.array([i])) for i in range(n)]
    rows, preds = [], {}
    for kind, meth, lab in specs:
        for f in (1.0, 0.25, 0.1):
            for sd in ((0,) if f == 1.0 else (0, 1, 2)):
                p = np.full(n, np.nan); eta = np.full(n, np.nan)
                for tr, te in lopo:
                    p[te], eta[te] = fit_predict(tr, te, kind, meth, f, sd)
                m = metrics(y, p)
                rows.append({"model": lab, "fraction": f, "seed": sd, "AUROC": m["AUROC"], "Brier": m["Brier"],
                             "cal_slope": m["cal_slope"]})
                preds[(lab, f, sd)] = (p, eta)
    res = pd.DataFrame(rows).groupby(["model", "fraction"]).mean(numeric_only=True).drop(columns="seed").reset_index()
    from scipy.stats import spearmanr
    logn = np.log1p([len(p["clonotypes"]) for p in pats])
    res["spearman_pred_logTCR_full"] = res.model.map({lab: spearmanr(preds[(lab, 1.0, 0)][0], logn)[0] for _, _, lab in specs})
    ci = {}
    for kind, meth, lab in specs:
        lo, hi = stratified_bootstrap_ci(y, preds[(lab, 1.0, 0)][0], B=10000, seed=0)
        ci[lab] = (float(lo), float(hi))
    # label-free predicted relative slope (valid only if the K1+K2 reference model is informative) of the plain models at 25%/10% (K1+K2 logits as reference)
    lf = []
    for f in (0.25, 0.1):
        for lab_plain, kind in (("Plug-in TCR (plain)", "naive"), ("K1 TCR (plain)", "k1")):
            g = []
            for sd in (0, 1, 2):
                eta_full = preds[(lab_plain, 1.0, 0)][1]
                eta_f = preds[(lab_plain, f, sd)][1]
                pk_full = preds[("K1+K2 TCR", 1.0, 0)][0]
                pk_f = preds[("K1+K2 TCR", f, sd)][0]
                s_full = T.predicted_slope_from_model(eta_full, np.log(pk_full / (1 - pk_full)))
                s_f = T.predicted_slope_from_model(eta_f, np.log(pk_f / (1 - pk_f)))
                g.append(s_f / s_full)
            lf.append({"model": lab_plain, "fraction": f, "predicted_relative_slope": float(np.mean(g))})
    # repeated stratified fourfold at full coverage
    from sklearn.model_selection import StratifiedKFold
    rsk = {}
    for kind, meth, lab in specs:
        a = []
        for r in range(repeats):
            p = np.full(n, np.nan)
            for tr, te in StratifiedKFold(4, shuffle=True, random_state=r).split(np.zeros(n), y):
                p[te], _ = fit_predict(tr, te, kind, meth)
            a.append(metrics(y, p)["AUROC"])
        rsk[lab] = (float(np.mean(a)), float(np.std(a)))
    return res, ci, pd.DataFrame(lf), rsk


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out", default="results_real")
    ap.add_argument("--R", type=int, default=300)
    ap.add_argument("--K", type=int, default=20)
    ap.add_argument("--n-boot", type=int, default=64)
    ap.add_argument("--repeats", type=int, default=20)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    pid = lambda s: int(re.search(r"_P(\d+)_", s).group(1))
    lab = pd.read_csv(a.labels).set_index("patient").response
    pats = []
    for f in sorted(glob.glob(os.path.join(a.raw, "*_Leukapheresis_tcr.csv.gz")), key=pid):
        p = f"P{pid(f)}"
        if p in lab.index:
            pats.append({"patient": p, "y": int(lab[p] == "LtR"),
                         "clonotypes": pd.read_csv(f).clonotype_id.dropna().astype(str).to_numpy()})
    cs = c_star_of([p["clonotypes"] for p in pats])
    vc = variance_check(pats, cs, a.R, a.K, a.n_boot)
    vc.to_csv(os.path.join(a.out, "real_bootstrap_variance_check.csv"), index=False)
    summ = vc.groupby(["descriptor", "depth"]).ratio.agg(["median", lambda s: s.quantile(0.25), lambda s: s.quantile(0.75), "count"])
    summ.columns = ["median_ratio", "q25", "q75", "patients"]
    print(summ.round(3).to_string())
    res, ci, lf, rsk = tcr_models(pats, a.n_boot, a.repeats)
    res.to_csv(os.path.join(a.out, "real_tcr_only_models.csv"), index=False)
    lf.to_csv(os.path.join(a.out, "real_tcr_only_labelfree.csv"), index=False)
    out = {"C_star": cs, "variance_check": summ.reset_index().to_dict(orient="records"),
           "LOPO_CI95": ci, "RSKF": rsk}
    json.dump(out, open(os.path.join(a.out, "real_tcr_extras_summary.json"), "w"), indent=2, default=float)
    print(res.round(3).to_string()); print(lf.round(3).to_string()); print(ci); print(rsk)


if __name__ == "__main__":
    main()
