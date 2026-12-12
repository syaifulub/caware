"""Amendment v12 (post hoc): calibration uncertainty, prediction stability, leakage check, P1 effect size.

Implements results_real/amend_v12/AMENDMENT_v12.md (fingerprinted before this script was written).
"""
import glob
import json
import os
import re
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_real_data as R  # noqa: E402
from run_sim_clinical import citl  # noqa: E402
from caware.features import clone_counts, tcr_naive, tcr_depth_invariant  # noqa: E402

warnings.filterwarnings("ignore")
D = os.environ.get("CAWARE_DATA", "data")
OUT = "results_real/amend_v12"
os.makedirs(OUT, exist_ok=True)


def slope(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    lp = np.log(p / (1 - p)).reshape(-1, 1)
    m = LogisticRegression(penalty=None, max_iter=1000).fit(lp, y)
    return float(m.coef_[0][0])


def calib_block(y, pn, pk, label, B=2000, seed=21):
    y = np.asarray(y, int)
    rng = np.random.default_rng(seed)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]

    def stats(idx):
        yy = y[idx]
        out = {}
        for nm, p in (("naive", pn), ("k1k2", pk)):
            pp = p[idx]
            out[f"{nm}_slope"] = slope(yy, pp)
            out[f"{nm}_citl"] = citl(yy, pp)
            out[f"{nm}_brier"] = float(np.mean((pp - yy) ** 2))
        out["d_slope"] = out["k1k2_slope"] - out["naive_slope"]
        out["d_abs_slope_minus1"] = abs(out["k1k2_slope"] - 1) - abs(out["naive_slope"] - 1)
        out["d_brier"] = out["k1k2_brier"] - out["naive_brier"]
        return out

    point = stats(np.arange(len(y)))
    boots, dropped = [], 0
    for _ in range(B):
        idx = np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]
        try:
            s = stats(idx)
        except Exception:
            dropped += 1
            continue
        if any(abs(s[k]) > 50 for k in ("naive_slope", "k1k2_slope")):  # separation: slope diverges
            dropped += 1
            continue
        boots.append(s)
    bdf = pd.DataFrame(boots)
    rows = []
    for k, v in point.items():
        rows.append(dict(cohort=label, metric=k, estimate=v, lo=float(bdf[k].quantile(0.025)),
                         hi=float(bdf[k].quantile(0.975)), B_used=len(bdf), B_dropped=dropped))
    return rows


# ---------------------------------------------------------------- V12-1
oof = pd.read_csv("results_real/full/oof_predictions.csv")
ext = pd.read_csv("results_real/amend_v9/v9_external_predictions.csv")
rows = calib_block(oof.y.values, oof["naive_plain(V3E-like)"].values, oof["k1_k2(proposed)"].values, "development")
rows += calib_block(ext.y.values, ext["naive plain"].values, ext["k1 k2"].values, "GSE267097")
v1 = pd.DataFrame(rows)
v1.to_csv(f"{OUT}/V12_1_calibration_uncertainty.csv", index=False)

# ---------------------------------------------------------------- V12-3
null = pd.read_csv("results_real/full/permutation_null.csv").perm_auroc.values
v3 = dict(n=len(null), mean=float(null.mean()), lo=float(np.quantile(null, 0.025)), hi=float(np.quantile(null, 0.975)))

# ---------------------------------------------------------------- V12-4
data, genes, _ = R.load_inputs(f"{D}/gse290722_cells.csv.gz", f"{D}/gse290722_tcr.csv.gz",
                               f"{D}/gse290722_labels.csv", f"{D}/gse290722_types.json")
cs = R.c_star_of(data)


def p1_changes(pats, cs, seed=120):
    """Per-patient |change| of plug-in and unbiased Gini-Simpson (as run_amendment_v5.a0_gatekeeper)."""
    rng = np.random.default_rng(seed)
    full, sub = [], []
    for p in pats:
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
    return chg[ok, 1], chg[ok, 4]


def hodges_lehmann(d):
    w = (d[:, None] + d[None, :]) / 2
    return float(np.median(w[np.triu_indices(len(d))]))


def hl_ci(d, B=5000, seed=23):
    rng = np.random.default_rng(seed)
    bs = [hodges_lehmann(d[rng.integers(0, len(d), len(d))]) for _ in range(B)]
    return float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))


v4 = {}
a_, b_ = p1_changes(data, cs)
v5 = json.load(open("results_real/amend_v5/amendment_v5_summary.json"))
d = a_ - b_
assert abs(float(np.median(a_)) - v5["A0_P1_gatekeeper"]["median_change_plugin"]) < 1e-9, "development P1 not reproduced"
v4["development"] = dict(n=len(d), median_plugin=float(np.median(a_)), median_K1=float(np.median(b_)),
                         HL=hodges_lehmann(d), ci=hl_ci(d))
reps = {}
for f in sorted(glob.glob(f"{D}/ext_raw_tcr/*_tcr.txt.gz")):
    pat, tp = re.search(r"_(CAR\d+)_([^_]+)_tcr", f).groups()
    t = pd.read_csv(f, sep=r"\s+", quotechar='"', compression="gzip")
    ok = (t.is_cell.astype(str) == "True") & (t.high_confidence.astype(str) == "True") & (t.productive.astype(str) == "True")
    cl = t[ok & t.raw_clonotype_id.notna()].drop_duplicates("barcode").raw_clonotype_id.astype(str).values
    reps.setdefault(pat, []).append((len(cl), tp, cl))
order = {"baseline": 0, "IP": 1, "D7": 2, "D14": 3}
chosen = []
for pat, lst in reps.items():
    n, tp, cl = sorted(lst, key=lambda r: (-r[0], order.get(r[1], 9)))[0]
    chosen.append(dict(patient=pat, clonotypes=cl, n=n))
rep = [c for c in sorted(chosen, key=lambda c: c["patient"]) if c["n"] >= 50]
a2, b2 = p1_changes(rep, cs)
d2 = a2 - b2
v4["replication"] = dict(n=len(d2), median_plugin=float(np.median(a2)), median_K1=float(np.median(b2)),
                         HL=hodges_lehmann(d2), ci=hl_ci(d2))
v10 = json.load(open("results_real/amend_v10/V10_summary.json"))["V10_1"]["replication"]
assert abs(v4["replication"]["median_plugin"] - v10["median_change_plugin"]) < 1e-9, "replication P1 not reproduced"

# ---------------------------------------------------------------- V12-2
G = len(genes)
y = np.array([p["y"] for p in data])
fc = R.FeatureCache(64, 0)
allidx = np.arange(len(data))
orig = {}
for name, rep_, est in (("naive", "naive", "plain"), ("k1k2", "k1", "k2")):
    p, _ = R.cv_predict(data, rep_, est, fc, G, genes, "fold", [(allidx, allidx)], seed=0)
    orig[name] = p
rng = np.random.default_rng(22)
pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
boot = {"naive": [], "k1k2": []}
for b in range(200):
    tr = np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]
    for name, rep_, est in (("naive", "naive", "plain"), ("k1k2", "k1", "k2")):
        p, _ = R.cv_predict(data, rep_, est, fc, G, genes, "fold", [(tr, allidx)], seed=0)
        boot[name].append(p)
    if b % 20 == 0:
        print("stability", b, flush=True)
v2 = {}
for name in boot:
    P = np.array(boot[name])
    mad = np.abs(P - orig[name][None]).mean(0)
    width = np.quantile(P, 0.975, axis=0) - np.quantile(P, 0.025, axis=0)
    v2[name] = dict(MAPE=float(mad.mean()), MAPE_max=float(mad.max()), median_range_width=float(np.median(width)))
    pd.DataFrame(P.T, index=[p["patient"] for p in data]).to_csv(f"{OUT}/V12_2_bootstrap_predictions_{name}.csv")

summary = dict(V12_2_stability=v2, V12_3_permutation_null=v3, V12_4_P1_effect=v4,
               V12_1_rows=len(v1))
json.dump(summary, open(f"{OUT}/V12_summary.json", "w"), indent=2)
pd.set_option("display.width", 200)
print(v1.round(3).to_string())
print(json.dumps(summary, indent=1))
