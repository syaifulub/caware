"""Amendment v11 (post hoc, exploratory): biological interpretation of the measurement framework.

Implements results_real/amend_v11/AMENDMENT_v11.md exactly (fingerprinted before this script was run).
V11-1 marker reliability (both cohorts, outcome-free); V11-2 phenotype of expanded CD8 clones (development);
V11-3 cross-cohort direction concordance of the RNA markers.
Bootstrap of a 0/1 indicator over cells is drawn as Binomial(n, p)/n, which has exactly the distribution of the
cell bootstrap of that indicator.
"""
import glob
import json
import os

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

DATA = os.environ.get("CAWARE_DATA", "data")
OUT = "results_real/amend_v11"
os.makedirs(OUT, exist_ok=True)
EXH = ["PDCD1", "HAVCR2", "LAG3", "TIGIT", "TOX"]


def bh(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    q = p[o] * len(p) / (np.arange(len(p)) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty_like(q)
    out[o] = np.minimum(q, 1)
    return out


def flags(df):
    m5 = (df.TCF7 > 0) & ((df.CCR7 > 0) | (df.IL7R > 0))
    m6 = (df[EXH] > 0).sum(axis=1) >= 2
    m7 = (df.GZMB > 0) & (df.PRF1 > 0)
    return m5.values, m6.values, m7.values


def gini_simpson_unbiased(counts):
    counts = np.asarray(counts, float)
    n = counts.sum()
    return 1 - (counts * (counts - 1)).sum() / (n * (n - 1))


# ---------------------------------------------------------------- load cohorts
dev = pd.read_csv(f"{DATA}/gse290722_cells.csv.gz")
ext = pd.read_csv(f"{DATA}/ext9/ext9_cells.csv.gz")
dev_lab = pd.read_csv(f"{DATA}/gse290722_labels.csv").set_index("patient").response.eq("LtR").astype(int)
ext_lab = pd.read_csv(f"{DATA}/ext9/ext9_labels_text.csv").set_index("patient").response.eq("LtR").astype(int)

COH = {
    "development": dict(df=dev, cd8="CD8 T Cells", tcells=["CD8 T Cells", "CD4 T Cells", "T regs"],
                        mono="Monocytes", b="B Cells", excl=["Doublets", "Erythrocytes", "Platelets"]),
    "external": dict(df=ext, cd8="CD8", tcells=["CD8", "CD4"], mono="Mono", b="B", excl=["Other"]),
}

# TCR (development): Cell.id -> clonotype_id
tcr = []
for f in sorted(glob.glob(f"{DATA}/raw/*_Leukapheresis_tcr.csv.gz")):
    pat = os.path.basename(f).split("_")[1]
    t = pd.read_csv(f)[["Cell.id", "clonotype_id"]]
    t["patient"] = pat
    tcr.append(t)
tcr = pd.concat(tcr, ignore_index=True)


def patient_markers(name, c):
    """Per patient: (estimate, n_denominator, numerator count) for M1-M3, M5-M7 (+ M8 counts in development)."""
    df = c["df"]
    rows = []
    for pat, g in df.groupby("patient"):
        allc = g[~g.cell_type.isin(c["excl"])]
        tc = g[g.cell_type.isin(c["tcells"])]
        cd8 = g[g.cell_type == c["cd8"]]
        r = dict(patient=pat)
        r["M1_n"], r["M1_k"] = len(tc), int((tc.cell_type == c["cd8"]).sum())
        r["M2_n"], r["M2_k"] = len(allc), int((allc.cell_type == c["mono"]).sum())
        r["M3_n"], r["M3_k"] = len(allc), int((allc.cell_type == c["b"]).sum())
        m5, m6, m7 = flags(cd8) if len(cd8) else (np.zeros(0, bool),) * 3
        for key, fl in zip(["M5", "M6", "M7"], [m5, m6, m7]):
            r[f"{key}_n"], r[f"{key}_k"] = len(cd8), int(fl.sum())
        r["cd8_median_nCount"] = float(cd8.nCount_RNA.median()) if len(cd8) else np.nan
        r["all_cells"] = len(allc)
        rows.append(r)
    out = pd.DataFrame(rows).set_index("patient")
    for key in ["M1", "M2", "M3", "M5", "M6", "M7"]:
        out[key] = out[f"{key}_k"] / out[f"{key}_n"].replace(0, np.nan)
    out["cohort"] = name
    return out


rng_w = np.random.default_rng(11)
B = 200


def within_var(n, k):
    p = k / n
    draws = rng_w.binomial(n, p, size=B) / n
    return draws.var(ddof=1)


# ---------------------------------------------------------------- V11-1 reliability
rel_rows, pat_tables = [], {}
for name, c in COH.items():
    pm = patient_markers(name, c)
    pat_tables[name] = pm
    keys = ["M1", "M2", "M3", "M5", "M6", "M7"]
    share_of_total = {"M1": None, "M2": None, "M3": None}
    # denominators as share of all cells (for conversion of units to total cells)
    den_share = {
        "M1": (pm.M1_n / pm.all_cells).median(),
        "M2": 1.0, "M3": 1.0,
        "M5": (pm.M5_n / pm.all_cells).median(), "M6": (pm.M5_n / pm.all_cells).median(),
        "M7": (pm.M5_n / pm.all_cells).median(),
    }
    est, var, nn = {}, {}, {}
    for key in keys:
        ok = pm[f"{key}_n"] >= 20
        n = pm.loc[ok, f"{key}_n"].values.astype(int)
        k = pm.loc[ok, f"{key}_k"].values.astype(int)
        v = np.array([within_var(a, b) for a, b in zip(n, k)])
        est[key], var[key], nn[key] = k / n, v, n
    if name == "development":
        e8, v8, n8, p8 = [], [], [], []
        for pat, g in tcr.groupby("patient"):
            cnt = g.clonotype_id.value_counts().values
            if cnt.sum() < 20:
                continue
            p = cnt / cnt.sum()
            boots = [gini_simpson_unbiased(rng_w.multinomial(cnt.sum(), p)) for _ in range(B)]
            e8.append(gini_simpson_unbiased(cnt)); v8.append(np.var(boots, ddof=1)); n8.append(cnt.sum()); p8.append(pat)
        est["M8"], var["M8"], nn["M8"] = np.array(e8), np.array(v8), np.array(n8)
        tcr_share = float(np.median(np.array(n8) / pm.all_cells.loc[p8].values))
        den_share["M8"] = tcr_share
    rng_p = np.random.default_rng(12)
    for key in est:
        e, v, n = est[key], var[key], nn[key]

        def rho_of(idx):
            s2 = np.median(n[idx] * v[idx])
            t2 = max(0.0, np.var(e[idx], ddof=1) - np.mean(v[idx]))
            return (t2 / s2 if s2 > 0 else np.nan), t2, s2

        rho, t2, s2 = rho_of(np.arange(len(e)))
        boots = np.array([rho_of(rng_p.integers(0, len(e), len(e)))[0] for _ in range(1000)])
        lam_i = n * rho / (1 + n * rho)
        need = {lv: (lv / ((1 - lv) * rho) if rho > 0 else np.inf) for lv in (0.8, 0.9)}
        rel_rows.append(dict(
            cohort=name, marker=key, patients=len(e), median_estimate=float(np.median(e)),
            median_units=float(np.median(n)), tau2=t2, sigma2=s2, rho=rho,
            rho_lo=float(np.nanquantile(boots, 0.025)), rho_hi=float(np.nanquantile(boots, 0.975)),
            units_lambda80=need[0.8], units_lambda90=need[0.9],
            denominator_share=float(den_share[key]),
            total_cells_lambda80=need[0.8] / den_share[key], total_cells_lambda90=need[0.9] / den_share[key],
            median_lambda=float(np.median(lam_i)), share_patients_lambda80=float(np.mean(lam_i >= 0.8)),
        ))
rel = pd.DataFrame(rel_rows)
rel.to_csv(f"{OUT}/V11_1_reliability.csv", index=False)
pd.concat(pat_tables.values()).to_csv(f"{OUT}/V11_patient_markers.csv")

# ---------------------------------------------------------------- V11-2 expanded clones (development)
cd8 = dev[dev.cell_type == "CD8 T Cells"].merge(tcr, left_on=["patient", "cell_id"], right_on=["patient", "Cell.id"])
m5, m6, m7 = flags(cd8)
cd8 = cd8.assign(M5=m5, M6=m6, M7=m7)
counts = cd8.groupby("patient").size()
elig = counts[counts >= 50].index
m = int(max(50, np.floor(np.quantile(counts[elig].values, 0.05))))
# Deviation (documented in RUN_NOTES): patients with fewer than m CD8 TCR cells cannot be subsampled to m
# without replacement and are excluded from V11-2 (the 5th-percentile rule implies this for ~5% of patients).
below_m = [p for p in elig if counts[p] < m]
elig = [p for p in elig if counts[p] >= m]
rows = []
for pat in elig:
    g = cd8[cd8.patient == pat].reset_index(drop=True)
    acc = []
    for seed in range(1, 51):
        r = np.random.default_rng(seed)
        sub = g.iloc[r.choice(len(g), m, replace=False)]
        size = sub.groupby("clonotype_id").clonotype_id.transform("size")
        ex = (size >= 2).values
        d = dict(E1=ex.mean())
        for key in ["M5", "M6", "M7"]:
            fl = sub[key].values
            d[f"Ex_{key}"] = fl[ex].mean() if ex.any() else np.nan
            d[f"NonEx_{key}"] = fl[~ex].mean() if (~ex).any() else np.nan
        d["Ex_nCount"] = np.median(sub.nCount_RNA.values[ex]) if ex.any() else np.nan
        d["NonEx_nCount"] = np.median(sub.nCount_RNA.values[~ex]) if (~ex).any() else np.nan
        acc.append(d)
    a = pd.DataFrame(acc).mean()
    a["patient"] = pat
    a["cd8_tcr_cells"] = len(g)
    rows.append(a)
ex = pd.DataFrame(rows).set_index("patient")
for key in ["M5", "M6", "M7"]:
    ex[f"Delta_{key}"] = ex[f"Ex_{key}"] - ex[f"NonEx_{key}"]
ex["LtR"] = dev_lab.reindex(ex.index)
ex.to_csv(f"{OUT}/V11_2_expanded_clones.csv")

within = []
for key in ["M5", "M6", "M7"]:
    d = ex[f"Delta_{key}"].dropna()
    w = stats.wilcoxon(d)
    within.append(dict(marker=key, patients=len(d), median_Ex=float(ex[f"Ex_{key}"].median()),
                       median_NonEx=float(ex[f"NonEx_{key}"].median()), median_delta=float(d.median()),
                       share_positive=float((d > 0).mean()), p=float(w.pvalue)))
within = pd.DataFrame(within)
within["q"] = bh(within.p)
nc = ex[["Ex_nCount", "NonEx_nCount"]].dropna()
tech = dict(median_ratio=float((nc.Ex_nCount / nc.NonEx_nCount).median()),
            p=float(stats.wilcoxon(nc.Ex_nCount, nc.NonEx_nCount).pvalue), patients=len(nc))

lab = ex.dropna(subset=["LtR"])
rng_b = np.random.default_rng(13)
outc = []
for key in ["E1", "Ex_M5", "Ex_M6", "Ex_M7"]:
    d = lab[[key, "LtR"]].dropna()
    y, x = d.LtR.values.astype(int), d[key].values
    auc = roc_auc_score(y, x)
    bs = []
    for _ in range(2000):
        i = rng_b.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        bs.append(roc_auc_score(y[i], x[i]))
    p = stats.mannwhitneyu(x[y == 1], x[y == 0], alternative="two-sided").pvalue
    outc.append(dict(metric=key, patients=len(y), LtR=int(y.sum()), median_LtR=float(np.median(x[y == 1])),
                     median_nonLtR=float(np.median(x[y == 0])), auroc=auc,
                     lo=float(np.quantile(bs, 0.025)), hi=float(np.quantile(bs, 0.975)), p=float(p)))
outc = pd.DataFrame(outc)
outc["q"] = bh(outc.p)
within.to_csv(f"{OUT}/V11_2_within_patient.csv", index=False)
outc.to_csv(f"{OUT}/V11_2_outcome.csv", index=False)

# ---------------------------------------------------------------- V11-3 cross-cohort concordance
conc = []
for name, labs in [("development", dev_lab), ("external", ext_lab)]:
    pm = pat_tables[name]
    for key in ["M1", "M2", "M3", "M5", "M6", "M7"]:
        d = pm[[key]].join(labs.rename("LtR"), how="inner").dropna()
        d = d[pm.loc[d.index, f"{key}_n"] >= 20]
        y, x = d.LtR.values, d[key].values
        conc.append(dict(cohort=name, marker=key, patients=len(y), auroc=roc_auc_score(y, x),
                         p=float(stats.mannwhitneyu(x[y == 1], x[y == 0], alternative="two-sided").pvalue)))
conc = pd.DataFrame(conc)
wide = conc.pivot(index="marker", columns="cohort", values="auroc")
agree = int(((wide.development - 0.5) * (wide.external - 0.5) > 0).sum())
rs = stats.spearmanr(wide.development, wide.external)
conc.to_csv(f"{OUT}/V11_3_concordance.csv", index=False)

summary = dict(
    m_subsample=m, eligible_patients=int(len(elig)), excluded_below_m=below_m, under_50=[p for p in counts.index if counts[p] < 50], labelled_eligible=int(lab.LtR.notna().sum()),
    technical_nCount=tech, sign_agreement=f"{agree}/6", spearman_rho=float(rs.statistic), spearman_p=float(rs.pvalue),
)
json.dump(summary, open(f"{OUT}/V11_summary.json", "w"), indent=2)
pd.set_option("display.width", 220)
print(rel.round(4).to_string())
print(within.round(4).to_string()); print(tech)
print(outc.round(4).to_string())
print(conc.round(3).to_string()); print(summary)
