"""Amendment v8 (post hoc), real-data parts: V8-2 variance at 17% TCR, V8-3 precision of E3, V8-4 covariate-shift
check, V8-5 annotation sensitivity. Usage: see README (paths as for run_external_v7.py plus --markers, --ext-raw)."""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_real_data as R  # noqa: E402
from run_qc import load_unlabelled  # noqa: E402
from run_real_tcr_extras import NAMES, tcr_feat  # noqa: E402
from caware.features import clone_counts  # noqa: E402
from caware.evaluation import metrics, subsample_patient  # noqa: E402
from caware.models import PatientClassifier  # noqa: E402

ap = argparse.ArgumentParser()
for k in ("dev-cells", "dev-tcr", "dev-labels", "dev-type-map", "ext-cells", "ext-tcr", "ext-type-map", "markers", "ext-raw", "out"):
    ap.add_argument(f"--{k}", required=True)
ap.add_argument("--only", default="2345")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
dev, genes, _ = R.load_inputs(a.dev_cells, a.dev_tcr, a.dev_labels, a.dev_type_map)
G, n = len(genes), len(dev)
y = np.array([p["y"] for p in dev])
info = json.load(open("results_real/amend_v7/E_info.json"))
fR, fT = info["f_R"], info["f_T"]
out = {}


def run_shift(data, conds, fc):
    """Nested LOPO with fold-specific C*; returns predictions {(model, cond): p}."""
    P = {}
    for i in range(n):
        tr = [j for j in range(n) if j != i]
        c = R.c_star_of([data[j] for j in tr])
        fits = {}
        for rep in ("naive", "k1"):
            X, V, groups = R.design([data[j] for j in tr], [data[j]["patient"] for j in tr], rep, c, fc, G, genes)
            fits[(rep, "plain")] = PatientClassifier(groups, "plain", seed=0).fit(X, y[tr], V)
            if rep == "k1":
                fits[(rep, "k2")] = PatientClassifier(groups, "k2", seed=0).fit(X, y[tr], V)
        for name, (fr, ft, s) in conds.items():
            test, key = data[i], data[i]["patient"]
            if s is not None:
                z, ct, cl = subsample_patient(test["z"], test["cell_types"], test["clonotypes"], fr, ft, rng=s + i)
                # cache keys as in E3 (run_external_v7.py) and P5 (run_real_data.cv_predict), so that the bootstrap
                # seeds, and hence the K2 predictions, reproduce those analyses exactly
                tag = "ext" if name.startswith("ext") else f"f{fr}"
                test, key = dict(test, z=z, cell_types=ct, clonotypes=cl), f"{key}|{tag}|s{s}"
            for (rep, est), clf in fits.items():
                Xt, Vt, _ = R.design([test], [key], rep, c, fc, G, genes)
                P.setdefault((f"{rep} {est}", name), np.full(n, np.nan))[i] = clf.predict(Xt, Vt if est != "plain" else None)[0][0]
    return P


def slope(yy, p):
    return metrics(yy, p)["cal_slope"]


CONDS = {"full": (1.0, 1.0, None)}
for s in (120, 221, 322):
    CONDS[f"ext s{s}"] = (fR, fT, s)
    CONDS[f"p25 s{s}"] = (0.25, 0.25, s)

if "3" in a.only:  # V8-3
    t0 = time.time()
    P = run_shift(dev, CONDS, R.FeatureCache(64, 0))
    pd.DataFrame({f"{m}|{c}": p for (m, c), p in P.items()}).assign(patient=[p["patient"] for p in dev], y=y).to_csv(
        os.path.join(a.out, "V8_3_predictions.csv"), index=False)
    rng = np.random.default_rng(2026)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    rows = []
    for m in ("naive plain", "k1 plain", "k1 k2"):
        for tag in ("ext", "p25"):
            names = [c for c in CONDS if c.startswith(tag)]
            est = slope(y, P[(m, "full")]) - np.mean([slope(y, P[(m, c)]) for c in names])
            bs = []
            for _ in range(2000):
                idx = np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]
                try:
                    bs.append(slope(y[idx], P[(m, "full")][idx]) - np.mean([slope(y[idx], P[(m, c)][idx]) for c in names]))
                except Exception:
                    pass
            bs = np.array(bs)
            bs = bs[np.isfinite(bs)]
            rows.append(dict(model=m, shift=tag, slope_full=slope(y, P[(m, "full")]),
                             slope_shift=np.mean([slope(y, P[(m, c)]) for c in names]), drop=est,
                             lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5), n_boot=len(bs)))
    V3 = pd.DataFrame(rows)
    V3.to_csv(os.path.join(a.out, "V8_3_slope_drop_ci.csv"), index=False)
    print(V3.round(3).to_string(), f"({time.time() - t0:.0f}s)", flush=True)

if "4" in a.only:  # V8-4 covariate-shift check
    ext, _ = load_unlabelled(a.ext_cells, a.ext_tcr, a.ext_type_map)
    ext = [p for p in ext if len(p["clonotypes"])]
    cs = R.c_star_of(dev)
    fc = R.FeatureCache(64, 0)
    X, _, _ = R.design(dev, [p["patient"] for p in dev], "k1", cs, fc, G, genes)
    Xe, _, _ = R.design(ext, [p["patient"] for p in ext], "k1", cs, fc, G, genes)
    loo = []
    for i in range(n):
        o = np.delete(X, i, 0)
        loo.append(np.nanmax(np.abs((X[i] - np.nanmean(o, 0)) / np.nanstd(o, 0, ddof=1))))
    thr = float(np.max(loo))
    ze = np.abs((Xe - np.nanmean(X, 0)) / np.nanstd(X, 0, ddof=1))
    V4 = pd.DataFrame(dict(sample=[p["patient"] for p in ext], max_abs_z=np.nanmax(ze, 1), n_z_gt3=(ze > 3).sum(1),
                           threshold=thr, flagged=np.nanmax(ze, 1) > thr))
    V4.to_csv(os.path.join(a.out, "V8_4_covariate_shift.csv"), index=False)
    out["V8_4_dev_loo_max_abs_z"] = dict(median=float(np.median(loo)), max=thr, values=[float(v) for v in loo])
    V4["dev_loo_pct_below"] = [100 * np.mean(np.array(loo) < v) for v in V4.max_abs_z]
    V4.to_csv(os.path.join(a.out, "V8_4_covariate_shift.csv"), index=False)
    print(V4.round(2).to_string(), out["V8_4_dev_loo_max_abs_z"], flush=True)

if "5" in a.only:  # V8-5 annotation sensitivity
    t0 = time.time()
    rows = []
    for p in dev:
        f = os.path.join(a.markers, f"{p['patient']}_annot.csv.gz")
        an = pd.read_csv(f).set_index("cell_id").cell_type
        rows.append(an)
    an = pd.concat(rows)
    cells = pd.read_csv(a.dev_cells)
    cells["cell_type"] = cells.cell_id.map(an).fillna("Other")
    an = an.replace({"Othe": "Other"})  # annotate_markers.py truncates 'Other' to 'Othe' (numpy <U4); same meaning
    cells["cell_type"] = cells.cell_id.map(an).fillna("Other")
    labelled = set(pd.read_csv(a.dev_labels).patient)
    match = float(cells[cells.patient.isin(labelled)].cell_id.isin(an.index).mean())
    alt = os.path.join(a.out, "_dev_cells_marker_annot.csv.gz")
    cells.to_csv(alt, index=False)
    tm = os.path.join(a.out, "_identity_types.json")
    json.dump({k: k for k in ("CD8", "CD4", "NK", "Mono", "B")}, open(tm, "w"))
    dev2, _, _ = R.load_inputs(alt, a.dev_tcr, a.dev_labels, tm)
    P = run_shift(dev2, {k: v for k, v in CONDS.items() if not k.startswith("p25")}, R.FeatureCache(64, 0))
    rows = []
    for m in ("naive plain", "k1 plain", "k1 k2"):
        mf = metrics(y, P[(m, "full")])
        se = [metrics(y, P[(m, c)])["cal_slope"] for c in CONDS if c.startswith("ext")]
        rows.append(dict(model=m, AUROC_full=mf["AUROC"], slope_full=mf["cal_slope"], slope_ext=np.mean(se),
                         rel_slope_ext=np.mean(se) / mf["cal_slope"]))
    V5 = pd.DataFrame(rows)
    V5.to_csv(os.path.join(a.out, "V8_5_annotation_sensitivity.csv"), index=False)
    out["V8_5_cell_id_match"] = match
    # agreement of the two annotations on development cells
    orig = pd.read_csv(a.dev_cells, usecols=["patient", "cell_id", "cell_type"])
    orig = orig[orig.patient.isin(labelled)].set_index("cell_id").cell_type
    tmap = json.load(open(a.dev_type_map))
    o = orig.map(lambda v: tmap.get(v, "Other"))
    o = o.where(o.isin(["CD8", "CD4", "NK", "Mono", "B"]), "Other")
    out["V8_5_dev_annotation_agreement"] = float((o.values == cells.set_index("cell_id").cell_type.reindex(o.index).values).mean())
    t_o = o.isin(["CD8", "CD4"]).values
    t_m = cells.set_index("cell_id").cell_type.reindex(o.index).isin(["CD8", "CD4"]).values
    out["V8_5_dev_Tcell_agreement"] = float((t_o == t_m).mean())
    # external CD3 agreement with a mixture threshold
    ext_cells = pd.read_csv(a.ext_cells)
    agr = {}
    for pf in sorted(glob.glob(os.path.join(a.ext_raw, "*_baseline_protein.txt.gz"))):
        pat = os.path.basename(pf).split("_")[1]
        pr = pd.read_csv(pf, sep=r"\s+", index_col=0, quotechar='"', compression="gzip")
        ce = ext_cells[ext_cells.patient == pat]
        v = np.log1p(pr.loc["CD3_CITEseq"].reindex(ce.cell_id).to_numpy(float))[:, None]
        gm = GaussianMixture(2, random_state=0).fit(v)
        posc = gm.predict(v) == int(np.argmax(gm.means_.ravel()))
        agr[pat] = float(np.mean(posc == ce.cell_type.isin(["CD8", "CD4"]).to_numpy()))
    out["V8_5_ext_CD3_agreement_mixture"] = agr
    print(V5.round(3).to_string(), out, f"({time.time() - t0:.0f}s)", flush=True)

if "2" in a.only:  # V8-2 variance at 17% TCR
    rng = np.random.default_rng(17)
    cs = R.c_star_of(dev)
    rows = []
    for p in dev:
        x = clone_counts(p["clonotypes"])
        N = int(x.sum())
        if N < 100:
            continue
        prob = x / N
        m = max(25, int(round(fT * N)))
        for kind in ("naive", "k1"):
            truth = []
            for _ in range(200):
                s = rng.multinomial(m, prob)
                truth.append(tcr_feat(np.repeat(np.arange(len(s)), s).astype(str), kind, cs, 2, int(rng.integers(1e9)))[0])
            tv = np.nanvar(np.array(truth), 0, ddof=1)
            bv = []
            for _ in range(10):
                s = rng.multinomial(m, prob)
                bv.append(tcr_feat(np.repeat(np.arange(len(s)), s).astype(str), kind, cs, 64, int(rng.integers(1e9)))[1])
            bv = np.nanmean(np.array(bv), 0)
            for j, nm in enumerate(NAMES[kind]):
                rows.append(dict(patient=p["patient"], n_TCR=N, m=m, descriptor=nm, true_var=tv[j], boot_var=bv[j],
                                 ratio=bv[j] / tv[j] if tv[j] > 0 else np.nan))
    V2 = pd.DataFrame(rows)
    V2.to_csv(os.path.join(a.out, "V8_2_variance_17pct.csv"), index=False)
    sm = V2.groupby("descriptor").ratio.agg(["median", lambda s: s.quantile(.25), lambda s: s.quantile(.75), "count"])
    sm.columns = ["median", "q25", "q75", "patients"]
    out["V8_2"] = sm.reset_index().to_dict(orient="records")
    print(sm.round(3).to_string(), flush=True)

prev = os.path.join(a.out, "V8_summary.json")
if os.path.exists(prev):
    out = {**json.load(open(prev)), **out}
json.dump(out, open(prev, "w"), indent=2, default=float)
