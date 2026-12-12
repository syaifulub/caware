"""Cell-level generative model for the simulation study.

Calibrated to the coverage statistics reported in the manuscript (Table 1): median 3,939 RNA cells
(IQR 2,702-7,219) with a small low-yield subgroup (<200 cells, cf. P12/P13), TCR/RNA ratio ~0.39-0.55,
CD8 share ~0.26. Cells and repertoires are synthetic; no GSE290722 measurements are used.

Latent biology per patient:
  a   : CD8-abundance latent (shifts CD8 share of the logistic-normal composition)
  zeta: CD8 activation latent (scales cytotoxic/inhibitory marker expression in CD8 cells)
  kap : repertoire clonality latent (Zipf exponent of the clonotype population)
Outcome:
  'signal': logit P(y=1) = b0 + 0.9 a + 0.6 zeta + 0.6 kap   (prevalence ~ 1/3)
  'null'  : y ~ Bernoulli(1/3), independent of biology
Measurement:
  N_cells ~ 0.92 LogNormal(ln 3900, 0.73) + 0.08 LogNormal(ln 250, 0.5)
  n_TCR   ~ Binomial(N_cells, rho), rho ~ Beta(mean mu_rho, concentration 12)
  depth confounding: mu_rho = 0.39 (y=0) vs 0.55 (y=1), as in Table 1; otherwise 0.47
"""
from __future__ import annotations

import numpy as np

TYPES = np.array(["CD8", "CD4", "NK", "Mono", "Other"])
BASE_LOGIT = np.log(np.array([0.25, 0.30, 0.10, 0.15, 0.20]))
# relative expression per 10^4 UMIs: rows = types, cols = 6 marker genes
GENES = ["CD8A", "CD3D", "GZMB", "PRF1", "TCF7", "PDCD1"]
Q = np.array([
    [20.0, 30.0, 10.0, 8.0, 6.0, 2.0],   # CD8
    [0.5, 30.0, 2.0, 2.0, 8.0, 2.0],     # CD4
    [1.0, 2.0, 25.0, 20.0, 0.5, 0.5],    # NK
    [0.5, 0.5, 0.5, 0.5, 0.5, 0.5],      # Mono
    [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],      # Other
])
K_POP = 30000
B0 = -1.05  # gives prevalence close to 1/3 under the signal model


def draw_latents(rng, n):
    return {"a": rng.standard_normal(n), "zeta": rng.standard_normal(n), "kap": rng.standard_normal(n)}


def draw_labels(rng, lat, scenario):
    n = len(lat["a"])
    if scenario == "null":
        return (rng.random(n) < 1 / 3).astype(int)
    eta = B0 + 0.9 * lat["a"] + 0.6 * lat["zeta"] + 0.6 * lat["kap"]
    return (rng.random(n) < 1 / (1 + np.exp(-eta))).astype(int)


def simulate_patient(rng, a, zeta, kap, y, confounded):
    # composition
    logit = BASE_LOGIT + rng.normal(0, 0.4, 5)
    logit[0] += 0.7 * a
    pi = np.exp(logit) / np.exp(logit).sum()
    # depth
    if rng.random() < 0.08:
        n_cells = int(max(30, rng.lognormal(np.log(250), 0.5)))
    else:
        n_cells = int(max(30, rng.lognormal(np.log(3900), 0.73)))
    mu_rho = (0.55 if y == 1 else 0.39) if confounded else 0.47
    rho = rng.beta(mu_rho * 12, (1 - mu_rho) * 12)
    types = rng.choice(5, size=n_cells, p=pi)
    # expression
    q = Q.copy()
    q[0, 2] *= np.exp(0.4 * zeta)
    q[0, 3] *= np.exp(0.4 * zeta)
    q[0, 5] *= np.exp(0.3 * zeta)
    q[0, 4] *= np.exp(-0.3 * zeta)
    q *= np.exp(rng.normal(0, 0.15, q.shape))
    L = rng.lognormal(np.log(2500), 0.5, n_cells)
    counts = rng.poisson(L[:, None] * q[types] / 1e4)
    z = np.log1p(1e4 * counts / np.maximum(L[:, None], 1))
    # repertoire
    s = 0.85 + 0.12 * kap
    w = np.arange(1, K_POP + 1, dtype=float) ** (-s)
    w /= w.sum()
    n_tcr = rng.binomial(n_cells, rho)
    clon = rng.choice(K_POP, size=n_tcr, p=w)
    return {"z": z, "cell_types": TYPES[types], "clonotypes": clon, "y": y,
            "n_cells": n_cells, "n_tcr": n_tcr,
            "truth": {"cd8_share": pi[0], "zeta": zeta, "kap": kap, "a": a}}


def simulate_cohort(rng, n, scenario, confounded):
    lat = draw_latents(rng, n)
    y = draw_labels(rng, lat, scenario)
    return [simulate_patient(rng, lat["a"][i], lat["zeta"][i], lat["kap"][i], y[i], confounded)
            for i in range(n)]


# ------------------------------------------------------------------------------------------------
# Separate parameter / measurement draws (used only by run_sim_bias_variance.py; the functions above
# are left unchanged so that the main simulation remains exactly reproducible).
def draw_patient_params(rng, a, zeta, kap, y, confounded):
    logit = BASE_LOGIT + rng.normal(0, 0.4, 5)
    logit[0] += 0.7 * a
    pi = np.exp(logit) / np.exp(logit).sum()
    if rng.random() < 0.08:
        n_cells = int(max(30, rng.lognormal(np.log(250), 0.5)))
    else:
        n_cells = int(max(30, rng.lognormal(np.log(3900), 0.73)))
    mu_rho = (0.55 if y == 1 else 0.39) if confounded else 0.47
    rho = rng.beta(mu_rho * 12, (1 - mu_rho) * 12)
    q = Q.copy()
    q[0, 2] *= np.exp(0.4 * zeta)
    q[0, 3] *= np.exp(0.4 * zeta)
    q[0, 5] *= np.exp(0.3 * zeta)
    q[0, 4] *= np.exp(-0.3 * zeta)
    q *= np.exp(rng.normal(0, 0.15, q.shape))
    s = 0.85 + 0.12 * kap
    w = np.arange(1, K_POP + 1, dtype=float) ** (-s)
    w /= w.sum()
    return {"pi": pi, "n_cells": n_cells, "rho": rho, "q": q, "w": w, "y": y,
            "truth": {"cd8_share": pi[0], "zeta": zeta, "kap": kap, "a": a}}


def measure_patient(rng, par, n_cells=None, n_tcr=None):
    """One measurement of a patient: cells drawn from the composition, TCR observations drawn
    with replacement from the clonotype population (default depth = the patient's own)."""
    n_cells = par["n_cells"] if n_cells is None else n_cells
    types = rng.choice(5, size=n_cells, p=par["pi"])
    L = rng.lognormal(np.log(2500), 0.5, n_cells)
    counts = rng.poisson(L[:, None] * par["q"][types] / 1e4)
    z = np.log1p(1e4 * counts / np.maximum(L[:, None], 1))
    if n_tcr is None:
        n_tcr = rng.binomial(par["n_cells"], par["rho"])
    clon = rng.choice(K_POP, size=n_tcr, p=par["w"])
    return {"z": z, "cell_types": TYPES[types], "clonotypes": clon, "y": par["y"],
            "n_cells": n_cells, "n_tcr": n_tcr, "truth": par["truth"]}
