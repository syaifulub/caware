"""Alternative generative models for the robustness analysis (third round).

The base model (caware/simulate.py) is unchanged. Each variant changes one assumption:
  genes20   : 20 marker genes instead of 6 (base pattern tiled with per-type, per-gene log-normal
              perturbation; activation acts on 8 of the 20 genes in CD8 cells)
  negbin    : gamma-Poisson (negative binomial) counts, dispersion 0.5, instead of Poisson
  lognormal : clonotype frequencies log-normal with sigma = 1.6 + 0.35 * kap (heavier expansions)
              instead of a Zipf law
  misannot  : 10% of cells receive a random wrong cell-type label
  combined  : all four changes together
"""
from __future__ import annotations

import numpy as np

from caware.simulate import TYPES, BASE_LOGIT, Q, K_POP, draw_latents, draw_labels

_rng_q = np.random.default_rng(12345)
Q20 = np.tile(Q, (1, 4))[:, :20] * np.exp(_rng_q.normal(0, 0.3, (5, 20)))
ACT20 = np.zeros(20)
ACT20[[2, 3, 8, 9, 14, 15, 5, 11]] = [0.4, 0.4, 0.35, 0.35, 0.3, 0.3, 0.3, 0.3]
ACT20[[4, 10, 16]] = [-0.3, -0.3, -0.25]
GENES20 = [f"g{k+1}" for k in range(20)]
VARIANTS = ("genes20", "negbin", "lognormal", "misannot", "combined")


def _flags(variant):
    c = variant == "combined"
    return {"genes20": c or variant == "genes20", "negbin": c or variant == "negbin",
            "lognormal": c or variant == "lognormal", "misannot": c or variant == "misannot"}


def n_genes(variant):
    return 20 if _flags(variant)["genes20"] else 6


def simulate_patient_variant(rng, a, zeta, kap, y, confounded, variant):
    fl = _flags(variant)
    logit = BASE_LOGIT + rng.normal(0, 0.4, 5)
    logit[0] += 0.7 * a
    pi = np.exp(logit) / np.exp(logit).sum()
    if rng.random() < 0.08:
        n_cells = int(max(30, rng.lognormal(np.log(250), 0.5)))
    else:
        n_cells = int(max(30, rng.lognormal(np.log(3900), 0.73)))
    mu_rho = (0.55 if y == 1 else 0.39) if confounded else 0.47
    rho = rng.beta(mu_rho * 12, (1 - mu_rho) * 12)
    types = rng.choice(5, size=n_cells, p=pi)
    if fl["genes20"]:
        q = Q20.copy()
        q[0] *= np.exp(ACT20 * zeta)
    else:
        q = Q.copy()
        q[0, 2] *= np.exp(0.4 * zeta)
        q[0, 3] *= np.exp(0.4 * zeta)
        q[0, 5] *= np.exp(0.3 * zeta)
        q[0, 4] *= np.exp(-0.3 * zeta)
    q *= np.exp(rng.normal(0, 0.15, q.shape))
    L = rng.lognormal(np.log(2500), 0.5, n_cells)
    mu = L[:, None] * q[types] / 1e4
    if fl["negbin"]:
        mu = mu * rng.gamma(2.0, 0.5, mu.shape)  # dispersion 0.5 (shape 2, mean 1)
    counts = rng.poisson(mu)
    z = np.log1p(1e4 * counts / np.maximum(L[:, None], 1))
    if fl["lognormal"]:
        lw = rng.normal(0, 1.6 + 0.35 * kap, K_POP)
        w = np.exp(lw - lw.max())
    else:
        s = 0.85 + 0.12 * kap
        w = np.arange(1, K_POP + 1, dtype=float) ** (-s)
    w /= w.sum()
    n_tcr = rng.binomial(n_cells, rho)
    clon = rng.choice(K_POP, size=n_tcr, p=w)
    labels = types.copy()
    if fl["misannot"]:
        flip = rng.random(n_cells) < 0.10
        labels[flip] = rng.integers(0, 5, flip.sum())
    return {"z": z, "cell_types": TYPES[labels], "clonotypes": clon, "y": y,
            "n_cells": n_cells, "n_tcr": n_tcr,
            "truth": {"cd8_share": pi[0], "zeta": zeta, "kap": kap, "a": a}}


def simulate_cohort_variant(rng, n, scenario, confounded, variant):
    lat = draw_latents(rng, n)
    yv = draw_labels(rng, lat, scenario)
    return [simulate_patient_variant(rng, lat["a"][i], lat["zeta"][i], lat["kap"][i], yv[i], confounded, variant)
            for i in range(n)]
