"""Closed-form results for prediction from error-prone patient-level features under coverage shift.

Model (standardized scale): true feature x ~ N(0, tau^2); observed w = x + e, e ~ N(0, v) with a
patient-specific variance v (v ~ sigma^2 / n for a mean over n cells); y | x ~ Bernoulli(F(a + b x))
with the probit approximation F(t) = Phi(kappa t), kappa^2 = pi / 8, to the logistic link.

Proposition 1 (error-propagated predictor). With reliability lam = tau^2 / (tau^2 + v),
    P(y = 1 | w, v) = F( (a + b lam w) / sqrt(1 + kappa^2 b^2 tau^2 (1 - lam)) )      (exact for probit)
i.e. the K2 predictor. It is calibrated (slope 1) at every v.

Proposition 2 (coverage-shift miscalibration). The best predictor that is linear in w for patients
with variance v0 has slope b lam0 / s0, s = sqrt(1 + kappa^2 b^2 tau^2 (1 - lam)). Applied to patients
with variance v1 its calibration slope is
    gamma(v1; v0) = (lam1 / lam0) * (s0 / s1),
which is < 1 (over-confidence) when v1 > v0 and > 1 when v1 < v0.
Corollary (coefficient correction). Using the error-free coefficient b on w (SIMEX-type correction
without propagation) gives slope lam1 / s1 < 1 for every v1 > 0, even without shift.
Corollary (coverage). For a mean over n cells, v = sigma^2 / n; retaining a fraction f of cells
multiplies v by 1/f, so gamma depends only on f and the cell-count reliability n tau^2 / sigma^2.

Label-free diagnostic. For a fitted linear model and a test sample with bootstrap variances, the
expected calibration slope is the least-squares slope of the error-propagated logit on the model's
own logit over the test patients (predicted_slope_from_model).
"""
from __future__ import annotations

import numpy as np

KAPPA2 = np.pi / 8


def reliability(tau2, v):
    return tau2 / (tau2 + v)


def s_factor(b, tau2, lam):
    return np.sqrt(1 + KAPPA2 * b ** 2 * tau2 * (1 - lam))


def slope_shift(b, tau2, v0, v1):
    """Proposition 2: calibration slope of the v0-optimal linear predictor applied at v1."""
    l0, l1 = reliability(tau2, v0), reliability(tau2, v1)
    return (l1 / l0) * s_factor(b, tau2, l0) / s_factor(b, tau2, l1)


def slope_corrected(b, tau2, v1):
    """Corollary: calibration slope when the error-free coefficient is applied to w."""
    l1 = reliability(tau2, v1)
    return l1 / s_factor(b, tau2, l1)


def slope_coverage(b, tau2, sigma2, n_cells, f):
    """Corollary: slope after retaining a fraction f of the n cells used in training."""
    return slope_shift(b, tau2, sigma2 / n_cells, sigma2 / (f * n_cells))


def predicted_slope_from_model(eta_model, eta_propagated):
    """Label-free expected calibration slope of a model on a test sample: OLS slope of the
    error-propagated logit on the model's logit."""
    x = np.asarray(eta_model) - np.mean(eta_model)
    y = np.asarray(eta_propagated) - np.mean(eta_propagated)
    return float(x @ y / (x @ x))


# ------------------------------------------------------------------------------------------------
# Third round (b): depth requirement and label-free depth-performance curves
def min_cells_for_slope(gamma_star, rho, n0, b, tau2=1.0, n_max=1e7):
    """Proposition 3: smallest number of cells n1 per sample such that a model trained on samples with
    n0 cells keeps calibration slope >= gamma_star (gamma_star < 1). rho = tau^2 / sigma^2 is the
    per-cell reliability ratio (between-patient variance of the true feature over the cell-level
    variance), so v = tau^2 / (rho n). Returns np.inf if unattainable."""
    sigma2 = tau2 / rho
    v0 = sigma2 / n0
    if slope_shift(b, tau2, v0, sigma2 / n_max) < gamma_star:
        return np.inf
    lo, hi = 1e-9, float(n0)
    if slope_shift(b, tau2, v0, sigma2 / hi) < gamma_star:
        return np.inf
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if slope_shift(b, tau2, v0, sigma2 / mid) >= gamma_star:
            hi = mid
        else:
            lo = mid
    return hi


def min_cells_closed_form(gamma_star, rho, n0):
    """Small-effect approximation of Proposition 3 (s factors ~ 1): lambda1 >= gamma* lambda0, i.e.
    n1 >= gamma* lambda0 / (rho (1 - gamma* lambda0)), lambda0 = n0 rho / (n0 rho + 1)."""
    lam0 = n0 * rho / (n0 * rho + 1)
    g = gamma_star * lam0
    return g / (rho * (1 - g))


def model_based_auc(scores, p):
    """Label-free expected AUROC of `scores` when outcomes follow calibrated probabilities p
    (model-based concordance, van Klaveren et al. 2016):
        sum_{i != j} p_i (1 - p_j) [1(s_i > s_j) + 0.5 1(s_i = s_j)] / sum_{i != j} p_i (1 - p_j)."""
    s = np.asarray(scores, float)
    p = np.asarray(p, float)
    W = np.outer(p, 1 - p)
    np.fill_diagonal(W, 0.0)
    C = (s[:, None] > s[None, :]).astype(float) + 0.5 * (s[:, None] == s[None, :])
    np.fill_diagonal(C, 0.0)
    return float((W * C).sum() / W.sum())
