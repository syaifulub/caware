"""Closed-form within-patient variances and a closed-form label-free depth-performance curve.

Amendment v13 (computing). Neither function changes the frozen `caware` package: both are drop-in
alternatives that the calling scripts can select.

1. analytic_patient_features(...) returns the same feature vector as caware.features.patient_features
   and replaces the B-resample bootstrap variance by closed forms wherever one exists:
     * RNA means (global and CD8):          s^2 / n                                (exact)
     * naive composition proportions:       pi (1 - pi) / N                        (multinomial, exact)
     * CLR of smoothed proportions:         g' N(diag(pi) - pi pi') g              (delta method)
     * unbiased Gini-Simpson (K1):          exact U-statistic variance (Hoeffding), plug-in moments
     * dominance q = 3 (K1):                exact U-statistic variance of the inner sum, then delta
     * plug-in Gini-Simpson (naive):        4 (sum p^3 - (sum p^2)^2) / n          (delta method)
     * top-clone fraction (naive):          p_max (1 - p_max) / n
     * evenness H / log S (naive):          (sum p log^2 p - H^2) / (n log^2 S)    (delta, S fixed)
     * Shannon entropy at coverage C* (K1): coverage-adjusted assemblage bootstrap with `n_boot_h`
       resamples (default 64), as in the frozen pipeline; or, with entropy="delta", the delta-method
       variance of the plug-in entropy under the assemblage frequencies (evaluated, see notes).
   Cost: O(n_cells x genes + n_TCR) per patient instead of O(B (n_cells x genes + n_TCR)).

2. closed_form_depth_curve(...) gives, without subsampling, the expected label-free calibration slope
   and expected AUROCs that caware's QC tool estimates by in-silico subsampling and recomputation.
   Retaining a fraction f of cells and TCRs leaves the expectation of depth-invariant features unchanged
   and adds independent noise of variance v (1/f - 1) to each standardized feature (v: within-patient
   variance at full depth). For the plain logit eta = a + b'u and the K2 logit
   l = (a + sum_j b_j r_j u_j) / d with r_j = tau_j^2 / (tau_j^2 + v_j / f) and
   d = (1 + kappa^2 sum_j b_j^2 r_j v_j / f)^(1/2), the expected OLS slope of l on eta, and the
   model-based concordances with Gaussian score noise, follow in O(N d + N^2).
"""
from __future__ import annotations

import numpy as np
from scipy.special import expit
from scipy.stats import norm

from caware.features import (COMP_TYPES, assemblage_probs, clone_counts, composition_clr, composition_naive,
                             rna_means, tcr_depth_invariant, tcr_naive, _h_at_coverage)

KAPPA2 = np.pi / 8.0


# ---------------------------------------------------------------------------------------------
# Factorial-moment estimators and exact U-statistic variances
# ---------------------------------------------------------------------------------------------
def _ff(x, q):
    """Falling factorial x (x-1) ... (x-q+1), elementwise."""
    out = np.ones_like(x, dtype=float)
    for k in range(q):
        out = out * (x - k)
    return out


def _sq(x, n, q):
    """Unbiased estimator of sum_k p_k^q from multinomial counts (requires n >= q)."""
    return float(np.sum(_ff(x, q)) / _ff(np.array([n], float), q)[0]) if n >= q else np.nan


def var_simpson_unbiased(x):
    """Exact variance of the U-statistic sum X(X-1)/(n(n-1)) (estimator of sum p^2), Hoeffding form:
    [2 (n-2) zeta1 + zeta2] / C(n,2), zeta1 = sum p^3 - (sum p^2)^2, zeta2 = sum p^2 - (sum p^2)^2,
    with p-moments replaced by their unbiased estimators."""
    x = np.asarray(x, float)
    x = x[x > 0]
    n = x.sum()
    if n < 4:
        return np.nan
    s2, s3 = _sq(x, n, 2), _sq(x, n, 3)
    z1 = max(s3 - s2 ** 2, 0.0)
    z2 = max(s2 - s2 ** 2, 0.0)
    return float((2 * (n - 2) * z1 + z2) / (n * (n - 1) / 2))


def var_dominance(x):
    """Variance of the dominance index sqrt(T), T = sum X(X-1)(X-2)/(n(n-1)(n-2)) (unbiased for
    sum p^3). Var(T) is the exact order-3 U-statistic variance
    [3 C(n-3,2) zeta1 + 3 (n-3) zeta2 + zeta3] / C(n,3), zeta1 = sum p^5 - (sum p^3)^2,
    zeta2 = sum p^4 - (sum p^3)^2, zeta3 = sum p^3 - (sum p^3)^2; then Var(sqrt T) ~ Var(T) / (4 T)."""
    x = np.asarray(x, float)
    x = x[x > 0]
    n = x.sum()
    if n < 6:
        return np.nan
    s3, s4, s5 = _sq(x, n, 3), _sq(x, n, 4), _sq(x, n, 5)
    t = max(s3, 0.0)
    if t <= 0:
        return np.nan
    z1 = max(s5 - s3 ** 2, 0.0)
    z2 = max(s4 - s3 ** 2, 0.0)
    z3 = max(s3 - s3 ** 2, 0.0)
    c_n3 = n * (n - 1) * (n - 2) / 6.0
    var_t = (3 * (n - 3) * (n - 4) / 2.0 * z1 + 3 * (n - 3) * z2 + z3) / c_n3
    return float(var_t / (4.0 * t))


def var_entropy_delta(q, n):
    """Delta-method variance of a plug-in entropy from n draws with frequencies q."""
    q = np.asarray(q, float)
    q = q[q > 0]
    lq = np.log(q)
    h = -np.sum(q * lq)
    return float(max(np.sum(q * lq ** 2) - h ** 2, 0.0) / n)


# ---------------------------------------------------------------------------------------------
# Patient-level features with closed-form variances
# ---------------------------------------------------------------------------------------------
def _var_composition(cell_types, kind, alpha=0.5):
    ct = np.asarray(cell_types)
    counts = np.array([np.sum(ct == t) for t in COMP_TYPES] + [np.sum(~np.isin(ct, COMP_TYPES))], float)
    N = counts.sum()
    if N < 2:
        return np.full(4, np.nan)
    pi = counts / N
    if kind == "naive":
        return pi[:4] * (1 - pi[:4]) / N
    K = len(counts)
    Sigma = N * (np.diag(pi) - np.outer(pi, pi))
    inv = 1.0 / (counts + alpha)
    # d clr_t / d c_u = delta_tu / (c_t + alpha) - 1 / (K (c_u + alpha))   (N fixed under resampling)
    J = np.diag(inv) - np.tile(inv / K, (K, 1))
    return np.einsum("tu,uv,tv->t", J, Sigma, J)[:4]


def analytic_patient_features(z, cell_types, clonotypes, kind, c_star=None, n_boot_h=64, rng=None,
                              entropy="assemblage", naive_boot=True):
    """Same values as caware.features.patient_features; variances in closed form (see module doc).
    entropy: 'assemblage' (bootstrap with n_boot_h resamples, frozen-pipeline method) or 'delta'.
    naive_boot: keep the observation bootstrap for naive evenness and top-clone fraction (V13-1 decision)."""
    z = np.asarray(z, float)
    cell_types = np.asarray(cell_types)
    is_cd8 = cell_types == "CD8"
    x = clone_counts(clonotypes)
    tcr_v = tcr_naive(x) if kind == "naive" else tcr_depth_invariant(x, c_star)
    comp_v = composition_naive(cell_types) if kind == "naive" else composition_clr(cell_types)
    vals = np.concatenate([rna_means(z, is_cd8), tcr_v, comp_v])

    G = z.shape[1]
    n = len(z)
    nc = int(is_cd8.sum())
    gv = z.var(axis=0, ddof=1) / n if n > 1 else np.full(G, np.nan)
    cv = z[is_cd8].var(axis=0, ddof=1) / nc if nc > 1 else np.full(G, np.nan)

    xx = np.asarray(x, float)
    xx = xx[xx > 0]
    nt = xx.sum()
    if nt < 6:
        tv = np.full(3, np.nan)
    elif kind == "naive":
        p = xx / nt
        lp = np.log(p)
        h = -np.sum(p * lp)
        s = len(p)
        v_gs = 4.0 * max(np.sum(p ** 3) - np.sum(p ** 2) ** 2, 0.0) / nt
        if naive_boot:
            # V13-1: the delta forms for evenness and top-clone fraction failed the adoption criterion,
            # so these two keep the observation bootstrap of the frozen pipeline (n_boot_h resamples).
            r = np.random.default_rng(rng)
            cl = np.asarray(clonotypes)
            bb = np.array([tcr_naive(clone_counts(cl[r.integers(0, len(cl), len(cl))]))[[0, 2]]
                           for _ in range(n_boot_h)])
            v_even, v_top = np.nanvar(bb, axis=0, ddof=1)
        else:
            v_even = (max(np.sum(p * lp ** 2) - h ** 2, 0.0) / nt) / np.log(s) ** 2 if s > 1 else np.nan
            v_top = p.max() * (1 - p.max()) / nt
        tv = np.array([v_even, v_gs, v_top])
    else:
        if entropy == "delta":
            v_h = var_entropy_delta(assemblage_probs(xx), nt)
        else:
            r = np.random.default_rng(rng)
            p_asm = assemblage_probs(xx)
            hb = np.empty(n_boot_h)
            for b in range(n_boot_h):
                xa = r.multinomial(int(nt), p_asm)
                hb[b] = _h_at_coverage(xa[xa > 0], c_star)
            v_h = float(np.nanvar(hb, ddof=1))
        tv = np.array([v_h, var_simpson_unbiased(xx), var_dominance(xx)])
    var = np.concatenate([gv, cv, tv, _var_composition(cell_types, kind)])
    return vals, var


# ---------------------------------------------------------------------------------------------
# Closed-form label-free depth-performance curve
# ---------------------------------------------------------------------------------------------
def _model_based_auc_noisy(mu, sd, p):
    """Model-based concordance (van Klaveren et al. 2016) of noisy scores N(mu_i, sd_i^2) under
    outcome probabilities p: sum_{i!=j} p_i (1-p_j) Phi((mu_i - mu_j) / sqrt(sd_i^2 + sd_j^2)) / sum p_i(1-p_j)."""
    mu, sd, p = (np.asarray(a, float) for a in (mu, sd, p))
    W = np.outer(p, 1 - p)
    np.fill_diagonal(W, 0.0)
    den = np.sqrt(sd[:, None] ** 2 + sd[None, :] ** 2)
    diff = mu[:, None] - mu[None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        C = np.where(den > 0, norm.cdf(diff / np.where(den > 0, den, 1.0)),
                     (diff > 0) + 0.5 * (diff == 0))
    np.fill_diagonal(C, 0.0)
    return float((W * C).sum() / W.sum())


def closed_form_depth_curve(U, Vu, coef, intercept, tau2, fractions=(1.0, 0.75, 0.5, 0.25, 0.1)):
    """Expected label-free quantities for new samples retained at fractions f of their depth.

    U, Vu: standardized features and within-patient variances of the new samples at full depth
    (model scale, as returned by PatientClassifier.pre.transform); coef, intercept, tau2: the fitted
    model. Returns one dict per fraction with expected_slope_plain (OLS slope of the K2 logit on the
    plain logit, averaged over the added noise), expected_auc_plain (model-based concordance of the
    plain scores under the K2 probabilities) and expected_auc_K2 (of the K2 scores under themselves).
    """
    U = np.asarray(U, float)
    Vu = np.asarray(Vu, float)
    b = np.asarray(coef, float)
    t2 = np.asarray(tau2, float)
    U = np.where(np.isfinite(U), U, 0.0)
    Vu = np.where(np.isfinite(Vu), Vu, np.nanmedian(Vu, axis=0))
    out = []
    for f in fractions:
        v_f = Vu / f                         # within-patient variance at fraction f
        add = Vu * (1.0 / f - 1.0)           # noise added to the full-depth measurement
        r = t2 / (t2 + v_f)
        d = np.sqrt(1.0 + KAPPA2 * np.sum(b ** 2 * r * v_f, axis=1))
        eta0 = intercept + U @ b             # E[eta | full-depth measurement]
        l0 = (intercept + (U * r) @ b) / d   # E[K2 logit | full-depth measurement]
        var_eta = add @ (b ** 2)
        cov_el = (add * r) @ (b ** 2) / d    # E[(eta - eta0)(l - l0)]
        var_l = (add * r ** 2) @ (b ** 2) / d ** 2
        N = len(eta0)
        m_eta, m_l = eta0.mean(), l0.mean()
        cov = (np.sum(eta0 * l0) + cov_el.sum()) / N - m_eta * m_l
        var = (np.sum(eta0 ** 2) + var_eta.sum()) / N - m_eta ** 2
        p_k2 = expit(l0 / np.sqrt(1.0 + KAPPA2 * var_l))   # E[p] for a noisy K2 logit (probit approx.)
        out.append({"fraction": f, "expected_slope_plain": float(cov / var),
                    "expected_auc_plain": _model_based_auc_noisy(eta0, np.sqrt(var_eta), p_k2),
                    "expected_auc_K2": _model_based_auc_noisy(l0, np.sqrt(var_l), p_k2)})
    return out


def prop2_depth_curve(Vu, coef, tau2, fractions=(1.0, 0.5, 0.25, 0.1), lam_min=0.5):
    """Relative calibration slope of a conventionally fitted model when a batch keeps a fraction f of its units
    (Proposition 2 with v1 = v0 / f; amendment v18). Vu: model-scale within-patient variances of the batch
    (n x d); coef, tau2: the fitted model's coefficients and between-patient variances. Returns a list of
    {"fraction", "rel_slope"}; rel_slope is NaN if no latent solution exists."""
    kappa2 = np.pi / 8
    beta = np.asarray(coef, float)
    tau2 = np.maximum(np.asarray(tau2, float), 1e-12)
    v0 = np.asarray(Vu, float).mean(axis=0)
    lam0 = tau2 / (tau2 + v0)
    S = lam0 >= lam_min
    A = kappa2 * np.sum(beta[S] ** 2 * tau2[S] * (1 - lam0[S]) / lam0[S] ** 2)
    if A >= 1:
        return [{"fraction": f, "rel_slope": np.nan} for f in fractions]
    s0 = np.sqrt(1.0 / (1.0 - A))
    b = np.zeros_like(beta)
    b[S] = beta[S] * s0 / lam0[S]

    def gamma(f):
        v1 = v0 / f
        lam1 = tau2 / (tau2 + v1)
        s1 = np.sqrt(1 + kappa2 * np.sum(b[S] ** 2 * tau2[S] * (1 - lam1[S])))
        return np.sum(beta[S] * b[S] * tau2[S]) / s1 / np.sum(beta ** 2 * (tau2 + v1))

    g1 = gamma(1.0)
    return [{"fraction": f, "rel_slope": float(gamma(f) / g1)} for f in fractions]
