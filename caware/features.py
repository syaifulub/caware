"""K1: depth-invariant patient-level descriptors and within-patient measurement variances.

Naive descriptors reproduce the original manuscript (v3) definitions:
  * TCR: normalized Shannon evenness H/log(S_obs), plug-in Gini-Simpson, largest-clone fraction
  * composition: raw proportions of CD8, CD4, NK, monocytes among RNA cells
  * RNA: patient means of log1p(1e4 * count / library size), globally and within CD8 cells

Depth-invariant (K1) descriptors:
  * TCR: Shannon entropy H(m*) at the sample size m* where the repertoire reaches a common sample
    coverage C* (Chao & Jost 2012; Chao et al. 2014), unbiased Gini-Simpson
    1 - sum X(X-1)/(n(n-1)), and an unbiased q=3 dominance index (see tcr_depth_invariant).
    (A coverage-standardized evenness ratio H/log S was evaluated during development and discarded:
    it was weakly informative and drifted under subsampling.)
  * composition: centred log-ratio of Dirichlet-smoothed proportions (Aitchison 1982).
  * RNA means are unchanged (their expectation does not depend on depth; their variance does).

Every descriptor can be accompanied by a within-patient bootstrap variance (cells or TCR
observations resampled with replacement), used by the K2 measurement-error model.
"""
from __future__ import annotations

import numpy as np
from scipy.special import gammaln, digamma

COMP_TYPES = ("CD8", "CD4", "NK", "Mono")


# ----------------------------------------------------------------------------------------------
# Sample coverage, rarefaction and extrapolation (Chao & Jost 2012; Chao et al. 2014)
# ----------------------------------------------------------------------------------------------
def _f1_f2(x: np.ndarray):
    return int(np.sum(x == 1)), int(np.sum(x == 2))


def coverage_observed(x: np.ndarray) -> float:
    """Good-Turing/Chao-Jost estimate of sample coverage of the observed sample."""
    x = np.asarray(x)
    x = x[x > 0]
    n = int(x.sum())
    if n <= 1:
        return 0.0
    f1, f2 = _f1_f2(x)
    if f1 == 0:
        return 1.0
    if f2 > 0:
        a = (n - 1) * f1 / ((n - 1) * f1 + 2 * f2)
    else:
        a = (n - 1) * (f1 - 1) / ((n - 1) * (f1 - 1) + 2)
    return float(1.0 - f1 / n * a)


def _log_comb(a, b):
    return gammaln(a + 1) - gammaln(b + 1) - gammaln(a - b + 1)


def coverage_at(x: np.ndarray, m: float) -> float:
    """Expected sample coverage at sample size m (interpolation m<n, extrapolation m>n)."""
    x = np.asarray(x)
    x = x[x > 0]
    n = int(x.sum())
    if m <= 0:
        return 0.0
    if m < n:
        m = int(round(m))
        # C_m = 1 - sum_i (X_i/n) * C(n-X_i, m) / C(n-1, m), defined where n - X_i >= m
        ok = (n - x) >= m
        terms = np.zeros_like(x, dtype=float)
        terms[ok] = (x[ok] / n) * np.exp(_log_comb(n - x[ok], m) - _log_comb(n - 1, m))
        return float(1.0 - terms.sum())
    f1, f2 = _f1_f2(x)
    if f1 == 0:
        return 1.0
    if f2 > 0:
        a = (n - 1) * f1 / ((n - 1) * f1 + 2 * f2)
    else:
        a = (n - 1) * (f1 - 1) / ((n - 1) * (f1 - 1) + 2)
    return float(1.0 - f1 / n * a ** (m - n + 1))


def size_for_coverage(x: np.ndarray, target: float, m_max_factor: float = 2.0) -> float:
    """Smallest sample size m (possibly > n) whose expected coverage reaches `target`.

    Extrapolation is capped at m_max_factor * n (Chao et al. 2014 recommend <= 2n)."""
    x = np.asarray(x)
    x = x[x > 0]
    n = int(x.sum())
    if n == 0:
        return 0.0
    if coverage_at(x, n) >= target:
        lo, hi = 1, n
        while lo < hi:
            mid = (lo + hi) // 2
            if coverage_at(x, mid) >= target:
                hi = mid
            else:
                lo = mid + 1
        return float(lo)
    lo, hi = n, int(np.ceil(m_max_factor * n))
    if coverage_at(x, hi) < target:
        return float(hi)
    while lo < hi:
        mid = (lo + hi) // 2
        if coverage_at(x, mid) >= target:
            hi = mid
        else:
            lo = mid + 1
    return float(lo)


def chao1(x: np.ndarray) -> float:
    x = np.asarray(x)
    x = x[x > 0]
    n = int(x.sum())
    f1, f2 = _f1_f2(x)
    s = len(x)
    if f2 > 0:
        f0 = (n - 1) / n * f1 ** 2 / (2 * f2)
    else:
        f0 = (n - 1) / n * f1 * (f1 - 1) / 2
    return s + f0, f0


def richness_at(x: np.ndarray, m: float) -> float:
    """Expected number of clonotypes in a sample of size m (Chao et al. 2014, q = 0)."""
    x = np.asarray(x)
    x = x[x > 0]
    n = int(x.sum())
    if m <= n:
        m = int(round(m))
        ok = (n - x) >= m
        p0 = np.zeros_like(x, dtype=float)
        p0[ok] = np.exp(_log_comb(n - x[ok], m) - _log_comb(n, m))
        return float(np.sum(1.0 - p0))
    s_obs = len(x)
    f1, _ = _f1_f2(x)
    _, f0 = chao1(x)
    if f0 <= 0 or f1 == 0:
        return float(s_obs)
    mstar = m - n
    return float(s_obs + f0 * (1.0 - (1.0 - f1 / (n * f0 + f1)) ** mstar))


def shannon_cwj(x: np.ndarray) -> float:
    """Chao, Wang & Jost (2013) nearly unbiased Shannon entropy estimator (natural log)."""
    x = np.asarray(x)
    x = x[x > 0]
    n = int(x.sum())
    if n <= 1:
        return 0.0
    f1, f2 = _f1_f2(x)
    xs = x[x <= n - 1]
    h = float(np.sum(xs / n * (digamma(n) - digamma(xs))))
    if f1 == 0:
        return h
    if f2 > 0:
        A = 2 * f2 / ((n - 1) * f1 + 2 * f2)
    elif f1 > 0:
        A = 2 / ((n - 1) * (f1 - 1) + 2)
    else:
        A = 1.0
    if A >= 1.0:
        return h
    # (1-A)^(1-n) * [-log A - sum_{r=1}^{n-1} (1-A)^r / r]  ==  sum_{j>=1} (1-A)^j / (j + n - 1)
    q = 1.0 - A
    j = np.arange(1, 20001)
    tail = float(np.sum(q ** j / (j + n - 1)))
    return h + f1 / n * tail


def shannon_at(x: np.ndarray, m: float) -> float:
    """Expected plug-in Shannon entropy of a rarefied sample of size m (m <= n, exact
    hypergeometric expectation) or extrapolated entropy (m > n; Chao et al. 2014)."""
    x = np.asarray(x)
    x = x[x > 0]
    n = int(x.sum())
    if n <= 1:
        return 0.0
    if m >= n:
        h_obs = -np.sum((x / n) * np.log(x / n))
        if m == n:
            return float(h_obs)
        h_inf = shannon_cwj(x)
        return float(n / m * h_obs + (m - n) / m * h_inf)
    m = int(round(m))
    if m <= 1:
        return 0.0
    vals, mult = np.unique(x, return_counts=True)
    k = np.arange(1, m + 1)
    hk = -(k / m) * np.log(k / m)
    total = 0.0
    lcn = _log_comb(n, m)
    for v, f in zip(vals, mult):
        kk = k[: min(v, m)]
        ok = (m - kk) <= (n - v)
        kk = kk[ok]
        if kk.size == 0:
            continue
        lp = _log_comb(v, kk) + _log_comb(n - v, m - kk) - lcn
        total += f * np.sum(np.exp(lp) * hk[kk - 1])
    return float(total)


# ----------------------------------------------------------------------------------------------
# TCR descriptors
# ----------------------------------------------------------------------------------------------
def tcr_naive(x: np.ndarray) -> np.ndarray:
    """Original (v3) descriptors: evenness H/log S_obs, plug-in Gini-Simpson, top-clone fraction."""
    x = np.asarray(x, dtype=float)
    x = x[x > 0]
    n = x.sum()
    if n == 0:
        return np.array([np.nan, np.nan, np.nan])
    p = x / n
    s = len(x)
    h = -np.sum(p * np.log(p))
    even = h / np.log(s) if s > 1 else 0.0
    return np.array([even, 1.0 - np.sum(p ** 2), p.max()])


def _h_at_coverage(x, c_star):
    x = np.asarray(x)
    x = x[x > 0].astype(int)
    if x.sum() < 3:
        return np.nan
    return shannon_at(x, size_for_coverage(x, c_star))


def _gs_unbiased(x):
    x = np.asarray(x, float)
    x = x[x > 0]
    n = x.sum()
    return np.nan if n < 3 else 1.0 - float(np.sum(x * (x - 1))) / (n * (n - 1))


def _dominance_q3(x):
    x = np.asarray(x, float)
    x = x[x > 0]
    n = x.sum()
    if n < 3:
        return np.nan
    return max(float(np.sum(x * (x - 1) * (x - 2))) / (n * (n - 1) * (n - 2)), 0.0) ** 0.5


def tcr_depth_invariant(x: np.ndarray, c_star: float) -> np.ndarray:
    """K1 descriptors, one per Hill order family:
      [0] Shannon entropy at common sample coverage C*  (q = 1, coverage-standardized;
          rarefied when the sample exceeds C*, extrapolated up to 2n otherwise)
      [1] unbiased Gini-Simpson 1 - sum X(X-1)/(n(n-1))     (q = 2; unbiased for 1 - sum p^2)
      [2] dominance (sum X(X-1)(X-2)/(n(n-1)(n-2)))^(1/2)    (q = 3; unbiased inner sum, equals the
          clone frequency when one clone dominates; depth-invariant analogue of top-clone fraction)
    """
    return np.array([_h_at_coverage(x, c_star), _gs_unbiased(x), _dominance_q3(x)])


def below_coverage_target(x: np.ndarray, c_star: float) -> bool:
    """True when the repertoire must be extrapolated to reach C* (flag used by the K3 gate)."""
    return coverage_observed(x) < c_star


def clone_counts(clonotypes: np.ndarray) -> np.ndarray:
    _, c = np.unique(np.asarray(clonotypes), return_counts=True)
    return c


# ----------------------------------------------------------------------------------------------
# Composition
# ----------------------------------------------------------------------------------------------
def composition_naive(cell_types: np.ndarray) -> np.ndarray:
    ct = np.asarray(cell_types)
    n = len(ct)
    return np.array([np.sum(ct == t) / n if n else np.nan for t in COMP_TYPES])


def composition_clr(cell_types: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    """CLR of Dirichlet-smoothed proportions over (CD8, CD4, NK, Mono, Other); returns the four
    named coordinates (the fifth is their negative sum)."""
    ct = np.asarray(cell_types)
    counts = np.array([np.sum(ct == t) for t in COMP_TYPES] + [np.sum(~np.isin(ct, COMP_TYPES))], float)
    p = (counts + alpha) / (counts.sum() + alpha * len(counts))
    lp = np.log(p)
    return (lp - lp.mean())[:4]


# ----------------------------------------------------------------------------------------------
# Patient-level feature construction with bootstrap variances
# ----------------------------------------------------------------------------------------------
def rna_means(z: np.ndarray, is_cd8: np.ndarray) -> np.ndarray:
    """z: cells x genes normalized expression. Returns global means then CD8 means."""
    g = z.mean(axis=0) if len(z) else np.full(z.shape[1], np.nan)
    c = z[is_cd8].mean(axis=0) if is_cd8.sum() else np.full(z.shape[1], np.nan)
    return np.concatenate([g, c])


def assemblage_probs(x: np.ndarray, f0_cap: int = 1_000_000) -> np.ndarray:
    """Bootstrap assemblage for population-level repertoire estimands (simplified from
    Chao et al. 2014): detected clonotypes get coverage-scaled frequencies C_hat * X_k / n and
    f0_hat (Chao1) undetected clonotypes share the missing mass 1 - C_hat equally."""
    x = np.asarray(x, float)
    x = x[x > 0]
    n = x.sum()
    c_hat = coverage_observed(x)
    _, f0 = chao1(x)
    f0 = int(min(np.ceil(f0), f0_cap)) if c_hat < 1 else 0
    if f0 <= 0 or c_hat >= 1:
        return x / n
    return np.r_[c_hat * x / n, np.full(f0, (1 - c_hat) / f0)]


def patient_features(z, cell_types, clonotypes, kind, c_star=None, n_boot=64, rng=None,
                     analytic_rna_var=False, tcr_boot=None):
    """Compute one patient's feature vector and within-patient bootstrap variances.

    kind: 'naive' or 'k1'. Returns (values, variances) ordered as
    [RNA global (G), RNA CD8 (G), TCR (3), composition (4)].
    analytic_rna_var: use s^2/n for RNA-mean variances (identical in expectation to the
    bootstrap variance of a mean; used only to speed up large simulations).
    tcr_boot: 'obs' resamples the observed TCR observations for all repertoire descriptors;
    'hybrid' (default for K1) uses the coverage-adjusted assemblage bootstrap (assemblage_probs) for
    the coverage-standardized entropy and the observation bootstrap for the Simpson and dominance
    indices. In simulation the observation bootstrap under-estimated the sampling variance of the
    coverage-standardized entropy (median ratio 0.35), while the simplified assemblage collapsed
    the variance of the abundance-weighted indices, hence the hybrid.
    """
    tcr_boot = tcr_boot or ("obs" if kind == "naive" else "hybrid")
    rng = np.random.default_rng(rng)
    z = np.asarray(z, float)
    cell_types = np.asarray(cell_types)
    is_cd8 = cell_types == "CD8"
    tcr_fun = tcr_naive if kind == "naive" else (lambda x: tcr_depth_invariant(x, c_star))
    comp_fun = composition_naive if kind == "naive" else composition_clr

    x_clone = clone_counts(clonotypes)
    vals = np.concatenate([rna_means(z, is_cd8), tcr_fun(x_clone), comp_fun(cell_types)])

    G = z.shape[1]
    ncell = len(z)
    ntcr = len(clonotypes)
    boots = np.empty((n_boot, len(vals)))
    clono = np.asarray(clonotypes)
    p_asm = assemblage_probs(x_clone) if (tcr_boot == "hybrid" and ntcr > 1) else None
    for b in range(n_boot):
        ic = rng.integers(0, ncell, ncell) if ncell else np.array([], int)
        ct_b = cell_types[ic]
        if p_asm is not None:
            xa = rng.multinomial(ntcr, p_asm)
            xo = clone_counts(clono[rng.integers(0, ntcr, ntcr)])
            tcr_b = [_h_at_coverage(xa[xa > 0], c_star), _gs_unbiased(xo), _dominance_q3(xo)]
        elif ntcr:
            it = rng.integers(0, ntcr, ntcr)
            tcr_b = tcr_fun(clone_counts(clono[it]))
        else:
            tcr_b = [np.nan] * 3
        if analytic_rna_var:
            rna_b = np.full(2 * G, np.nan)
        else:
            rna_b = rna_means(z[ic], ct_b == "CD8")
        boots[b] = np.concatenate([rna_b, tcr_b, comp_fun(ct_b)])
    var = np.nanvar(boots, axis=0, ddof=1)
    if analytic_rna_var:
        gv = z.var(axis=0, ddof=1) / max(ncell, 1) if ncell > 1 else np.full(G, np.nan)
        nc = is_cd8.sum()
        cv = z[is_cd8].var(axis=0, ddof=1) / nc if nc > 1 else np.full(G, np.nan)
        var[: 2 * G] = np.concatenate([gv, cv])
    return vals, var


def coverage_target(tcr_counts_list, quantile: float = 0.0) -> float:
    """Common coverage C*: by default the minimum observed coverage across (training) patients."""
    covs = [coverage_observed(x) for x in tcr_counts_list if np.sum(x) > 1]
    return float(np.quantile(covs, quantile))


def coverage_covariates(n_cells: int, n_tcr: int) -> np.ndarray:
    """Quality covariates used only by the coverage-only negative-control model."""
    return np.array([np.log1p(n_cells), np.log1p(n_tcr), n_tcr / max(n_cells, 1)])
