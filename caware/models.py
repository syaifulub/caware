"""Patient-level classifiers.

All models share the same preprocessing, fitted on training patients only:
  training-mean imputation -> feature-wise standardization -> group weights w_g = d_g^{-1/2}
  -> L2-regularized logistic regression (liblinear), C selected by stratified inner CV log-loss.

Variants
  plain        : naive fit on observed (error-prone) features                    (V3E-like)
  v3f          : reliability shrinkage + 8 Gaussian noise replicates (weight 1/8)  (V3F-like re-implementation)
  k2           : measurement-error-aware prediction (final K2): naive coefficients; for the held-out
                 patient, error-propagated prediction:
                   x_hat = shrinkage posterior mean of the true feature, s2 = sum_j beta_j^2 post_var_j,
                   p = sigmoid(eta / sqrt(1 + pi * s2 / 8))  (MacKay 1992 probit approximation)
  k2_simex     : K2 with heteroscedastic SIMEX-corrected coefficients (Cook & Stefanski 1994;
                 Devanarayan & Stefanski 2002). Evaluated and NOT recommended for prediction: it removed
                 attenuation but increased coefficient error and gave no predictive gain (see paper).
  simex_only   : ablation - SIMEX coefficients, prediction on the observed features
  prop_only    : alias of k2 (name used in the first ablation run)
The predictive logit SD sqrt(s2) is returned as a per-patient measurement-reliability score.
"""
from __future__ import annotations

import warnings
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import log_loss

C_GRID = (0.05, 0.5, 5.0, 50.0)
SIMEX_LAMBDAS = (0.5, 1.0, 1.5, 2.0)


def _lr(C):
    return LogisticRegression(C=C, solver="liblinear", max_iter=1000)


class Preprocessor:
    """Training-only imputation, standardization and group weighting (also maps variances)."""

    def __init__(self, groups):
        self.groups = np.asarray(groups)
        _, inv, cnt = np.unique(self.groups, return_inverse=True, return_counts=True)
        self.w = 1.0 / np.sqrt(cnt[inv])

    def fit(self, X):
        self.mean_ = np.nanmean(X, axis=0)
        Xi = np.where(np.isnan(X), self.mean_, X)
        sd = Xi.std(axis=0, ddof=1)
        self.sd_ = np.where(sd > 1e-12, sd, 1.0)
        return self

    def transform(self, X, V=None):
        Xi = np.where(np.isnan(X), self.mean_, X)
        U = (Xi - self.mean_) / self.sd_ * self.w
        if V is None:
            return U
        Vi = np.where(np.isnan(V), np.nanmedian(V, axis=0), V)
        Vi = np.where(np.isnan(Vi), 0.0, Vi)
        return U, Vi / self.sd_ ** 2 * self.w ** 2


def select_C(U, y, n_splits=3, seed=0, sample_weight=None):
    """Stratified inner-CV log-loss selection of C (fallback: C=0.5 when a class is too small)."""
    y = np.asarray(y)
    k = min(n_splits, int(np.bincount(y).min()))
    if k < 2:
        return 0.5
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    best, best_c = np.inf, C_GRID[0]
    for C in C_GRID:
        ll = []
        for tr, va in skf.split(U, y):
            m = _lr(C).fit(U[tr], y[tr])
            ll.append(log_loss(y[va], m.predict_proba(U[va])[:, 1], labels=[0, 1]))
        if np.mean(ll) < best:
            best, best_c = np.mean(ll), C
    return best_c


def _reliability(Ut, Vt):
    """Between-patient variance tau^2 and per-patient reliability (training-derived tau^2)."""
    tau2 = np.maximum(Ut.var(axis=0, ddof=1) - np.median(Vt, axis=0), 1e-6)
    return tau2


def _shrink(U, V, tau2, eps=1e-12):
    r = tau2 / (tau2 + V + eps)
    return r * U, r * V  # training mean is 0 after standardization


class PatientClassifier:
    def __init__(self, groups, method="plain", C=None, seed=0, simex_B=25):
        self.pre = Preprocessor(groups)
        self.method = method
        self.C = C
        self.seed = seed
        self.simex_B = simex_B

    # -------------------------------------------------------------------------------------
    def fit(self, X, y, V=None):
        y = np.asarray(y).astype(int)
        self.pre.fit(X)
        if self.method == "plain":
            U = self.pre.transform(X)
            self.C_ = self.C or select_C(U, y, seed=self.seed)
            m = _lr(self.C_).fit(U, y)
            self.coef_, self.intercept_ = m.coef_.ravel(), float(m.intercept_[0])
            return self
        U, Vu = self.pre.transform(X, V)
        self.tau2_ = _reliability(U, Vu)
        rng = np.random.default_rng(self.seed)
        if self.method == "v3f":
            Us, Vs = _shrink(U, Vu, self.tau2_)
            self.C_ = self.C or select_C(Us, y, seed=self.seed)
            reps = [Us] + [Us + rng.standard_normal(Us.shape) * np.sqrt(Vs) for _ in range(8)]
            Xa = np.vstack(reps)
            ya = np.tile(y, 9)
            wa = np.concatenate([np.ones(len(y))] + [np.full(len(y), 1 / 8)] * 8)
            m = _lr(self.C_).fit(Xa, ya, sample_weight=wa)
            self.coef_, self.intercept_ = m.coef_.ravel(), float(m.intercept_[0])
            return self
        if self.method in ("k2", "prop_only"):
            # K2: naive coefficients, error-propagated prediction
            self.C_ = self.C or select_C(U, y, seed=self.seed)
            m = _lr(self.C_).fit(U, y)
            self.coef_, self.intercept_ = m.coef_.ravel(), float(m.intercept_[0])
            return self
        if self.method in ("k2_simex", "simex_only"):
            self.C_ = self.C or select_C(U, y, seed=self.seed)
            lams = (0.0,) + SIMEX_LAMBDAS
            thetas = []
            for lam in lams:
                if lam == 0.0:
                    m = _lr(self.C_).fit(U, y)
                    thetas.append(np.r_[m.intercept_, m.coef_.ravel()])
                    continue
                acc = []
                for _ in range(self.simex_B):
                    Ub = U + np.sqrt(lam * Vu) * rng.standard_normal(U.shape)
                    m = _lr(self.C_).fit(Ub, y)
                    acc.append(np.r_[m.intercept_, m.coef_.ravel()])
                thetas.append(np.mean(acc, axis=0))
            thetas = np.asarray(thetas)
            lam_arr = np.asarray(lams)
            naive = thetas[0]
            # quadratic extrapolation to lambda = -1, linear fallback if unstable
            Q = np.vstack([np.ones_like(lam_arr), lam_arr, lam_arr ** 2]).T
            coefq, *_ = np.linalg.lstsq(Q, thetas, rcond=None)
            ext = coefq[0] - coefq[1] + coefq[2]
            if np.linalg.norm(ext[1:]) > 3.0 * max(np.linalg.norm(naive[1:]), 1e-8):
                L = np.vstack([np.ones_like(lam_arr), lam_arr]).T
                coefl, *_ = np.linalg.lstsq(L, thetas, rcond=None)
                ext = coefl[0] - coefl[1]
                self.extrapolation_ = "linear"
            else:
                self.extrapolation_ = "quadratic"
            self.intercept_, self.coef_ = float(ext[0]), ext[1:]
            self.simex_path_ = thetas
            return self
        raise ValueError(self.method)

    # -------------------------------------------------------------------------------------
    def predict(self, X, V=None):
        """Returns (probability, reliability score = predictive logit SD; 0 for plain)."""
        if self.method in ("plain", "simex_only"):
            # simex_only (ablation): SIMEX coefficients applied to the observed features
            U = self.pre.transform(X)
            eta = self.intercept_ + U @ self.coef_
            return 1 / (1 + np.exp(-eta)), np.zeros(len(U))
        if V is None:
            raise ValueError("method %s needs within-patient variances" % self.method)
        U, Vu = self.pre.transform(X, V)
        if self.method == "v3f":
            Us, Vs = _shrink(U, Vu, self.tau2_)
            eta = self.intercept_ + Us @ self.coef_
            s2 = Vs @ (self.coef_ ** 2)
            return 1 / (1 + np.exp(-eta)), np.sqrt(s2)
        Us, Vs = _shrink(U, Vu, self.tau2_)
        eta = self.intercept_ + Us @ self.coef_
        s2 = Vs @ (self.coef_ ** 2)
        p = 1 / (1 + np.exp(-eta / np.sqrt(1 + np.pi * s2 / 8)))
        return p, np.sqrt(s2)


def nested_lopo(X, y, groups, method, V=None, seed=0, C=None):
    """Outer leave-one-patient-out with inner C selection; returns OOF probabilities and
    reliability scores."""
    y = np.asarray(y).astype(int)
    n = len(y)
    p = np.empty(n)
    s = np.empty(n)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for i in range(n):
            tr = np.setdiff1d(np.arange(n), [i])
            clf = PatientClassifier(groups, method=method, seed=seed, C=C)
            clf.fit(X[tr], y[tr], None if V is None else V[tr])
            pi, si = clf.predict(X[[i]], None if V is None else V[[i]])
            p[i], s[i] = pi[0], si[0]
    return p, s
