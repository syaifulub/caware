"""Monte Carlo error propagation (MC-K2) for any probabilistic learner.

K2 (caware.models) propagates each patient's within-sample measurement variance through a logistic model in closed
form. MC-K2 does the same for any learner f trained on the observed (standardized, group-weighted) features U:
for a new patient with observed U and variances V, the true features are drawn from the Gaussian posterior used by
K2, x | U ~ N(r U, r V) with r = tau^2 / (tau^2 + V) (training-estimated tau^2, training mean 0), and the predicted
probability is the average of f over M draws: p = mean_m f(x_m). For a logistic f this approximates K2's probit
closed form; for trees and boosting it is the only way to propagate the variance. Learners are trained on the
observed training features, as K2 trains on them ("ordinary coefficients").

Learners (hyperparameters fixed in advance, no tuning on outcomes except the frozen inner C selection for the
penalized logistic and elastic-net models):
  logistic  L2 logistic regression, C by stratified threefold inner CV over {0.05, 0.5, 5, 50} (as caware.models)
  enet      elastic-net logistic (saga, l1_ratio 0.5), same C grid and inner CV
  rf        random forest, 300 trees, max_depth 3, min_samples_leaf 2
  gbm       histogram gradient boosting (scikit-learn implementation of the LightGBM algorithm), max_depth 2, learning_rate 0.05, max_iter 100, min_samples_leaf 3
"""
import warnings

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from caware.models import Preprocessor, _reliability, select_C

LEARNERS = ("logistic", "enet", "rf", "gbm")


def _make(name, C=None, seed=0):
    if name == "logistic":
        return LogisticRegression(C=C, solver="liblinear", max_iter=1000)
    if name == "enet":
        return LogisticRegression(C=C, penalty="elasticnet", l1_ratio=0.5, solver="saga", max_iter=5000)
    if name == "rf":
        return RandomForestClassifier(n_estimators=300, max_depth=3, min_samples_leaf=2, random_state=seed, n_jobs=1)
    if name == "gbm":
        return HistGradientBoostingClassifier(max_depth=2, learning_rate=0.05, max_iter=100, min_samples_leaf=3,
                                              early_stopping=False, random_state=seed)
    raise ValueError(name)


def _select_C_enet(U, y, seed=0, grid=(0.05, 0.5, 5.0, 50.0)):
    from sklearn.model_selection import StratifiedKFold
    from sklearn.metrics import log_loss
    k = min(3, int(np.bincount(y).min()))
    if k < 2:
        return 0.5
    best, bc = np.inf, 0.5
    for C in grid:
        ll = []
        for tr, te in StratifiedKFold(k, shuffle=True, random_state=seed).split(U, y):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                m = _make("enet", C).fit(U[tr], y[tr])
            ll.append(log_loss(y[te], m.predict_proba(U[te])[:, 1], labels=[0, 1]))
        if np.mean(ll) < best:
            best, bc = np.mean(ll), C
    return bc


class AnyLearner:
    def __init__(self, learner, groups, M=50, seed=0):
        self.name, self.pre, self.M, self.seed = learner, Preprocessor(groups), M, seed

    def fit(self, X, y, V=None):
        y = np.asarray(y).astype(int)
        self.pre.fit(X)
        if V is not None:
            U, Vu = self.pre.transform(X, V)
            self.tau2_ = _reliability(U, Vu)
        else:
            U = self.pre.transform(X)
        C = None
        if self.name == "logistic":
            C = select_C(U, y, seed=self.seed)
        elif self.name == "enet":
            C = _select_C_enet(U, y, seed=self.seed)
        self.C_ = C
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.model_ = _make(self.name, C, self.seed).fit(U, y)
        return self

    def predict_plain(self, X):
        return self.model_.predict_proba(self.pre.transform(X))[:, 1]

    def predict_mck2(self, X, V):
        U, Vu = self.pre.transform(X, V)
        r = self.tau2_ / (self.tau2_ + Vu + 1e-12)
        mu, sd = r * U, np.sqrt(r * Vu)
        rng = np.random.default_rng(self.seed + 17)
        n, d = U.shape
        draws = mu[None] + sd[None] * rng.standard_normal((self.M, n, d))
        p = self.model_.predict_proba(draws.reshape(-1, d))[:, 1].reshape(self.M, n)
        return p.mean(0)
