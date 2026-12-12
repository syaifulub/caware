"""Minimum sample size for developing each pre-specified model (Riley et al. 2020, BMJ 368:m441).

Anticipated Cox-Snell R^2 is derived from an anticipated AUROC by simulation (Riley, Van Calster & Collins 2021,
Stat Med 40:859-864): the linear predictor is N(0,1) in non-events and N(sqrt(2)*Phi^-1(C),1) in events, a logistic
model is fitted to a large sample and R^2_CS = 1 - exp(-LR/n).
Criteria: (i) expected uniform shrinkage >= 0.9; (ii) optimism in Nagelkerke R^2 <= 0.05; (iii) overall risk
estimated within +-0.05. Also reports the number of parameters a cohort of 29 (13 events) supports under (i).
Writes results_sim/sample_size_development.csv.
"""
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression

PHI = 13 / 29  # development prevalence of long-term response
N_DEV = 29
rng = np.random.default_rng(2020)


def r2cs_from_auc(auc, phi, n=400_000):
    y = (rng.random(n) < phi).astype(int)
    mu = np.sqrt(2) * norm.ppf(auc)
    lp = rng.standard_normal(n) + mu * y
    m = LogisticRegression(C=1e6, max_iter=1000).fit(lp[:, None], y)
    p = m.predict_proba(lp[:, None])[:, 1]
    ll1 = np.sum(y * np.log(p) + (1 - y) * np.log(1 - p))
    p0 = y.mean()
    ll0 = np.sum(y * np.log(p0) + (1 - y) * np.log(1 - p0))
    return 1 - np.exp(-2 * (ll1 - ll0) / n)


def max_r2cs(phi):
    return 1 - (phi ** phi * (1 - phi) ** (1 - phi)) ** 2


MODELS = {"single feature (CD8 share or CD8A)": 1, "coverage-only control": 3,
          "K1+K2 or naive, 20-marker panel (2x20 RNA + 3 TCR + 4 CLR)": 47}
rows = []
for auc in (0.65, 0.70, 0.75, 0.80):
    r2 = r2cs_from_auc(auc, PHI)
    mx = max_r2cs(PHI)
    s_ii = r2 / (r2 + 0.05 * mx)
    for name, p in MODELS.items():
        n_i = p / ((0.9 - 1) * np.log(1 - r2 / 0.9))
        n_ii = p / ((s_ii - 1) * np.log(1 - r2 / s_ii))
        n_iii = (1.96 / 0.05) ** 2 * PHI * (1 - PHI)
        rows.append({"anticipated_AUROC": auc, "R2_CS": r2, "max_R2_CS": mx, "model": name, "parameters": p,
                     "n_crit_i": int(np.ceil(n_i)), "n_crit_ii": int(np.ceil(n_ii)), "n_crit_iii": int(np.ceil(n_iii)),
                     "n_required": int(np.ceil(max(n_i, n_ii, n_iii))),
                     "events_required": int(np.ceil(max(n_i, n_ii, n_iii) * PHI)),
                     "parameters_supported_n29": N_DEV * (0.9 - 1) * np.log(1 - r2 / 0.9)})
d = pd.DataFrame(rows)
d.to_csv("results_sim/sample_size_development.csv", index=False)
pd.set_option("display.width", 200)
print(d.to_string())
