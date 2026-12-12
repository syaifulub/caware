"""Unit tests for the coverage-aware package (run: python -m pytest -q tests)."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from caware import features as F  # noqa: E402
from caware import theory as T  # noqa: E402
from caware.models import PatientClassifier  # noqa: E402
from caware.evaluation import calibration_slope, subsample_patient  # noqa: E402


def zipf_counts(rng, n_obs, n_types=30000, a=1.1):
    w = 1.0 / np.arange(1, n_types + 1) ** a
    draw = rng.choice(n_types, size=n_obs, p=w / w.sum())
    return np.bincount(draw)[np.bincount(draw) > 0]


def test_coverage_full_when_no_singletons():
    assert F.coverage_observed(np.array([2, 3, 5])) == 1.0


def test_coverage_matches_good_turing_order():
    x = np.array([1, 1, 1, 2, 2, 5, 10])
    c = F.coverage_observed(x)
    assert 0 < c < 1
    assert abs(c - (1 - 3 / x.sum())) < 0.05  # close to the Good-Turing value 1 - f1/n


def test_coverage_at_interpolates_monotonically():
    x = zipf_counts(np.random.default_rng(1), 2000)
    cs = [F.coverage_at(x, m) for m in (100, 500, 1000, 1999)]
    assert all(a <= b + 1e-12 for a, b in zip(cs, cs[1:]))
    assert abs(cs[-1] - F.coverage_observed(x)) < 0.02


def test_chao1_not_below_observed_richness():
    x = zipf_counts(np.random.default_rng(2), 1000)
    s_hat, f0 = F.chao1(x)  # returns (richness estimate, unseen-class estimate)
    assert s_hat >= len(x) and f0 >= 0


def test_k1_descriptors_depth_invariant_in_expectation():
    """K1 Gini-Simpson and dominance change little under 25% subsampling, the plug-in Gini-Simpson more."""
    rng = np.random.default_rng(3)
    w = 1.0 / np.arange(1, 30001) ** 1.1
    obs = rng.choice(30000, size=4000, p=w / w.sum())
    full = F.clone_counts(obs.astype(str))
    c_star = 0.5 * F.coverage_observed(full)
    k_full = F.tcr_depth_invariant(full, c_star)
    n_full = F.tcr_naive(full)
    ks, ns = [], []
    for s in range(20):
        sub = F.clone_counts(rng.choice(obs, size=1000, replace=False).astype(str))
        ks.append(F.tcr_depth_invariant(sub, c_star))
        ns.append(F.tcr_naive(sub))
    k_change = np.abs(np.mean(ks, axis=0) - k_full)
    n_change = np.abs(np.mean(ns, axis=0) - n_full)
    assert k_change[1] < n_change[1]  # unbiased vs plug-in Gini-Simpson
    assert k_change[1] < 0.01


def test_clr_sums_to_zero():
    ct = np.array(["CD8"] * 50 + ["CD4"] * 30 + ["NK"] * 10 + ["Mono"] * 20 + ["Other"] * 5)
    v = F.composition_clr(ct)
    alpha = 0.5
    counts = np.array([50, 30, 10, 20, 5], float) + alpha
    lp = np.log(counts / counts.sum())
    assert np.allclose(v, (lp - lp.mean())[:4])
    ct2 = np.r_[ct, ["CD8"] * 50]
    assert F.composition_clr(ct2)[0] > v[0]


def test_proposition2_identity_and_direction():
    assert T.slope_shift(1.0, 1.0, 0.2, 0.2) == pytest.approx(1.0)
    assert T.slope_shift(1.0, 1.0, 0.2, 0.8) < 1.0
    assert T.slope_shift(1.0, 1.0, 0.8, 0.2) > 1.0


def test_corollary1_coefficient_correction_below_one():
    assert T.slope_corrected(1.0, 1.0, 0.3) < 1.0


def test_corollary3_root():
    n1 = T.min_cells_for_slope(0.9, 0.01, 1000, 1.0)
    sigma2 = 1.0 / 0.01
    assert T.slope_shift(1.0, 1.0, sigma2 / 1000, sigma2 / n1) == pytest.approx(0.9, abs=1e-6)
    assert n1 < 1000


def test_model_based_auc_extremes():
    p = np.array([0.0, 0.0, 1.0, 1.0])
    assert T.model_based_auc(np.array([0.1, 0.2, 0.8, 0.9]), p) == pytest.approx(1.0)
    assert T.model_based_auc(np.array([0.9, 0.8, 0.2, 0.1]), p) == pytest.approx(0.0)


def test_calibration_slope_of_true_probabilities_near_one():
    rng = np.random.default_rng(4)
    p = 1 / (1 + np.exp(-rng.normal(0, 1.5, 20000)))
    y = (rng.random(20000) < p).astype(int)
    assert calibration_slope(y, p) == pytest.approx(1.0, abs=0.05)


def test_subsample_patient_fraction():
    z = np.zeros((1000, 3))
    ct = np.array(["CD8"] * 1000)
    cl = np.array([str(i % 50) for i in range(600)])
    z2, ct2, cl2 = subsample_patient(z, ct, cl, 0.25, 0.1, rng=0)
    assert len(z2) == 250 and len(ct2) == 250 and len(cl2) == 60


def test_classifier_k2_shrinks_noisy_patients_toward_prevalence():
    rng = np.random.default_rng(5)
    n = 200
    x = rng.normal(size=(n, 2))
    y = (rng.random(n) < 1 / (1 + np.exp(-2 * x[:, 0]))).astype(int)
    V = np.full((n, 2), 0.05)
    clf = PatientClassifier(np.array([0, 1]), method="k2", seed=0).fit(x, y, V)
    xt = np.array([[2.0, 0.0], [2.0, 0.0]])
    p, _ = clf.predict(xt, np.array([[0.01, 0.01], [5.0, 5.0]]))
    assert abs(p[1] - y.mean()) < abs(p[0] - y.mean())
