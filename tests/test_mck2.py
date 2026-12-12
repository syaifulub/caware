import numpy as np

from caware.models import PatientClassifier
from caware_ext.mck2 import AnyLearner, LEARNERS


def _data(n=200, seed=1):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 3))
    V = rng.uniform(0.05, 1.5, (n, 3))
    w = x + rng.normal(size=(n, 3)) * np.sqrt(V)
    y = (rng.random(n) < 1 / (1 + np.exp(-(1.5 * x[:, 0] - x[:, 1])))).astype(int)
    return w, V, y, np.array([0, 0, 1])


def test_mck2_matches_analytic_k2_for_logistic():
    w, V, y, g = _data()
    p_an, _ = PatientClassifier(g, "k2", seed=0).fit(w, y, V).predict(w, V)
    p_mc = AnyLearner("logistic", g, M=2000, seed=0).fit(w, y, V).predict_mck2(w, V)
    assert np.abs(p_an - p_mc).max() < 0.02


def test_all_learners_run_and_return_probabilities():
    w, V, y, g = _data(80)
    for lr in LEARNERS:
        al = AnyLearner(lr, g, M=10, seed=0).fit(w, y, V)
        for p in (al.predict_plain(w), al.predict_mck2(w, V)):
            assert p.shape == (80,) and np.all((p >= 0) & (p <= 1))


def test_zero_variance_reduces_to_plain():
    w, V, y, g = _data(80)
    al = AnyLearner("rf", g, M=5, seed=0).fit(w, y, V)
    assert np.allclose(al.predict_mck2(w, np.zeros_like(V)), al.predict_plain(w))
