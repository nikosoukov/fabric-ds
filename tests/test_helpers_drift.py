import numpy as np

from ds_helpers.drift import drift_status, psi_edges, psi_from_edges


def test_psi_identical_is_zero():
    rng = np.random.default_rng(2)
    reference = rng.beta(2, 20, 50_000)
    edges = psi_edges(reference)
    assert len(edges) == 9
    assert psi_from_edges(edges, rng.beta(2, 20, 50_000)) < 0.01


def test_psi_shifted_exceeds_warn():
    rng = np.random.default_rng(2)
    edges = psi_edges(rng.beta(2, 20, 50_000))
    assert psi_from_edges(edges, rng.beta(3, 20, 50_000)) > 0.10


def test_drift_status_boundaries():
    assert drift_status(0.09) == "ok"
    assert drift_status(0.10) == "warn"
    assert drift_status(0.249) == "warn"
    assert drift_status(0.25) == "fail"
