"""``transform_backend="jax"`` puts the scoring trajectories on the fit's RK4 too."""

import numpy as np
import pytest

pytest.importorskip("jax")

from test_transform_jax import fitted_model  # noqa: E402

from COMIND_transformer import subtyping_em_transformer as sem  # noqa: E402
from COMIND_transformer.optimizer_jax import solve_trajectories_jax  # noqa: E402


def _no_lsoda(*a, **k):
    raise AssertionError("LSODA solve on a transform_backend='jax' scoring path")


def test_score_trajectories_jax_matches_rk4_and_lsoda():
    em, X, trajs = fitted_model(n_patients=20)
    em.transform_backend = "jax"
    got = em._score_trajectories()
    rk4 = np.asarray(solve_trajectories_jax(em.cluster_f, em.final_kappa, em.final_scalar_K,
                                            em.K, em.t_span))
    for z, x in enumerate(got):
        assert x.shape == trajs[z].shape
        np.testing.assert_array_equal(x, rk4[z].T)
        np.testing.assert_allclose(x, trajs[z], atol=1e-3)
    em.transform_backend = None
    for z, x in enumerate(em._score_trajectories()):
        np.testing.assert_allclose(x, trajs[z], atol=1e-6)


def test_scoring_paths_skip_lsoda(monkeypatch):
    em, X, _ = fitted_model(n_patients=20)
    em.transform_backend = "jax"
    monkeypatch.setattr(sem, "solve_system", _no_lsoda)
    out = em.transform(X)
    lse = em._compute_val_score(X, out["beta"], out["subtype"])
    sse, n = em.sse_per_biomarker(X, transformed=out)
    assert np.isfinite(lse) and np.all(np.isfinite(sse)) and n.sum() > 0
    assert np.isclose(sse.sum(), lse)
