"""Tests for the network-role options: kappa_mode, scalar_K_fixed and f_mask (JAX only)."""
import os
import sys

import numpy as np
import pytest

pytest.importorskip("jax")

from COMIND_transformer.optimizer_jax import _KappaLayout  # noqa: E402
from COMIND_transformer.subtyping_em_transformer import SubtypingEM  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
from test_zsym_weights import _zsym_em, _zsym_toy  # noqa: E402


@pytest.fixture(scope="module")
def toy():
    return _zsym_toy([1.5, 2.5, 1.5, 2.5])


def test_layout_default_is_identity():
    lay = _KappaLayout(3, [0.1, 0.2, 0.3], 0.5)
    assert lay.size == 4
    assert np.allclose(lay.x0, [0.1, 0.2, 0.3, 0.5])
    kappa, sK = lay.unpack(lay.x0)
    assert np.allclose(kappa, [0.1, 0.2, 0.3]) and sK == 0.5
    assert np.allclose(lay.grad([1.0, 2.0, 3.0], 4.0), [1, 2, 3, 4])


def test_layout_shared_off_fixed():
    lay = _KappaLayout(3, [0.1, 0.2, 0.3], 0.5, "shared", scalar_K_fixed=0.2)
    assert lay.size == 2 and np.allclose(lay.x0, [0.2, 0.2])
    assert lay.bounds[-1] == (0.2, 0.2)
    kappa, _ = lay.unpack([0.7, 0.2])
    assert np.allclose(kappa, 0.7)
    assert np.allclose(lay.grad([1.0, 2.0, 3.0], 4.0), [6.0, 4.0])
    off = _KappaLayout(3, [0.1, 0.2, 0.3], 0.5, "off")
    assert np.allclose(off.x0[:3], 0) and all(b == (0.0, 0.0) for b in off.bounds[:3])


@pytest.mark.parametrize("obs_model", ["zsym", "scale"])
def test_em_respects_options(toy, obs_model):
    B = toy["K"].shape[0]
    mask = np.array([True, False, True, True])
    kw = dict(max_iter=6, min_iter=1, obs_model=obs_model)
    if obs_model == "scale":
        kw.update(s_lower_value=None, s_upper=None)
    em = _zsym_em(toy, kappa_mode="shared", scalar_K_fixed=0.3, f_mask=mask,
                  initial_kappa=np.linspace(0, 0.2, B), **kw).fit(toy["pats"])
    assert np.ptp(em.final_kappa) == 0.0
    assert em.final_scalar_K == 0.3
    for f in em.cluster_f:
        assert np.all(np.ravel(f)[~mask] == 0.0)
    off = _zsym_em(toy, kappa_mode="off", initial_kappa=np.full(B, 0.1), **kw).fit(toy["pats"])
    assert np.all(off.final_kappa == 0.0)


def test_numpy_backend_rejects_options(toy):
    with pytest.raises(ValueError, match="require backend='jax'"):
        SubtypingEM(K=toy["K"], n_subtypes=2, backend="numpy", kappa_mode="shared")
    with pytest.raises(ValueError, match="kappa_mode"):
        SubtypingEM(K=toy["K"], n_subtypes=2, backend="jax", kappa_mode="bogus")
