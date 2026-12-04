"""Gated forcing f * g(t) (gate_kind / gate_tau), kappa_scope and the sparse gated init.

Numbering follows the gated-forcing plan (T1 = the existing suite, unchanged).
"""
import os
import sys

import numpy as np
import pytest

jax = pytest.importorskip("jax")

from scipy.integrate import solve_ivp  # noqa: E402

from COMIND_transformer import jax_core as jc  # noqa: E402
from COMIND_transformer.initialization import initial_values  # noqa: E402
from COMIND_transformer.optimizer_jax import _KappaLayout, solve_trajectories_jax  # noqa: E402
from COMIND_transformer.subtyping_em_transformer import SubtypingEM  # noqa: E402
from COMIND_transformer.utils import (  # noqa: E402
    gate_values,
    make_gate_spec,
    snap_gate_tau,
    solve_system,
)

sys.path.insert(0, os.path.dirname(__file__))
from test_zsym_weights import _packed  # noqa: E402

B_CONN, B_DISC = 4, 2
B = B_CONN + B_DISC
T_MAX, STEP = 30.0, 0.05


def _toy_K():
    """Chain over the 4 connected nodes; nodes 4 and 5 are disconnected (zero rows/cols)."""
    K = np.zeros((B, B))
    for b in range(B_CONN - 1):
        K[b, b + 1] = K[b + 1, b] = 1.0
    return K


def _mask():
    return (np.abs(_toy_K()).sum(axis=1) > 0).astype(float)


def _t_span():
    return np.linspace(0.0, T_MAX, int(T_MAX / STEP))


def _F():
    F = np.zeros((2, B))
    F[0, 0] = 0.3
    F[1, B_CONN - 1] = 0.3
    F[:, B_CONN] = 0.03
    F[:, B_CONN + 1] = [0.05, 0.02]
    return F


KAPPA = np.array([0.0, 0.0, 0.0, 0.0, 0.04, 0.02])
SK = 0.4


def _gate(kind, tau):
    return make_gate_spec(kind, snap_gate_tau(kind, tau, _t_span()), _mask())


def _rk4(gate, F=None, kappa=KAPPA, sK=SK):
    F = _F() if F is None else F
    return np.asarray(solve_trajectories_jax(list(F), kappa, sK, _toy_K(), _t_span(), gate=gate))


def _lsoda(gate, F=None, kappa=KAPPA, sK=SK):
    F = _F() if F is None else F
    return np.stack([
        solve_system(np.zeros(B), F[z], _toy_K(), _t_span(), sK, kappa, gate=gate).T
        for z in range(F.shape[0])
    ])


def _tight_reference(gate, F=None):
    F = _F() if F is None else F
    K_eff = SK * _toy_K() + np.diag(KAPPA)

    def rhs(t, x, f):
        x = np.clip(x, 0.0, 1.0 - 1e-9)
        return (1.0 - x) * (K_eff @ x + f * gate_values(t, gate))

    out = []
    for f in F:
        sol = solve_ivp(rhs, [0.0, T_MAX], np.zeros(B), t_eval=_t_span(), args=(f,),
                        method="DOP853", rtol=1e-11, atol=1e-12, max_step=0.01)
        out.append(sol.y.T)
    return np.stack(out)


# T2. A gate that never closes is the ungated model ------------------------------

def test_gate_that_never_closes_matches_no_gate():
    base_rk, base_ls = _rk4(None), _lsoda(None)
    for gate in (_gate("exp", 1e9), make_gate_spec("step", T_MAX + 1.0, _mask())):
        assert np.max(np.abs(_rk4(gate) - base_rk)) < 1e-8
    # LSODA: the step gate with T > t_max is the same ODE; exp(-t / 1e9) is 1 - O(3e-8).
    assert np.max(np.abs(_lsoda(make_gate_spec("step", T_MAX + 1.0, _mask())) - base_ls)) < 1e-8
    assert np.max(np.abs(_lsoda(_gate("exp", 1e9)) - base_ls)) < 1e-6


# T3. JAX RK4 vs LSODA, both gate kinds -------------------------------------------

@pytest.mark.parametrize("kind,tau", [("exp", 2.0), ("step", 3.3)])
def test_rk4_and_lsoda_agree(kind, tau):
    """RK4 matches a tight reference to 1e-6. ``solve_system`` runs LSODA at
    solve_ivp's default rtol=1e-3, so it is checked against the same reference
    at that level (the ungated LSODA differs from RK4 by ~5e-4 on this toy)."""
    gate = _gate(kind, tau)
    ref = _tight_reference(gate)
    rk, ls = _rk4(gate), _lsoda(gate)
    assert np.max(np.abs(rk - ref)) < 1e-6
    assert np.max(np.abs(ls - ref)) < 3e-3
    # The gate visibly changes the connected nodes.
    assert np.max(np.abs(rk - _rk4(None))[:, :, :B_CONN]) > 0.05


def test_step_gate_is_exact_on_grid():
    """With T on the grid, the step gate's RK4 equals two ungated-style pieces."""
    gate = _gate("step", 2.0)
    i_T = int(round(gate.tau / (_t_span()[1] - _t_span()[0])))
    rk = _rk4(gate)
    ref = _tight_reference(gate)
    assert np.max(np.abs(rk[:, : i_T + 1] - ref[:, : i_T + 1])) < 1e-8


# T4. Exact gradient of the gated cluster loss -----------------------------------

def test_cluster_loss_grad_matches_finite_differences():
    rng = np.random.default_rng(3)
    t_span = _t_span()
    _, h, n_steps = jc.grid_from_t_span(t_span)
    traj = _rk4(_gate("exp", 2.0))
    pats = []
    for i in range(12):
        z, b0 = i % 2, rng.uniform(0, 20)
        dt = np.array([0.0, 1.5])
        x = np.array([[np.interp(b0 + d, t_span, traj[z, :, b]) for b in range(B)] for d in dt])
        pats.append({"X_obs": x + rng.normal(0, 0.02, x.shape), "dt": dt, "beta": b0, "z": z})
    _, _, _, data, meta = _packed(pats)
    beta = jc.pad_beta(np.array([p["beta"] for p in pats]), meta["P"])
    assign = jc.pad_assignments(np.array([p["z"] for p in pats]), meta["P"])
    hyp = jc.make_hyp(lambda_f=0.1)
    G = jc.to_jax_gate(_gate("exp", 2.0))
    args = (jc.f64(np.ones(B)), jc.f64(KAPPA), jc.f64(SK), beta, assign, data,
            jc.f64(_toy_K()), hyp, jc.f64(h))
    F0 = _F() + 0.01

    def loss(F):
        return float(jc.cluster_loss(jc.f64(F), *args, n_steps=n_steps, gate=G))

    _, g = jc._cluster_vg(jc.f64(F0), *args, n_steps=n_steps, gate=G)
    g = np.asarray(g)
    eps = 1e-6
    g_fd = np.zeros_like(F0)
    for idx in np.ndindex(F0.shape):
        Fp, Fm = F0.copy(), F0.copy()
        Fp[idx] += eps
        Fm[idx] -= eps
        g_fd[idx] = (loss(Fp) - loss(Fm)) / (2 * eps)
    np.testing.assert_allclose(g, g_fd, rtol=1e-5, atol=1e-5 * np.max(np.abs(g_fd)))


# T5. Disconnected nodes are never gated ------------------------------------------

@pytest.mark.parametrize("kind", ["exp", "step"])
def test_disconnected_nodes_ignore_gate(kind):
    """Exact on RK4. LSODA picks its steps for the whole coupled system, so gating the
    connected nodes moves the disconnected ones within its rtol=1e-3 error only."""
    gate = _gate(kind, 2.0)
    for solve, atol in ((_rk4, 1e-12), (_lsoda, 1e-4)):
        a, b = solve(gate), solve(None)
        np.testing.assert_allclose(a[:, :, B_CONN:], b[:, :, B_CONN:], rtol=0, atol=atol)


def test_gate_kind_and_tau_do_not_recompile():
    _rk4(_gate("exp", 2.0))
    before = jc._traj_jit._cache_size()
    _rk4(_gate("exp", 3.0))
    _rk4(_gate("step", 4.0))
    assert jc._traj_jit._cache_size() == before


# Small gated EM fixture ------------------------------------------------------------

def _gated_patients(kind="exp", tau=2.0, seed=0, n_pat=60):
    rng = np.random.default_rng(seed)
    t_span = _t_span()
    traj = _rk4(_gate(kind, tau))
    s_true = np.full(B, 2.0)
    pats = []
    for i in range(n_pat):
        z, b0 = i % 2, rng.uniform(0, 20)
        dt = np.array([0.0, 1.0, 2.0])
        x = np.array([[np.interp(b0 + d, t_span, traj[z, :, b]) for b in range(B)] for d in dt])
        pats.append({"id": i, "X_obs": s_true * (2 * x - 1) + rng.normal(0, 0.05, x.shape),
                     "dt": dt, "cog": np.zeros((3, 1)), "initial_beta": b0})
    return pats


def _gated_em(**kw):
    args = dict(K=_toy_K(), initial_f=_F() + 0.01, initial_scalar_K=0.3,
                initial_kappa=np.full(B, 0.05), n_subtypes=2, max_iter=4, min_iter=1,
                t_max=T_MAX, step=STEP, s_lower_value=1.0, s_upper=3.0, verbose=0,
                backend="jax", obs_model="zsym", gate_kind="exp", gate_tau=2.0,
                initial_assignments=np.arange(60) % 2, rng=np.random.default_rng(0))
    args.update(kw)
    return SubtypingEM(**args)


@pytest.fixture(scope="module")
def pats():
    return _gated_patients()


@pytest.fixture(scope="module")
def fitted(pats):
    return _gated_em(transform_backend="jax").fit(pats)


def test_gated_fit_runs(fitted):
    assert np.isfinite(fitted.lse_final)
    assert fitted.lse_history[-1] <= fitted.lse_history[0]
    assert fitted.gate_tau_effective_ == 2.0
    assert getattr(fitted, "jax_nonfinite_events_", 0) == 0


# T6. kappa_scope="connected" with kappa_mode off / shared ---------------------------

def test_layout_with_kappa_mask():
    m = np.array([True, True, False, True])
    kg = [0.1, 0.3, 0.7, 0.2]
    off = _KappaLayout(4, kg, 0.5, "off", kappa_mask=m)
    assert off.bounds[:4] == [(0.0, 0.0), (0.0, 0.0), (0.0, np.inf), (0.0, 0.0)]
    assert np.allclose(off.x0, [0.0, 0.0, 0.7, 0.0, 0.5])
    sh = _KappaLayout(4, kg, 0.5, "shared", kappa_mask=m)
    assert sh.size == 3 and np.allclose(sh.x0, [0.7, 0.2, 0.5])
    kappa, sK = sh.unpack([0.9, 0.4, 0.5])
    assert np.allclose(kappa, [0.4, 0.4, 0.9, 0.4]) and sK == 0.5
    assert np.allclose(sh.grad([1.0, 2.0, 3.0, 4.0], 5.0), [3.0, 7.0, 5.0])
    # No mask: the original layouts.
    assert np.allclose(_KappaLayout(4, kg, 0.5, "shared").x0, [np.mean(kg), 0.5])


@pytest.mark.parametrize("mode", ["off", "shared"])
def test_kappa_scope_connected(pats, mode):
    em = _gated_em(kappa_mode=mode, kappa_scope="connected",
                   initial_kappa=np.linspace(0.01, 0.1, B)).fit(pats)
    conn = em._connected_mask()
    k = np.asarray(em.final_kappa)
    if mode == "off":
        assert np.all(k[conn] == 0.0)
    else:
        assert np.ptp(k[conn]) == 0.0
    # Disconnected nodes keep their own kappa (free, not forced equal / zero).
    assert np.ptp(k[~conn]) > 0.0 or np.any(k[~conn] > 0.0)
    for hist_col in np.asarray(em.kappa_history).T:
        if mode == "off":
            assert np.all(hist_col[conn] == 0.0)


# T7. save -> load -> transform ------------------------------------------------------

@pytest.mark.parametrize("backend", ["jax", None])
def test_save_load_transform(fitted, pats, tmp_path, backend):
    fitted.set_params(transform_backend=backend)
    try:
        path = fitted.save(str(tmp_path / "gated.npz"))
        loaded = SubtypingEM.load(path)
        assert loaded.gate_kind == "exp" and loaded.gate_tau == 2.0
        assert loaded.gate_tau_effective_ == 2.0
        held = pats[:10]
        a, b = fitted.transform(held), loaded.transform(held)
        np.testing.assert_allclose(a["beta"], b["beta"], rtol=0, atol=1e-10)
        assert np.array_equal(a["subtype"], b["subtype"])
        if backend == "jax":  # the fit scored CVIC on RK4; a loaded model must too
            np.testing.assert_allclose(fitted.score_cvic(held), loaded.score_cvic(held),
                                       rtol=1e-8)
    finally:
        fitted.set_params(transform_backend="jax")


def test_numpy_and_jax_transform_agree(fitted, pats):
    held = pats[:10]
    a = fitted.transform(held)
    fitted.set_params(transform_backend=None)
    try:
        b = fitted.transform(held)
    finally:
        fitted.set_params(transform_backend="jax")
    assert np.mean(a["subtype"] == b["subtype"]) >= 0.9
    assert np.median(np.abs(a["beta"] - b["beta"])) < 0.1


# T8. Step T off the grid ------------------------------------------------------------

def test_step_tau_snapped_to_grid(pats):
    em = _gated_em(gate_kind="step", gate_tau=2.013, max_iter=2).fit(pats)
    h = em.t_span[1] - em.t_span[0]
    T = em.gate_tau_effective_
    assert T != 2.013
    assert abs(T / h - round(T / h)) < 1e-9
    assert abs(T - 2.013) <= h / 2 + 1e-12
    assert np.isfinite(em.lse_final)


# T9. Sparse initialization -----------------------------------------------------------

def _sparse_spec(n_seeds=2, value=0.025):
    return dict(connected=_mask().astype(bool), n_seeds=n_seeds, seed_value=value)


@pytest.mark.parametrize("restart", [0, 1, 3])
def test_sparse_init_seeds(pats, restart):
    spec = _sparse_spec()
    start = initial_values(restart, pats, 2, np.zeros(B), np.arange(B_CONN), 0.25, 7,
                           zsym_s0=2.0, sparse_seed=spec)
    f0 = start["initial_f"]
    conn = spec["connected"]
    seed_sets = []
    for z in range(2):
        nz = np.flatnonzero(f0[z, conn])
        assert nz.size == spec["n_seeds"]
        assert np.allclose(f0[z, conn][nz], spec["seed_value"])
        seed_sets.append(set(nz.tolist()))
        assert np.all(f0[z, ~conn] > 0)  # disconnected nodes keep the usual start
    assert seed_sets[0] != seed_sets[1]


def test_sparse_init_off_without_gate(pats):
    a = initial_values(1, pats, 2, np.zeros(B), np.arange(B_CONN), 0.25, 7, zsym_s0=2.0)
    assert np.all(a["initial_f"] > 0)


def test_gated_kmeans_fit_starts_sparse(pats):
    em = SubtypingEM(
        K=_toy_K(), n_subtypes=2, max_iter=2, min_iter=1, t_max=T_MAX, step=STEP,
        s_lower_value=1.0, s_upper=3.0, verbose=0, backend="jax", obs_model="zsym",
        init="kmeans", n_init=2, random_state=3, init_pattern_cols=np.arange(B_CONN),
        gate_kind="exp", gate_tau=2.0, n_seeds=1, seed_dose=0.05,
        transform_backend="jax",
    ).fit(pats)
    f0 = np.asarray(em.chosen_initial_f_)
    conn = em._connected_mask()
    assert np.all(np.sum(f0[:, conn] > 0, axis=1) == 1)
    assert np.allclose(f0[:, conn].max(axis=1), 0.05 / 2.0)


# Validation ----------------------------------------------------------------------------

def test_validation():
    K = _toy_K()
    with pytest.raises(ValueError, match="gate_kind requires backend='jax'"):
        SubtypingEM(K=K, n_subtypes=2, backend="numpy", gate_kind="exp")
    with pytest.raises(ValueError, match="gate_kind must be"):
        SubtypingEM(K=K, n_subtypes=2, backend="jax", gate_kind="ramp")
    with pytest.raises(ValueError, match="gate_tau"):
        SubtypingEM(K=K, n_subtypes=2, backend="jax", gate_kind="exp", gate_tau=0.0)
    with pytest.raises(ValueError, match="kappa_scope"):
        SubtypingEM(K=K, n_subtypes=2, backend="jax", kappa_scope="some")
    em = SubtypingEM(K=K, n_subtypes=2, backend="numpy")
    assert em._gate() is None and em.gate_kind is None


def test_gate_diagnostics(fitted):
    from COMIND_transformer.experiment.diagnostics import gate_diagnostics, json_safe
    d = gate_diagnostics(fitted)
    json_safe(d)
    assert d["gate_kind"] == "exp" and d["gate_tau_effective"] == 2.0
    assert 0.0 <= d["f_frac_zero"] <= 1.0 and len(d["f_n90"]) == 2
    assert all(1 <= n <= B_CONN for n in d["f_n90"])
    assert 0.0 <= d["traj_inflection_frac"] <= 1.0
    # chain K: rho = 2 cos(pi / 5); kappa on connected nodes adds its mean
    rho = 2 * np.cos(np.pi / 5)
    k = np.asarray(fitted.final_kappa)[:B_CONN].mean()
    assert np.isclose(d["network_rate"], fitted.final_scalar_K * rho + k)
