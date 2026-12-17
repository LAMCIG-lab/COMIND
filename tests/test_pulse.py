"""Time-localized (pulse) forcing: gate_kind="pulse", gate_sigma, fitted pulse centres.

    f_zb(t) = a_zb * phi((t - o_zb) / w) / m(w),   phi(r) = (1 - r^2)^3 on |r| < 1,
    w = T sigma / (1 - sigma),   T = t_max,   m(w) = utils.pulse_norm(w, T)

Besides the usual checks (kernel, limits, RK4 against a tight reference, save /
load / transform), ``test_autodiff_matches_sensitivity_equations`` compares the
JAX reverse-mode gradient through the fixed-step RK4 solve with the gradient
from the hand-written forward sensitivity equations
``dS/dt = J S + dF/dtheta``, integrated with a tight-tolerance adaptive solver.
"""
import os
import sys

import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402

from scipy.integrate import solve_ivp  # noqa: E402

from COMIND_transformer import jax_core as jc  # noqa: E402
from COMIND_transformer.optimizer_jax import solve_trajectories_jax  # noqa: E402
from COMIND_transformer.subtyping_em_transformer import SubtypingEM  # noqa: E402
from COMIND_transformer.utils import (  # noqa: E402
    gate_for_subtype,
    gate_values,
    make_gate_spec,
    pulse_norm,
    pulse_width,
    solve_system,
    triweight,
)

sys.path.insert(0, os.path.dirname(__file__))
from test_gate import B, B_CONN, SK, STEP, T_MAX, _mask, _t_span, _toy_K  # noqa: E402

KAPPA = np.array([0.0, 0.02, 0.0, 0.01, 0.04, 0.0])


def _F():
    """Pulse magnitudes (mean forcing rates over a T-window): one seed per subtype."""
    F = np.zeros((2, B))
    F[0, 0] = 0.05
    F[1, B_CONN - 1] = 0.05
    F[:, B_CONN] = [0.02, 0.01]
    F[:, B_CONN + 1] = [0.01, 0.03]
    return F


def _offsets():
    O = np.zeros((2, B))
    O[0, 0], O[1, B_CONN - 1] = 4.0, 8.0
    O[:, B_CONN] = [2.0, 6.0]
    return O


def _pulse(sigma, offsets=None, mask=None):
    w = pulse_width(sigma, T_MAX)
    return make_gate_spec("pulse", w, _mask() if mask is None else mask,
                          offsets=_offsets() if offsets is None else offsets,
                          norm=pulse_norm(w, T_MAX))


def _rk4(gate, F=None, kappa=KAPPA, t_span=None):
    F = _F() if F is None else F
    t_span = _t_span() if t_span is None else t_span
    return np.asarray(solve_trajectories_jax(list(F), kappa, SK, _toy_K(), t_span, gate=gate))


def _reference(gate, F=None, kappa=KAPPA):
    """Tight DOP853 solve with each subtype's own centres, on ``_t_span()``."""
    F = _F() if F is None else F
    K_eff = SK * _toy_K() + np.diag(kappa)
    out = []
    for z, f in enumerate(F):
        g = gate_for_subtype(gate, z)

        def rhs(t, x):
            x = np.clip(x, 0.0, 1.0 - 1e-9)
            return (1.0 - x) * (K_eff @ x + f * gate_values(t, g))

        sol = solve_ivp(rhs, [0.0, T_MAX], np.zeros(B), t_eval=_t_span(), method="DOP853",
                        rtol=1e-12, atol=1e-14, max_step=gate.tau / 20)
        out.append(sol.y.T)
    return np.stack(out)


# Kernel and normalization -----------------------------------------------------------

def test_norm_makes_f_the_mean_rate_over_a_window():
    t = np.linspace(-T_MAX / 2, T_MAX / 2, 600001)
    for sigma in (0.01, 0.1, 0.5, 0.9, 0.99):
        w = pulse_width(sigma, T_MAX)
        mean = np.trapezoid(triweight(t / w) / pulse_norm(w, T_MAX), t) / T_MAX
        assert mean == pytest.approx(1.0, abs=1e-7), sigma
    # m(w) is continuous with a continuous slope at w = T / 2.
    e = 1e-7
    lo, mid, hi = (pulse_norm(T_MAX / 2 + d, T_MAX) for d in (-e, 0.0, e))
    assert lo == pytest.approx(mid, abs=1e-8) and hi == pytest.approx(mid, abs=1e-8)
    assert (mid - lo) / e == pytest.approx((hi - mid) / e, rel=1e-5)


def test_kernel_is_c2():
    """phi, phi' and phi'' are 0 at the support edge |r| = 1 (phi''' jumps there)."""
    r = 1.0 - np.array([1e-4, 1e-5])
    assert np.all(triweight(r) < 1e-11)
    dphi = -6 * r * (1 - r ** 2) ** 2
    d2phi = -6 * (1 - r ** 2) * (1 - 5 * r ** 2)
    assert np.all(np.abs(dphi) < 1e-6) and np.all(np.abs(d2phi) < 1e-2)
    assert triweight(np.array([1.0, 1.5, -2.0])).tolist() == [0.0, 0.0, 0.0]


def test_jax_gate_matches_numpy():
    gate = _pulse(0.1)
    G = jc.to_jax_gate(gate)
    for z in range(2):
        Gz = G._replace(offsets=G.offsets[z])
        for t in (0.0, 1.3, 4.0, 7.77, 29.0):
            np.testing.assert_allclose(
                np.asarray(jc.gate_value(jc.f64(t), jc.f64(t), Gz)),
                gate_values(t, gate_for_subtype(gate, z)), rtol=0, atol=1e-14)


# Forward solve ------------------------------------------------------------------------

def test_rk4_matches_tight_reference_at_fourth_order():
    gate = _pulse(0.05)  # w = 1.58 y, about 32 solver steps
    ref = _reference(gate)
    err = np.abs(_rk4(gate) - ref).max()
    assert err < 1e-6, err
    t_half = np.linspace(0.0, T_MAX, 2 * (len(_t_span()) - 1) + 1)
    err_half = np.abs(_rk4(gate, t_span=t_half)[:, ::2] - ref).max()
    assert 10.0 < err / err_half < 24.0, (err, err_half)  # 16 at fourth order


def test_disconnected_node_has_the_closed_form():
    """kappa_b = 0, no network input: x_b = 1 - exp(-a int_0^t g), exact for the pulse."""
    gate = _pulse(0.1, mask=np.ones(B))  # gate_scope "all": disconnected node B_CONN is pulsed
    node = B_CONN  # centres 2 and 6 years
    kappa = KAPPA.copy()
    kappa[node] = 0.0
    traj = _rk4(gate, kappa=kappa)
    t, w, m = _t_span(), gate.tau, gate.norm
    for z in range(2):
        o, a = gate.offsets[z, node], _F()[z, node]

        def Phi(r):
            r = np.clip(r, -1.0, 1.0)
            return r - r ** 3 + 0.6 * r ** 5 - r ** 7 / 7.0

        x_exact = 1.0 - np.exp(-a * (w / m) * (Phi((t - o) / w) - Phi(-o / w)))
        np.testing.assert_allclose(traj[z, :, node], x_exact, rtol=0, atol=1e-8)  # RK4 error


def test_wide_pulse_is_constant_forcing():
    gate = _pulse(0.9999)
    np.testing.assert_allclose(_rk4(gate), _rk4(None), rtol=0, atol=1e-5)


def test_offsets_do_not_recompile():
    gate = _pulse(0.1)
    _rk4(gate)
    before = jc._traj_jit._cache_size()
    _rk4(gate._replace(offsets=gate.offsets + 1.0))
    _rk4(_pulse(0.3))
    assert jc._traj_jit._cache_size() == before


# Gradients: autodiff vs finite differences vs the forward sensitivity equations ------

def _grid_loss_setup(gate, n_steps_scale=1):
    """A least-squares loss on grid times (no interpolation error in either method)."""
    rng = np.random.default_rng(3)
    n_steps = n_steps_scale * (len(_t_span()) - 1)
    h = T_MAX / n_steps
    idx = n_steps_scale * np.array([30, 80, 150, 240, 400, 590])
    y = np.clip(_reference(gate)[0][idx // n_steps_scale] + rng.normal(0, 0.02, (idx.size, B)),
                0, 1)
    return h, n_steps, idx, y


def _jax_loss_impl(F, O, sK, kappa, G, K, h, idx, y, n_steps):
    traj = jc.solve_trajectories(F[None, :], kappa, sK, K, h, n_steps,
                                 G._replace(offsets=O[None, :]))
    return jnp.sum((traj[0, idx] - y) ** 2)


_jax_loss_jit = jax.jit(_jax_loss_impl, static_argnames=("n_steps",))


def _jax_loss(F, O, sK, kappa, gate, h, n_steps, idx, y):
    """Least squares on the RK4 trajectory of one subtype at grid indices ``idx``."""
    return _jax_loss_jit(F, O, sK, kappa, jc.to_jax_gate(gate), jc.f64(_toy_K()), jc.f64(h),
                         jnp.asarray(idx), jc.f64(y), n_steps=n_steps)


def _sensitivity_gradient(gate, a, o, sK, kappa, t_obs, y, rk4_steps=None):
    """
    dL/d(a, o, scalar_K, kappa) from the forward sensitivity equations.

    The state x and the sensitivities S = dx/dtheta solve, with S(0) = 0,
        dx/dt = F(x, t) = (1 - x) (A x + f(t)),   A = scalar_K K + diag(kappa)
        dS/dt = J S + dF/dtheta,   J = diag(1 - x) A - diag(A x + f(t))
        dF/da_j = (1 - x_j) g_j(t),   dF/do_j = (1 - x_j) a_j 6 r_j (1 - r_j^2)^2 / (w m)
        dF/dscalar_K = (1 - x) (K x),   dF/dkappa_j = (1 - x_j) x_j
    and dL/dtheta = sum_m 2 (x(t_m) - y_m)^T S(t_m). ``rk4_steps=None`` integrates
    with tight-tolerance DOP853 (the continuous gradient); ``rk4_steps=(h, idx)``
    with classical RK4 on the grid ``i h``, stage times as in ``jax_core.solve_rk4``.
    """
    K = _toy_K()
    A = sK * K + np.diag(kappa)
    mask, w, m = gate.mask, gate.tau, gate.norm

    def forcing(t):
        r = (t - o) / w
        u = np.maximum(1.0 - r * r, 0.0)
        g = mask * u ** 3 / m + (1.0 - mask)
        dg_do = mask * 6.0 * r * u ** 2 / (w * m)  # d/do of phi((t - o) / w) / m
        return g, dg_do

    def rhs(t, Y):
        x = Y[:B]
        Sa = Y[B:B + B * B].reshape(B, B)
        So = Y[B + B * B:B + 2 * B * B].reshape(B, B)
        Ss = Y[B + 2 * B * B:2 * B + 2 * B * B]
        Sk = Y[2 * B + 2 * B * B:].reshape(B, B)
        g, dg_do = forcing(t)
        f = a * g
        one = 1.0 - x
        J = one[:, None] * A - np.diag(A @ x + f)
        return np.concatenate([
            one * (A @ x + f),
            (J @ Sa + np.diag(one * g)).ravel(),
            (J @ So + np.diag(one * a * dg_do)).ravel(),
            J @ Ss + one * (K @ x),
            (J @ Sk + np.diag(one * x)).ravel(),
        ])

    n = 2 * B + 3 * B * B
    if rk4_steps is None:
        sol = solve_ivp(rhs, [0.0, t_obs[-1]], np.zeros(n), t_eval=t_obs, method="DOP853",
                        rtol=1e-12, atol=1e-14, max_step=w / 20)
        Ys = sol.y
    else:
        h, idx = rk4_steps
        Ys, Y = np.zeros((n, len(idx))), np.zeros(n)
        want = {int(i): j for j, i in enumerate(idx)}
        for i in range(int(max(idx))):
            t, tm = i * h, i * h + 0.5 * h
            k1 = rhs(t, Y)
            k2 = rhs(tm, Y + 0.5 * h * k1)
            k3 = rhs(tm, Y + 0.5 * h * k2)
            k4 = rhs(t + h, Y + h * k3)
            Y = Y + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            if i + 1 in want:
                Ys[:, want[i + 1]] = Y
    ga, go, gs, gk = np.zeros(B), np.zeros(B), 0.0, np.zeros(B)
    for j in range(t_obs.size):
        Y = Ys[:, j]
        r = 2.0 * (Y[:B] - y[j])
        ga += r @ Y[B:B + B * B].reshape(B, B)
        go += r @ Y[B + B * B:B + 2 * B * B].reshape(B, B)
        gs += r @ Y[B + 2 * B * B:2 * B + 2 * B * B]
        gk += r @ Y[2 * B + 2 * B * B:].reshape(B, B)
    return ga, go, gs, gk


def _rel(a, b):
    a, b = np.ravel(a), np.ravel(b)
    return np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-300)


@pytest.fixture(scope="module")
def grad_case():
    gate = _pulse(0.0625, mask=np.ones(B))  # w = 2 y; every node pulsed
    a, o = _F()[0], _offsets()[0]
    return gate, a, o


def _ad_gradient(gate, a, o, scale=1):
    h, n_steps, idx, y = _grid_loss_setup(gate, n_steps_scale=scale)
    ad = jax.grad(_jax_loss, argnums=(0, 1, 2, 3))(
        jc.f64(a), jc.f64(o), jc.f64(SK), jc.f64(KAPPA),
        gate, h, n_steps, jnp.asarray(idx), jnp.asarray(y))
    return ad, h, idx, y


def test_autodiff_matches_finite_differences(grad_case):
    """Reverse mode is the exact derivative of the discrete (RK4) loss.

    Every f_b is moved off the f >= 0 bound: at f_b = 0 an unforced node sits at
    x_b = 0, where the clip makes the loss one-sided, so a central difference is
    not defined there (autodiff returns the derivative from the feasible side).
    """
    gate, a, o = grad_case
    a = a + 0.01
    h, n_steps, idx, y = _grid_loss_setup(gate)
    args = (gate, h, n_steps, jnp.asarray(idx), jnp.asarray(y))
    theta = [jc.f64(a), jc.f64(o), jc.f64(SK), jc.f64(KAPPA)]
    grads = jax.grad(lambda *p: _jax_loss(*p, *args), argnums=(0, 1, 2, 3))(*theta)
    eps = 1e-6
    for k, g in enumerate(grads):
        base = np.atleast_1d(np.asarray(theta[k], dtype=float))
        fd = np.zeros_like(base)
        for i in range(base.size):
            for sgn in (1.0, -1.0):
                p = list(theta)
                v = base.copy()
                v[i] += sgn * eps
                p[k] = jc.f64(v.reshape(np.shape(theta[k])))
                fd[i] += sgn * float(_jax_loss(*p, *args)) / (2 * eps)
        assert _rel(g, fd) < 1e-7, (k, _rel(g, fd))


def test_autodiff_equals_sensitivity_equations_on_the_same_grid(grad_case):
    """The hand-written sensitivity equations, integrated with the same RK4 steps,
    give the autodiff gradient to round-off: differentiating the RK4 scheme and
    applying RK4 to the sensitivity equations are the same computation."""
    gate, a, o = grad_case
    ad, h, idx, y = _ad_gradient(gate, a, o)
    se = _sensitivity_gradient(gate, a, o, SK, KAPPA, idx * h, y, rk4_steps=(h, idx))
    for k in range(4):
        assert _rel(ad[k], se[k]) < 1e-10, (k, _rel(ad[k], se[k]))


def test_autodiff_converges_to_the_continuous_gradient(grad_case):
    """Against the sensitivity equations solved at tight tolerance, the gap is RK4's
    discretization error: about 1e-6 relative at the fit's step and shrinking with h."""
    gate, a, o = grad_case
    errs = []
    for scale in (1, 8):
        ad, h, idx, y = _ad_gradient(gate, a, o, scale)
        se = _sensitivity_gradient(gate, a, o, SK, KAPPA, idx * h, y)
        errs.append([_rel(ad[k], se[k]) for k in range(4)])
    errs = np.array(errs)
    assert np.all(errs[0] < 1e-5), errs[0]
    assert np.all(errs[1] < 1e-8), errs[1]


# EM fit with fitted pulse centres -----------------------------------------------------

def _patients(seed=0, n_pat=60):
    rng = np.random.default_rng(seed)
    t_span = _t_span()
    traj = _rk4(_pulse(0.1))
    pats = []
    for i in range(n_pat):
        z, b0 = i % 2, rng.uniform(0, 20)
        dt = np.array([0.0, 1.0, 2.0])
        x = np.array([[np.interp(b0 + d, t_span, traj[z, :, b]) for b in range(B)] for d in dt])
        pats.append({"id": i, "X_obs": 2.0 * (2 * x - 1) + rng.normal(0, 0.05, x.shape),
                     "dt": dt, "cog": np.zeros((3, 1)), "initial_beta": b0})
    return pats


def _pulse_em(**kw):
    args = dict(K=_toy_K(), initial_f=_F() + 0.005, initial_scalar_K=0.3,
                initial_kappa=np.full(B, 0.02), n_subtypes=2, max_iter=4, min_iter=1,
                t_max=T_MAX, step=STEP, s_lower_value=1.0, s_upper=3.0, verbose=0,
                backend="jax", obs_model="zsym", gate_kind="pulse", gate_sigma=0.1,
                lambda_offset=1.0, initial_assignments=np.arange(60) % 2,
                rng=np.random.default_rng(0), transform_backend="jax")
    args.update(kw)
    return SubtypingEM(**args)


@pytest.fixture(scope="module")
def pats():
    return _patients()


@pytest.fixture(scope="module")
def fitted(pats):
    return _pulse_em().fit(pats)


def test_pulse_fit_runs(fitted):
    assert np.isfinite(fitted.lse_final)
    assert fitted.lse_history[-1] <= fitted.lse_history[0]
    assert getattr(fitted, "jax_nonfinite_events_", 0) == 0
    assert fitted.gate_tau_effective_ == pytest.approx(pulse_width(0.1, T_MAX))
    O = fitted.pulse_offsets_
    assert O.shape == (2, B)
    assert np.all(O[:, ~fitted._connected_mask()] == 0.0)  # gate_scope "connected"
    assert np.any(np.abs(O) > 0.1)  # the centres moved off 0
    assert np.all(np.abs(O) <= T_MAX)


def test_polish_refits_offsets(pats):
    em = _pulse_em(max_iter=2).fit(pats)
    before = em.pulse_offsets_.copy()
    em.polish_cluster_f(pats)
    assert em.pulse_offsets_.shape == (2, B) and np.isfinite(em.lse_final)
    assert not np.array_equal(em.pulse_offsets_, before)


def test_save_load_transform_and_cvic(fitted, pats, tmp_path):
    loaded = SubtypingEM.load(fitted.save(str(tmp_path / "pulse.npz")))
    assert loaded.gate_kind == "pulse" and loaded.gate_sigma == 0.1
    np.testing.assert_array_equal(loaded.pulse_offsets_, fitted.pulse_offsets_)
    held = pats[:10]
    a, b = fitted.transform(held), loaded.transform(held)
    np.testing.assert_allclose(a["beta"], b["beta"], rtol=0, atol=1e-10)
    assert np.array_equal(a["subtype"], b["subtype"])
    np.testing.assert_allclose(fitted.score_cvic(held), loaded.score_cvic(held), rtol=1e-8)


def test_numpy_and_jax_paths_agree(fitted, pats):
    """LSODA per subtype (gate_for_subtype) vs JAX RK4 (vmapped centres)."""
    jax_traj = fitted._score_trajectories()
    fitted.set_params(transform_backend=None)
    try:
        np_traj = fitted._score_trajectories()
        b = fitted.transform(pats[:10])
    finally:
        fitted.set_params(transform_backend="jax")
    for x_j, x_n in zip(jax_traj, np_traj):  # LSODA runs at solve_ivp's default rtol 1e-3
        np.testing.assert_allclose(x_j, x_n, rtol=0, atol=1e-2)
    a = fitted.transform(pats[:10])
    assert np.mean(a["subtype"] == b["subtype"]) >= 0.9


def test_gate_scope_all_pulses_disconnected_nodes(pats):
    em = _pulse_em(gate_scope="all", max_iter=2).fit(pats)
    assert np.all(em._gate().mask == 1.0)
    conn = em._connected_mask()
    assert np.any(em.pulse_offsets_[:, ~conn] != 0.0)


def test_validation():
    with pytest.raises(ValueError, match="gate_sigma"):
        _pulse_em(gate_sigma=1.0)
    with pytest.raises(ValueError, match="solver steps"):
        _pulse_em(gate_sigma=1e-4)
    with pytest.raises(ValueError, match="gate_scope"):
        _pulse_em(gate_scope="some")
    with pytest.raises(ValueError, match="lambda_offset"):
        _pulse_em(lambda_offset=-1.0)
    with pytest.raises(ValueError, match="offsets"):
        make_gate_spec("exp", 2.0, _mask(), offsets=np.zeros(B))


@pytest.mark.parametrize("start", ["peak", "onset"])
def test_pulse_start_sets_centre_start_and_ridge_centre(pats, start):
    """A huge ridge holds every gated centre at its start: 0 ("peak") or min(w, t_max / 2) ("onset")."""
    em = _pulse_em(pulse_start=start, lambda_offset=1e9, max_iter=1).fit(pats)
    w = pulse_width(0.1, T_MAX)
    expect = 0.0 if start == "peak" else min(w, T_MAX / 2)
    assert em._pulse_offset_center() == pytest.approx(expect)
    conn = em._connected_mask()  # gate_scope "connected": only these are gated
    np.testing.assert_allclose(em.pulse_offsets_[:, conn], expect, atol=1e-4)
    assert np.isfinite(em.lse_final)


def test_offset_center_is_inert_without_the_ridge(pats):
    """With lambda_offset = 0 the ridge centre must not change a cluster step."""
    a = _pulse_em(pulse_start="peak", lambda_offset=0.0, max_iter=1).fit(pats)
    from COMIND_transformer.optimizer_jax import fit_theta_cluster_pulse_jax
    flat = a._prepare_data(pats)
    kw = dict(cluster_f=a.cluster_f, offsets=a.pulse_offsets_, gate=a._gate(),
              assignments=np.asarray(a.final_assignments), s=np.asarray(a.final_s),
              scalar_K=float(a.final_scalar_K), lambda_f=float(a.lambda_f), lambda_offset=0.0,
              offset_bounds=a._pulse_offset_bounds(), beta_pred=np.asarray(a.final_beta_),
              kappa=np.asarray(a.final_kappa), obs_weight=flat["obs_weight"])
    args = (flat["X_obs"] - np.asarray(a.final_c)[None, :], flat["dt"], flat["ids"], a.K, a.t_span)
    F0, O0 = fit_theta_cluster_pulse_jax(*args, offset_center=0.0, **kw)
    F1, O1 = fit_theta_cluster_pulse_jax(*args, offset_center=3.0, **kw)
    np.testing.assert_array_equal(O0, O1)
    for f0, f1 in zip(F0, F1):
        np.testing.assert_array_equal(f0, f1)


@pytest.mark.parametrize("sigma", [0.02, 0.1, 0.3, 0.4, 0.5, 0.8, 0.95])
def test_onset_centre_delivers_the_full_mean_rate(sigma):
    """At the onset start the gate averages 1 over [0, t_max] at every width (peak loses up to half)."""
    em = _pulse_em(pulse_start="onset", gate_sigma=sigma)
    c = em._pulse_offset_center()
    t = np.linspace(0.0, T_MAX, 200001)
    w = pulse_width(sigma, T_MAX)
    g = triweight((t - c) / w) / pulse_norm(w, T_MAX)
    assert np.trapz(g, t) / T_MAX == pytest.approx(1.0, abs=1e-6)


def test_centre_bounds_follow_pulse_start():
    assert _pulse_em(pulse_start="onset")._pulse_offset_bounds() == (0.0, T_MAX)
    assert _pulse_em(pulse_start="peak")._pulse_offset_bounds() == (-T_MAX, T_MAX)


def test_pulse_start_validation():
    with pytest.raises(ValueError, match="pulse_start"):
        _pulse_em(pulse_start="middle")


# ---- search for the pulse centres (pulse_search_step) ----

def _late_patients(n_pat=80):
    """Two subtypes whose pulses sit at 4-16 y, far from the onset start."""
    rng = np.random.default_rng(3)
    t_span = _t_span()
    O = np.where(np.arange(2 * B).reshape(2, B) % 2 == 0, 4.0, 15.0)
    F = np.full((2, B), 0.03)
    traj = _rk4(_pulse(0.1, offsets=O, mask=np.ones(B)), F=F)
    pats = []
    for i in range(n_pat):
        z, b0 = i % 2, rng.uniform(0, T_MAX - 3.0)
        dt = np.array([0.0, 1.0, 2.0])
        x = np.array([[np.interp(b0 + d, t_span, traj[z, :, b]) for b in range(B)] for d in dt])
        pats.append({"id": i, "X_obs": 2.0 * (2 * x - 1) + rng.normal(0, 0.02, x.shape),
                     "dt": dt, "cog": np.zeros((3, 1)), "initial_beta": b0})
    return pats, O


def test_search_node_loss_matches_the_coupled_loss(pats):
    """With the network input of the same trajectories, the node-wise losses add up to the fit's SSE (weights included)."""
    from COMIND_transformer import pulse_search as ps
    from COMIND_transformer.optimizer_jax import _grid

    em = _pulse_em(gate_scope="all", pulse_start="onset", max_iter=1, biomarker_weights=np.linspace(0.5, 2.0, B)).fit(pats)
    flat = em._prepare_data(pats)
    data, meta = jc.pack_data(flat["X_obs"], flat["obs_weight"], flat["dt"], flat["ids"], flat["cog"], flat["n_patients"])
    data = jc.shift_data(data, jc.f64(em.final_c))
    F, O, gate = np.stack(em.cluster_f), em.pulse_offsets_, em._gate()
    h, n_steps = _grid(em.t_span)
    bf, af = jc.pad_beta(em.final_beta_, meta["P"]), jc.pad_assignments(em.final_assignments, meta["P"])
    traj = solve_trajectories_jax(list(F), em.final_kappa, em.final_scalar_K, em.K, em.t_span, gate=gate)
    d = ps.node_data(traj, data, bf, af, em.final_s, em.final_kappa, em.final_scalar_K, em.K, h)
    c = dict(t=jnp.arange(np.asarray(traj).shape[1]) * h, h=h, w=gate.tau, m=gate.norm, lam_f=0.0, lam_o=0.0, o0=0.0,
             lo=0.0, hi=T_MAX)
    nodes = np.asarray(jax.vmap(jax.vmap(lambda f, o, d_: ps.node_loss(f, o, d_, c)))(jnp.asarray(F), jnp.asarray(O), d))
    coupled = float(jc._cluster_pulse_vg(
        jc.f64(F), jc.f64(O), jc.f64(em.final_s), jc.f64(em.final_kappa), jc.f64(em.final_scalar_K), bf, af, data,
        jc.f64(em.K), jc.make_hyp(lambda_f=0.0, lambda_offset=0.0), h, n_steps=n_steps, gate=jc.to_jax_gate(gate))[0])
    assert nodes.sum() == pytest.approx(coupled, rel=2e-3)


def test_search_step_finds_far_centres():
    """
    Disease times, subtypes, kappa, scalar_K and s at the truth, centres at the onset start: the search lowers the coupled
    loss and, with the usual gradient step after it, finds centres up to 12 y away.
    (A whole EM from a poor kappa start need not: the globals step can explain the curves with kappa first.)
    """
    from COMIND_transformer.optimizer_jax import fit_theta_cluster_pulse_jax
    from COMIND_transformer.pulse_search import search_pulse_centres, search_starts

    pats, O_true = _late_patients()
    em = _pulse_em(gate_scope="all", pulse_start="onset")
    n = len(pats)
    X = np.concatenate([p["X_obs"] for p in pats])
    dt, ids = np.concatenate([p["dt"] for p in pats]), np.repeat(np.arange(n), 3)
    beta, assign = np.array([p["initial_beta"] for p in pats]), np.arange(n) % 2
    s, c = np.full(B, 4.0), np.full(B, -2.0)                  # z = s_clip (2 x - 1), s_clip = 2
    data, meta = jc.pack_data(X, np.ones_like(X), dt, ids, np.zeros((len(X), 1)), n)
    packed = (jc.shift_data(data, jc.f64(c)), meta)
    F0, O0 = [np.full(B, 0.01) for _ in range(2)], np.full((2, B), em._pulse_offset_center())
    t_span, K = _t_span(), _toy_K()
    kw = dict(assignments=assign, s=s, scalar_K=SK, kappa=KAPPA, beta_pred=beta, lambda_f=1e-3, lambda_offset=1e-3,
              offset_bounds=em._pulse_offset_bounds(), offset_center=em._pulse_offset_center(), packed=packed)

    def step(F, O):
        return fit_theta_cluster_pulse_jax(X - c, dt, ids, K, t_span, cluster_f=F, offsets=O, gate=em._gate(O), **kw)

    def sse(F, O):
        traj = np.asarray(solve_trajectories_jax(F, KAPPA, SK, K, t_span, gate=em._gate(O)))
        pred = np.array([[np.interp(beta[i] + d, t_span, traj[assign[i], :, b]) for b in range(B)] for i, d in zip(ids, dt)])
        return float(np.sum((X - (s * pred + c)) ** 2))

    F1, O1, jumped = search_pulse_centres(K, t_span, starts=search_starts(2.0, T_MAX, 0), cluster_f=F0, offsets=O0,
                                          gate=em._gate(O0), **kw)
    assert jumped > 0 and sse(F1, O1) < sse(F0, O0)
    for _ in range(4):
        F1, O1 = step(F1, O1)
        F1, O1, _ = search_pulse_centres(K, t_span, starts=search_starts(2.0, T_MAX, 0), cluster_f=F1, offsets=O1,
                                         gate=em._gate(O1), **kw)
    Fp, Op = F0, O0
    for _ in range(5):
        Fp, Op = step(Fp, Op)
    noise = X.size * 0.02 ** 2
    # Nodes 1 and 3 are saturated by their neighbours before their own pulse at 15 y, so the data do not determine it.
    seen = [0, 2, 4, 5]
    err, err_plain = (np.abs(o - O_true)[:, seen].max() for o in (O1, Op))
    print(f"SSE search {sse(F1, O1):.3f}, gradient only {sse(Fp, Op):.3f}, noise {noise:.3f}; centre error {err:.2f} vs {err_plain:.2f}")
    assert sse(F1, O1) < 1.2 * noise and err < 0.1
    assert sse(F1, O1) < 1.001 * sse(Fp, Op)


def test_search_respects_masks_bounds_and_schedule(pats):
    from COMIND_transformer import pulse_search as ps

    em = _pulse_em(pulse_start="onset", pulse_search_step=2.0)      # gate_scope connected: clinical nodes ungated
    em.fit(pats)
    ungated = em._gate_mask() == 0
    assert ungated.any() and np.all(em.pulse_offsets_[:, ungated] == 0.0)
    assert np.all((em.pulse_offsets_ >= 0) & (em.pulse_offsets_ <= T_MAX))
    starts = ps.search_starts(2.0, T_MAX, 0)
    assert starts[0] == 0.0 and starts[-1] == T_MAX
    assert len(ps.search_starts(2.0, T_MAX, 10)) == 0 and len(ps.search_starts(2.0, T_MAX, 12)) == len(starts)


def test_search_save_load_and_validation(pats, tmp_path):
    em = _pulse_em(pulse_start="onset", pulse_search_step=4.0, estep_mode="joint_grid", estep_grid_size=21).fit(pats)
    back = SubtypingEM.load(em.save(str(tmp_path / "m.npz")))
    assert back.pulse_search_step == 4.0
    np.testing.assert_array_equal(back.pulse_search_jumps_, em.pulse_search_jumps_)
    for bad in (0.0, -1.0, 2 * T_MAX):
        with pytest.raises(ValueError, match="pulse_search_step"):
            _pulse_em(pulse_search_step=bad)
