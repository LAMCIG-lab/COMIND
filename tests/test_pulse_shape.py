"""Fitted pulse half-widths (``pulse_shape``) and the width-centred ridge (``pulse_start="width"``).

    f_zb(t) = a_zb * phi((t - o_zb) / w_zb) / m(w_zb),   o_zb = onset_zb + shift * w_zb,
    ridge 0.5 * lambda_offset * sum(onset**2),   log w fitted per scope (global / subtype /
    biomarker / subtype_biomarker), no penalty on w.

Checks: per-pulse widths in the NumPy and JAX gates match scalar-width solves; the JAX loss and
its gradient (magnitudes, onsets, log-widths) against central finite differences; the fixed-width
loss is the special case; EM fits for every scope (shapes, bounds, moved widths, save / load /
transform / CVIC); the ridge holds every centre at its own width; validation.
"""
import os
import sys

import numpy as np
import pytest

jax = pytest.importorskip("jax")

from COMIND_transformer import jax_core as jc  # noqa: E402
from COMIND_transformer.optimizer_jax import (  # noqa: E402
    _get_packed,
    _grid,
    fit_theta_cluster_pulse_shape_jax,
)
from COMIND_transformer.subtyping_em_transformer import SubtypingEM  # noqa: E402
from COMIND_transformer.utils import (  # noqa: E402
    PULSE_FIT_SIGMA_BOUNDS,
    gate_for_subtype,
    gate_values,
    make_gate_spec,
    pulse_norm,
    pulse_norm_array,
    pulse_scope_index,
    pulse_width,
    triweight,
)

sys.path.insert(0, os.path.dirname(__file__))
from test_gate import B, STEP, T_MAX, _mask, _t_span, _toy_K  # noqa: E402
from test_pulse import _F, _offsets, _patients, _pulse, _pulse_em, _rk4  # noqa: E402

SCOPES = ("global", "subtype", "biomarker", "subtype_biomarker")


def _widths(rows):
    """(2, B) widths from two per-subtype half-widths."""
    return np.repeat(np.asarray(rows, dtype=float)[:, None], B, axis=1)


def _pulse_rows(W, offsets=None, mask=None):
    W = np.asarray(W, dtype=float)
    return make_gate_spec("pulse", W, _mask() if mask is None else mask,
                          offsets=_offsets() if offsets is None else offsets,
                          norm=pulse_norm_array(W, T_MAX))


# Normalization, scope map and gates with one width per pulse ------------------------------

def test_norm_array_matches_scalar_norm():
    ws = np.array([0.3, 1.0, 7.5, 14.9, 15.0, 15.1, 40.0, 500.0])
    np.testing.assert_allclose(pulse_norm_array(ws, T_MAX), [pulse_norm(w, T_MAX) for w in ws], rtol=1e-14)
    got = np.asarray(jc.pulse_norm_jax(jc.f64(ws), jc.f64(T_MAX)))
    np.testing.assert_allclose(got, pulse_norm_array(ws, T_MAX), rtol=1e-14)


def test_norm_jax_gradient_is_finite_and_continuous_at_half_t():
    g = jax.vmap(jax.grad(lambda lw: jc.pulse_norm_jax(jax.numpy.exp(lw), jc.f64(T_MAX))))
    lw = np.log(0.5 * T_MAX) + np.array([-1e-7, 0.0, 1e-7])
    d = np.asarray(g(jc.f64(lw)))
    assert np.all(np.isfinite(d))
    np.testing.assert_allclose(d, d[1], rtol=1e-5)  # m is C^1 (indeed C^2) in log w at w = T / 2


@pytest.mark.parametrize("scope,n", [("global", 1), ("subtype", 3), ("biomarker", 4),
                                     ("subtype_biomarker", 12)])
def test_scope_index(scope, n):
    idx = pulse_scope_index(scope, 3, 4)
    assert idx.shape == (3, 4) and idx.min() == 0 and idx.max() + 1 == n
    assert len(np.unique(idx)) == n
    with pytest.raises(ValueError):
        pulse_scope_index("fixed", 3, 4)


def test_equal_row_widths_match_the_scalar_gate():
    w = pulse_width(0.1, T_MAX)
    a = _rk4(_pulse(0.1))
    b = _rk4(_pulse_rows(_widths([w, w])))
    np.testing.assert_allclose(b, a, rtol=0, atol=1e-13)


def test_per_subtype_widths_match_separate_solves():
    w0, w1 = pulse_width(0.05, T_MAX), pulse_width(0.3, T_MAX)
    both = _rk4(_pulse_rows(_widths([w0, w1])))
    np.testing.assert_allclose(both[0], _rk4(_pulse(0.05))[0], rtol=0, atol=1e-13)
    np.testing.assert_allclose(both[1], _rk4(_pulse(0.3))[1], rtol=0, atol=1e-13)


def test_numpy_gate_values_with_per_biomarker_widths():
    W = np.vstack([np.linspace(0.5, 9.0, B), np.linspace(2.0, 30.0, B)])
    gate = _pulse_rows(W, mask=np.ones(B))
    t = np.linspace(0.0, T_MAX, 7)
    for z in range(2):
        g = gate_values(t, gate_for_subtype(gate, z))  # (B, T)
        expect = triweight((t[None, :] - _offsets()[z][:, None]) / W[z][:, None]) / pulse_norm_array(W[z], T_MAX)[:, None]
        np.testing.assert_allclose(g, expect, rtol=1e-14)
    with pytest.raises(ValueError, match="gate_for_subtype"):
        gate_values(t, gate)


def test_gate_spec_validation():
    with pytest.raises(ValueError, match="same shape"):
        make_gate_spec("pulse", _widths([1.0, 2.0]), _mask(), offsets=_offsets(), norm=1.0)
    with pytest.raises(ValueError, match="offsets of the same shape"):
        make_gate_spec("pulse", _widths([1.0, 2.0]), _mask(), norm=np.ones((2, B)))
    with pytest.raises(ValueError, match="> 0"):
        make_gate_spec("pulse", np.zeros(B), _mask(), offsets=np.zeros(B), norm=np.ones(B))
    with pytest.raises(ValueError, match="only the pulse"):
        make_gate_spec("exp", np.ones(B), _mask())


# JAX loss and gradient ---------------------------------------------------------------------

@pytest.fixture(scope="module")
def pats():
    return _patients()


@pytest.fixture(scope="module")
def loss_case(pats):
    """A fitted model's globals, packed data and a (Z, B) point to differentiate at."""
    em = _pulse_em(max_iter=1, gate_scope="all").fit(pats)
    flat = em._prepare_data(pats)
    X = flat["X_obs"] - np.asarray(em.final_c)[None, :]
    data, meta = _get_packed(None, X, flat["obs_weight"], flat["dt"], flat["ids"], None, len(pats))
    h, n_steps = _grid(em.t_span)
    args = dict(
        s=jc.f64(np.ravel(em.final_s)), kappa=jc.f64(np.ravel(em.final_kappa)),
        scalar_K=jc.f64(em.final_scalar_K),
        beta_full=jc.pad_beta(np.asarray(em.final_beta_), meta["P"]),
        assign_full=jc.pad_assignments(np.asarray(em.final_assignments), meta["P"]),
        data=data, K=jc.f64(em.K), hyp=jc.make_hyp(lambda_f=0.3, lambda_offset=0.02), h=h,
        n_steps=n_steps, gate=jc.to_jax_gate(em._gate()), T=jc.f64(T_MAX),
    )
    rng = np.random.default_rng(1)
    F = np.abs(_F()) + 0.01
    onsets = rng.uniform(-2.0, 6.0, (2, B))
    LW = np.log(rng.uniform(1.0, 8.0, (2, B)))
    return em, args, F, onsets, LW


def _loss(args, F, On, LW, shift):
    return float(jc.cluster_loss_pulse_shape(jc.f64(F), jc.f64(On), jc.f64(LW), shift=jc.f64(shift), **args))


@pytest.mark.parametrize("shift", [0.0, 1.0])
def test_shape_gradient_matches_finite_differences(loss_case, shift):
    _, args, F, On, LW = loss_case
    _, (gF, gOn, gLW) = jc._cluster_pulse_shape_vg(jc.f64(F), jc.f64(On), jc.f64(LW), shift=jc.f64(shift), **args)
    grads = [np.asarray(gF), np.asarray(gOn), np.asarray(gLW)]
    for which, (eps, g) in enumerate(zip((1e-7, 1e-5, 1e-6), grads)):
        for z, b in [(0, 0), (0, 3), (1, 2), (1, 5)]:
            p = [F.copy(), On.copy(), LW.copy()]
            p[which][z, b] += eps
            up = _loss(args, *p, shift)
            p[which][z, b] -= 2 * eps
            dn = _loss(args, *p, shift)
            fd = (up - dn) / (2 * eps)
            assert g[z, b] == pytest.approx(fd, rel=2e-4, abs=1e-6 * max(1.0, abs(fd))), (which, z, b)


def test_fixed_width_loss_is_the_special_case(loss_case):
    """Equal log-widths, shift 0: the shape loss equals cluster_loss_pulse at that w."""
    em, args, F, On, _ = loss_case
    w = pulse_width(0.1, T_MAX)
    LW = np.full((2, B), np.log(w))
    a = _loss(args, F, On, LW, 0.0)
    gate = jc.to_jax_gate(make_gate_spec("pulse", w, np.ones(B), offsets=On, norm=pulse_norm(w, T_MAX)))
    rest = {k: v for k, v in args.items() if k not in ("gate", "T")}
    b = float(jc.cluster_loss_pulse(jc.f64(F), jc.f64(On), gate=gate, **rest))
    assert a == pytest.approx(b, rel=1e-12)


def test_shift_one_ridge_pulls_centres_to_their_widths(loss_case):
    """shift 1: the data term sees centres onset + w; the ridge is on the onsets only."""
    _, args, F, On, LW = loss_case
    a = _loss(args, F, On, LW, 1.0)
    b = _loss(args, F, On + np.exp(LW), LW, 0.0)
    lam = float(args["hyp"].lambda_offset)
    ridge_a = 0.5 * lam * np.sum(On ** 2)
    ridge_b = 0.5 * lam * np.sum((On + np.exp(LW)) ** 2)
    assert a - ridge_a == pytest.approx(b - ridge_b, rel=1e-12)


# EM fits with fitted widths ------------------------------------------------------------------

def _shape_em(scope, **kw):
    args = dict(pulse_shape=scope, pulse_start="width", gate_scope="all", max_iter=3)
    args.update(kw)
    return _pulse_em(**args)


@pytest.fixture(scope="module", params=SCOPES)
def shape_fit(request, pats):
    return request.param, _shape_em(request.param).fit(pats)


def test_shape_fit_runs_for_every_scope(shape_fit):
    scope, em = shape_fit
    n = {"global": 1, "subtype": 2, "biomarker": B, "subtype_biomarker": 2 * B}[scope]
    assert np.isfinite(em.lse_final) and em.lse_history[-1] <= em.lse_history[0]
    assert getattr(em, "jax_nonfinite_events_", 0) == 0
    assert em.pulse_log_w_.shape == (n,)
    assert em.pulse_widths_.shape == (2, B)
    lo, hi = em._pulse_log_w_bounds()
    assert np.all(em.pulse_log_w_ >= lo - 1e-12) and np.all(em.pulse_log_w_ <= hi + 1e-12)
    assert np.any(np.abs(em.pulse_log_w_ - np.log(pulse_width(0.1, T_MAX))) > 1e-3)  # moved
    gate = em._gate()
    assert np.shape(gate.tau) == (2, B)
    np.testing.assert_allclose(gate.tau, em.pulse_widths_)
    np.testing.assert_allclose(gate.offsets, em.pulse_offsets_)
    np.testing.assert_allclose(em.pulse_widths_, np.exp(em.pulse_log_w_[em._pulse_scope_index()]))
    onset = em.pulse_offsets_ - em.pulse_widths_
    assert np.all(np.abs(onset) <= T_MAX + 1e-9)


def test_shape_fit_save_load_transform_and_cvic(shape_fit, pats, tmp_path):
    scope, em = shape_fit
    loaded = SubtypingEM.load(em.save(str(tmp_path / f"shape_{scope}.npz")))
    assert loaded.pulse_shape == scope
    np.testing.assert_array_equal(loaded.pulse_log_w_, em.pulse_log_w_)
    np.testing.assert_array_equal(loaded.pulse_widths_, em.pulse_widths_)
    held = pats[:10]
    a, b = em.transform(held), loaded.transform(held)
    np.testing.assert_allclose(a["beta"], b["beta"], rtol=0, atol=1e-10)
    assert np.array_equal(a["subtype"], b["subtype"])
    np.testing.assert_allclose(em.score_cvic(held), loaded.score_cvic(held), rtol=1e-8)


def test_shape_fit_numpy_and_jax_trajectories_agree(pats):
    em = _shape_em("subtype_biomarker", max_iter=2).fit(pats)
    jax_traj = em._score_trajectories()
    em.set_params(transform_backend=None)
    try:
        np_traj = em._score_trajectories()
    finally:
        em.set_params(transform_backend="jax")
    for x_j, x_n in zip(jax_traj, np_traj):  # LSODA at solve_ivp's default rtol 1e-3
        np.testing.assert_allclose(x_j, x_n, rtol=0, atol=1e-2)


def test_polish_refits_widths(pats):
    em = _shape_em("subtype", max_iter=2).fit(pats)
    before = em.pulse_log_w_.copy()
    em.polish_cluster_f(pats)
    assert np.isfinite(em.lse_final) and em.pulse_log_w_.shape == before.shape
    assert not np.array_equal(em.pulse_log_w_, before)
    np.testing.assert_allclose(em.pulse_widths_, np.exp(em.pulse_log_w_[em._pulse_scope_index()]))


@pytest.mark.parametrize("scope", ["global", "subtype_biomarker"])
def test_huge_ridge_holds_every_centre_at_its_own_width(pats, scope):
    em = _shape_em(scope, lambda_offset=1e9, max_iter=2).fit(pats)
    np.testing.assert_allclose(em.pulse_offsets_, em.pulse_widths_, atol=1e-4)


def test_fixed_shape_width_start_centres_and_bounds(pats):
    em = _pulse_em(pulse_start="width", gate_scope="all", lambda_offset=1e9, max_iter=1).fit(pats)
    w = pulse_width(0.1, T_MAX)
    assert em._pulse_offset_center() == pytest.approx(w)
    assert em._pulse_offset_bounds() == pytest.approx((w - T_MAX, w + T_MAX))
    np.testing.assert_allclose(em.pulse_offsets_, w, atol=1e-4)
    assert em.pulse_log_w_ is None and em.pulse_widths_ is None
    assert np.ndim(em._gate().tau) == 0


def test_shape_step_recovers_per_subtype_widths():
    """Truth: subtype widths 1 y and 6 y. From a common start (3 y) the cluster step, with the
    truth's magnitudes and onsets, moves each subtype's width toward its own value."""
    w_true = np.array([1.0, 6.0])
    W = _widths(w_true)
    F = _F() + 0.002
    On = np.where(_F() > 0, np.array([[2.0], [5.0]]), 0.0)
    gate = _pulse_rows(W, offsets=On + W, mask=np.ones(B))
    traj = _rk4(gate, F=F)
    rng = np.random.default_rng(5)
    t_span = _t_span()
    rows, dts, ids, betas, z_of = [], [], [], [], []
    for i in range(80):
        z, b0 = i % 2, rng.uniform(0.0, 18.0)
        for d in (0.0, 1.0, 2.0, 3.0):
            rows.append([np.interp(b0 + d, t_span, traj[z, :, b]) for b in range(B)])
            dts.append(d)
            ids.append(i)
        betas.append(b0)
        z_of.append(z)
    X = np.asarray(rows) + rng.normal(0.0, 0.002, (len(rows), B))
    em = _shape_em("subtype", gate_sigma=0.1)
    lw0 = np.full(2, np.log(3.0))
    lo, hi = em._pulse_log_w_bounds()
    common = dict(cluster_f=list(F), offsets=On + 3.0, scope_index=pulse_scope_index("subtype", 2, B),
                  gate=make_gate_spec("pulse", 3.0, np.ones(B), offsets=On + 3.0, norm=pulse_norm(3.0, T_MAX)),
                  assignments=np.asarray(z_of), s=np.ones(B), scalar_K=0.4, lambda_f=0.0, lambda_offset=1e-3,
                  shift=1.0, onset_bounds=(-T_MAX, T_MAX), log_w_bounds=(lo, hi), t_ref=T_MAX,
                  beta_pred=np.asarray(betas), kappa=np.array([0.0, 0.02, 0.0, 0.01, 0.04, 0.0]),
                  obs_weight=np.ones_like(X))
    info = {}
    _, _, lw = fit_theta_cluster_pulse_shape_jax(X, np.asarray(dts), np.asarray(ids), _toy_K(), t_span,
                                                 log_w=lw0, info=info, **common)
    w_fit = np.exp(lw)
    assert info["nonfinite"] == 0
    assert w_fit[0] < 3.0 < w_fit[1]
    np.testing.assert_allclose(w_fit, w_true, rtol=0.25)


def test_shape_validation():
    with pytest.raises(ValueError, match="pulse_shape must be one of"):
        _pulse_em(pulse_shape="region")
    with pytest.raises(ValueError, match="pulse_start 'peak' or 'width'"):
        _pulse_em(pulse_shape="global", pulse_start="onset")
    with pytest.raises(ValueError, match="pulse_search_step"):
        _pulse_em(pulse_shape="global", pulse_start="width", pulse_search_step=2.0)
    with pytest.raises(ValueError, match="gate_sigma must lie in"):
        _pulse_em(pulse_shape="global", pulse_start="width", gate_sigma=0.97)
    assert PULSE_FIT_SIGMA_BOUNDS == (0.01, 0.95)
    em = _pulse_em(pulse_shape="biomarker", pulse_start="peak")
    assert em._pulse_shift() == 0.0 and _pulse_em(pulse_shape="global", pulse_start="width")._pulse_shift() == 1.0


# forcing_penalty="rms": lambda_f * sum(F * RMS of the pulse over [0, T]) ------------------------

def _loss_rms(args, F, On, LW, shift, rms):
    return float(jc.cluster_loss_pulse_shape(jc.f64(F), jc.f64(On), jc.f64(LW), shift=jc.f64(shift),
                                             rms=jc.f64(rms), **args))


@pytest.mark.parametrize("centre,w", [(0.4, 0.4), (10.0, 10.0), (20.0, 20.0), (5.0, 10.0), (-3.0, 2.0),
                                      (100.0, 100.0), (30.0, 15.0), (39.0, 3.0)])
def test_rms_factor_matches_numerical_integration(centre, w):
    t = np.linspace(0.0, T_MAX, 400001)
    m = pulse_norm(w, T_MAX)
    g = np.maximum(1.0 - ((t - centre) / w) ** 2, 0.0) ** 3 / m
    expect = np.sqrt(max(np.trapezoid(g ** 2, t) / T_MAX, 1.0))
    W = jc.f64(np.array([[w]]))
    got = float(jc.pulse_rms_factor(jc.f64(np.array([[centre]])), W, jc.pulse_norm_jax(W, jc.f64(T_MAX)),
                                    jc.f64(np.ones(1)), jc.f64(T_MAX))[0, 0])
    assert got == pytest.approx(expect, rel=1e-7)
    if w <= T_MAX / 2 and 0.0 <= centre - w and centre + w <= T_MAX:   # whole pulse on the timeline
        assert got == pytest.approx(np.sqrt(92160 / 135135 * (35 / 32) ** 2 * T_MAX / w), rel=1e-6)


def test_rms_factor_is_one_for_ungated_nodes():
    W = jc.f64(np.full((2, 3), 0.5))
    f = jc.pulse_rms_factor(jc.f64(np.full((2, 3), 0.5)), W, jc.pulse_norm_jax(W, jc.f64(T_MAX)),
                            jc.f64(np.zeros(3)), jc.f64(T_MAX))
    np.testing.assert_array_equal(np.asarray(f), 1.0)


def test_rms_zero_is_the_dose_penalty(loss_case):
    _, args, F, On, LW = loss_case
    assert _loss_rms(args, F, On, LW, 1.0, 0.0) == _loss(args, F, On, LW, 1.0)


def test_rms_adds_the_rms_excess(loss_case):
    """rms 1 adds lambda_f * sum(F * (factor - 1)), the factor at the centres onset + shift * w."""
    _, args, F, On, LW = loss_case
    W = np.exp(LW)
    norm = jc.pulse_norm_jax(jc.f64(W), jc.f64(T_MAX))
    factor = np.asarray(jc.pulse_rms_factor(jc.f64(On + W), jc.f64(W), norm, args["gate"].mask, jc.f64(T_MAX)))
    assert np.all(factor >= 1.0) and np.any(factor > 1.0)
    lam = float(args["hyp"].lambda_f)
    diff = _loss_rms(args, F, On, LW, 1.0, 1.0) - _loss(args, F, On, LW, 1.0)
    assert diff == pytest.approx(lam * np.sum(F * (factor - 1.0)), rel=1e-9)


@pytest.mark.parametrize("shift", [0.0, 1.0])
def test_rms_gradient_matches_finite_differences(loss_case, shift):
    _, args, F, On, LW = loss_case
    _, (gF, gOn, gLW) = jc._cluster_pulse_shape_vg(jc.f64(F), jc.f64(On), jc.f64(LW), shift=jc.f64(shift),
                                                   rms=jc.f64(1.0), **args)
    grads = [np.asarray(gF), np.asarray(gOn), np.asarray(gLW)]
    for which, (eps, g) in enumerate(zip((1e-7, 1e-5, 1e-6), grads)):
        for z, b in [(0, 0), (0, 3), (1, 2), (1, 5)]:
            p = [F.copy(), On.copy(), LW.copy()]
            p[which][z, b] += eps
            up = _loss_rms(args, *p, shift, 1.0)
            p[which][z, b] -= 2 * eps
            dn = _loss_rms(args, *p, shift, 1.0)
            fd = (up - dn) / (2 * eps)
            assert g[z, b] == pytest.approx(fd, rel=2e-4, abs=1e-6 * max(1.0, abs(fd))), (which, z, b)


def test_rms_fit_runs_saves_and_loads(pats, tmp_path):
    em = _shape_em("global", forcing_penalty="rms").fit(pats)
    assert np.isfinite(em.lse_final) and getattr(em, "jax_nonfinite_events_", 0) == 0
    loaded = SubtypingEM.load(em.save(str(tmp_path / "rms.npz")))
    assert loaded.forcing_penalty == "rms"
    np.testing.assert_array_equal(loaded.pulse_log_w_, em.pulse_log_w_)
    np.testing.assert_allclose(em.score_cvic(pats[:10]), loaded.score_cvic(pats[:10]), rtol=1e-8)


def test_rms_penalty_pushes_widths_up(loss_case):
    """At fixed F and onsets the RMS excess falls as a pulse on the timeline widens: its log-w gradient is <= 0."""
    _, args, F, On, LW = loss_case
    W = np.exp(LW)
    inside = (On >= 0.0) & (On + 2 * W <= T_MAX) & (W <= T_MAX / 2) & (F > 0)
    assert inside.any()
    g = []
    for rms in (0.0, 1.0):
        _, (_, _, gLW) = jc._cluster_pulse_shape_vg(jc.f64(F), jc.f64(On), jc.f64(LW), shift=jc.f64(1.0),
                                                    rms=jc.f64(rms), **args)
        g.append(np.asarray(gLW))
    excess = g[1] - g[0]
    assert np.all(excess[inside] < 0.0)


def test_rms_validation():
    with pytest.raises(ValueError, match="forcing_penalty"):
        _pulse_em(pulse_shape="fixed", forcing_penalty="rms")
    with pytest.raises(ValueError, match="forcing_penalty"):
        _shape_em("global", forcing_penalty="peak")
