"""Search for the pulse centres (``SubtypingEM(pulse_search_step=...)``).

The joint L-BFGS-B step for (f, centre) moves a centre by about half a year from its start on ADNI-sized data
(experiments/2026_12_08_pulse_recovery). This step runs before it and lets every region try centres over the
whole timeline.

Given disease times, subtypes, s, kappa and the network input u_b(t) = scalar_K (K x)_b of the current
trajectories, each (subtype, node) is its own 2-parameter problem. With q = 1 / (1 - x),
    x' = (1 - x)(kappa x + u + f g)   ->   q' = (kappa + u + f g) q - kappa,
    x(t) = 1 - exp(-A) / (1 - kappa int_0^t exp(-A)),   A(t) = kappa t + int u + f int g   (closed form in g),
so a candidate (f, o) costs one cumulative sum. The squared error over a subtype's visits is a quadratic form in
x on the solver grid (linear interpolation, as in the fit). Every node is solved by Levenberg-Marquardt from
many starting centres. Holding u fixed is an approximation, so the proposal is accepted only if the full coupled
loss goes down; the search can never make the cluster step's starting point worse.
"""
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from . import jax_core as jc
from .utils import make_gate_spec

FULL_SEARCH_ITERS = 10    # every one of the first EM iterations searches all start centres ...
SEARCH_EVERY = 3          # ... then every third; the iterations between refine the current centres only
LM_ITERS = 14
# Starting magnitudes (mean forcing rates, 1 / years) tried at every start centre.
F_GRID = np.concatenate([[1e-5], np.geomspace(5e-4, 0.5, 20)])


def _Phi(r):
    return r - r ** 3 + 0.6 * r ** 5 - r ** 7 / 7.0


def node_traj(f, o, kappa, U, t, h, w, m):
    """x(t) of one node on the grid t (T,), for scalar f, o, kappa and integrated input U (T,)."""
    G = w / m * (_Phi(jnp.clip((t - o) / w, -1.0, 1.0)) - _Phi(jnp.clip(-o / w, -1.0, 1.0)))
    E = jnp.exp(-(kappa * t + U + f * G))
    I = jnp.concatenate([jnp.zeros(1), jnp.cumsum(0.5 * h * (E[1:] + E[:-1]))])
    return 1.0 - E / (1.0 - kappa * I)


def _bil(a, b, Q0, Q1):
    return jnp.dot(Q0, a * b) + 0.5 * jnp.dot(Q1[:-1], a[:-1] * b[1:] + a[1:] * b[:-1])


def node_loss(f, o, d, c):
    x = node_traj(f, o, d["kappa"], d["U"], c["t"], c["h"], c["w"], c["m"])
    s = d["s"]
    return (d["YY"] - 2 * s * jnp.dot(d["D1"], x) + s * s * _bil(x, x, d["Q0"], d["Q1"])
            + c["lam_f"] * f + 0.5 * c["lam_o"] * (o - c["o0"]) ** 2)


def _lm(f, o, d, c, n_it):
    tr = lambda f_, o_: node_traj(f_, o_, d["kappa"], d["U"], c["t"], c["h"], c["w"], c["m"])
    s, Q0, Q1 = d["s"], d["Q0"], d["Q1"]

    def body(st, _):
        f, o, mu, L = st
        x, xf = jax.jvp(lambda v: tr(v, o), (f,), (1.0,))
        _, xo = jax.jvp(lambda v: tr(f, v), (o,), (1.0,))
        gf = 2 * (s * s * _bil(x, xf, Q0, Q1) - s * jnp.dot(d["D1"], xf)) + c["lam_f"]
        go = 2 * (s * s * _bil(x, xo, Q0, Q1) - s * jnp.dot(d["D1"], xo)) + c["lam_o"] * (o - c["o0"])
        a = 2 * s * s * _bil(xf, xf, Q0, Q1) * (1 + mu) + 1e-8
        e = (2 * s * s * _bil(xo, xo, Q0, Q1) + c["lam_o"]) * (1 + mu) + 1e-8
        b = 2 * s * s * _bil(xf, xo, Q0, Q1)
        det = jnp.maximum(a * e - b * b, 1e-300)
        fn = jnp.maximum(f - (e * gf - b * go) / det, 0.0)
        on = jnp.clip(o + jnp.clip(-(a * go - b * gf) / det, -3.0, 3.0), c["lo"], c["hi"])
        Ln = node_loss(fn, on, d, c)
        ok = Ln < L
        return (jnp.where(ok, fn, f), jnp.where(ok, on, o), jnp.where(ok, mu * 0.3, jnp.minimum(mu * 8, 1e12)),
                jnp.where(ok, Ln, L)), None

    (f, o, _, L), _ = jax.lax.scan(body, (f, o, 1e-2, node_loss(f, o, d, c)), None, length=n_it)
    return f, o, L


@partial(jax.jit, static_argnums=(5,))
def _multistart(starts, f_cur, o_cur, d, c, n_it):
    """Best (f, o, loss) per (subtype, node) over every start centre plus the current point."""
    nodes = jax.vmap(jax.vmap(lambda f, o, d_: _lm(f, o, d_, c, n_it)))

    def from_centre(o):
        losses = jax.lax.map(lambda f: jax.vmap(jax.vmap(lambda d_: node_loss(f, o, d_, c)))(d), jnp.asarray(F_GRID))
        f0 = jnp.asarray(F_GRID)[jnp.argmin(losses, axis=0)]
        return nodes(f0, jnp.full_like(f0, o), d)

    fs, os_, Ls = jax.lax.map(from_centre, starts)
    f1, o1, L1 = nodes(f_cur, o_cur, d)
    fs, os_, Ls = (jnp.concatenate([a, b[None]]) for a, b in ((fs, f1), (os_, o1), (Ls, L1)))
    i = jnp.argmin(Ls, axis=0)[None]
    return tuple(jnp.take_along_axis(a, i, 0)[0] for a in (fs, os_, Ls)) + (Ls,)


@partial(jax.jit, static_argnums=(4,))
def _refine(f, o, d, c, n_it):
    """Levenberg-Marquardt from the current (f, o) only."""
    return jax.vmap(jax.vmap(lambda f_, o_, d_: _lm(f_, o_, d_, c, n_it)))(f, o, d)


def node_data(traj, data, beta_full, assign_full, s, kappa, scalar_K, K, h):
    """Quadratic-form data of every (subtype, node), with the network input taken from ``traj`` (Z, T, B)."""
    traj = np.asarray(traj)
    Z, T, B = traj.shape
    h = float(h)
    X, W, dt, ids, valid = (np.asarray(v) for v in (data.X, data.W, data.dt, data.ids, data.row_valid))
    W = W ** 2                               # the fit's residuals are W * (X - pred)
    u = np.clip((np.asarray(beta_full)[ids] + dt) / h, 0.0, T - 1.0)
    i0 = np.minimum(np.floor(u).astype(int), T - 2)
    a = u - i0
    z = np.asarray(assign_full)[ids]
    D1, Q0, Q1, YY = np.zeros((Z, T, B)), np.zeros((Z, T, B)), np.zeros((Z, T, B)), np.zeros((Z, B))
    for k in range(Z):
        r = (z == k) & (valid > 0)
        w, y, j, al = W[r], X[r], i0[r], a[r][:, None]
        np.add.at(D1[k], j, w * y * (1 - al)); np.add.at(D1[k], j + 1, w * y * al)
        np.add.at(Q0[k], j, w * (1 - al) ** 2); np.add.at(Q0[k], j + 1, w * al ** 2)
        np.add.at(Q1[k], j, w * 2 * al * (1 - al))
        YY[k] = (w * y * y).sum(0)
    u_in = float(scalar_K) * traj @ np.asarray(K).T                       # (Z, T, B)
    U = np.concatenate([np.zeros((Z, 1, B)), np.cumsum(0.5 * h * (u_in[:, 1:] + u_in[:, :-1]), axis=1)], axis=1)
    f64 = lambda v: jnp.asarray(v, dtype=jnp.float64)
    return dict(D1=f64(D1.transpose(0, 2, 1)), Q0=f64(Q0.transpose(0, 2, 1)), Q1=f64(Q1.transpose(0, 2, 1)),
                U=f64(U.transpose(0, 2, 1)), YY=f64(YY), s=f64(np.broadcast_to(np.ravel(s), (Z, B))),
                kappa=f64(np.broadcast_to(np.ravel(kappa), (Z, B))))


def _propose(traj, F, O, data, beta_full, assign_full, s, kappa, scalar_K, K, h, w, m, lam_f, lam_o, o0, bounds,
             starts, n_it=LM_ITERS):
    """(F, O) of the node-wise search; ``starts`` empty = refine the current centres only."""
    T = np.asarray(traj).shape[1]
    d = node_data(traj, data, beta_full, assign_full, s, kappa, scalar_K, K, h)
    c = dict(t=jnp.arange(T) * float(h), h=float(h), w=float(w), m=float(m), lam_f=float(lam_f), lam_o=float(lam_o),
             o0=float(o0), lo=float(bounds[0]), hi=float(bounds[1]))
    if len(starts) == 0:
        f, o, _ = _refine(jnp.asarray(F), jnp.asarray(O), d, c, n_it)
    else:
        f, o, _, _ = _multistart(jnp.asarray(starts, dtype=jnp.float64), jnp.asarray(F), jnp.asarray(O), d, c, n_it)
    return np.asarray(f), np.asarray(o)


def search_starts(step, t_max, loop_iter):
    """Start centres of this EM iteration: 0, step, ..., t_max, or none (refine only) between full searches."""
    if loop_iter < FULL_SEARCH_ITERS or loop_iter % SEARCH_EVERY == 0:
        return np.arange(0.0, float(t_max) + 1e-9, float(step))
    return np.zeros(0)


def search_pulse_centres(K, t_span, *, starts, cluster_f, offsets, gate, assignments, s, scalar_K, kappa, beta_pred,
                         lambda_f, lambda_offset, offset_bounds, offset_center, packed, f_mask=None):
    """
    Propose new (f, centre) for every gated node and keep them if the full coupled loss goes down.

    Parameters are those of ``optimizer_jax.fit_theta_cluster_pulse_jax``; ``starts`` comes from ``search_starts``.
    Ungated nodes, ``f_mask`` False nodes and empty subtypes keep their values.

    Returns
    -------
    cluster_f : list of np.ndarray
    offsets : np.ndarray, (Z, B)
    n_jumped : int
        Centres of active nodes (f > 1e-3) the search moved by more than 2 years; 0 if the proposal was rejected.
    """
    from .optimizer_jax import _grid, solve_trajectories_jax

    data, meta = packed
    P, (h, n_steps) = meta["P"], _grid(t_span)
    beta_full, assign_full = jc.pad_beta(beta_pred, P), jc.pad_assignments(assignments, P)
    F = np.stack([np.ravel(f) for f in cluster_f]).astype(float)
    Z, B = F.shape
    O = np.clip(np.asarray(offsets, dtype=float).reshape(Z, B), *offset_bounds)
    free = np.asarray(gate.mask, dtype=float).ravel() > 0
    if f_mask is not None:
        free &= np.asarray(f_mask, dtype=bool).ravel()
    nonempty = np.array([np.any(np.asarray(assignments) == z) for z in range(Z)])
    free = nonempty[:, None] & free[None, :]

    spec = make_gate_spec("pulse", gate.tau, gate.mask, offsets=O, norm=gate.norm)
    G = jc.to_jax_gate(spec)
    hyp = jc.make_hyp(lambda_f=lambda_f, lambda_offset=0.0)
    fixed = (jc.f64(np.ravel(s)), jc.f64(np.ravel(kappa)), jc.f64(scalar_K), beta_full, assign_full, data, jc.f64(K), hyp, h)

    def loss(F_, O_):
        sse = float(jc._cluster_pulse_vg(jc.f64(F_), jc.f64(O_), *fixed, n_steps=n_steps, gate=G)[0])
        return sse + 0.5 * float(lambda_offset) * float(np.sum((O_ - float(offset_center)) ** 2))

    traj = solve_trajectories_jax(list(F), kappa, scalar_K, K, t_span, gate=spec)
    F1, O1 = _propose(traj, F, O, data, beta_full, assign_full, s, kappa, scalar_K, K, h, gate.tau, gate.norm,
                      lambda_f, lambda_offset, offset_center, offset_bounds, starts)
    F1, O1 = np.where(free, F1, F), np.where(free, O1, O)
    if not loss(F1, O1) < loss(F, O):
        return [f.copy() for f in F], O, 0
    return [f.copy() for f in F1], O1, int(np.sum((np.abs(O1 - O) > 2.0) & (F1 > 1e-3)))
