"""
NumPy-facing wrappers for the JAX backend.

Every wrapper takes and returns NumPy, converts at the boundary, and drives
``scipy.optimize.minimize(method="L-BFGS-B", jac=True)`` with loss/gradient
evaluations from the module-level jitted functions in ``jax_core``. Follow
the recompile rules in the ``jax_core`` module docstring when editing.

Each wrapper accepts an optional ``packed=(PackedData, meta)`` keyword. Pass
the pair built once by ``jax_core.pack_data`` (``SubtypingEM`` does) to avoid
re-packing on every call and to keep shapes fixed across calls. Without it,
the stacked NumPy arrays are packed with the default padding.

Non-finite guard: if a loss or gradient is non-finite (e.g. RK4 instability
at very stiff parameters), the objective returns ``(1e30, zeros)`` and one
``RuntimeWarning`` is emitted per wrapper call. The total count is available
from ``nonfinite_events()``.
"""

import warnings
from typing import List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize

from . import jax_core as jc
from .optimizer_beta import _beta_bounds
from .optimizer_theta_globals import SCALAR_K_CENTER, _s_bounds, resolve_s_mask

_STRICT_OPTIONS = {"maxiter": 200, "ftol": 2.2e-10, "gtol": 1e-6}
_NONFINITE_LOSS = 1e30

_NONFINITE_EVENTS = 0


def nonfinite_events() -> int:
    """
    Total number of non-finite loss/gradient evaluations replaced by the guard.

    Returns
    -------
    int
    """
    return _NONFINITE_EVENTS


def reset_nonfinite_events() -> None:
    """Reset the module-level non-finite event counter to 0."""
    global _NONFINITE_EVENTS
    _NONFINITE_EVENTS = 0


class _Guard:
    """Per-wrapper-call bookkeeping for the non-finite guard."""

    def __init__(self, name: str):
        self.name = name
        self.count = 0

    def check(self, loss: float, grad: np.ndarray) -> Tuple[float, np.ndarray]:
        global _NONFINITE_EVENTS
        if np.isfinite(loss) and np.all(np.isfinite(grad)):
            return loss, grad
        _NONFINITE_EVENTS += 1
        self.count += 1
        if self.count == 1:
            warnings.warn(
                f"{self.name}: non-finite loss or gradient (loss={loss}); "
                f"returning {_NONFINITE_LOSS:g} with a zero gradient.",
                RuntimeWarning,
                stacklevel=3,
            )
        return _NONFINITE_LOSS, np.zeros_like(grad)


KAPPA_MODES = ("per_region", "shared", "off")


class _KappaLayout:
    """
    The (kappa, scalar_K) block of a globals L-BFGS-B vector.

    ``kappa_mode``: "per_region" (default) fits one kappa_b >= 0 per biomarker;
    "shared" fits one kappa used for every biomarker (gradient = sum over b);
    "off" holds kappa at 0. ``kappa_mask`` (B,) bool, optional, limits
    "shared" / "off" to the True entries; False entries keep their own free
    kappa_b (None = every entry, the original behavior). ``scalar_K_fixed``
    (None = free) holds scalar_K at that value with equal bounds. The block is
    ``n_kappa`` kappa entries then scalar_K; for "shared" the kappa entries
    are the free (unmasked) kappa_b in order, then the shared value.
    """

    def __init__(self, B, kappa_guess, scalar_K_guess, kappa_mode="per_region",
                 scalar_K_fixed=None, kappa_mask=None):
        if kappa_mode not in KAPPA_MODES:
            raise ValueError(f"kappa_mode must be one of {KAPPA_MODES}, got {kappa_mode!r}")
        self.B = int(B)
        self.mode = kappa_mode
        kg = np.asarray(kappa_guess, dtype=float).ravel()
        m = (np.ones(self.B, dtype=bool) if kappa_mask is None
             else np.asarray(kappa_mask, dtype=bool).ravel())
        if m.shape != (self.B,):
            raise ValueError(f"kappa_mask must have shape ({self.B},), got {m.shape}")
        self.mask = m
        if kappa_mode == "shared":
            self.n_kappa = int((~m).sum()) + 1
            shared0 = float(np.mean(kg[m])) if m.any() else 0.0
            k_x0 = kg[~m].tolist() + [shared0]
            k_bounds = [(0.0, np.inf)] * self.n_kappa
        elif kappa_mode == "off":
            self.n_kappa = self.B
            k_x0 = np.where(m, 0.0, kg).tolist()
            k_bounds = [(0.0, 0.0) if mb else (0.0, np.inf) for mb in m]
        else:
            self.n_kappa = self.B
            k_x0 = kg.tolist()
            k_bounds = [(0.0, np.inf)] * self.B
        if scalar_K_fixed is None:
            sk_x0, sk_bounds = float(scalar_K_guess), (0.0, np.inf)
        else:
            v = float(scalar_K_fixed)
            sk_x0, sk_bounds = v, (v, v)
        self.x0 = np.asarray(k_x0 + [sk_x0], dtype=float)
        self.bounds = k_bounds + [sk_bounds]
        self.size = self.n_kappa + 1

    def unpack(self, block):
        """``(kappa (B,), scalar_K)`` from the block."""
        k = np.asarray(block[: self.n_kappa], dtype=float)
        if self.mode == "shared":
            kappa = np.empty(self.B)
            kappa[self.mask] = float(k[-1])
            kappa[~self.mask] = k[:-1]
        else:
            kappa = k.copy()
        return kappa, float(block[self.n_kappa])

    def grad(self, gk, gK):
        """Block gradient from the per-biomarker kappa gradient and the scalar_K one."""
        gk = np.asarray(gk, dtype=np.float64).ravel()
        if self.mode == "shared":
            gk = np.concatenate([gk[~self.mask], [gk[self.mask].sum()]])
        return np.concatenate([gk, np.atleast_1d(np.asarray(gK, dtype=np.float64))])


def _lbfgs_options(
    strict_tol: bool, base: Optional[dict] = None, ftol: Optional[float] = None
) -> Optional[dict]:
    """scipy L-BFGS-B options. ``ftol`` (None = scipy's 2.2e-9) loosens the inner stop."""
    opts = dict(base or {})
    if ftol is not None:
        opts["ftol"] = float(ftol)
    if strict_tol:
        opts.update(_STRICT_OPTIONS)
    return opts or None


def _get_packed(packed, X_obs, obs_weight, dt, ids, cog, n_patients):
    if packed is not None:
        return packed
    if cog is None:
        cog = np.zeros((len(dt), 1))
    return jc.pack_data(X_obs, obs_weight, dt, ids, cog, n_patients)


def _n_patients_from_ids(ids: np.ndarray) -> int:
    return len(np.unique(ids))


def _stack_f(cluster_f: Sequence[np.ndarray]) -> np.ndarray:
    return np.stack([np.ravel(np.asarray(f, dtype=float)) for f in cluster_f])


def _stack_cog(cog_a, cog_b, n_subtypes: int, n_cog: int) -> Tuple[np.ndarray, np.ndarray]:
    """Per-subtype (Z, C) slopes and (Z,) intercepts from list or shared values."""
    if cog_a is None:
        A = np.zeros((n_subtypes, n_cog))
    elif isinstance(cog_a, list):
        A = np.stack([np.ravel(np.asarray(a, dtype=float)) for a in cog_a])
    else:
        A = np.tile(np.ravel(np.asarray(cog_a, dtype=float)), (n_subtypes, 1))
    if cog_b is None:
        b = np.zeros(n_subtypes)
    elif isinstance(cog_b, list):
        b = np.array([float(np.asarray(v).ravel()[0]) for v in cog_b])
    else:
        b = np.full(n_subtypes, float(np.asarray(cog_b).ravel()[0]))
    return A, b


def _grid(t_span: np.ndarray) -> Tuple[object, int]:
    _, h, n_steps = jc.grid_from_t_span(t_span)
    return jc.f64(h), n_steps


def trajectories_to_jax(trajectories) -> object:
    """
    Convert per-subtype trajectories to a (Z, T, B) float64 JAX array.

    Parameters
    ----------
    trajectories : list of np.ndarray or jax.Array
        Either a list of (B, T) arrays (NumPy convention) or a (Z, T, B)
        JAX/NumPy array (``_traj_jit`` output), which is passed through.

    Returns
    -------
    jax.Array
    """
    if isinstance(trajectories, (list, tuple)):
        return jc.f64(np.stack([np.asarray(x, dtype=float).T for x in trajectories]))
    return jc.f64(trajectories)


def trajectories_to_numpy(traj) -> List[np.ndarray]:
    """
    Convert a (Z, T, B) trajectory array to a list of (B, T) NumPy arrays.

    Parameters
    ----------
    traj : jax.Array
        Output of ``_traj_jit``.

    Returns
    -------
    list of np.ndarray
    """
    arr = np.asarray(traj, dtype=np.float64)
    return [np.ascontiguousarray(arr[z].T) for z in range(arr.shape[0])]


def solve_trajectories_jax(
    cluster_f: Sequence[np.ndarray],
    kappa: np.ndarray,
    scalar_K: float,
    K: np.ndarray,
    t_span: np.ndarray,
    gate=None,
):
    """
    Solve every subtype trajectory with ``_traj_jit``.

    Parameters
    ----------
    cluster_f : sequence of np.ndarray
        Per-subtype forcing, each (B,).
    kappa : np.ndarray
        Shape (B,).
    scalar_K : float
    K : np.ndarray
        Shape (B, B).
    t_span : np.ndarray
        Uniform grid starting at 0.
    gate : utils.GateSpec or jax_core.Gate, optional
        Forcing gate. ``None`` = constant forcing.

    Returns
    -------
    jax.Array
        Trajectories of shape (Z, T, B).
    """
    h, n_steps = _grid(t_span)
    return jc._traj_jit(
        jc.f64(_stack_f(cluster_f)),
        jc.f64(np.ravel(kappa)),
        jc.f64(scalar_K),
        jc.f64(K),
        h,
        n_steps=n_steps,
        gate=jc.to_jax_gate(gate),
    )


def fit_theta_globals_jax(
    X_obs: np.ndarray,
    dt_obs: np.ndarray,
    ids: np.ndarray,
    K: np.ndarray,
    t_span: np.ndarray,
    cluster_f: list,
    assignments: np.ndarray,
    beta_pred: np.ndarray = None,
    s_guess: np.ndarray = None,
    scalar_K_guess: float = None,
    kappa_guess: np.ndarray = None,
    lambda_s: float = 0.0,
    lambda_scalar: float = 0.0,
    lambda_kappa: float = 0.0,
    scalar_K_center: float = SCALAR_K_CENTER,
    fit_s: bool = True,
    method: str = "jax",
    strict_tol: bool = False,
    ftol: Optional[float] = None,
    ode_method: str = "LSODA",
    obs_weight: np.ndarray = None,
    s_mask=None,
    s_lower: np.ndarray = None,
    s_upper=None,
    *,
    packed: Optional[tuple] = None,
    info: Optional[dict] = None,
    kappa_mode: str = "per_region",
    scalar_K_fixed: Optional[float] = None,
    kappa_mask: Optional[np.ndarray] = None,
    gate=None,
) -> tuple:
    """
    JAX version of ``fit_theta_globals``: fit (s, kappa, scalar_K) with exact gradients.

    ``kappa_mode`` / ``scalar_K_fixed`` / ``kappa_mask``: see ``_KappaLayout``
    (defaults = unchanged fit). ``gate`` (``utils.GateSpec``, optional): forcing
    gate used by every solve here (None = constant forcing).

    Parameters
    ----------
    X_obs, dt_obs, ids, K, t_span, cluster_f, assignments, beta_pred,
    s_guess, scalar_K_guess, kappa_guess, lambda_s, lambda_scalar,
    lambda_kappa, scalar_K_center, fit_s, strict_tol, obs_weight, s_mask, s_lower
        As in ``fit_theta_globals``. ``s_mask`` False entries (and every
        entry when ``fit_s`` is False) are held at 1 with bounds (1, 1).
    method, ode_method
        Accepted for signature compatibility and ignored.
    packed : tuple, optional
        ``(PackedData, meta)`` from ``jax_core.pack_data``.
    info : dict, optional
        If given, filled with the scipy result fields ``nfev``, ``nit``,
        ``message`` and the number of non-finite evaluations.

    Returns
    -------
    s_fit, kappa_fit, scalar_K_fit
        Fitted globals (NumPy arrays and a float).
    trajectories : list of np.ndarray
        Per-subtype (B, T) trajectories solved with ``_traj_jit`` at the
        converged parameters. Valid for the E-step only while ``cluster_f``
        is unchanged.
    """
    del method, ode_method
    n_biomarkers = X_obs.shape[1]
    n_patients = len(assignments)
    data, meta = _get_packed(packed, X_obs, obs_weight, dt_obs, ids, None, n_patients)
    P = meta["P"]
    h, n_steps = _grid(t_span)

    s_mask_bool = resolve_s_mask(n_biomarkers, fit_s, s_mask)
    if scalar_K_guess is None:
        scalar_K_guess = 1.0
    if kappa_guess is None:
        kappa_guess = np.zeros(K.shape[0])
    if s_guess is None:
        s_guess = np.ones(n_biomarkers)
    else:
        s_guess = np.asarray(s_guess, dtype=float).ravel().copy()
        if s_guess.shape != (n_biomarkers,):
            raise ValueError(
                f"s_guess must have shape ({n_biomarkers},), got {s_guess.shape}"
            )
    s_guess[~s_mask_bool] = 1.0

    lay = _KappaLayout(n_biomarkers, kappa_guess, scalar_K_guess, kappa_mode, scalar_K_fixed,
                       kappa_mask)
    G = jc.to_jax_gate(gate)
    x0 = np.concatenate([s_guess, lay.x0])
    bounds = (
        [
            tuple(b) if free else (1.0, 1.0)
            for b, free in zip(_s_bounds(s_lower, n_biomarkers, s_upper).tolist(), s_mask_bool)
        ]
        + lay.bounds
    )

    F = jc.f64(_stack_f(cluster_f))
    beta_full = jc.pad_beta(beta_pred, P)
    assign_full = jc.pad_assignments(assignments, P)
    K_j = jc.f64(K)
    s_free = jc.f64(s_mask_bool.astype(float))
    hyp = jc.make_hyp(
        lambda_s=lambda_s,
        lambda_scalar=lambda_scalar,
        scalar_K_center=scalar_K_center,
        lambda_kappa=lambda_kappa,
    )
    guard = _Guard("fit_theta_globals_jax")
    B = n_biomarkers

    def objective(params):
        kappa_v, sK = lay.unpack(params[B:])
        loss, (gs, gk, gK) = jc._globals_vg(
            jc.f64(params[:B]),
            jc.f64(kappa_v),
            jc.f64(sK),
            F,
            beta_full,
            assign_full,
            data,
            K_j,
            hyp,
            h,
            n_steps=n_steps,
            s_free=s_free,
            gate=G,
        )
        grad = np.concatenate([np.asarray(gs, dtype=np.float64), lay.grad(gk, gK)])
        return guard.check(float(loss), grad)

    result = minimize(
        objective,
        x0=x0,
        method="L-BFGS-B",
        jac=True,
        bounds=bounds,
        options=_lbfgs_options(strict_tol, ftol=ftol),
    )

    s_fit = np.asarray(result.x[:B], dtype=float).copy()
    s_fit[~s_mask_bool] = 1.0
    kappa_fit, scalar_K_fit = lay.unpack(result.x[B:])

    traj = jc._traj_jit(
        F, jc.f64(kappa_fit), jc.f64(scalar_K_fit), K_j, h, n_steps=n_steps, gate=G
    )
    if info is not None:
        info.update(nfev=result.nfev, nit=result.nit, message=str(result.message),
                    nonfinite=guard.count)
    return s_fit, kappa_fit, scalar_K_fit, trajectories_to_numpy(traj)


def fit_theta_globals_intercept_jax(
    X_obs: np.ndarray,
    dt_obs: np.ndarray,
    ids: np.ndarray,
    K: np.ndarray,
    t_span: np.ndarray,
    cluster_f: list,
    assignments: np.ndarray,
    beta_pred: np.ndarray,
    s_guess: np.ndarray,
    scalar_K_guess: float,
    kappa_guess: np.ndarray,
    c_guess: np.ndarray,
    c_bounds: np.ndarray,
    c_center: np.ndarray = None,
    lambda_c: float = 0.0,
    lambda_scalar: float = 0.0,
    lambda_kappa: float = 0.0,
    scalar_K_center: float = SCALAR_K_CENTER,
    fit_s: bool = True,
    strict_tol: bool = False,
    ftol: Optional[float] = None,
    obs_weight: np.ndarray = None,
    s_mask=None,
    s_lower: np.ndarray = None,
    s_upper=None,
    *,
    packed: Optional[tuple] = None,
    info: Optional[dict] = None,
    kappa_mode: str = "per_region",
    scalar_K_fixed: Optional[float] = None,
    kappa_mask: Optional[np.ndarray] = None,
    gate=None,
) -> tuple:
    """
    ``fit_theta_globals_jax`` plus a per-biomarker intercept ``c``.

    The prediction is ``c + s * x``. ``packed`` must hold the UNSHIFTED data.

    Parameters
    ----------
    c_guess : (B,)
        Starting intercept.
    c_bounds : (B, 2)
        Lower and upper bound per biomarker. Equal bounds hold that entry fixed
        (use this for biomarkers whose zero is already meaningful).
    c_center, lambda_c
        Optional ridge ``lambda_c * sum((c - c_center)**2)``. ``c_center=None``
        means zeros.
    Other parameters as in ``fit_theta_globals_jax`` (``lambda_s`` is 0).

    Returns
    -------
    s_fit, kappa_fit, scalar_K_fit, c_fit, trajectories
        ``trajectories`` as in ``fit_theta_globals_jax``.
    """
    n_biomarkers = X_obs.shape[1]
    B = n_biomarkers
    n_patients = len(assignments)
    data, meta = _get_packed(packed, X_obs, obs_weight, dt_obs, ids, None, n_patients)
    P = meta["P"]
    h, n_steps = _grid(t_span)

    s_mask_bool = resolve_s_mask(n_biomarkers, fit_s, s_mask)
    s_guess = np.asarray(s_guess, dtype=float).ravel().copy()
    s_guess[~s_mask_bool] = 1.0
    c_guess = np.asarray(c_guess, dtype=float).ravel()
    c_bounds = np.asarray(c_bounds, dtype=float).reshape(B, 2)
    c_guess = np.clip(c_guess, c_bounds[:, 0], c_bounds[:, 1])
    c_center = np.zeros(B) if c_center is None else np.asarray(c_center, dtype=float).ravel()

    lay = _KappaLayout(B, kappa_guess, scalar_K_guess, kappa_mode, scalar_K_fixed, kappa_mask)
    G = jc.to_jax_gate(gate)
    nb = B + lay.size  # start of c
    x0 = np.concatenate([s_guess, lay.x0, c_guess])
    bounds = (
        [
            tuple(b) if free else (1.0, 1.0)
            for b, free in zip(_s_bounds(s_lower, n_biomarkers, s_upper).tolist(), s_mask_bool)
        ]
        + lay.bounds
        + [(float(lo), float(hi)) for lo, hi in c_bounds]
    )

    F = jc.f64(_stack_f(cluster_f))
    beta_full = jc.pad_beta(beta_pred, P)
    assign_full = jc.pad_assignments(assignments, P)
    K_j = jc.f64(K)
    s_free = jc.f64(s_mask_bool.astype(float))
    c_center_j = jc.f64(c_center)
    hyp = jc.make_hyp(
        lambda_scalar=lambda_scalar,
        scalar_K_center=scalar_K_center,
        lambda_kappa=lambda_kappa,
        lambda_c=lambda_c,
    )
    guard = _Guard("fit_theta_globals_intercept_jax")

    def objective(params):
        kappa_v, sK = lay.unpack(params[B:nb])
        loss, (gs, gk, gK, gc) = jc._globals_c_vg(
            jc.f64(params[:B]),
            jc.f64(kappa_v),
            jc.f64(sK),
            jc.f64(params[nb:]),
            F,
            beta_full,
            assign_full,
            data,
            K_j,
            hyp,
            h,
            c_center_j,
            n_steps=n_steps,
            s_free=s_free,
            gate=G,
        )
        grad = np.concatenate([
            np.asarray(gs, dtype=np.float64), lay.grad(gk, gK), np.asarray(gc, dtype=np.float64),
        ])
        return guard.check(float(loss), grad)

    result = minimize(
        objective, x0=x0, method="L-BFGS-B", jac=True, bounds=bounds,
        options=_lbfgs_options(strict_tol, ftol=ftol),
    )
    s_fit = np.asarray(result.x[:B], dtype=float).copy()
    s_fit[~s_mask_bool] = 1.0
    kappa_fit, scalar_K_fit = lay.unpack(result.x[B:nb])
    c_fit = np.asarray(result.x[nb:], dtype=float).copy()

    traj = jc._traj_jit(F, jc.f64(kappa_fit), jc.f64(scalar_K_fit), K_j, h, n_steps=n_steps,
                        gate=G)
    if info is not None:
        info.update(nfev=result.nfev, nit=result.nit, message=str(result.message),
                    nonfinite=guard.count)
    return s_fit, kappa_fit, scalar_K_fit, c_fit, trajectories_to_numpy(traj)


def fit_theta_globals_zsym_jax(
    X_obs: np.ndarray,
    dt_obs: np.ndarray,
    ids: np.ndarray,
    K: np.ndarray,
    t_span: np.ndarray,
    cluster_f: list,
    assignments: np.ndarray,
    beta_pred: np.ndarray,
    s_guess: np.ndarray,
    scalar_K_guess: float,
    kappa_guess: np.ndarray,
    lambda_scalar: float = 0.0,
    lambda_kappa: float = 0.0,
    scalar_K_center: float = SCALAR_K_CENTER,
    fit_s: bool = True,
    strict_tol: bool = False,
    ftol: Optional[float] = None,
    obs_weight: np.ndarray = None,
    s_mask=None,
    s_lower: np.ndarray = None,
    s_upper=None,
    *,
    packed: Optional[tuple] = None,
    info: Optional[dict] = None,
    kappa_mode: str = "per_region",
    scalar_K_fixed: Optional[float] = None,
    kappa_mask: Optional[np.ndarray] = None,
    gate=None,
) -> tuple:
    """
    Globals step of the symmetric clipping model (``jax_core.globals_loss_zsym``).

    The L-BFGS-B parameters are (s, kappa, scalar_K), with ``s`` the clipping
    level: the prediction is ``s * (2 x - 1)``, i.e. scale ``2 s`` and
    intercept ``-s``. ``packed`` must hold the UNSHIFTED data. ``s`` bounds
    come from ``s_lower`` / ``s_upper``; ``s_mask`` False entries are held at 1.
    There is no intercept penalty.

    Returns
    -------
    s_fit, kappa_fit, scalar_K_fit, trajectories
        ``s_fit`` is the clipping level (not ``2 s``). ``trajectories`` as in
        ``fit_theta_globals_jax``.
    """
    B = X_obs.shape[1]
    n_patients = len(assignments)
    data, meta = _get_packed(packed, X_obs, obs_weight, dt_obs, ids, None, n_patients)
    P = meta["P"]
    h, n_steps = _grid(t_span)

    s_mask_bool = resolve_s_mask(B, fit_s, s_mask)
    s_guess = np.asarray(s_guess, dtype=float).ravel().copy()
    s_guess[~s_mask_bool] = 1.0
    lay = _KappaLayout(B, kappa_guess, scalar_K_guess, kappa_mode, scalar_K_fixed, kappa_mask)
    G = jc.to_jax_gate(gate)
    x0 = np.concatenate([s_guess, lay.x0])
    bounds = (
        [
            tuple(b) if free else (1.0, 1.0)
            for b, free in zip(_s_bounds(s_lower, B, s_upper).tolist(), s_mask_bool)
        ]
        + lay.bounds
    )

    F = jc.f64(_stack_f(cluster_f))
    beta_full = jc.pad_beta(beta_pred, P)
    assign_full = jc.pad_assignments(assignments, P)
    K_j = jc.f64(K)
    s_free = jc.f64(s_mask_bool.astype(float))
    c_center_j = jc.f64(np.zeros(B))
    hyp = jc.make_hyp(
        lambda_scalar=lambda_scalar,
        scalar_K_center=scalar_K_center,
        lambda_kappa=lambda_kappa,
    )
    guard = _Guard("fit_theta_globals_zsym_jax")

    def objective(params):
        kappa_v, sK = lay.unpack(params[B:])
        loss, (gs, gk, gK) = jc._globals_zsym_vg(
            jc.f64(params[:B]),
            jc.f64(kappa_v),
            jc.f64(sK),
            F,
            beta_full,
            assign_full,
            data,
            K_j,
            hyp,
            h,
            c_center_j,
            n_steps=n_steps,
            s_free=s_free,
            gate=G,
        )
        grad = np.concatenate([np.asarray(gs, dtype=np.float64), lay.grad(gk, gK)])
        return guard.check(float(loss), grad)

    result = minimize(
        objective, x0=x0, method="L-BFGS-B", jac=True, bounds=bounds,
        options=_lbfgs_options(strict_tol, ftol=ftol),
    )
    s_fit = np.asarray(result.x[:B], dtype=float).copy()
    s_fit[~s_mask_bool] = 1.0
    kappa_fit, scalar_K_fit = lay.unpack(result.x[B:])

    traj = jc._traj_jit(F, jc.f64(kappa_fit), jc.f64(scalar_K_fit), K_j, h, n_steps=n_steps,
                        gate=G)
    if info is not None:
        info.update(nfev=result.nfev, nit=result.nit, message=str(result.message),
                    nonfinite=guard.count)
    return s_fit, kappa_fit, scalar_K_fit, trajectories_to_numpy(traj)


def fit_theta_cluster_all_jax(
    X_obs: np.ndarray,
    dt_obs: np.ndarray,
    ids: np.ndarray,
    K: np.ndarray,
    t_span: np.ndarray,
    *,
    cluster_f: list,
    assignments: np.ndarray,
    s: np.ndarray,
    scalar_K: float,
    lambda_f: float,
    beta_pred: np.ndarray,
    kappa: np.ndarray = None,
    strict_tol: bool = False,
    ftol: Optional[float] = None,
    obs_weight: np.ndarray = None,
    packed: Optional[tuple] = None,
    info: Optional[dict] = None,
    f_mask: Optional[np.ndarray] = None,
    gate=None,
) -> List[np.ndarray]:
    """
    Fit every subtype's forcing ``f_z`` jointly (separable; see ``jax_core.cluster_loss``).

    ``f_mask`` (B,) bool, optional: False entries are held at f = 0 in every
    non-empty subtype (bounds (0, 0)). None = every entry free (unchanged fit).
    ``gate`` (``utils.GateSpec``, optional): forcing gate (None = constant forcing).

    Parameters
    ----------
    X_obs, dt_obs, ids : np.ndarray
        Stacked observations for all patients (not a per-subtype subset).
    K : np.ndarray
        Connectivity, shape (B, B).
    t_span : np.ndarray
        Uniform grid starting at 0.
    cluster_f : list of np.ndarray
        Current per-subtype forcing; used as the initial guess.
    assignments : np.ndarray
        Subtype per patient, shape (n_patients,).
    s, scalar_K, kappa
        Fixed globals. ``kappa=None`` means zeros.
    lambda_f : float
        L1 weight on f (f >= 0 via bounds).
    beta_pred : np.ndarray
        Betas per patient, shape (n_patients,).
    strict_tol : bool
        Use the strict L-BFGS-B options, as in ``fit_theta_cluster``.
    obs_weight : np.ndarray, optional
        (n_rows, B) observation weight.
    packed : tuple, optional
        ``(PackedData, meta)`` from ``jax_core.pack_data``.
    info : dict, optional
        Filled with ``nfev``, ``nit``, ``message`` and ``nonfinite``.

    Returns
    -------
    list of np.ndarray
        ``Z`` fitted forcing vectors. Subtypes with no assigned patients keep
        their input ``f_z`` exactly (bounds ``(f, f)``), as the NumPy path
        skips them.
    """
    n_biomarkers = X_obs.shape[1]
    n_patients = len(assignments)
    data, meta = _get_packed(packed, X_obs, obs_weight, dt_obs, ids, None, n_patients)
    P = meta["P"]
    h, n_steps = _grid(t_span)

    F0 = _stack_f(cluster_f)
    Z = F0.shape[0]
    assignments = np.asarray(assignments)
    empty = np.array([not np.any(assignments == z) for z in range(Z)])
    free_b = (np.ones(n_biomarkers, dtype=bool) if f_mask is None
              else np.asarray(f_mask, dtype=bool).ravel())
    if free_b.shape != (n_biomarkers,):
        raise ValueError(f"f_mask must have shape ({n_biomarkers},), got {free_b.shape}")
    if f_mask is not None:
        F0 = F0.copy()
        F0[np.ix_(~empty, ~free_b)] = 0.0

    bounds = []
    for z in range(Z):
        if empty[z]:
            bounds.extend((float(v), float(v)) for v in F0[z])
        else:
            bounds.extend((0.0, np.inf) if fb else (0.0, 0.0) for fb in free_b)

    if kappa is None:
        kappa = np.zeros(n_biomarkers)
    s_j = jc.f64(np.ravel(s))
    kappa_j = jc.f64(np.ravel(kappa))
    scalar_K_j = jc.f64(scalar_K)
    beta_full = jc.pad_beta(beta_pred, P)
    assign_full = jc.pad_assignments(assignments, P)
    K_j = jc.f64(K)
    hyp = jc.make_hyp(lambda_f=lambda_f)
    G = jc.to_jax_gate(gate)
    guard = _Guard("fit_theta_cluster_all_jax")

    def objective(params):
        loss, g = jc._cluster_vg(
            jc.f64(params.reshape(Z, n_biomarkers)),
            s_j,
            kappa_j,
            scalar_K_j,
            beta_full,
            assign_full,
            data,
            K_j,
            hyp,
            h,
            n_steps=n_steps,
            gate=G,
        )
        return guard.check(float(loss), np.asarray(g, dtype=np.float64).ravel())

    result = minimize(
        objective,
        x0=F0.ravel(),
        method="L-BFGS-B",
        jac=True,
        bounds=bounds,
        options=_lbfgs_options(strict_tol, ftol=ftol),
    )

    F_fit = np.asarray(result.x, dtype=float).reshape(Z, n_biomarkers).copy()
    F_fit[empty] = F0[empty]
    if info is not None:
        info.update(nfev=result.nfev, nit=result.nit, message=str(result.message),
                    nonfinite=guard.count)
    return [F_fit[z].copy() for z in range(Z)]


def fit_theta_cluster_pulse_jax(
    X_obs: np.ndarray,
    dt_obs: np.ndarray,
    ids: np.ndarray,
    K: np.ndarray,
    t_span: np.ndarray,
    *,
    cluster_f: list,
    offsets: np.ndarray,
    gate,
    assignments: np.ndarray,
    s: np.ndarray,
    scalar_K: float,
    lambda_f: float,
    lambda_offset: float,
    offset_bounds: Tuple[float, float],
    beta_pred: np.ndarray,
    kappa: np.ndarray = None,
    strict_tol: bool = False,
    ftol: Optional[float] = None,
    obs_weight: np.ndarray = None,
    packed: Optional[tuple] = None,
    info: Optional[dict] = None,
    f_mask: Optional[np.ndarray] = None,
    offset_center: float = 0.0,
) -> Tuple[List[np.ndarray], np.ndarray]:
    """
    Fit every subtype's pulse magnitudes ``f_z`` and pulse centres jointly
    (``jax_core.cluster_loss_pulse``; separable over subtypes as ``cluster_loss``).

    Parameters
    ----------
    cluster_f : list of np.ndarray
        Current magnitudes, the initial guess.
    offsets : np.ndarray
        Current centres, shape (Z, B), the initial guess.
    gate : utils.GateSpec
        The pulse gate (kind "pulse"); its own offsets are ignored.
    lambda_offset : float
        Ridge ``0.5 * lambda_offset * sum((offsets - offset_center)**2)``.
    offset_bounds : (float, float)
        Bounds for the free centres, in years.
    offset_center : float
        Centre of the ridge, in years (0 = pulse peak at t = 0). The jitted loss
        carries ``0.5 * lambda_offset * sum(offsets**2)``; the shift is added here
        exactly (a term linear in the offsets plus a constant).
    Other parameters as in ``fit_theta_cluster_all_jax``.

    Returns
    -------
    cluster_f : list of np.ndarray
        ``Z`` fitted magnitude vectors.
    offsets : np.ndarray
        Fitted centres, shape (Z, B).

    Notes
    -----
    Free entries: f_zb >= 0 where ``f_mask`` allows, and the centre of every
    gated (mask 1) node whose f is free. Centres of ungated nodes and of
    ``f_mask`` False nodes carry no signal and are held at 0. Empty subtypes
    keep their input f and centres exactly, as in ``fit_theta_cluster_all_jax``.
    """
    n_biomarkers = X_obs.shape[1]
    n_patients = len(assignments)
    data, meta = _get_packed(packed, X_obs, obs_weight, dt_obs, ids, None, n_patients)
    P = meta["P"]
    h, n_steps = _grid(t_span)
    G = jc.to_jax_gate(gate)
    if G is None or int(G.code) != jc.GATE_CODES["pulse"]:
        raise ValueError("fit_theta_cluster_pulse_jax needs a pulse gate")

    F0 = _stack_f(cluster_f)
    Z = F0.shape[0]
    O0 = np.array(offsets, dtype=float).reshape(Z, n_biomarkers)
    assignments = np.asarray(assignments)
    empty = np.array([not np.any(assignments == z) for z in range(Z)])
    free_b = (np.ones(n_biomarkers, dtype=bool) if f_mask is None
              else np.asarray(f_mask, dtype=bool).ravel())
    if free_b.shape != (n_biomarkers,):
        raise ValueError(f"f_mask must have shape ({n_biomarkers},), got {free_b.shape}")
    gated = np.asarray(gate.mask, dtype=float).ravel() > 0
    free_o = free_b & gated
    if f_mask is not None:
        F0 = F0.copy()
        F0[np.ix_(~empty, ~free_b)] = 0.0
    O0[np.ix_(~empty, ~free_o)] = 0.0
    lo, hi = (float(v) for v in offset_bounds)
    O0[~empty] = np.clip(O0[~empty], lo, hi)

    bounds_f, bounds_o = [], []
    for z in range(Z):
        if empty[z]:
            bounds_f.extend((float(v), float(v)) for v in F0[z])
            bounds_o.extend((float(v), float(v)) for v in O0[z])
        else:
            bounds_f.extend((0.0, np.inf) if fb else (0.0, 0.0) for fb in free_b)
            bounds_o.extend((lo, hi) if fo else (0.0, 0.0) for fo in free_o)

    if kappa is None:
        kappa = np.zeros(n_biomarkers)
    s_j = jc.f64(np.ravel(s))
    kappa_j = jc.f64(np.ravel(kappa))
    scalar_K_j = jc.f64(scalar_K)
    beta_full = jc.pad_beta(beta_pred, P)
    assign_full = jc.pad_assignments(assignments, P)
    K_j = jc.f64(K)
    hyp = jc.make_hyp(lambda_f=lambda_f, lambda_offset=lambda_offset)
    n_f = Z * n_biomarkers
    c_off = float(offset_center)
    lambda_offset = float(lambda_offset)
    guard = _Guard("fit_theta_cluster_pulse_jax")

    def objective(params):
        loss, (gF, gO) = jc._cluster_pulse_vg(
            jc.f64(params[:n_f].reshape(Z, n_biomarkers)),
            jc.f64(params[n_f:].reshape(Z, n_biomarkers)),
            s_j,
            kappa_j,
            scalar_K_j,
            beta_full,
            assign_full,
            data,
            K_j,
            hyp,
            h,
            n_steps=n_steps,
            gate=G,
        )
        gO = np.asarray(gO, dtype=np.float64).ravel()
        loss = float(loss)
        if c_off != 0.0 and lambda_offset != 0.0:
            # 0.5 l sum((o - c)^2) = 0.5 l sum(o^2) - l c sum(o) + 0.5 l c^2 n
            o = params[n_f:]
            loss += -lambda_offset * c_off * float(np.sum(o)) + 0.5 * lambda_offset * c_off ** 2 * o.size
            gO = gO - lambda_offset * c_off
        grad = np.concatenate([np.asarray(gF, dtype=np.float64).ravel(), gO])
        return guard.check(loss, grad)

    result = minimize(
        objective,
        x0=np.concatenate([F0.ravel(), O0.ravel()]),
        method="L-BFGS-B",
        jac=True,
        bounds=bounds_f + bounds_o,
        options=_lbfgs_options(strict_tol, ftol=ftol),
    )

    x = np.asarray(result.x, dtype=float)
    F_fit = x[:n_f].reshape(Z, n_biomarkers).copy()
    O_fit = x[n_f:].reshape(Z, n_biomarkers).copy()
    F_fit[empty] = F0[empty]
    O_fit[empty] = O0[empty]
    if info is not None:
        info.update(nfev=result.nfev, nit=result.nit, message=str(result.message),
                    nonfinite=guard.count)
    return [F_fit[z].copy() for z in range(Z)], O_fit


def fit_theta_cluster_pulse_shape_jax(
    X_obs: np.ndarray,
    dt_obs: np.ndarray,
    ids: np.ndarray,
    K: np.ndarray,
    t_span: np.ndarray,
    *,
    cluster_f: list,
    offsets: np.ndarray,
    log_w: np.ndarray,
    scope_index: np.ndarray,
    gate,
    assignments: np.ndarray,
    s: np.ndarray,
    scalar_K: float,
    lambda_f: float,
    lambda_offset: float,
    shift: float,
    onset_bounds: Tuple[float, float],
    log_w_bounds: Tuple[float, float],
    t_ref: float,
    beta_pred: np.ndarray,
    forcing_rms: bool = False,
    kappa: np.ndarray = None,
    strict_tol: bool = False,
    ftol: Optional[float] = None,
    obs_weight: np.ndarray = None,
    packed: Optional[tuple] = None,
    info: Optional[dict] = None,
    f_mask: Optional[np.ndarray] = None,
) -> Tuple[List[np.ndarray], np.ndarray, np.ndarray]:
    """
    Fit the pulse magnitudes, centres and half-widths of every subtype jointly
    (``jax_core.cluster_loss_pulse_shape``).

    Parameters
    ----------
    offsets : np.ndarray
        Current pulse centres, shape (Z, B), the initial guess.
    log_w : np.ndarray
        Current fitted log half-widths, one per scope entry (``utils.pulse_scope_index``).
    scope_index : np.ndarray
        (Z, B) int: the entry of ``log_w`` each pulse uses.
    shift : float
        Ridge centre in units of the pulse's own width: the centre is
        ``onset + shift * w`` and the ridge is ``0.5 * lambda_offset * sum(onset**2)``
        (1 = ``pulse_start="width"``, 0 = ``"peak"``).
    onset_bounds : (float, float)
        Bounds of ``onset = centre - shift * w`` for the free pulses, years.
    log_w_bounds : (float, float)
        Bounds of the fitted log half-widths.
    t_ref : float
        Reference timescale T of the normalization ``m(w)`` (t_max).
    Other parameters as in ``fit_theta_cluster_pulse_jax``.

    Returns
    -------
    cluster_f : list of np.ndarray
    offsets : np.ndarray
        Fitted centres, shape (Z, B).
    log_w : np.ndarray
        Fitted log half-widths, shape of the input ``log_w``.

    Notes
    -----
    Free entries: f_zb >= 0 where ``f_mask`` allows; the onset of every gated node
    whose f is free (others are held at onset 0); and every log-width that some
    free pulse of a non-empty subtype uses. Empty subtypes keep their input f and
    centres exactly; their own widths (per-subtype scopes) are held.
    """
    n_biomarkers = X_obs.shape[1]
    n_patients = len(assignments)
    data, meta = _get_packed(packed, X_obs, obs_weight, dt_obs, ids, None, n_patients)
    P = meta["P"]
    h, n_steps = _grid(t_span)
    G = jc.to_jax_gate(gate)
    if G is None or int(G.code) != jc.GATE_CODES["pulse"]:
        raise ValueError("fit_theta_cluster_pulse_shape_jax needs a pulse gate")

    F0 = _stack_f(cluster_f)
    Z = F0.shape[0]
    idx = np.asarray(scope_index, dtype=int)
    if idx.shape != (Z, n_biomarkers):
        raise ValueError(f"scope_index must have shape ({Z}, {n_biomarkers}), got {idx.shape}")
    LW0 = np.array(log_w, dtype=float).ravel()
    n_w = LW0.size
    if idx.min() < 0 or idx.max() >= n_w:
        raise ValueError(f"scope_index entries must lie in [0, {n_w})")
    O0 = np.array(offsets, dtype=float).reshape(Z, n_biomarkers)
    assignments = np.asarray(assignments)
    empty = np.array([not np.any(assignments == z) for z in range(Z)])
    free_b = (np.ones(n_biomarkers, dtype=bool) if f_mask is None
              else np.asarray(f_mask, dtype=bool).ravel())
    if free_b.shape != (n_biomarkers,):
        raise ValueError(f"f_mask must have shape ({n_biomarkers},), got {free_b.shape}")
    gated = np.asarray(gate.mask, dtype=float).ravel() > 0
    free_o = free_b & gated
    if f_mask is not None:
        F0 = F0.copy()
        F0[np.ix_(~empty, ~free_b)] = 0.0
    shift = float(shift)
    wlo, whi = (float(v) for v in log_w_bounds)
    free_pulse = (~empty)[:, None] & free_o[None, :]
    free_w = np.bincount(idx[free_pulse], minlength=n_w) > 0
    LW0 = np.where(free_w, np.clip(LW0, wlo, whi), LW0)
    On0 = O0 - shift * np.exp(LW0[idx])
    On0[np.ix_(~empty, ~free_o)] = 0.0
    lo, hi = (float(v) for v in onset_bounds)
    On0[~empty] = np.clip(On0[~empty], lo, hi)

    bounds_f, bounds_o = [], []
    for z in range(Z):
        if empty[z]:
            bounds_f.extend((float(v), float(v)) for v in F0[z])
            bounds_o.extend((float(v), float(v)) for v in On0[z])
        else:
            bounds_f.extend((0.0, np.inf) if fb else (0.0, 0.0) for fb in free_b)
            bounds_o.extend((lo, hi) if fo else (0.0, 0.0) for fo in free_o)
    bounds_w = [(wlo, whi) if fw else (float(v), float(v)) for fw, v in zip(free_w, LW0)]

    if kappa is None:
        kappa = np.zeros(n_biomarkers)
    s_j = jc.f64(np.ravel(s))
    kappa_j = jc.f64(np.ravel(kappa))
    scalar_K_j = jc.f64(scalar_K)
    beta_full = jc.pad_beta(beta_pred, P)
    assign_full = jc.pad_assignments(assignments, P)
    K_j = jc.f64(K)
    hyp = jc.make_hyp(lambda_f=lambda_f, lambda_offset=lambda_offset)
    # Widths, norms and centres are replaced inside the loss; fixed shapes keep one trace.
    G = G._replace(tau=jc.f64(np.ones((Z, n_biomarkers))), norm=jc.f64(np.ones((Z, n_biomarkers))),
                   offsets=jc.f64(np.zeros((Z, n_biomarkers))))
    T_j, shift_j = jc.f64(t_ref), jc.f64(shift)
    rms_j = jc.f64(1.0 if forcing_rms else 0.0)
    n_f = Z * n_biomarkers
    flat_idx = idx.ravel()
    guard = _Guard("fit_theta_cluster_pulse_shape_jax")

    def objective(params):
        lw = params[2 * n_f:]
        loss, (gF, gOn, gLW) = jc._cluster_pulse_shape_vg(
            jc.f64(params[:n_f].reshape(Z, n_biomarkers)),
            jc.f64(params[n_f:2 * n_f].reshape(Z, n_biomarkers)),
            jc.f64(lw[idx]),
            s_j,
            kappa_j,
            scalar_K_j,
            beta_full,
            assign_full,
            data,
            K_j,
            hyp,
            h,
            n_steps=n_steps,
            gate=G,
            T=T_j,
            shift=shift_j,
            rms=rms_j,
        )
        g_w = np.bincount(flat_idx, weights=np.asarray(gLW, dtype=np.float64).ravel(), minlength=n_w)
        grad = np.concatenate([np.asarray(gF, dtype=np.float64).ravel(),
                               np.asarray(gOn, dtype=np.float64).ravel(), g_w])
        return guard.check(float(loss), grad)

    result = minimize(
        objective,
        x0=np.concatenate([F0.ravel(), On0.ravel(), LW0]),
        method="L-BFGS-B",
        jac=True,
        bounds=bounds_f + bounds_o + bounds_w,
        options=_lbfgs_options(strict_tol, ftol=ftol),
    )

    x = np.asarray(result.x, dtype=float)
    F_fit = x[:n_f].reshape(Z, n_biomarkers).copy()
    On_fit = x[n_f:2 * n_f].reshape(Z, n_biomarkers)
    LW_fit = np.where(free_w, x[2 * n_f:], LW0)
    O_fit = On_fit + shift * np.exp(LW_fit[idx])
    F_fit[empty] = F0[empty]
    O_fit[empty] = O0[empty]
    if info is not None:
        info.update(nfev=result.nfev, nit=result.nit, message=str(result.message),
                    nonfinite=guard.count)
    return [F_fit[z].copy() for z in range(Z)], O_fit, LW_fit


def estimate_beta_jax(
    beta_all: np.ndarray,
    X_obs: np.ndarray,
    dt: np.ndarray,
    ids: np.ndarray,
    cog: np.ndarray,
    t_span: np.ndarray,
    trajectories,
    s: np.ndarray,
    assignments: np.ndarray,
    cog_a,
    cog_b,
    lambda_cog: float = 0.0,
    lambda_jsd: float = 0.0,
    lambda_beta: float = 0.0,
    beta_mean: float = None,
    beta_var: float = None,
    t_max: float = 12.0,
    jsd_n_bins: int = None,
    jsd_bandwidth: float = None,
    jsd_value_range: tuple = None,
    strict_tol: bool = False,
    obs_weight: np.ndarray = None,
    beta_upper: np.ndarray = None,
    *,
    packed: Optional[tuple] = None,
    info: Optional[dict] = None,
    maxiter: Optional[int] = None,
) -> tuple:
    """
    JAX version of ``estimate_beta``: optimize all real betas jointly.

    Parameters
    ----------
    beta_all : np.ndarray
        Initial betas, shape (n_patients,).
    X_obs, dt, ids, cog : np.ndarray
        Stacked observations.
    t_span : np.ndarray
        Uniform grid starting at 0.
    trajectories : list of np.ndarray or jax.Array
        Precomputed trajectories at the current (f, kappa, scalar_K): a list
        of (B, T) arrays or the (Z, T, B) ``_traj_jit`` output. The ODE is not
        solved here.
    s : np.ndarray
        Output scale, shape (B,).
    assignments : np.ndarray
        Subtype per patient, shape (n_patients,).
    cog_a, cog_b
        Per-subtype lists, or shared values, as in ``estimate_beta``.
    lambda_cog, lambda_jsd, lambda_beta, beta_mean, beta_var, t_max
        As in ``estimate_beta``. The beta prior is active only when
        ``lambda_beta > 0`` and both ``beta_mean`` and ``beta_var`` are given.
    jsd_n_bins, jsd_bandwidth, jsd_value_range
        JSD settings. Defaults: range ``(0, t_max)``,
        ``n_bins = max(20, int((hi - lo) * 2))``, automatic bandwidth.
    strict_tol : bool
        Add the strict L-BFGS-B options on top of ``maxiter = 100``.
    obs_weight : np.ndarray, optional
        (n_rows, B) observation weight.
    beta_upper : np.ndarray, optional
        Per-patient upper bound, shape (n_patients,). ``None`` means ``t_max``
        for everyone (the original bounds).
    packed : tuple, optional
        ``(PackedData, meta)`` from ``jax_core.pack_data``.
    info : dict, optional
        Filled with ``nfev``, ``nit``, ``message`` and ``nonfinite``.
    maxiter : int, optional
        Overrides the L-BFGS-B ``maxiter`` after ``strict_tol`` is applied.
        ``None`` keeps 100 (200 with ``strict_tol``).

    Returns
    -------
    beta : np.ndarray
        Optimized betas, shape (n_patients,).
    reconstruction_lse : float
        Plain weighted SSE at the optimum (no penalties).
    """
    n_patients = len(assignments)
    data, meta = _get_packed(packed, X_obs, obs_weight, dt, ids, cog, n_patients)
    P = meta["P"]
    h, _ = _grid(t_span)

    traj = trajectories_to_jax(trajectories)
    Z = traj.shape[0]
    n_cog = data.cog.shape[1]
    A, b = _stack_cog(cog_a, cog_b, Z, n_cog)

    use_prior = lambda_beta > 0 and beta_mean is not None and beta_var is not None
    hyp = jc.make_hyp(
        lambda_cog=lambda_cog,
        lambda_beta=lambda_beta if use_prior else 0.0,
        beta_mean=beta_mean if use_prior else 0.0,
        beta_var=beta_var if use_prior else 1.0,
        lambda_jsd=lambda_jsd,
    )
    lo, hi = jsd_value_range if jsd_value_range is not None else (0.0, t_max)
    n_bins = int(jsd_n_bins) if jsd_n_bins is not None else max(20, int((hi - lo) * 2))
    auto_bw = jsd_bandwidth is None
    bandwidth = jc.f64(1.0 if auto_bw else jsd_bandwidth)
    use_jsd = bool(lambda_jsd > 0)

    s_j = jc.f64(np.ravel(s))
    assign_full = jc.pad_assignments(assignments, P)
    A_j, b_j = jc.f64(A), jc.f64(b)
    lo_j, hi_j = jc.f64(lo), jc.f64(hi)
    guard = _Guard("estimate_beta_jax")
    pad = np.zeros(P - n_patients)

    def objective(beta_vec):
        loss, g = jc._beta_vg(
            jc.f64(np.concatenate([beta_vec, pad])),
            traj,
            s_j,
            assign_full,
            A_j,
            b_j,
            data,
            hyp,
            h,
            lo_j,
            hi_j,
            bandwidth,
            n_bins=n_bins,
            use_jsd=use_jsd,
            auto_bandwidth=auto_bw,
        )
        grad = np.asarray(g, dtype=np.float64)[:n_patients]
        return guard.check(float(loss), grad)

    options = _lbfgs_options(strict_tol, {"maxiter": 100})
    if maxiter is not None:
        options["maxiter"] = int(maxiter)
    result = minimize(
        objective,
        x0=np.asarray(beta_all, dtype=float).copy(),
        method="L-BFGS-B",
        jac=True,
        bounds=_beta_bounds(n_patients, t_max, beta_upper),
        options=options,
    )
    beta_opt = np.asarray(result.x, dtype=float)

    lse = float(
        jc._recon_sse_jit(traj, s_j, jc.pad_beta(beta_opt, P), assign_full, data, h)
    )
    if info is not None:
        info.update(nfev=result.nfev, nit=result.nit, message=str(result.message),
                    nonfinite=guard.count)
    return beta_opt, lse


def _sse_matrix_np(
    packed,
    beta: np.ndarray,
    X_preds,
    s: np.ndarray,
    t_span: np.ndarray,
    cluster_cog_a,
    cluster_cog_b,
    lambda_cog: float,
    n_patients: int,
) -> np.ndarray:
    data, meta = packed
    h, _ = _grid(t_span)
    traj = trajectories_to_jax(X_preds)
    A, b = _stack_cog(cluster_cog_a, cluster_cog_b, traj.shape[0], data.cog.shape[1])
    sse = jc._sse_matrix_jit(
        traj,
        jc.f64(np.ravel(s)),
        jc.pad_beta(beta, meta["P"]),
        data,
        jc.f64(A),
        jc.f64(b),
        jc.f64(lambda_cog),
        h,
    )
    return np.asarray(sse, dtype=np.float64)[:n_patients]


def update_assignments_hard_jax(
    X_obs: np.ndarray,
    dt: np.ndarray,
    ids: np.ndarray,
    cog: np.ndarray,
    beta: np.ndarray,
    cluster_f: list,
    scalar_K: float,
    kappa: np.ndarray,
    s: np.ndarray,
    K: np.ndarray,
    t_span: np.ndarray,
    cluster_cog_a,
    cluster_cog_b,
    lambda_cog: float,
    ode_method: str = "LSODA",
    obs_weight: np.ndarray = None,
    X_preds=None,
    *,
    packed: Optional[tuple] = None,
    gate=None,
) -> np.ndarray:
    """
    Hard E-step: argmin of ``sse_matrix_jax`` over subtypes for each real patient.

    Parameters
    ----------
    X_obs, dt, ids, cog, beta, cluster_f, scalar_K, kappa, s, K, t_span,
    cluster_cog_a, cluster_cog_b, lambda_cog, obs_weight
        As in ``assignments.update_assignments_hard``.
    ode_method
        Ignored.
    X_preds : list of np.ndarray or jax.Array, optional
        Precomputed trajectories (only valid while ``cluster_f``, ``scalar_K``
        and ``kappa`` are unchanged). ``None`` solves with ``_traj_jit``.
    packed : tuple, optional
        ``(PackedData, meta)`` from ``jax_core.pack_data``.

    Returns
    -------
    np.ndarray
        Integer assignments, shape (n_patients,).
    """
    del ode_method
    n_patients = len(beta)
    packed = _get_packed(packed, X_obs, obs_weight, dt, ids, cog, n_patients)
    if X_preds is None:
        X_preds = solve_trajectories_jax(cluster_f, kappa, scalar_K, K, t_span, gate=gate)
    sse = _sse_matrix_np(
        packed, beta, X_preds, s, t_span, cluster_cog_a, cluster_cog_b,
        lambda_cog, n_patients,
    )
    return np.argmin(sse, axis=1).astype(int)


def _pad_upper(beta_upper: Optional[np.ndarray], n_patients: int, P: int, t_max: float):
    out = np.full(P, float(t_max))
    if beta_upper is None:
        out[:n_patients] = np.inf
    else:
        out[:n_patients] = np.asarray(beta_upper, dtype=float).ravel()
    return jc.f64(out)


def _grid_candidates(beta_grid: np.ndarray, P: int, beta: Optional[np.ndarray] = None):
    """(G, P) grid table, with the padded current β prepended when ``beta`` is given."""
    beta_grid = np.asarray(beta_grid, dtype=float).ravel()
    rows = np.repeat(beta_grid[:, None], P, axis=1)
    if beta is not None:
        rows = np.vstack([np.asarray(jc.pad_beta(beta, P))[None, :], rows])
    return jc.f64(rows)


def update_assignments_joint_grid_jax(
    X_obs: np.ndarray,
    dt: np.ndarray,
    ids: np.ndarray,
    cog: np.ndarray,
    beta: np.ndarray,
    cluster_f: list,
    scalar_K: float,
    kappa: np.ndarray,
    s: np.ndarray,
    K: np.ndarray,
    t_span: np.ndarray,
    cluster_cog_a,
    cluster_cog_b,
    lambda_cog: float,
    beta_grid: np.ndarray,
    beta_upper: np.ndarray = None,
    ode_method: str = "LSODA",
    obs_weight: np.ndarray = None,
    X_preds=None,
    *,
    packed: Optional[tuple] = None,
    gate=None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    JAX version of ``assignments.update_assignments_joint_grid``.

    Candidates are the current β (index 0) followed by ``beta_grid``; the
    joint argmin over (candidate, subtype) comes from
    ``jax_core.joint_grid_select``. The same guarantee holds: each patient's
    chosen loss is <= their loss at the current (β, z), since the current β
    is never masked (effective bound ``max(beta_upper[i], beta[i])``). The
    full objective may still rise, because the search ignores the JSD term
    and the β prior.

    Parameters
    ----------
    X_obs, dt, ids, cog, beta, cluster_f, scalar_K, kappa, s, K, t_span,
    cluster_cog_a, cluster_cog_b, lambda_cog, beta_grid, beta_upper, obs_weight
        As in ``assignments.update_assignments_joint_grid``.
    ode_method
        Ignored.
    X_preds : list of np.ndarray or jax.Array, optional
        Precomputed trajectories. ``None`` solves with ``_traj_jit``.
    packed : tuple, optional
        ``(PackedData, meta)`` from ``jax_core.pack_data``.

    Returns
    -------
    assignments : np.ndarray
        Shape (n_patients,).
    beta_start : np.ndarray
        Chosen candidate β per patient, shape (n_patients,).
    """
    del ode_method
    n_patients = len(beta)
    data, meta = _get_packed(packed, X_obs, obs_weight, dt, ids, cog, n_patients)
    P = meta["P"]
    h, _ = _grid(t_span)
    if X_preds is None:
        X_preds = solve_trajectories_jax(cluster_f, kappa, scalar_K, K, t_span, gate=gate)
    traj = trajectories_to_jax(X_preds)
    A, b = _stack_cog(cluster_cog_a, cluster_cog_b, traj.shape[0], data.cog.shape[1])

    beta = np.asarray(beta, dtype=float)
    upper = None if beta_upper is None else np.maximum(np.asarray(beta_upper, float), beta)
    best_beta, best_z = jc._joint_grid_select_jit(
        traj,
        jc.f64(np.ravel(s)),
        _grid_candidates(beta_grid, P, beta),
        data,
        jc.f64(A),
        jc.f64(b),
        jc.f64(lambda_cog),
        _pad_upper(upper, n_patients, P, t_span[-1]),
        h,
    )
    return (
        np.asarray(best_z)[:n_patients].astype(int),
        np.asarray(best_beta, dtype=np.float64)[:n_patients].copy(),
    )


def update_assignments_jitter_jax(
    X_obs: np.ndarray,
    dt: np.ndarray,
    ids: np.ndarray,
    cog: np.ndarray,
    beta: np.ndarray,
    cluster_f: list,
    scalar_K: float,
    kappa: np.ndarray,
    s: np.ndarray,
    K: np.ndarray,
    t_span: np.ndarray,
    cluster_cog_a,
    cluster_cog_b,
    lambda_cog: float,
    temperature: float = 1.0,
    rng: np.random.Generator = None,
    ode_method: str = "LSODA",
    obs_weight: np.ndarray = None,
    X_preds=None,
    *,
    packed: Optional[tuple] = None,
    gate=None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Sample assignments from ``softmax(-SSE / temperature)``.

    Uses the reconstruction-only SSE (``lambda_cog = 0``), matching
    ``assignments.update_assignments_jitter``, then the same per-patient
    NumPy softmax and ``rng.choice`` sequence.

    Parameters
    ----------
    X_obs, dt, ids, cog, beta, cluster_f, scalar_K, kappa, s, K, t_span,
    cluster_cog_a, cluster_cog_b, lambda_cog, temperature, rng, obs_weight
        As in ``assignments.update_assignments_jitter``. ``lambda_cog`` is
        ignored.
    ode_method
        Ignored.
    X_preds : list of np.ndarray or jax.Array, optional
        Precomputed trajectories. ``None`` solves with ``_traj_jit``.
    packed : tuple, optional
        ``(PackedData, meta)`` from ``jax_core.pack_data``.

    Returns
    -------
    assignments : np.ndarray
        Shape (n_patients,).
    probabilities : np.ndarray
        Shape (n_patients, n_subtypes).
    """
    del ode_method, lambda_cog
    if rng is None:
        rng = np.random.default_rng()
    n_patients = len(beta)
    n_subtypes = len(cluster_f)
    packed = _get_packed(packed, X_obs, obs_weight, dt, ids, cog, n_patients)
    if X_preds is None:
        X_preds = solve_trajectories_jax(cluster_f, kappa, scalar_K, K, t_span, gate=gate)
    sse = _sse_matrix_np(
        packed, beta, X_preds, s, t_span, cluster_cog_a, cluster_cog_b,
        0.0, n_patients,
    )

    assignments = np.zeros(n_patients, dtype=int)
    probabilities = np.zeros((n_patients, n_subtypes))
    for p_idx in range(n_patients):
        log_p = -sse[p_idx] / temperature
        log_p -= np.max(log_p)
        p = np.exp(log_p)
        p /= p.sum()
        probabilities[p_idx, :] = p
        assignments[p_idx] = rng.choice(n_subtypes, p=p)
    return assignments, probabilities
