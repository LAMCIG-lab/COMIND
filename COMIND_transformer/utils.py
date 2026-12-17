import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from scipy.optimize import linear_sum_assignment
import statsmodels.formula.api as smf
from typing import NamedTuple, Optional, Sequence

SOLVE_SYSTEM_CALLS = 0


# ---------------------------------------------------------------------------
# Forcing gate g(t): dx/dt = (1 - x) (K_eff x + f * g(t))
# ---------------------------------------------------------------------------

GATE_KINDS = (None, "exp", "step", "pulse")
GATE_SCOPES = ("connected", "all")
# The pulse half-width w must cover at least this many solver steps.
PULSE_MIN_STEPS = 5
# Where the pulse centres start and where the lambda_offset ridge pulls them: "peak" = 0,
# "onset" = min(w, T / 2), "width" = w (every pulse starts at t = 0, whatever its width).
PULSE_STARTS = ("peak", "onset", "width")
# Pulse half-width: "fixed" = one w from gate_sigma (a hyperparameter); otherwise log w is fitted
# with f and the centres, one value per scope: all pulses, each subtype, each biomarker, or each
# (subtype, biomarker).
PULSE_SHAPES = ("fixed", "global", "subtype", "biomarker", "subtype_biomarker")
# A fitted shape keeps sigma = w / (T + w) in this range (the range gate_sigma is searched over).
PULSE_FIT_SIGMA_BOUNDS = (0.01, 0.95)


class GateSpec(NamedTuple):
    """Time gate on the forcing (NumPy side; ``jax_core.to_jax_gate`` converts it).

    Attributes
    ----------
    kind : {"exp", "step", "pulse"}
        ``"exp"``: g(t) = exp(-t / tau). ``"step"``: g(t) = 1 for t < tau, else 0.
        ``"pulse"``: time-localized forcing, ``g_b(t) = phi((t - offset_b) / w) / m(w)``
        with the triweight ``phi(r) = (1 - r^2)^3`` on ``|r| < 1`` (C^2) and the
        normalization ``m(w)`` (``pulse_norm``) that makes ``f_b`` the mean forcing
        rate over a window of length T for every width.
    tau : float or np.ndarray
        tau (exp), T (step) or the pulse half-width w (pulse), in years. A step T
        should sit on the solver grid (``snap_gate_tau``) so no RK4 step straddles
        the switch. A pulse may give one width per pulse: (B,), or (Z, B) with one
        row per subtype (fitted widths, ``pulse_shape``).
    mask : np.ndarray
        (B,) float, 1 = gated node, 0 = always on. Per node:
        ``g_b(t) = mask_b g(t) + (1 - mask_b)``.
    offsets : np.ndarray, optional
        Pulse only: pulse centres in years, (Z, B) with one row per subtype, or
        (B,) for one trajectory. None = every centre at 0. Single-trajectory
        solves take one subtype's row (``gate_for_subtype``).
    norm : float or np.ndarray
        Pulse only: ``m(w)``, same shape as ``tau``; 1 for the other kinds.
    """

    kind: str
    tau: float
    mask: np.ndarray
    offsets: Optional[np.ndarray] = None
    norm: float = 1.0


def make_gate_spec(kind, tau, mask, offsets=None, norm=1.0) -> Optional[GateSpec]:
    """``GateSpec`` for ``kind`` in ("exp", "step", "pulse"); ``None`` for ``kind=None`` (no gate)."""
    if kind not in GATE_KINDS:
        raise ValueError(f"gate kind must be one of {GATE_KINDS}, got {kind!r}")
    if kind is None:
        return None
    mask = np.asarray(mask, dtype=float).ravel().copy()
    tau, norm = _gate_scalar_or_rows(kind, tau, "tau", mask.size), _gate_scalar_or_rows(kind, norm, "norm", mask.size)
    if np.ndim(tau) != np.ndim(norm) or np.shape(tau) != np.shape(norm):
        raise ValueError(f"pulse tau and norm must have the same shape, got {np.shape(tau)} and {np.shape(norm)}")
    if offsets is not None:
        if kind != "pulse":
            raise ValueError("gate offsets are only used by the pulse gate")
        offsets = np.array(offsets, dtype=float)
        if offsets.ndim not in (1, 2) or offsets.shape[-1] != mask.size:
            raise ValueError(f"pulse offsets must be (B,) or (Z, B) with B = {mask.size}, "
                             f"got {offsets.shape}")
    if np.ndim(tau) == 2 and (offsets is None or offsets.shape != np.shape(tau)):
        raise ValueError(f"(Z, B) pulse widths need (Z, B) offsets of the same shape, got "
                         f"{None if offsets is None else offsets.shape} and {np.shape(tau)}")
    return GateSpec(kind, tau, mask, offsets, norm)


def _gate_scalar_or_rows(kind, value, name, n_biomarkers):
    """A float, or (pulse only) a (B,) / (Z, B) float array; every entry > 0."""
    arr = np.array(value, dtype=float)
    if not np.all(arr > 0):
        raise ValueError(f"gate {name} must be > 0, got {value!r}")
    if arr.ndim == 0:
        return float(arr)
    if kind != "pulse":
        raise ValueError(f"only the pulse gate takes an array {name}")
    if arr.ndim not in (1, 2) or arr.shape[-1] != n_biomarkers:
        raise ValueError(f"pulse {name} must be a float, (B,) or (Z, B) with B = {n_biomarkers}, "
                         f"got {arr.shape}")
    return arr


def gate_for_subtype(gate, z: int):
    """The gate subtype ``z``'s own solve uses: its row of pulse offsets (and of the
    pulse widths and norms when they are per subtype); other gates unchanged."""
    offsets = getattr(gate, "offsets", None)
    if offsets is None or np.ndim(offsets) == 1:
        return gate
    out = gate._replace(offsets=np.asarray(offsets, dtype=float)[int(z)])
    if np.ndim(gate.tau) == 2:
        out = out._replace(tau=np.asarray(gate.tau, dtype=float)[int(z)],
                           norm=np.asarray(gate.norm, dtype=float)[int(z)])
    return out


def pulse_width(sigma: float, T: float) -> float:
    """Pulse half-width ``w = T sigma / (1 - sigma)`` for the shape ``sigma`` in (0, 1).

    ``sigma -> 0`` gives a Dirac delta (a seeding jump), ``sigma -> 1`` constant forcing.
    """
    sigma = float(sigma)
    if not 0.0 < sigma < 1.0:
        raise ValueError(f"pulse sigma must lie in (0, 1), got {sigma!r}")
    return float(T) * sigma / (1.0 - sigma)


def triweight(r):
    """``phi(r) = (1 - r^2)^3`` on ``|r| < 1``, 0 outside. C^2: phi'' is 0 at ``|r| = 1``."""
    u = np.maximum(1.0 - np.square(np.asarray(r, dtype=float)), 0.0)
    return u * u * u


def pulse_norm(w: float, T: float) -> float:
    """
    ``m(w)``: mean of ``phi(t / w)`` over a window of length T centred on the pulse.

    Dividing by it makes ``f_b`` the mean forcing rate over a T-window for every
    width: ``m = 32 w / (35 T)`` for ``w <= T / 2`` (the whole pulse fits in the
    window, so the pulse integral is ``f_b T``) and ``m -> 1`` as ``w -> inf``
    (constant forcing ``f_b``). ``m`` is C^2 in ``log w`` across ``w = T / 2``.
    """
    w, T = float(w), float(T)
    if w <= 0.5 * T:
        return 32.0 * w / (35.0 * T)
    rho = 0.5 * T / w
    return 1.0 - rho ** 2 + 0.6 * rho ** 4 - rho ** 6 / 7.0


def pulse_norm_array(w, T: float) -> np.ndarray:
    """``pulse_norm`` for every entry of an array of half-widths ``w``."""
    w = np.asarray(w, dtype=float)
    T = float(T)
    rho = 0.5 * T / np.maximum(w, 0.5 * T)
    wide = 1.0 - rho ** 2 + 0.6 * rho ** 4 - rho ** 6 / 7.0
    return np.where(w <= 0.5 * T, 32.0 * w / (35.0 * T), wide)


def pulse_scope_index(scope: str, n_subtypes: int, n_biomarkers: int) -> np.ndarray:
    """
    (Z, B) int map from each pulse to its fitted log-width (``pulse_shape``).

    "global": every pulse shares entry 0; "subtype": entry z; "biomarker": entry b;
    "subtype_biomarker": entry z * B + b. The number of fitted widths is ``max + 1``.
    """
    Z, B = int(n_subtypes), int(n_biomarkers)
    zz, bb = np.meshgrid(np.arange(Z), np.arange(B), indexing="ij")
    if scope == "global":
        return np.zeros((Z, B), dtype=int)
    if scope == "subtype":
        return zz.astype(int)
    if scope == "biomarker":
        return bb.astype(int)
    if scope == "subtype_biomarker":
        return (zz * B + bb).astype(int)
    raise ValueError(f"no fitted widths for pulse_shape {scope!r}; use one of {PULSE_SHAPES[1:]}")


def gate_active(gate) -> bool:
    """True when ``gate`` actually gates something (not None, kind not None)."""
    return gate is not None and getattr(gate, "kind", None) is not None


def snap_gate_tau(kind, tau: float, t_span: np.ndarray) -> float:
    """Step T snapped to the grid of ``t_span`` (``h * round(T / h)``, at least h); exp tau unchanged."""
    if kind != "step":
        return float(tau)
    t_span = np.asarray(t_span, dtype=float)
    h = float(t_span[1] - t_span[0])
    return float(h * max(1, int(round(float(tau) / h))))


def gate_integral(kind, tau: float) -> float:
    """``int_0^inf g(t) dt``: tau for "exp", T for "step", inf for no gate."""
    if kind is None:
        return float("inf")
    if kind == "pulse":
        raise ValueError("gate_integral is not defined for the pulse gate (pulse fits use "
                         "the ungated start, not the sparse seed init)")
    return float(tau)


def gate_values(t, gate) -> np.ndarray:
    """
    Per-node gate ``g_b(t)``.

    Returns (B,) for a scalar ``t`` and (B, T) for a 1-D ``t``. The step gate is
    ``1`` for ``t < tau`` (0 at ``t = tau``). A pulse gate needs (B,) offsets
    (``gate_for_subtype``). ``gate=None`` raises; callers check ``gate_active`` first.
    """
    t = np.asarray(t, dtype=float)
    m = np.asarray(gate.mask, dtype=float)
    if gate.kind == "pulse":
        off = np.zeros_like(m) if gate.offsets is None else np.asarray(gate.offsets, dtype=float)
        if off.shape != m.shape or np.ndim(gate.tau) == 2:
            raise ValueError(f"pulse gate_values needs (B,) offsets and widths, got {off.shape} and "
                             f"{np.shape(gate.tau)}; pick one subtype with gate_for_subtype")
        g = triweight((t[..., None] - off) / gate.tau) / gate.norm  # (B,) or (T, B)
        g = g if t.ndim == 0 else g.T
        return m * g + (1.0 - m) if t.ndim == 0 else m[:, None] * g + (1.0 - m)[:, None]
    if gate.kind == "exp":
        g = np.exp(-t / gate.tau)
    elif gate.kind == "step":
        g = (t < gate.tau).astype(float)
    else:
        raise ValueError(f"unknown gate kind {gate.kind!r}")
    if t.ndim == 0:
        return m * g + (1.0 - m)
    return m[:, None] * g[None, :] + (1.0 - m)[:, None]


def ode_rhs_on_grid(x: np.ndarray, f: np.ndarray, K_eff: np.ndarray, t_span, gate=None) -> np.ndarray:
    """ODE right-hand side on a (B, T) trajectory: ``(1 - x)(K_eff x + f g(t))``."""
    f = np.asarray(f, dtype=np.float64).ravel()
    forcing = f[:, None] if not gate_active(gate) else f[:, None] * gate_values(t_span, gate)
    return (1.0 - x) * (K_eff @ x + forcing)


def _ivp_on_grid(ode_system, jacobian_ode, x0, t0, t1, t_eval, ode_method, jac_sparsity_arg,
                 max_step=np.inf):
    """``solve_ivp`` on ``[t0, t1]`` returning (B, len(t_eval)), interpolating if it stops early.

    ``max_step`` caps the internal step (a narrow pulse must not be stepped over).
    """
    ivp_kwargs = dict(t_eval=t_eval, method=ode_method, jac=jacobian_ode, max_step=max_step)
    if jac_sparsity_arg is not None:
        ivp_kwargs["jac_sparsity"] = jac_sparsity_arg
    sol = solve_ivp(ode_system, [t0, t1], x0, **ivp_kwargs)
    y = sol.y
    if y.shape[1] == len(t_eval):
        return y
    if not sol.success:
        import warnings
        warnings.warn(
            f"solve_ivp ({ode_method}) did not reach all t_eval points "
            f"({y.shape[1]}/{len(t_eval)}); interpolating onto t_span.",
            RuntimeWarning,
            stacklevel=3,
        )
    y_out = np.empty((y.shape[0], len(t_eval)), dtype=float)
    for b in range(y.shape[0]):
        y_out[b] = np.interp(t_eval, sol.t, y[b], left=y[b, 0], right=y[b, -1])
    return y_out


def _solve_system_gated(x0, f, K_eff, t_span, ode_method, jac_sparsity_arg, gate):
    """Gated LSODA solve. A step gate is integrated in two pieces, split at T."""
    diag_K_eff = np.diag(K_eff)
    eps = 1e-9
    t_span = np.asarray(t_span, dtype=float)
    t0, t_end = float(t_span[0]), float(t_span[-1])

    def make(gfun):
        def ode_system(t, x):
            x = np.clip(x, 0.0, 1.0 - eps)
            return (1.0 - x) * (K_eff @ x + f * gfun(t))

        def jacobian_ode(t, x):
            x = np.clip(x, 0.0, 1.0 - eps)
            g = (K_eff @ x) + f * gfun(t)
            J = (1 - x)[:, None] * K_eff
            J[np.diag_indices_from(J)] = (1.0 - x) * diag_K_eff - g
            return J

        return ode_system, jacobian_ode

    if gate.kind != "step":
        ode_system, jacobian_ode = make(lambda t: gate_values(t, gate))
        max_step = float(np.min(gate.tau)) / 5.0 if gate.kind == "pulse" else np.inf
        return _ivp_on_grid(ode_system, jacobian_ode, x0, t0, t_end, t_span,
                            ode_method, jac_sparsity_arg, max_step=max_step)

    T = float(gate.tau)
    breaks = [t0, T, t_end] if t0 < T < t_end else [t0, t_end]
    out = np.empty((len(x0), len(t_span)), dtype=float)
    x_start = np.asarray(x0, dtype=float)
    for k, (a, b) in enumerate(zip(breaks[:-1], breaks[1:])):
        last = k == len(breaks) - 2
        # Grid points of this piece: [a, b) (or [a, b] for the last piece).
        sel = (t_span >= a) & ((t_span <= b) if last else (t_span < b))
        g_piece = gate_values(0.5 * (a + b), gate)  # constant inside the piece
        ode_system, jacobian_ode = make(lambda t, g=g_piece: g)
        t_eval = np.unique(np.concatenate([t_span[sel], [a, b]]))
        y = _ivp_on_grid(ode_system, jacobian_ode, x_start, a, b, t_eval,
                         ode_method, jac_sparsity_arg)
        out[:, sel] = y[:, np.searchsorted(t_eval, t_span[sel])]
        x_start = y[:, -1]
    return out


def solve_system(
    x0: np.ndarray,
    f: np.ndarray,
    K: np.ndarray,
    t_span: np.ndarray,
    scalar_K: float = 1.0,
    kappa: np.ndarray = None,
    ode_method: str = "LSODA",
    gate: Optional[GateSpec] = None,
) -> np.ndarray:
    """
    Solves the multivariate logistic ODE system given initial conditions and parameters.

    Parameters
    ----------
    x0 : np.ndarray
        Initial state vector (typically zeros).
    f : np.ndarray
        Forcing term vector.
    K : np.ndarray
        Connectivity matrix.
    t_span : np.ndarray
        Array of time points to solve over.
    scalar_K : float
        Scalar for the connectivity matrix.
    kappa : np.ndarray
        Diag of K, representing self-propagation
    gate : GateSpec, optional
        Forcing gate: ``f`` becomes ``f * g_b(t)``. ``None`` = constant forcing.
    Returns
    -------
    np.ndarray
        Simulated biomarker trajectories of shape (n_biomarkers, len(t_span)).
    """
    global SOLVE_SYSTEM_CALLS
    SOLVE_SYSTEM_CALLS += 1

    if kappa is None:
        kappa = np.zeros(K.shape[0])
    K_eff = scalar_K * K + np.diag(kappa)
    diag_K_eff = np.diag(K_eff)

    if ode_method == "BDF":
        K_sparsity = (np.abs(K_eff) > 0).astype(int)
        K_sparsity[np.arange(K.shape[0]), np.arange(K.shape[0])] = 1
        jac_sparsity_arg = K_sparsity
    else:
        jac_sparsity_arg = None

    if gate_active(gate):
        return _solve_system_gated(
            np.asarray(x0, dtype=float), np.asarray(f, dtype=float), K_eff, t_span,
            ode_method, jac_sparsity_arg, gate,
        )

    def ode_system(t, x):
        # Logistic state must stay in [0, 1); clip to avoid blow-up in K_eff @ x.
        eps = 1e-9
        x = np.clip(x, 0.0, 1.0 - eps)
        dxdt = (1.0 - x) * (K_eff @ x + f)
        return dxdt

    def jacobian_ode(t, x):
        eps = 1e-9
        x = np.clip(x, 0.0, 1.0 - eps)
        g = (K_eff @ x) + f
        J = (1 - x)[:, None] * K_eff
        J[np.diag_indices_from(J)] = (1.0 - x) * diag_K_eff - g
        return J

    ivp_kwargs = dict(
        t_eval=t_span,
        method=ode_method,
        jac=jacobian_ode,
    )
    if jac_sparsity_arg is not None:
        ivp_kwargs["jac_sparsity"] = jac_sparsity_arg

    sol = solve_ivp(
        ode_system,
        [t_span[0], t_span[-1]],
        x0,
        **ivp_kwargs,
    )

    y = sol.y
    if y.shape[1] == len(t_span):
        return y

    # LSODA can stop early on stiff/unstable trajectories; interpolate onto t_span
    # so downstream np.interp callers always see len(t_span) points.
    if not sol.success:
        import warnings
        warnings.warn(
            f"solve_ivp ({ode_method}) did not reach all t_eval points "
            f"({y.shape[1]}/{len(t_span)}); interpolating onto t_span.",
            RuntimeWarning,
            stacklevel=2,
        )
    y_out = np.empty((y.shape[0], len(t_span)), dtype=float)
    for b in range(y.shape[0]):
        y_out[b] = np.interp(t_span, sol.t, y[b], left=y[b, 0], right=y[b, -1])
    return y_out


def split_observed(X_obs):
    """
    Split a (possibly NaN-containing) observation array into a finite
    placeholder array and an elementwise observation weight.

    Parameters
    ----------
    X_obs : array-like
        Observed biomarker values, shape (n_rows, n_biomarkers). Missing
        entries are indicated by NaN (or any non-finite value).

    Returns
    -------
    X_filled : ndarray
        Copy of ``X_obs`` with non-finite entries replaced by 0.0.
    obs_weight : ndarray
        Same shape as ``X_obs``, 1.0 where ``X_obs`` is finite, 0.0 otherwise.

    Implementation: multiply every residual by ``obs_weight`` before
    summing. Residuals MUST be computed on ``X_filled``, then weighted —
    never the reverse (0 * NaN is NaN in IEEE754). The placeholder 0.0
    never affects results because it is always paired with weight 0.0.

    a patient can have one biomarker missing at one visit while everything else
    at that visit is used normally. Assumes missingness is MAR/MCAR 
    """
    X_obs = np.asarray(X_obs, dtype=float)
    obs_weight = np.isfinite(X_obs).astype(float)
    X_filled = np.where(obs_weight > 0, X_obs, 0.0)
    return X_filled, obs_weight


def beta_upper_from_followup(dt_per_patient: Sequence, t_max: float) -> np.ndarray:
    """
    Per-patient β upper bound that keeps every visit inside ``[0, t_max]``.

    Parameters
    ----------
    dt_per_patient : sequence of array-like
        Time since first visit for each patient.
    t_max : float
        End of the model time grid.

    Returns
    -------
    np.ndarray
        ``cap_i = t_max - max(dt_i)``, shape (n_patients,).

    Raises
    ------
    ValueError
        If any ``cap_i <= 0``, i.e. ``t_max`` is shorter than that patient's
        follow-up. The message lists the offending patient indices.
    """
    max_dt = np.array(
        [float(np.max(np.asarray(d, dtype=float))) for d in dt_per_patient], dtype=float
    )
    cap = float(t_max) - max_dt
    bad = np.flatnonzero(cap <= 0)
    if bad.size:
        raise ValueError(
            f"cap_beta_by_followup: t_max={t_max} is shorter than the follow-up of "
            f"patient index(es) {bad.tolist()} (max dt = {max_dt[bad].tolist()}), "
            f"so their beta upper bound t_max - max(dt) is <= 0."
        )
    return cap


def uniform_grid_bracket(t: np.ndarray, t_span: np.ndarray) -> np.ndarray:
    """
    Interval index ``j`` with ``t_span[j] <= t < t_span[j + 1]``, as ``np.interp`` finds it.

    Parameters
    ----------
    t : np.ndarray
        Query times, shape (N,).
    t_span : np.ndarray
        Increasing grid, shape (T,), T >= 2.

    Returns
    -------
    np.ndarray
        Integer indices in ``[0, T - 2]``, shape (N,). Times outside the grid
        get the first or last interval; ``interp_uniform`` clamps them.

    Notes
    -----
    On a uniform grid (``np.linspace``) the index is ``floor(t / h)`` followed
    by a one-step correction against the actual ``t_span`` values, because
    ``t_span[j]`` equals ``j * h`` only up to rounding. Non-uniform grids fall
    back to ``np.searchsorted``.
    """
    t = np.asarray(t, dtype=float)
    T = t_span.shape[0]
    h = t_span[1] - t_span[0]
    diffs = np.diff(t_span)
    if not np.allclose(diffs, h, rtol=1e-9, atol=0.0):
        return np.clip(np.searchsorted(t_span, t, side="right") - 1, 0, T - 2)
    j = np.clip(np.floor((t - t_span[0]) / h), 0, T - 2).astype(np.intp)
    down = (t < t_span[j]) & (j > 0)
    j[down] -= 1
    up = (t >= t_span[j + 1]) & (j < T - 2)
    j[up] += 1
    return j


def interp_uniform(
    fp: np.ndarray,
    t: np.ndarray,
    t_span: np.ndarray,
    slopes: np.ndarray = None,
) -> np.ndarray:
    """
    ``np.interp(t, t_span, fp[b])`` for every row ``b`` of ``fp`` at once.

    Parameters
    ----------
    fp : np.ndarray
        Values on the grid, shape (B, T).
    t : np.ndarray
        Query times, shape (N,).
    t_span : np.ndarray
        Grid, shape (T,).
    slopes : np.ndarray, optional
        Precomputed ``np.diff(fp, axis=1) / np.diff(t_span)``, shape (B, T - 1).

    Returns
    -------
    np.ndarray
        Interpolated values, shape (B, N).

    Notes
    -----
    Uses ``np.interp``'s own formula ``slope_j * (t - t_span[j]) + fp[j]``,
    its exact-hit branch (``t == t_span[j]`` returns ``fp[j]``) and its end
    clamping, so results match ``np.interp`` to rounding (in practice
    bit-for-bit).
    """
    t = np.asarray(t, dtype=float)
    j = uniform_grid_bracket(t, t_span)
    if slopes is None:
        slopes = np.diff(fp, axis=1) / np.diff(t_span)
    x0 = t_span[j]
    out = slopes[:, j] * (t - x0) + fp[:, j]
    exact = t == x0
    if exact.any():
        out[:, exact] = fp[:, j[exact]]
    left = t < t_span[0]
    if left.any():
        out[:, left] = fp[:, :1]
    right = t >= t_span[-1]
    if right.any():
        out[:, right] = fp[:, -1:]
    return out


def make_beta_grid(
    t_max: float, n: int, lo_frac: float = 0.1, hi_frac: float = 0.9
) -> np.ndarray:
    """
    β grid shared by ``transform``, ``transform_soft`` and the joint-grid E-step.

    Parameters
    ----------
    t_max : float
        End of the model time grid.
    n : int
        Number of grid points.
    lo_frac, hi_frac : float
        Grid range as fractions of ``t_max``.

    Returns
    -------
    np.ndarray
        ``np.linspace(lo_frac * t_max, hi_frac * t_max, n)``.
    """
    return np.linspace(lo_frac * t_max, hi_frac * t_max, n)


def check_beta_grid_within_cap(beta_grid: np.ndarray, beta_upper: np.ndarray) -> None:
    """
    Raise if some patient's cap excludes every β grid point.

    Parameters
    ----------
    beta_grid : np.ndarray
        Candidate βs, shape (G,).
    beta_upper : np.ndarray
        Per-patient upper bound, shape (n_patients,).

    Raises
    ------
    ValueError
        Lists the patient indices whose ``beta_upper`` is below every grid
        point, i.e. ``t_max`` is too short for their follow-up.
    """
    bad = np.flatnonzero(np.asarray(beta_upper) < np.min(beta_grid))
    if bad.size:
        raise ValueError(
            f"cap_beta_by_followup: every beta grid point exceeds the cap "
            f"t_max - max(dt) of patient index(es) {bad.tolist()} "
            f"(smallest grid point {float(np.min(beta_grid)):.6g}); t_max is "
            f"too short for their follow-up."
        )


def initialize_beta(ids: np.ndarray, beta_range: tuple = (0, 12), rng: np.random.Generator = None) -> np.ndarray:
    """
    Uniformly randomly initialize beta values for each unique patient ID.

    Returns
    -------
    np.ndarray
        1D array of beta values indexed by patient.
    """
    if rng is None:
        rng = np.random.default_rng(75)
    patient_ids = np.unique(ids)
    initial_beta = rng.uniform(beta_range[0], beta_range[1], size=len(patient_ids))
    
    return initial_beta

def initialize_f_eigen(
    K: np.ndarray,
    n_subtypes: int = 1,
    n_eigs: int = 8,
    jitter_strength: float = 0.05,
    jitter: bool = True,
    sparsity_mask: bool = False,
    sparsity_top_frac: float = 0.33,
    sparsity_zero_frac: float = 0.5,
    rng=None,
) -> np.ndarray:
    """
    Initialize forcing term f for each subtype using top eigenvectors of K.

    Weighting: subtype j weights eigenvector j most (with 0.25 on adjacent).
    Order: weighted sum -> normalize -> jitter -> optional sparsity mask.

    Returns
    -------
    np.ndarray
        Shape (n_subtypes, n_biomarkers). Use initial_f[k] for subtype k.
    """
    if rng is None:
        rng = np.random.default_rng(75)
    w, V = np.linalg.eigh(K)
    order = np.argsort(np.abs(w))[::-1]
    V = V[:, order]
    n_biomarkers = V.shape[0]
    n_eigs = min(n_eigs, V.shape[1])

    f_list = []
    for j in range(n_subtypes):
        # Subtype j: weight eigenvector (j % n_eigs) most, adjacent less
        weights = np.zeros(n_eigs)
        idx_dom = j % n_eigs
        weights[idx_dom] = 1.0
        if idx_dom > 0:
            weights[idx_dom - 1] = 0.25
        if idx_dom < n_eigs - 1:
            weights[idx_dom + 1] = 0.25

        f_j = np.zeros(n_biomarkers)
        for i in range(n_eigs):
            f_j += weights[i] * np.abs(V[:, i])

        # Normalize
        nrm = np.linalg.norm(f_j)
        if nrm > 1e-12:
            f_j = f_j / nrm

        # Jitter (different per subtype via rng)
        if jitter:
            f_j = f_j + rng.normal(0, jitter_strength, size=f_j.shape)
            f_j = np.clip(f_j, 0.0, None)

        # Optional sparsity: preserve top 33%, zero out 50% of the rest
        if sparsity_mask:
            n_top = max(1, int(n_biomarkers * sparsity_top_frac))
            idx_sorted = np.argsort(f_j)[::-1]
            mask_keep = np.zeros(n_biomarkers, dtype=bool)
            mask_keep[idx_sorted[:n_top]] = True
            remaining = np.where(~mask_keep)[0]
            n_zero = int(len(remaining) * sparsity_zero_frac)
            zero_idx = rng.choice(remaining, size=min(n_zero, len(remaining)), replace=False)
            f_j[zero_idx] = 0.0

        f_list.append(f_j)
    return np.array(f_list)

def set_diagonal_K(K: np.ndarray, s: float = 1.0, k: float = 0.05): # TODO: ask BG if K should be zeroed beforehand?
    """
    Params:
    s: global strength of connections? scales everything
    k: 
    
    """
    K = np.array(K, dtype=float, copy=True)
    if K.ndim != 2 or K.shape[0] != K.shape[1]:
        raise ValueError(f"K needs to be a square matrix, not {K.shape}")
    
    n = K.shape[0]
    I = np.eye(n)
    
    K_diag = s * K + k * I
    return K_diag
    # then return K with a diag
    
def ensure_2d_cog(c, n_rows_expected: int) -> np.ndarray:
    c = np.asarray(c)
    # (n_obs,) -> (n_obs, 1)
    if c.ndim == 1:
        c = c.reshape(-1, 1)

    # (1, n_obs) -> (n_obs, 1)
    if c.ndim == 2 and c.shape[0] == 1 and c.shape[1] == n_rows_expected:
        c = c.T

    # Final check: first dim must match number of observations for this patient
    if c.ndim != 2 or c.shape[0] != n_rows_expected:
        raise ValueError(
            f"cog shape mismatch; expected first dim {n_rows_expected}, got {c.shape}"
        )
    return c


def get_subtype_mapping_from_f(
    fitted_f_list: Sequence[np.ndarray],
    true_f_list: Sequence[np.ndarray],
) -> np.ndarray:
    """
    Create a mapping from fitted subtype indices to true subtype indices based on f parameters.

    Supports unequal counts: multiple fitted subtypes can map to the same true subtype
    (when n_fitted > n_true), or some true subtypes have no fitted counterpart (when n_fitted < n_true).
    Uses Hungarian algorithm on (n_fitted x n_true) cost matrix; any extra fitted subtypes
    are assigned to their closest true subtype.

    Parameters
    ----------
    fitted_f_list : Sequence[np.ndarray]
        List of fitted f arrays, one per subtype. Each should be shape (n_biomarkers,).
    true_f_list : Sequence[np.ndarray]
        List of true f arrays, one per subtype. Each should be shape (n_biomarkers,).

    Returns
    -------
    np.ndarray
        Mapping array where mapping[fitted_subtype] = true_subtype (in 0..n_true-1).
        Shape: (n_fitted,). All values are valid indices into true_f_list.
    """
    fitted_f_list = [np.asarray(f) for f in fitted_f_list]
    true_f_list = [np.asarray(f) for f in true_f_list]

    n_fitted = len(fitted_f_list)
    n_true = len(true_f_list)
    if n_true == 0:
        return np.array([], dtype=int)

    # Cost matrix: (n_fitted, n_true) — cost[i, j] = distance(fitted_i, true_j)
    cost_matrix = np.zeros((n_fitted, n_true))
    for i in range(n_fitted):
        for j in range(n_true):
            cost_matrix[i, j] = np.linalg.norm(fitted_f_list[i] - true_f_list[j])

    # Optimal assignment: assigns min(n_fitted, n_true) pairs
    row_ind, col_ind = linear_sum_assignment(cost_matrix)

    # mapping[fitted_subtype] = true_subtype; length n_fitted, values in 0..n_true-1
    mapping = np.zeros(n_fitted, dtype=int)
    for fitted_idx, true_idx in zip(row_ind, col_ind):
        mapping[fitted_idx] = true_idx
    # When n_fitted > n_true, some fitted indices are unassigned; assign to closest true
    assigned_rows = set(row_ind)
    for i in range(n_fitted):
        if i not in assigned_rows:
            mapping[i] = int(np.argmin(cost_matrix[i]))

    return mapping


def get_subtype_mapping(fitted_assignments: np.ndarray, true_assignments: np.ndarray) -> np.ndarray:
    """
    Create a mapping from fitted subtype indices to true subtype indices.
    
    Uses Hungarian algorithm to find the best match between fitted and true subtypes
    based on patient overlap. Returns an array where index = fitted subtype, 
    value = corresponding true subtype.
    
    Parameters
    ----------
    fitted_assignments : np.ndarray
        Subtype assignments from fitted model (shape: n_patients,)
    true_assignments : np.ndarray
        True subtype assignments (shape: n_patients,)
    
    Returns
    -------
    np.ndarray
        Mapping array where mapping[fitted_subtype] = true_subtype
        Shape: (n_subtypes,)
    """
    fitted_assignments = np.asarray(fitted_assignments)
    true_assignments = np.asarray(true_assignments)
    
    if len(fitted_assignments) != len(true_assignments):
        raise ValueError(
            f"fitted_assignments and true_assignments must have same length, "
            f"got {len(fitted_assignments)} and {len(true_assignments)}"
        )
    
    n_fitted = len(np.unique(fitted_assignments))
    n_true = len(np.unique(true_assignments))
    n_subtypes = max(n_fitted, n_true)
    
    # Build confusion matrix: cost[i, j] = number of patients with fitted=i and true=j
    # We want to maximize agreement, so we use negative counts as costs
    cost_matrix = np.zeros((n_subtypes, n_subtypes))
    for i in range(n_subtypes):
        for j in range(n_subtypes):
            mask = (fitted_assignments == i) & (true_assignments == j)
            cost_matrix[i, j] = -np.sum(mask)  # Negative because we want to maximize
    
    # Use Hungarian algorithm to find optimal assignment
    row_ind, col_ind = linear_sum_assignment(cost_matrix)
    
    # Create mapping: mapping[fitted_subtype] = true_subtype
    mapping = np.zeros(n_subtypes, dtype=int)
    for fitted_idx, true_idx in zip(row_ind, col_ind):
        mapping[fitted_idx] = true_idx
    
    return mapping


def match_labels_best_overlap(em_labels: np.ndarray, true_labels: np.ndarray) -> np.ndarray:
    """
    Match EM-assigned labels to true labels based on best overlap using Hungarian algorithm.
    
    This function finds the optimal permutation of EM labels that maximizes agreement
    with true labels. This is necessary because EM assigns arbitrary label numbers
    that don't necessarily correspond to true subtype indices.
    
    Parameters
    ----------
    em_labels : np.ndarray
        Labels assigned by EM algorithm (shape: n_patients,)
    true_labels : np.ndarray
        True subtype labels (shape: n_patients,)
    
    Returns
    -------
    np.ndarray
        Remapped EM labels that best match true labels (shape: n_patients,)
    """
    em_labels = np.asarray(em_labels)
    true_labels = np.asarray(true_labels)
    
    if len(em_labels) != len(true_labels):
        raise ValueError(f"em_labels and true_labels must have same length, got {len(em_labels)} and {len(true_labels)}")
    
    n_em_clusters = len(np.unique(em_labels))
    n_true_clusters = len(np.unique(true_labels))
    n_clusters = max(n_em_clusters, n_true_clusters)
    
    # Build confusion matrix: cost[i, j] = number of patients with em_label=i and true_label=j
    # We want to maximize agreement, so we use negative counts as costs
    cost_matrix = np.zeros((n_clusters, n_clusters))
    for i in range(n_clusters):
        for j in range(n_clusters):
            # Count how many patients have em_label=i and true_label=j
            mask = (em_labels == i) & (true_labels == j)
            cost_matrix[i, j] = -np.sum(mask)  # Negative because we want to maximize
    
    # Use Hungarian algorithm to find optimal assignment
    row_ind, col_ind = linear_sum_assignment(cost_matrix)
    
    # Create mapping from EM labels to true labels
    label_mapping = np.zeros(n_clusters, dtype=int)
    for em_idx, true_idx in zip(row_ind, col_ind):
        label_mapping[em_idx] = true_idx
    
    # Remap EM labels
    remapped_labels = label_mapping[em_labels]
    
    return remapped_labels


def print_parameter_comparison(
    fitted_f_list: Sequence[np.ndarray],
    fitted_scalar_K: float,
    fitted_s: np.ndarray,
    true_f_list: Sequence[np.ndarray],
    true_scalar_K_list: Sequence[float],
    true_s: np.ndarray,
    subtype_mapping: np.ndarray = None,
    n_subtypes: int = None,
):
    """
    Print a comparison of fitted vs true parameters (f, scalar_K, s).
    
    Parameters
    ----------
    fitted_f_list : Sequence[np.ndarray]
        List of fitted f arrays, one per subtype.
    fitted_scalar_K : float
        Fitted global scalar_K value (shared across all subtypes).
    fitted_s : np.ndarray
        Fitted global s array.
    true_f_list : Sequence[np.ndarray]
        List of true f arrays, one per subtype.
    true_scalar_K_list : Sequence[float]
        List of true scalar_K values, one per subtype (for comparison).
    true_s : np.ndarray
        True global s array.
    subtype_mapping : np.ndarray, optional
        Mapping array where mapping[fitted_subtype] = true_subtype.
        If None, assumes fitted subtype i corresponds to true subtype i.
    n_subtypes : int, optional
        Number of subtypes. If None, inferred from fitted_f_list.
    """
    n_fitted = len(fitted_f_list)
    n_true = len(true_f_list)
    if subtype_mapping is None:
        subtype_mapping = np.arange(min(n_fitted, n_true))

    # Compare f by fitted subtype (handles n_fitted != n_true)
    for fitted_subtype in range(n_fitted):
        if fitted_subtype >= len(subtype_mapping):
            break
        true_subtype = int(subtype_mapping[fitted_subtype])
        if true_subtype < 0 or true_subtype >= n_true:
            print(f"\nFitted Subtype {fitted_subtype} -> (no true match)")
            print(f"  f_fitted:      {np.asarray(fitted_f_list[fitted_subtype])}")
            continue
        f_fitted = np.asarray(fitted_f_list[fitted_subtype])
        f_true = np.asarray(true_f_list[true_subtype])
        f_error = np.mean(np.abs(f_fitted - f_true))
        print(f"\nFitted Subtype {fitted_subtype} -> True Subtype {true_subtype}:")
        print(f"  f_fitted:      {f_fitted}")
        print(f"  f_true:        {f_true}")
    
    # Compare global scalar_K (single value, compare with average of true values)
    true_scalar_K_mean = np.mean(true_scalar_K_list)
    scalar_K_error = np.abs(fitted_scalar_K - true_scalar_K_mean)
    print(f"\nGlobal scalar_K:")
    print(f"  scalar_K_fitted: {fitted_scalar_K:.6f}")
    print(f"  scalar_K_true (mean): {true_scalar_K_mean:.6f}")
    if len(true_scalar_K_list) > 1:
        print(f"  scalar_K_true (per subtype): {true_scalar_K_list}")
    
    # Compare global s
    print(f"\nGlobal s:")
    print(f"  s_fitted:      {fitted_s}")
    print(f"  s_true:        {true_s}")


def _z(x):
    """Z-score normalization helper function."""
    x = np.asarray(x, float)
    m = np.nanmean(x)
    s = np.nanstd(x)
    return (x - m) / (s if np.isfinite(s) and s > 0 else 1.0)


def build_severity_index(df: pd.DataFrame = None, cog: np.ndarray = None) -> np.ndarray:
    """
    Build a severity index from clinical scores.
    
    Works for both real data (with MCATOT, TD_score, PIGD_score) and synthetic data
    (with cognitive_score). For real data, higher severity = worse (lower MoCA, higher TD/PIGD).
    For synthetic data, uses cognitive_score directly.
    
    Parameters
    ----------
    df : pd.DataFrame, optional
        DataFrame with clinical scores. Must have either:
        - For real data: "MCATOT", "TD_score", "PIGD_score" columns
        - For synthetic data: "cognitive_score" column
    cog : np.ndarray, optional
        Alternative input: array of cognitive scores (for synthetic data).
        If provided, df is ignored.
    
    Returns
    -------
    np.ndarray
        Severity index (higher = worse/later disease stage)
    """
    if cog is not None:
        # Synthetic data: use cognitive_score directly
        # For synthetic data, higher cognitive_score typically means later disease
        # We negate it to make higher = worse (consistent with real data)
        cog_array = np.asarray(cog, float)
        return -_z(cog_array)
    
    if df is None:
        raise ValueError("Either df or cog must be provided")
    
    # Check if this is real data (has MCATOT, TD_score, PIGD_score)
    if all(col in df.columns for col in ["MCATOT", "TD_score", "PIGD_score"]):
        moca = _z(df["MCATOT"].to_numpy())        # higher is better
        td = _z(df["TD_score"].to_numpy())
        pigd = _z(df["PIGD_score"].to_numpy())
        S = (-moca + td + pigd) / 3.0             # higher = worse / later
        return S
    # Check if this is synthetic data (has cognitive_score)
    elif "cognitive_score" in df.columns:
        cog_array = df["cognitive_score"].to_numpy()
        return -_z(cog_array)  # Negate to make higher = worse
    else:
        raise ValueError(
            "df must contain either (MCATOT, TD_score, PIGD_score) for real data "
            "or 'cognitive_score' for synthetic data"
        )


def fit_mixedlm_beta_from_clinical(df: pd.DataFrame = None, ids: np.ndarray = None, 
                                   dt: np.ndarray = None, t_max: float = 30,
                                   cog: np.ndarray = None, verbose: bool = False,
                                   rng: np.random.Generator = None) -> tuple:
    """
    Initialize beta values from clinical scores using mixed-effects linear model.
    
    Works for both real data (with MCATOT, TD_score, PIGD_score) and synthetic data
    (with cognitive_score). Fits a mixed-effects model: severity ~ dt + (1|id)
    and uses random intercepts to estimate patient-specific beta values.
    
    Parameters
    ----------
    df : pd.DataFrame, optional
        DataFrame with clinical scores and time information.
        Must have columns: patient id, dt (or time), and clinical scores.
    ids : np.ndarray, optional
        Patient IDs (required if df not provided)
    dt : np.ndarray, optional
        Time since first visit (required if df not provided)
    t_max : float
        Maximum time value for clipping beta
    cog : np.ndarray, optional
        Cognitive scores array (for synthetic data, alternative to df)
    verbose : bool
        Whether to print summary statistics
    rng : np.random.Generator, optional
        Random number generator for jitter
    
    Returns
    -------
    tuple
        (initial_beta, pid_to_beta, result)
        initial_beta : np.ndarray of beta values indexed by unique patient IDs
        pid_to_beta : dict mapping patient ID to beta value
        result : fitted model result (or None if failed)
    """
    if rng is None:
        rng = np.random.default_rng(0)
    
    # Build severity index
    if df is not None:
        S = build_severity_index(df=df)
        if ids is None:
            # Try to infer from df
            if "patient_id" in df.columns:
                ids = df["patient_id"].to_numpy()
            elif "subj_id" in df.columns:
                ids = df["subj_id"].to_numpy()
            else:
                raise ValueError("Cannot infer ids from df. Please provide ids parameter.")
        if dt is None:
            if "dt" in df.columns:
                dt = df["dt"].to_numpy()
            elif "time" in df.columns:
                dt = df["time"].to_numpy()
            else:
                raise ValueError("Cannot infer dt from df. Please provide dt parameter.")
    elif cog is not None and ids is not None and dt is not None:
        S = build_severity_index(cog=cog)
    else:
        raise ValueError("Must provide either (df) or (ids, dt, cog)")
    
    # Create DataFrame for mixed model
    dfm = pd.DataFrame({"id": ids, "dt": dt.astype(float), "S": S})
    
    # Keep longitudinal subjects (at least 2 observations)
    good_ids = dfm.groupby("id").size().pipe(lambda s: s[s >= 2]).index
    dfm = dfm[dfm["id"].isin(good_ids)].copy()
    
    # Clean + tiny jitter on dt to avoid exact duplicate rows
    dfm = dfm.replace([np.inf, -np.inf], np.nan).dropna(subset=["id", "dt", "S"])
    dfm["dt"] = dfm["dt"] + 1e-6 * rng.standard_normal(len(dfm))
    
    # Fit: severity ~ dt + (1|id)
    model = smf.mixedlm("S ~ dt", data=dfm, groups=dfm["id"], re_formula="1")
    result = None
    for meth in ("bfgs", "nm"):
        try:
            result = model.fit(method=meth, reml=True, maxiter=500, disp=False)
            if result.converged:
                break
        except:
            continue
    
    # Get slope k (fixed effect of dt)
    if result is not None and result.converged:
        k = float(result.params.get("dt", np.nan))
    else:
        # Fallback OLS for slope if MixedLM fails
        ols = smf.ols("S ~ dt", data=dfm).fit()
        k = float(ols.params.get("dt", np.nan))
    
    if not np.isfinite(k) or abs(k) < 1e-8:
        # if slope is (near) zero, default to small positive slope to avoid blow-up
        if verbose:
            print("[MixedLM] slope near zero; using fallback k=1.0")
        k = 1.0
    
    # Random intercepts u_i
    re = {}
    if result is not None and hasattr(result, "random_effects"):
        re = {pid: float(eff.get("Group", 0.0)) for pid, eff in result.random_effects.items()}
    
    unique_ids = np.unique(ids)
    beta_raw = np.array([re.get(pid, 0.0) / k for pid in unique_ids], dtype=float)
    
    # shift & clip: make the smallest beta zero, cap at t_max
    beta_shift = beta_raw - np.nanmin(beta_raw)
    initial_beta = np.clip(beta_shift, 0.0, t_max)
    
    pid_to_beta = {pid: initial_beta[i] for i, pid in enumerate(unique_ids)}
    
    if verbose:
        print("beta_init summary:", pd.Series(initial_beta).describe())
    
    return initial_beta, pid_to_beta, result
