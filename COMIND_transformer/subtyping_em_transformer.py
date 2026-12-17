"""
SubtypingEM: EM algorithm for COMIND disease progression modeling with subtype discovery.

sklearn-compatible (BaseEstimator, TransformerMixin).

Missing biomarker entries are indicated by NaN in a patient's ``X_obs``
array (shape (n_visits, n_biomarkers)). Because the likelihood is a
product of independent per-entry Gaussians, the EM treatment of a
missing y^k_ij is to omit its term from the sum of squares (equivalent
to taking the expectation of the log-likelihood under the model's own
current prediction). This is implemented as an elementwise weight
(1.0 = observed, 0.0 = missing) multiplied into every residual. A whole
missing visit is already handled by omitting that row; this mechanism
is for missing entries within an otherwise-present visit. Assumes
MAR/MCAR missingness (not MNAR).

fit() is organized into four helpers:

    _prepare_data     flatten patient dicts → stacked numpy arrays
    _initialize_state build initial EM state (params + history arrays)
    _run_em_loop      outer EM loop: checkpoint / solver escalation / accept
    _finalize_fit     trim histories, store fitted attributes on self

E-step and BIC helpers live in assignments.py and model_selection.py.
"""

import os
import signal
import time
import warnings
import numpy as np
from tqdm import tqdm
from sklearn.base import BaseEstimator, TransformerMixin

from .assignments import (
    precompute_trajectories,
    sse_matrix,
    update_assignments_hard,
    update_assignments_joint_grid,
    update_assignments_jitter,
)
from .cvic import silverman_bandwidth, subject_logliks_cvic, subtype_trajs_and_dxdt
from .model_selection import (
    compute_sse_per_biomarker,
    count_bic_params,
    compute_bic,
)
from .optimizer_theta_globals import fit_theta_globals, resolve_s_mask
from .optimizer_theta_cluster import fit_theta_cluster
from .optimizer_beta import estimate_beta, reconstruction_sse
from .optimizer_cognitive_regression import fit_linear_cog_regression_multi
from .utils import (
    beta_upper_from_followup,
    check_beta_grid_within_cap,
    make_beta_grid,
    solve_system,
    initialize_beta,
    GATE_KINDS,
    GATE_SCOPES,
    PULSE_MIN_STEPS,
    PULSE_SHAPES,
    PULSE_STARTS,
    PULSE_FIT_SIGMA_BOUNDS,
    gate_for_subtype,
    gate_integral,
    make_gate_spec,
    pulse_norm,
    pulse_norm_array,
    pulse_scope_index,
    pulse_width,
    snap_gate_tau,
    ensure_2d_cog,
    match_labels_best_overlap,
    split_observed,
)


_BACKENDS = {"numpy", "jax"}
_ESTEP_MODES = {"current", "joint_grid"}
_OBS_MODELS = ("scale", "zsym")
_INITS = ("given", "kmeans")
_KAPPA_SCOPES = ("all", "connected")
_ZSYM_S0 = 2.0  # zsym start when the s bounds are not both set (the middle of [1, 3])
_AT_UPPER_TOL = 1e-3


def _lse_improvement_acceptable(best, lse_val, eps, rel_tol):
    """True when the trial LSE improves enough over the running best."""
    if not np.isfinite(lse_val):
        return False
    if not np.isfinite(best) or best == np.inf:
        return True
    delta = best - lse_val
    if delta >= eps:
        return True
    return delta / max(abs(best), 1e-12) >= rel_tol


def em_relative_stop(prev_loss, loss, n_small, n_completed, stop_rel_tol,
                     stop_patience, min_iter):
    """After an accepted step, decide whether the relative gain has flattened.

    ``prev_loss`` is the loss the loop just compared against (``best_lse``
    before this step). The first accepted step has a non-finite previous
    loss and does not count. ``stop_rel_tol is None`` never stops, which is
    the historical loop: run until ``max_iter`` or a step that does not
    improve at all.

    Returns ``(stop, n_small)``.
    """
    if stop_rel_tol is None or not np.isfinite(prev_loss):
        return False, 0
    rel = (float(prev_loss) - float(loss)) / max(abs(float(loss)), 1e-12)
    n_small = int(n_small) + 1 if rel < float(stop_rel_tol) else 0
    stop = int(n_completed) >= int(min_iter) and n_small >= int(stop_patience)
    return bool(stop), int(n_small)


def replay_lse_stop(lse_history, stop_rel_tol=None, stop_patience=3, min_iter=15,
                    max_iter=None):
    """Walk a saved ``lse_history`` (index 0 = initial loss) with the EM stop.

    Returns ``n_iter`` (accepted steps), ``stop_reason`` and the loss at the
    stop. ``stop_rel_tol=None`` accepts every strictly improving step until
    ``max_iter`` or the end of the history, matching the loop before this
    stop existed.
    """
    h = np.asarray(lse_history, dtype=float).ravel()
    if h.size == 0:
        return {"n_iter": 0, "stop_reason": "max_iter", "loss": float("nan")}
    best = np.inf
    n_small = 0
    n_completed = 0
    reason = None
    for t in range(1, h.size):
        loss = float(h[t])
        if np.isfinite(best) and loss >= best:
            reason = "no_improvement"
            break
        prev = best
        n_completed = t
        best = loss if not np.isfinite(best) else min(best, loss)
        stop, n_small = em_relative_stop(
            prev, loss, n_small, n_completed, stop_rel_tol, stop_patience, min_iter,
        )
        if stop:
            reason = "converged"
            break
        if max_iter is not None and n_completed >= int(max_iter):
            reason = "max_iter"
            break
    if reason is None:
        reason = "end"
    return {
        "n_iter": int(n_completed),
        "stop_reason": reason,
        "loss": float(h[min(n_completed, h.size - 1)]),
    }


class SubtypingEM(BaseEstimator, TransformerMixin):
    """
    EM algorithm for recovering disease progression model parameters
    and patient-specific time shifts from cross-sectional observations.

    Missing data: NaN in a patient's ``X_obs`` marks a missing biomarker
    at that visit. The likelihood is a product of independent per-entry
    Gaussians (paper eq. 4), so the EM treatment of a missing y^k_ij is
    to omit its squared-residual term — equivalent to taking the
    expectation of that term under N(current prediction, sigma_k^2),
    which is a constant independent of theta and beta. Implemented as
    an elementwise ``obs_weight`` (1.0 = observed, 0.0 = missing)
    multiplied into every residual. Assumes missingness is MAR/MCAR
    (not MNAR: e.g. not "segmentation failed because atrophy was too
    severe to parcellate"). A whole missing visit is handled by
    omitting that row; this mechanism is for missing entries within an
    otherwise-present visit.

    Global (s, kappa, scalar_K) and cluster (f) θ-steps use staged optimizers
    from ``theta_solver_stages`` (default ``lbfgs_approx`` → ``nelder_mead``).
    Add ``lbfgs_exact`` for exact LSODA sensitivities (slower), or ``lbfgs_rk4`` for
    fixed-step RK4 sensitivities on the forward grid.

    Each outer iteration starts from the cheapest solver. If reconstruction LSE
    improvement is too small, the iteration retries with the next stage. After
    an accepted update the next iteration starts cheaply again.

    If, after exhausting all stages, LSE still does not strictly improve vs
    ``best_lse``, EM exits early and restores the checkpoint from that outer
    iteration (``stop_reason_="no_improvement"``).

    ``stop_rel_tol`` (default ``None``) is a stop on the same accepted-step
    loss. After ``min_iter`` accepted steps, if
    ``(prev - loss) / max(|loss|, 1e-12)`` stays below ``stop_rel_tol`` for
    ``stop_patience`` steps in a row, the loop stops with
    ``stop_reason_="converged"``. ``None`` keeps the historical loop.
    Reaching ``max_iter`` sets ``stop_reason_="max_iter"``. ``n_iter_`` is
    the number of accepted steps.

    Warm-start: pass ``initial_f``, ``initial_s``, ``initial_scalar_K``,
    ``initial_kappa``, ``initial_assignments``, per-subtype cognitive params,
    ``initial_beta``, or use
    :func:`COMIND_transformer.warm_start.load_warm_start_from_npz`.

    ``s_mask`` (optional boolean vector): True = optimize that biomarker's
    scale ``s``; False = hold it at 1. Use this for ceiling-normalized
    clinical scores whose scale is already known. ``fit_s=False`` fixes
    every entry regardless of ``s_mask``. ``s_lower_percentile`` (e.g. 95)
    bounds each free ``s`` (the biomarker's asymptote) from below by that
    percentile of the biomarker's observed training values (floored at 0);
    initial ``s`` is raised to the bound. ``None`` (default) keeps the lower
    bound at 0. The bound is stored as ``s_lower_`` after ``fit``.
    ``s_lower_value`` (a scalar) takes precedence over ``s_lower_percentile``
    when both are set. ``s_upper`` (scalar or per-biomarker array, default
    None = inf) caps free ``s`` from above.

    ``backend="jax"`` replaces the globals, E-step, cluster-f and beta steps
    with JAX versions (RK4 forward solve on ``t_span``, exact reverse-mode
    gradients, scipy L-BFGS-B). ``theta_solver_stages`` is ignored: each
    outer iteration runs exactly one stage. Cognitive regression, BIC and
    checkpointing stay NumPy/LSODA. ``transform`` / ``transform_soft`` and the
    scoring trajectories (training SSE / sigma, BIC, CVIC, ``score``,
    ``sse_per_biomarker``, cv_lse / val_*) stay NumPy/LSODA unless
    ``transform_backend="jax"``, which puts all of them on the fit's RK4.
    Pass the same ``jax_pad_rows`` / ``jax_pad_patients`` to every CV fold so
    all folds share one compiled function. Requires ``pip install "jax[cpu]"``.

    ``cap_beta_by_followup=True`` bounds patient i's beta to
    ``[0, t_max - max(dt_i)]`` in the beta step and in ``transform`` /
    ``transform_soft``, so every visit stays inside ``t_span`` instead of
    reading the clamped end value of the trajectory. Initial betas are clipped
    to that range. The bounds are stored as ``beta_upper_`` after ``fit``.

    ``estep_mode="joint_grid"`` replaces the hard E-step with a joint search
    over (beta, subtype): each patient's candidates are their current beta and
    the ``estep_grid_size``-point grid ``make_beta_grid(t_max, n)`` (default
    ``n_beta_grid`` points), and the beta step then warm-starts from the
    chosen beta. On iterations where the jittered E-step runs
    (``assignments_jitter``), it runs exactly as before and ``estep_mode`` is
    ignored for that iteration. See
    ``assignments.update_assignments_joint_grid`` for the guarantees.

    ``transform_backend="jax"`` runs ``transform`` / ``transform_soft`` on
    JAX (RK4 trajectories, ``joint_grid_select``, one joint L-BFGS-B
    refinement per call). It is independent of ``backend``: the default
    ``None`` keeps the NumPy/LSODA transform for both backends, so held-out
    scores of past fits are unchanged. Pass the same
    ``transform_pad_rows`` / ``transform_pad_patients`` to every CV fold to
    share one compiled shape.

    ``obs_model="zsym"`` (JAX only, ``fit_intercept=False``) is the symmetric
    clipping model for z-scored inputs: ``s`` is the clipping level and the
    prediction is ``s * (2 x - 1)`` on [-s, s]. It runs on the intercept path
    with ``final_s = 2 s`` and ``final_c = -s`` tied to s; the fitted s itself
    is ``final_s_clip``. Bounds ``s_lower_value`` / ``s_upper`` apply to s,
    ``initial_s`` is s (default: the middle of the s bounds, else 2), and
    ``lambda_c`` is not used. The default ``"scale"`` is the plain ``s * x`` model.

    ``biomarker_weights`` (JAX only, shape (B,), default None = ones) weights
    biomarker b's squared residuals by ``w_b`` in every fitting step and in
    ``transform``, by multiplying the observation mask by ``sqrt(w_b)``. BIC
    and ``_sse_per_biomarker`` stay unweighted. ``score(weighted=True)`` uses
    the weights; ``score_blocks`` reports unweighted per-group MSE.

    ``init="kmeans"`` makes ``fit`` pick its own start. It runs ``n_init``
    restarts from ``initialization.initial_values`` (restart 0: k-means on each
    subject's pattern over ``init_pattern_cols``; the others: small random f,
    restart 3 with kappa = 0.1), seeded by ``random_state``, and keeps the
    restart with the lowest penalized objective among non-failed ones
    (``restarts_`` records every restart). ``initial_f`` / ``initial_s`` /
    ``initial_kappa`` / ``initial_scalar_K`` / ``initial_assignments`` and
    ``rng`` are then ignored, and per-subject ``initial_beta`` comes from the
    patient dicts, so ``clone`` and ``sklearn.model_selection.cross_validate``
    work directly. The default ``"given"`` uses the ``initial_*`` arguments.

    ``inner_ftol`` (JAX backend) is the L-BFGS-B ``ftol`` of the globals and
    cluster-f steps. The default ``None`` keeps scipy's 2.2e-9, which solves
    every M-step far past what the outer EM loop needs: on ADNI zsym, 1e-7 is
    1.7x faster with the same assignments and LSE within 0.01% after 25
    iterations (1e-6 is 3x faster but 0.15% worse).

    Diagnostics recorded every iteration (index 0 = initial state):
    ``subtype_counts_history_`` (n_subtypes, n_iter + 1),
    ``beta_at_upper_fraction_history_`` (fraction of patients with
    ``beta_i >= beta_upper_i - 1e-3``) and ``estep_beta_moves_history_``
    (patients whose beta the E-step moved; always 0 in ``"current"`` mode).

    After ``fit``, training empirical quantities used by integral CVIC are
    stored as ``sigma_sq_`` / ``sigma_`` (per-biomarker residual variance),
    ``subtype_prior_`` (hard-assignment frequencies), ``beta_train_`` (fitted
    time-shifts), ``beta_var_``, and ``beta_kde_bandwidth_`` (Silverman).
    ``subject_loglik_cvic`` / ``score_cvic`` score held-out subjects by
    Gauss–Hermite marginalization of β and a log-sum-exp over subtypes;
    they do not refit β or z on the test subject.

    Gated forcing (JAX backend only; default ``gate_kind=None`` = constant f):
    ``dx/dt = (1 - x)(K_eff x + f_z * g_b(t))`` with ``g_b(t) = g(t)`` on
    connected nodes (nonzero row of ``K``) and ``g_b = 1`` on disconnected
    ones (ventricles, clinical scores). ``gate_kind="exp"``: g = exp(-t / tau);
    ``"step"``: g = 1 for t < T, else 0, with T snapped to the solver grid
    (``gate_tau_effective_``). ``gate_tau`` holds tau or T in years. Every
    solve (fit, transform, scoring, CVIC) uses the gate. With
    ``init="kmeans"`` a gated fit starts from a sparse f: ``n_seeds`` connected
    seed regions per subtype at ``seed_dose / int g dt``, other connected
    nodes at 0 (``initialization.initial_values``).

    ``gate_kind="pulse"``: time-localized forcing. Subtype z drives node b with
    ``f_zb phi((t - o_zb) / w) / m(w)``, triweight ``phi(r) = (1 - r^2)^3`` on
    ``|r| < 1`` (C^2), half-width ``w = T gate_sigma / (1 - gate_sigma)`` with
    ``T = t_max``, and ``m(w)`` (``utils.pulse_norm``) making ``f_zb`` the mean
    forcing rate over a T-window. ``gate_sigma -> 1`` is constant forcing,
    ``gate_sigma -> 0`` a seeding delta at ``o_zb``. The centres ``o_zb``
    (``pulse_offsets_``, (Z, B), years) are fitted with f in the cluster step,
    with the ridge ``0.5 * lambda_offset * sum((o - o_0)**2)``; ``gate_sigma`` is a
    hyperparameter like ``gate_tau``. Pulse fits start from the ungated init
    (the family contains constant forcing), and need ``w >= 5`` solver steps.
    ``pulse_start`` sets the centres' start and ridge centre ``o_0``: ``"peak"``
    (default) ``o_0 = 0``, so every pulse peaks at t = 0 and half of it lies
    before the timeline; ``"onset"`` ``o_0 = min(w, t_max / 2)``: a pulse with
    ``w <= t_max / 2`` starts from 0 at t = 0 and lies wholly on the timeline, a
    wider one is centred on it (flat as ``w`` grows), so ``f_zb`` is the mean
    forcing over ``[0, t_max]`` at every width. Centres are bounded to
    ``[0, t_max]`` with ``"onset"`` and ``[-t_max, t_max]`` with ``"peak"``.
    ``"width"`` ``o_0 = w`` with no cap: every pulse, whatever its width, starts
    at t = 0 and the ridge pulls its centre back to its own w; the onset
    ``o - w`` is bounded to ``[-t_max, t_max]``.

    ``pulse_shape`` (default ``"fixed"``: one w from ``gate_sigma``) fits the
    half-widths with f and the centres in the cluster step, as ``log w`` with no
    penalty: one w for every pulse (``"global"``), per subtype (``"subtype"``),
    per biomarker (``"biomarker"``) or per pulse (``"subtype_biomarker"``).
    ``gate_sigma`` is then the start, and sigma is kept in
    ``PULSE_FIT_SIGMA_BOUNDS`` (``w = t_max sigma / (1 - sigma)``). Needs
    ``pulse_start`` "peak" or "width" (the ridge pulls the centre to
    ``0`` or to the pulse's current w). Fitted values: ``pulse_log_w_`` (one per
    scope entry) and ``pulse_widths_`` (Z, B).

    ``pulse_search_step`` (years; default None = off) adds a search before the
    cluster step: every region tries the start centres 0, step, ..., ``t_max``
    (``pulse_search.py``), and the result is kept only if the full loss goes
    down. All start centres are tried in the first 10 EM iterations and every
    third one after; in between only the current centres are refined.
    ``pulse_search_jumps_`` records how many centres moved by more than 2 years
    per iteration. Use it with ``estep_mode="joint_grid"``, so that the patients'
    disease times are searched too.

    ``gate_scope``: nodes the gate acts on, ``"connected"`` (default, as above)
    or ``"all"`` (clinical scores and other disconnected nodes too).

    ``kappa_scope="connected"`` limits ``kappa_mode`` "shared" / "off" to the
    connected nodes; disconnected nodes keep their own free kappa_b. The
    default ``"all"`` applies the mode to every node.
    """

    def __init__(
        self,
        max_iter: int = 50,
        t_max: float = 30,
        step: float = 0.01,
        K: np.ndarray = None,
        rng: np.random.Generator = None,
        lambda_f: float = 0.01,
        lambda_cog: float = 0,
        lambda_scalar: float = 0.0,
        scalar_K_center: float = 0.25,
        lambda_jsd: float = 0.0,
        lambda_beta: float = 0.0,
        lambda_kappa: float = 0.0,
        fit_s: bool = True,
        s_mask: np.ndarray = None,
        initial_f: np.ndarray = None,
        initial_s: np.ndarray = None,
        initial_scalar_K: float = None,
        initial_kappa: np.ndarray = None,
        initial_assignments: np.ndarray = None,
        initial_cluster_cog_a: np.ndarray = None,
        initial_cluster_cog_b: np.ndarray = None,
        initial_beta: np.ndarray = None,
        theta_solver_stages=None,
        epsilon: float = 1e-2,
        relative_tolerance: float = 1e-3,
        stop_rel_tol: float = None,
        stop_patience: int = 3,
        min_iter: int = 15,
        n_subtypes: int = 2,
        assignments_jitter: bool = False,
        jitter_iter: int = 1,
        jitter_temperature: float = 1.0,
        verbose: int = 1,
        n_beta_grid: int = 20,
        strict_tol: bool = False,
        ode_method: str = "LSODA",
        n_anneal_iters: int = 0,
        kappa_anneal_strength: float = 0.05,
        f_anneal_strength: float = 0.01,
        anneal_decay: float = 0.7,
        backend: str = "numpy",
        jax_pad_rows: int = None,
        jax_pad_patients: int = None,
        cap_beta_by_followup: bool = False,
        estep_mode: str = "current",
        estep_grid_size: int = None,
        transform_backend: str = None,
        transform_pad_rows: int = None,
        transform_pad_patients: int = None,
        s_lower_percentile: float = None,
        s_lower_value: float = None,
        s_upper=None,
        fit_intercept: bool = False,
        initial_c: np.ndarray = None,
        c_bounds=None,
        c_mask: np.ndarray = None,
        lambda_c: float = 0.0,
        c_center: np.ndarray = None,
        obs_model: str = "scale",
        biomarker_weights: np.ndarray = None,
        init: str = "given",
        n_init: int = 1,
        random_state: int = 75,
        init_pattern_cols=None,
        init_scalar_k_cap: float = None,
        inner_ftol: float = None,
        kappa_mode: str = "per_region",
        scalar_K_fixed: float = None,
        f_mask: np.ndarray = None,
        kappa_scope: str = "all",
        gate_kind: str = None,
        gate_tau: float = 5.0,
        n_seeds: int = 3,
        seed_dose: float = 0.05,
        gate_sigma: float = 0.5,
        gate_scope: str = "connected",
        lambda_offset: float = 1.0,
        pulse_start: str = "peak",
        pulse_search_step: float = None,
        pulse_shape: str = "fixed",
        forcing_penalty: str = "mean",
    ):
        self.max_iter = max_iter
        self.t_max = t_max
        self.step = step
        self.K = K
        self.rng = np.random.default_rng(75) if rng is None else rng

        self.lambda_f = lambda_f
        self.lambda_cog = lambda_cog
        self.lambda_scalar = lambda_scalar
        self.scalar_K_center = scalar_K_center
        self.lambda_jsd = lambda_jsd
        self.lambda_beta = lambda_beta
        self.lambda_kappa = lambda_kappa
        self.fit_s = fit_s
        self.s_mask = s_mask

        self.initial_f = initial_f
        self.initial_s = initial_s
        self.initial_scalar_K = initial_scalar_K
        self.initial_kappa = initial_kappa
        self.initial_assignments = initial_assignments
        self.initial_cluster_cog_a = initial_cluster_cog_a
        self.initial_cluster_cog_b = initial_cluster_cog_b
        self.initial_beta = initial_beta

        if theta_solver_stages is not None:
            self.theta_solver_stages = tuple(theta_solver_stages)
        else:
            self.theta_solver_stages = ("lbfgs_approx", "nelder_mead")

        self.epsilon = epsilon
        self.relative_tolerance = relative_tolerance
        if stop_rel_tol is not None and not (float(stop_rel_tol) > 0):
            raise ValueError("stop_rel_tol must be positive or None")
        if int(stop_patience) < 1:
            raise ValueError("stop_patience must be >= 1")
        if int(min_iter) < 1:
            raise ValueError("min_iter must be >= 1")
        self.stop_rel_tol = None if stop_rel_tol is None else float(stop_rel_tol)
        self.stop_patience = int(stop_patience)
        self.min_iter = int(min_iter)
        self.n_iter_ = 0
        self.stop_reason_ = None

        self.n_subtypes = n_subtypes
        self.assignments_jitter = assignments_jitter
        self.jitter_iter = jitter_iter
        self.jitter_temperature = jitter_temperature

        self.verbose = verbose
        self.n_beta_grid = n_beta_grid
        self.strict_tol = strict_tol
        self.ode_method = ode_method
        self.n_anneal_iters = n_anneal_iters
        self.kappa_anneal_strength = kappa_anneal_strength
        self.f_anneal_strength = f_anneal_strength
        self.anneal_decay = anneal_decay
        self.backend = backend
        self.jax_pad_rows = jax_pad_rows
        self.jax_pad_patients = jax_pad_patients
        self.cap_beta_by_followup = cap_beta_by_followup
        self.estep_mode = estep_mode
        self.estep_grid_size = estep_grid_size
        self.transform_backend = transform_backend
        self.transform_pad_rows = transform_pad_rows
        self.transform_pad_patients = transform_pad_patients
        self.s_lower_percentile = s_lower_percentile
        self.s_lower_value = s_lower_value
        self.s_upper = s_upper
        # Per-biomarker intercept: prediction = c + s * x (JAX backend only).
        self.fit_intercept = fit_intercept
        self.initial_c = initial_c
        self.c_bounds = c_bounds
        self.c_mask = c_mask
        self.lambda_c = lambda_c
        self.c_center = c_center
        # "scale": prediction s * x. "zsym": prediction s * (2 x - 1) with s the
        # clipping level (intercept path with scale 2 s and c = -s tied to s).
        self.obs_model = obs_model
        # Per-biomarker loss weights w_b (None = all ones). sqrt(w_b) multiplies
        # the observation mask, so every squared residual is weighted by w_b.
        self.biomarker_weights = biomarker_weights
        # init="kmeans": fit picks its own start over n_init restarts (class doc).
        self.init = init
        self.n_init = n_init
        self.random_state = random_state
        self.init_pattern_cols = init_pattern_cols
        self.init_scalar_k_cap = init_scalar_k_cap
        # JAX globals / cluster-f L-BFGS-B ftol (None = scipy's 2.2e-9); see class doc.
        self.inner_ftol = inner_ftol
        # Network-role experiments (JAX only; defaults = unchanged model):
        # kappa_mode "per_region" | "shared" (one kappa for all b) | "off" (kappa = 0);
        # scalar_K_fixed holds scalar_K at a value; f_mask (B,) bool holds f_b = 0
        # in every subtype where False.
        self.kappa_mode = kappa_mode
        self.scalar_K_fixed = scalar_K_fixed
        self.f_mask = f_mask
        # kappa_scope "all" | "connected": nodes kappa_mode shared / off act on.
        self.kappa_scope = kappa_scope
        # Gated forcing (class doc): gate_kind None | "exp" | "step", gate_tau in
        # years; n_seeds / seed_dose shape the sparse init of gated kmeans fits.
        self.gate_kind = gate_kind
        self.gate_tau = gate_tau
        self.n_seeds = n_seeds
        self.seed_dose = seed_dose
        # gate_kind "pulse": shape sigma in (0, 1) and the ridge on the fitted
        # pulse centres; gate_scope "connected" | "all": nodes the gate acts on.
        self.gate_sigma = gate_sigma
        self.gate_scope = gate_scope
        self.lambda_offset = lambda_offset
        self.pulse_start = pulse_start
        # Years between the start centres every region tries (pulse_search.py); None = no search.
        self.pulse_search_step = pulse_search_step
        # "fixed": one half-width from gate_sigma; otherwise log w is fitted per scope (PULSE_SHAPES).
        self.pulse_shape = pulse_shape
        # "mean": lambda_f * sum(f) (the dose); "rms": lambda_f * sum(f * RMS of the pulse over [0, t_max]),
        # >= the dose, so tall narrow pulses cost more (fitted pulse_shape only).
        self.forcing_penalty = forcing_penalty
        self._validate_backend()

    def _validate_backend(self):
        if self.backend not in _BACKENDS:
            raise ValueError(
                f"backend must be one of {sorted(_BACKENDS)}, got {self.backend!r}"
            )
        if getattr(self, "fit_intercept", False) and self.backend != "jax":
            raise ValueError("fit_intercept=True requires backend='jax'")
        obs_model = getattr(self, "obs_model", "scale")
        if obs_model not in _OBS_MODELS:
            raise ValueError(f"obs_model must be one of {_OBS_MODELS}, got {obs_model!r}")
        if obs_model == "zsym":
            if self.backend != "jax":
                raise ValueError("obs_model='zsym' requires backend='jax'")
            if getattr(self, "fit_intercept", False):
                raise ValueError(
                    "obs_model='zsym' requires fit_intercept=False (c is tied to -s)"
                )
        if getattr(self, "biomarker_weights", None) is not None and self.backend != "jax":
            raise ValueError("biomarker_weights requires backend='jax'")
        kappa_mode = getattr(self, "kappa_mode", "per_region")
        if kappa_mode not in ("per_region", "shared", "off"):
            raise ValueError(
                f"kappa_mode must be 'per_region', 'shared' or 'off', got {kappa_mode!r}"
            )
        network_opts = (
            kappa_mode != "per_region"
            or getattr(self, "scalar_K_fixed", None) is not None
            or getattr(self, "f_mask", None) is not None
        )
        if network_opts and self.backend != "jax":
            raise ValueError("kappa_mode / scalar_K_fixed / f_mask require backend='jax'")
        if getattr(self, "kappa_scope", "all") not in _KAPPA_SCOPES:
            raise ValueError(
                f"kappa_scope must be one of {_KAPPA_SCOPES}, got {self.kappa_scope!r}"
            )
        gate_kind = getattr(self, "gate_kind", None)
        if gate_kind not in GATE_KINDS:
            raise ValueError(f"gate_kind must be one of {GATE_KINDS}, got {gate_kind!r}")
        if getattr(self, "gate_scope", "connected") not in GATE_SCOPES:
            raise ValueError(
                f"gate_scope must be one of {GATE_SCOPES}, got {self.gate_scope!r}"
            )
        if gate_kind is not None:
            if self.backend != "jax":
                raise ValueError("gate_kind requires backend='jax'")
            tau = getattr(self, "gate_tau", None)
            if tau is None or not np.isfinite(float(tau)) or not float(tau) > 0:
                raise ValueError(f"gate_tau must be a finite value > 0, got {tau!r}")
        if gate_kind == "pulse":
            sigma = getattr(self, "gate_sigma", None)
            if sigma is None or not 0.0 < float(sigma) < 1.0:
                raise ValueError(f"gate_sigma must lie in (0, 1), got {sigma!r}")
            t_span = self._fit_t_span()
            h = float(t_span[1] - t_span[0])
            w = pulse_width(float(sigma), float(self.t_max))
            if w < PULSE_MIN_STEPS * h:
                raise ValueError(
                    f"pulse half-width w = {w:.3g} y is under {PULSE_MIN_STEPS} solver steps "
                    f"(step {h:.3g}); raise gate_sigma or lower step"
                )
            if not float(getattr(self, "lambda_offset", 1.0)) >= 0:
                raise ValueError(f"lambda_offset must be >= 0, got {self.lambda_offset!r}")
            if getattr(self, "pulse_start", "peak") not in PULSE_STARTS:
                raise ValueError(f"pulse_start must be one of {PULSE_STARTS}, got {self.pulse_start!r}")
            search = getattr(self, "pulse_search_step", None)
            if search is not None and not 0.0 < float(search) <= float(self.t_max):
                raise ValueError(f"pulse_search_step must lie in (0, t_max] or be None, got {search!r}")
            shape = getattr(self, "pulse_shape", "fixed")
            if shape not in PULSE_SHAPES:
                raise ValueError(f"pulse_shape must be one of {PULSE_SHAPES}, got {shape!r}")
            if shape != "fixed":
                if getattr(self, "pulse_start", "peak") not in ("peak", "width"):
                    raise ValueError("a fitted pulse_shape needs pulse_start 'peak' or 'width', "
                                     f"got {self.pulse_start!r}")
                if search is not None:
                    raise ValueError("pulse_search_step is not implemented for a fitted pulse_shape")
                lo, hi = (pulse_width(v, float(self.t_max)) for v in PULSE_FIT_SIGMA_BOUNDS)
                if not lo <= w <= hi:
                    raise ValueError(f"gate_sigma must lie in {PULSE_FIT_SIGMA_BOUNDS} with a fitted "
                                     f"pulse_shape, got {sigma!r}")
        penalty = getattr(self, "forcing_penalty", "mean")
        if penalty not in ("mean", "rms"):
            raise ValueError(f"forcing_penalty must be 'mean' or 'rms', got {penalty!r}")
        if penalty == "rms" and (gate_kind != "pulse" or getattr(self, "pulse_shape", "fixed") == "fixed"):
            raise ValueError("forcing_penalty 'rms' needs gate_kind 'pulse' with a fitted pulse_shape")
        if int(getattr(self, "n_seeds", 3)) < 1:
            raise ValueError(f"n_seeds must be >= 1, got {self.n_seeds!r}")
        if not float(getattr(self, "seed_dose", 0.05)) > 0:
            raise ValueError(f"seed_dose must be > 0, got {self.seed_dose!r}")
        if getattr(self, "init", "given") not in _INITS:
            raise ValueError(f"init must be one of {_INITS}, got {self.init!r}")
        if int(getattr(self, "n_init", 1)) < 1:
            raise ValueError(f"n_init must be >= 1, got {self.n_init}")
        if self.estep_mode not in _ESTEP_MODES:
            raise ValueError(
                f"estep_mode must be one of {sorted(_ESTEP_MODES)}, got {self.estep_mode!r}"
            )
        if self.transform_backend not in (None, "numpy", "jax"):
            raise ValueError(
                f"transform_backend must be None, 'numpy' or 'jax', "
                f"got {self.transform_backend!r}"
            )
        if self.estep_grid_size is not None and int(self.estep_grid_size) < 1:
            raise ValueError(
                f"estep_grid_size must be >= 1 or None, got {self.estep_grid_size!r}"
            )

    def _resolve_c_bounds(self, n_biomarkers: int) -> np.ndarray:
        """(B, 2) intercept bounds. ``c_mask`` False entries are fixed at their initial c."""
        if self.c_bounds is None:
            b = np.tile([-np.inf, np.inf], (n_biomarkers, 1))
        else:
            b = np.asarray(self.c_bounds, dtype=float)
            b = np.tile(b.reshape(1, 2), (n_biomarkers, 1)) if b.size == 2 else b.reshape(n_biomarkers, 2).copy()
        return b

    def _connected_mask(self) -> np.ndarray:
        """(B,) bool: True where the row of ``K`` has a nonzero entry (gets network input)."""
        return np.abs(np.asarray(self.K, dtype=float)).sum(axis=1) > 0

    def _kappa_mask(self):
        """Nodes ``kappa_mode`` shared / off act on: None = all, else the connected mask."""
        if getattr(self, "kappa_scope", "all") == "connected":
            return self._connected_mask()
        return None

    def _fit_t_span(self) -> np.ndarray:
        """The solver grid ``fit`` uses (``t_span`` once fitted)."""
        t_span = getattr(self, "t_span", None)
        if t_span is not None:
            return np.asarray(t_span, dtype=float)
        return np.linspace(0.0, self.t_max, int(self.t_max / self.step))

    def _gate_tau_eff(self) -> float:
        """``gate_tau``, snapped to the solver grid for a step gate; the half-width w for a pulse."""
        kind = getattr(self, "gate_kind", None)
        if kind == "pulse":
            return pulse_width(float(self.gate_sigma), float(self.t_max))
        return snap_gate_tau(kind, float(self.gate_tau), self._fit_t_span())

    def _is_pulse(self) -> bool:
        return getattr(self, "gate_kind", None) == "pulse"

    def _gate_mask(self) -> np.ndarray:
        """(B,) float: nodes the gate acts on (``gate_scope``)."""
        conn = self._connected_mask()
        if getattr(self, "gate_scope", "connected") == "all":
            return np.ones(conn.size)
        return conn.astype(float)

    def _pulse_offset_center(self) -> float:
        """Start and ridge centre of the pulse centres (``pulse_start``), years. With a fitted
        shape this is the start; the ridge then follows each pulse's current w ("width")."""
        start = getattr(self, "pulse_start", "peak")
        if start == "onset":
            return float(min(self._gate_tau_eff(), 0.5 * float(self.t_max)))
        if start == "width":
            return float(self._gate_tau_eff())
        return 0.0

    def _pulse_offset_bounds(self):
        """Bounds of a fitted pulse centre (fixed shape), years: [0, t_max] ("onset"),
        [-t_max, t_max] ("peak"), [w - t_max, w + t_max] ("width")."""
        start = getattr(self, "pulse_start", "peak")
        T = float(self.t_max)
        if start == "width":
            w = float(self._gate_tau_eff())
            return (w - T, w + T)
        lo = 0.0 if start == "onset" else -T
        return (lo, T)

    def _pulse_shape_fitted(self) -> bool:
        """True when the pulse half-widths are fitted (``pulse_shape`` other than "fixed")."""
        return self._is_pulse() and getattr(self, "pulse_shape", "fixed") != "fixed"

    def _pulse_scope_index(self) -> np.ndarray:
        """(Z, B) map from each pulse to its entry of the fitted log-widths."""
        B = np.asarray(self.K).shape[0]
        return pulse_scope_index(self.pulse_shape, self.n_subtypes, B)

    def _pulse_log_w_bounds(self):
        """Bounds of the fitted log half-widths: sigma in ``PULSE_FIT_SIGMA_BOUNDS``, w >= 5 steps."""
        T = float(self.t_max)
        t_span = self._fit_t_span()
        w_min = max(pulse_width(PULSE_FIT_SIGMA_BOUNDS[0], T), PULSE_MIN_STEPS * float(t_span[1] - t_span[0]))
        return (float(np.log(w_min)), float(np.log(pulse_width(PULSE_FIT_SIGMA_BOUNDS[1], T))))

    def _pulse_shift(self) -> float:
        """Ridge centre of a pulse in units of its own w: 1 ("width"), 0 ("peak")."""
        return 1.0 if getattr(self, "pulse_start", "peak") == "width" else 0.0

    def _pulse_widths(self, log_w) -> np.ndarray:
        """(Z, B) half-widths from the fitted log-widths (one per scope entry)."""
        return np.exp(np.asarray(log_w, dtype=float).ravel()[self._pulse_scope_index()])

    def _pulse_param_adjust(self, cluster_f) -> int:
        """BIC count of the pulse centres: one per gated node with an active f (f_zb >= 0.01)."""
        if not self._is_pulse():
            return 0
        gated = self._gate_mask() > 0
        F = np.stack([np.ravel(f) for f in cluster_f])
        n_shape = int(self._pulse_scope_index().max()) + 1 if self._pulse_shape_fitted() else 0
        return int(np.sum((F >= 0.01) & gated[None, :])) + n_shape

    def _gate(self, offsets=None, log_w=None):
        """
        Forcing gate (``utils.GateSpec``) for every solve; None = constant forcing.

        Pulse gates carry the per-subtype centres: ``offsets`` (Z, B) during the
        EM (``state["pulse_offsets"]``), else the fitted ``pulse_offsets_``. With a
        fitted shape they also carry (Z, B) widths from ``log_w`` (EM state) or the
        fitted ``pulse_log_w_``; before any is known, the start w from ``gate_sigma``.
        """
        kind = getattr(self, "gate_kind", None)
        if kind is None:
            return None
        if kind == "pulse":
            if offsets is None:
                offsets = getattr(self, "pulse_offsets_", None)
            if self._pulse_shape_fitted():
                if log_w is None:
                    log_w = getattr(self, "pulse_log_w_", None)
                if log_w is not None and offsets is not None and np.ndim(offsets) == 2:
                    W = self._pulse_widths(log_w)
                    return make_gate_spec(kind, W, self._gate_mask(), offsets=offsets,
                                          norm=pulse_norm_array(W, float(self.t_max)))
            w = self._gate_tau_eff()
            return make_gate_spec(kind, w, self._gate_mask(), offsets=offsets,
                                  norm=pulse_norm(w, float(self.t_max)))
        return make_gate_spec(kind, self._gate_tau_eff(), self._gate_mask())

    def _pulse_shape_kwargs(self, state) -> dict:
        """Arguments of ``fit_theta_cluster_pulse_shape_jax`` besides f, centres and log-widths."""
        T = float(self.t_max)
        return dict(
            scope_index=self._pulse_scope_index(),
            gate=self._gate_state(state),
            lambda_offset=float(self.lambda_offset),
            shift=self._pulse_shift(),
            onset_bounds=(-T, T),
            log_w_bounds=self._pulse_log_w_bounds(),
            t_ref=T,
            forcing_rms=getattr(self, "forcing_penalty", "mean") == "rms",
        )

    def _gate_state(self, state):
        """``_gate`` at the EM state's pulse centres and widths (None = no state)."""
        if state is None:
            return self._gate()
        return self._gate(state.get("pulse_offsets"), state.get("pulse_log_w"))

    def _network_kwargs(self, state=None) -> dict:
        """kappa_mode / scalar_K_fixed / kappa_mask / gate for the JAX globals fits."""
        return dict(
            kappa_mode=getattr(self, "kappa_mode", "per_region"),
            scalar_K_fixed=getattr(self, "scalar_K_fixed", None),
            kappa_mask=self._kappa_mask(),
            gate=self._gate_state(state),
        )

    def _conform_network(self, kappa, scalar_K, cluster_f):
        """Apply kappa_mode, scalar_K_fixed and f_mask to starting / jittered values."""
        kappa = np.asarray(kappa, dtype=float).copy()
        mode = getattr(self, "kappa_mode", "per_region")
        km = self._kappa_mask()
        km = np.ones(kappa.size, dtype=bool) if km is None else km
        if mode == "shared" and km.any():
            kappa[km] = float(np.mean(kappa[km]))
        elif mode == "off":
            kappa[km] = 0.0
        if getattr(self, "scalar_K_fixed", None) is not None:
            scalar_K = float(self.scalar_K_fixed)
        f_mask = getattr(self, "f_mask", None)
        if f_mask is not None:
            m = np.asarray(f_mask, dtype=bool).ravel()
            cluster_f = [np.where(m, np.ravel(f), 0.0) for f in cluster_f]
        return kappa, scalar_K, cluster_f

    def _network_param_adjust(self, final_kappa) -> int:
        """BIC count correction: shared kappa is 1 parameter, off is 0, fixed scalar_K is 0."""
        mode = getattr(self, "kappa_mode", "per_region")
        km = self._kappa_mask()
        kap = np.abs(np.ravel(final_kappa))
        k_active = int(np.sum((kap if km is None else kap[km]) >= 0.01))
        adj = 0
        if mode == "shared":
            adj += int(k_active > 0) - k_active
        elif mode == "off":
            adj -= k_active
        if getattr(self, "scalar_K_fixed", None) is not None:
            adj -= 1
        return adj

    def _initial_c(self, n_biomarkers: int) -> np.ndarray:
        if self.initial_c is None:
            return np.zeros(n_biomarkers)
        c = np.asarray(self.initial_c, dtype=float).ravel().copy()
        if c.shape != (n_biomarkers,):
            raise ValueError(f"initial_c must have shape ({n_biomarkers},), got {c.shape}")
        return c

    def _final_c_or_zero(self, n_biomarkers: int) -> np.ndarray:
        c = getattr(self, "final_c", None)
        return np.zeros(n_biomarkers) if c is None else np.asarray(c, dtype=float)

    def _is_zsym(self) -> bool:
        return getattr(self, "obs_model", "scale") == "zsym"

    def _zsym_s0(self) -> float:
        """zsym starting clipping level: the middle of [s_lower_value, s_upper] when both are scalars."""
        lo, hi = self.s_lower_value, self.s_upper
        if lo is not None and hi is not None and np.ndim(hi) == 0:
            return 0.5 * (float(lo) + float(hi))
        return _ZSYM_S0

    def _uses_shift(self) -> bool:
        """True when predictions are ``c + s * x`` (free intercept or zsym)."""
        return bool(self.fit_intercept) or self._is_zsym()

    def _sqrt_weights(self, n_biomarkers: int):
        """``sqrt(biomarker_weights)`` as (B,), or None when unweighted."""
        w = getattr(self, "biomarker_weights", None)
        if w is None:
            return None
        w = np.asarray(w, dtype=float).ravel()
        if w.shape != (n_biomarkers,):
            raise ValueError(
                f"biomarker_weights must have shape ({n_biomarkers},), got {w.shape}"
            )
        if not np.all(np.isfinite(w)) or np.any(w < 0):
            raise ValueError("biomarker_weights must be finite and >= 0")
        return np.sqrt(w)

    def _split_weighted(self, X_obs):
        """``split_observed`` with the mask multiplied by ``sqrt(w_b)``."""
        X_filled, obs_weight = split_observed(X_obs)
        sw = self._sqrt_weights(X_filled.shape[1])
        if sw is not None:
            obs_weight = obs_weight * sw[None, :]
        return X_filled, obs_weight

    def _shift_patients(self, X: list) -> list:
        """Copies of the patient dicts with ``X_obs - final_c`` (no-op without an intercept)."""
        if not self._uses_shift() or getattr(self, "final_c", None) is None:
            return X
        c = np.asarray(self.final_c, dtype=float)
        return [{**p, "X_obs": np.asarray(p["X_obs"], dtype=float) - c[None, :]} for p in X]

    def _estep_beta_grid(self) -> np.ndarray:
        """beta grid for the joint-grid E-step (``n_beta_grid`` points by default)."""
        n = self.n_beta_grid if self.estep_grid_size is None else int(self.estep_grid_size)
        return make_beta_grid(self.t_max, n)

    def _fit_restarts(self, X: list):
        """``init="kmeans"``: fit ``n_init`` starts and keep the best (class doc)."""
        from sklearn.base import clone

        from .initialization import (
            FAILED_INIT_RATIO,
            init_ratio,
            initial_values,
            penalized_objective,
            restart_is_failed,
            select_restart,
        )

        B = np.asarray(X[0]["X_obs"]).shape[1]
        c0 = np.zeros(B) if self.initial_c is None else np.asarray(self.initial_c, dtype=float)
        cols = np.arange(B) if self.init_pattern_cols is None else self.init_pattern_cols
        penalties = dict(
            lambda_f=self.lambda_f,
            lambda_kappa=self.lambda_kappa,
            lambda_scalar=self.lambda_scalar,
            scalar_K_center=self.scalar_K_center,
        )
        fits, records = [], []
        for r in range(int(self.n_init)):
            start = initial_values(
                r, X, self.n_subtypes, c0, cols, self.scalar_K_center, self.random_state,
                init_scalar_k_cap=self.init_scalar_k_cap,
                zsym_s0=self._zsym_s0() if self._is_zsym() else None,
                sparse_seed=self._sparse_seed_spec(),
            )
            em = clone(self).set_params(
                init="given",
                n_init=1,
                rng=start["rng"],
                **{k: start[k] for k in (
                    "initial_f", "initial_s", "initial_kappa", "initial_scalar_K",
                    "initial_assignments",
                )},
            )
            em.fit(X)
            ratio = init_ratio(em, X, c0, self.biomarker_weights)
            records.append({
                "restart": r,
                "objective": penalized_objective(
                    em, penalties, lambda_c=self.lambda_c, c_center=self.c_center
                ),
                "init_ratio": float(ratio),
                "bic": float(em.bic_),
                "lse_final": float(em.lse_final),
                # A zsym start predicts z = -s0 for everyone, so its init_ratio is
                # always above 1; only the empty-subtype check applies there.
                "failed": restart_is_failed(
                    em, init_ratio_value=ratio, n_patients=len(X),
                    init_ratio_max=np.inf if self._is_zsym() else FAILED_INIT_RATIO,
                ),
            })
            fits.append(em)
        chosen, failed_all = select_restart(records)
        best = fits[chosen["restart"]]
        param_names = set(self.get_params(deep=False))
        for name, value in vars(best).items():
            if name not in param_names:
                setattr(self, name, value)
        self.restarts_ = records
        self.chosen_restart_ = int(chosen["restart"])
        self.failed_all_restarts_ = bool(failed_all)
        self.chosen_initial_f_ = np.asarray(best.initial_f, dtype=float)
        return self

    def _sparse_seed_spec(self):
        """Sparse-init settings for gated kmeans fits (None = the ungated init, also for pulses)."""
        gate = self._gate()
        if gate is None or gate.kind == "pulse":
            return None
        return dict(
            connected=self._connected_mask(),
            n_seeds=int(self.n_seeds),
            seed_value=float(self.seed_dose) / gate_integral(gate.kind, gate.tau),
        )

    # Fitted state written by ``save``; enough for transform, score and CVIC.
    _SAVED_ATTRS = (
        "t_span", "cluster_f", "final_s", "final_c", "final_s_clip", "final_kappa",
        "final_scalar_K", "final_assignments", "final_beta_", "cluster_cog_a",
        "cluster_cog_b", "lse_final", "lse_history", "bic_", "bic_n_params_", "n_obs_",
        "n_iter_", "stop_reason_", "s_lower_", "s_mask_", "beta_upper_",
        "_sse_per_biomarker", "_var_per_biomarker_null", "sigma_sq_", "sigma_",
        "subtype_prior_", "log_subtype_prior_", "beta_train_", "beta_var_",
        "beta_kde_bandwidth_", "chosen_restart_", "failed_all_restarts_",
        "chosen_initial_f_", "gate_tau_effective_", "pulse_offsets_",
        "pulse_search_jumps_", "pulse_log_w_", "pulse_widths_",
    )
    _HISTORY_ATTRS = (
        "theta_history", "beta_history", "kappa_history", "assignment_history",
        "subtype_counts_history_", "c_history_",
    )

    def save(self, path: str, histories: bool = False, **extra) -> str:
        """
        Write constructor params and fitted state to a compressed npz.

        ``rng`` is not saved. ``histories=True`` adds the per-iteration EM
        histories. ``extra`` arrays are stored under their own names (read
        them back with ``np.load``). Returns ``path``.
        """
        out = {}
        for name, value in self.get_params(deep=False).items():
            if name != "rng" and value is not None:
                out[f"param__{name}"] = np.asarray(value)
        names = self._SAVED_ATTRS + (self._HISTORY_ATTRS if histories else ())
        list_attrs = []
        for name in names:
            value = getattr(self, name, None)
            if value is not None:
                out[f"fit__{name}"] = np.asarray(value)
                if isinstance(value, list):
                    list_attrs.append(name)
        out["list_attrs"] = np.array(list_attrs, dtype=str)
        if getattr(self, "restarts_", None) is not None:
            for key in self.restarts_[0]:
                out[f"fit__restart_{key}"] = np.array([r[key] for r in self.restarts_])
        for name, value in extra.items():
            if name.startswith(("param__", "fit__")):
                raise ValueError(f"extra key {name!r} uses a reserved prefix")
            out[name] = np.asarray(value)
        np.savez_compressed(path, **out)
        return path

    @classmethod
    def load(cls, path: str) -> "SubtypingEM":
        """Rebuild an estimator written by ``save``; ready for ``transform`` / ``score``."""
        def _unbox(a):
            return a.item() if a.ndim == 0 else a

        with np.load(path, allow_pickle=False) as d:
            params = {k[len("param__"):]: _unbox(d[k]) for k in d.files if k.startswith("param__")}
            est = cls(**params)
            list_attrs = set(d["list_attrs"].tolist()) if "list_attrs" in d.files else set()
            for k in d.files:
                if k.startswith("fit__") and not k.startswith("fit__restart_"):
                    name = k[len("fit__"):]
                    value = _unbox(d[k])
                    setattr(est, name, list(value) if name in list_attrs else value)
        return est

    def fit(self, X: list, y=None, checkpoint_path=None):
        """
        Fit on patient list ``X``.

        Parameters
        ----------
        checkpoint_path : str or None
            If set, write an atomic overwrite checkpoint after each accepted EM
            iteration (for recovery after walltime limits). Not used during CV
            unless you pass it on fold fits (not recommended).
        """
        self._validate_backend()
        if self.init == "kmeans":
            return self._fit_restarts(X)
        self.t_span = np.linspace(0.0, self.t_max, int(self.t_max / self.step))
        self.gate_tau_effective_ = (
            None if getattr(self, "gate_kind", None) is None else self._gate_tau_eff()
        )
        self.assignment_probabilities_ = None
        self._checkpoint_path = checkpoint_path
        self._checkpoint_X = X
        self._checkpoint_snapshot = None

        flat = self._prepare_data(X)
        if self.backend == "jax":
            from . import jax_core
            from .optimizer_jax import nonfinite_events

            packed, meta = jax_core.pack_data(
                flat["X_obs"],
                flat["obs_weight"],
                flat["dt"],
                flat["ids"],
                flat["cog"],
                flat["n_patients"],
                pad_rows=self.jax_pad_rows,
                pad_patients=self.jax_pad_patients,
            )
            flat["jax"] = dict(packed=(packed, meta), packed_raw=(packed, meta), meta=meta)
            self.jax_padded_shape_ = (meta["R"], meta["P"])
            nonfinite_start = nonfinite_events()
        state = self._initialize_state(flat, X)
        self._register_checkpoint_signal_handler()
        try:
            self._run_em_loop(state, flat, X)
            self._finalize_fit(state, flat, X)
            if self.backend == "jax":
                self.jax_nonfinite_events_ = nonfinite_events() - nonfinite_start
            if self._checkpoint_path:
                self._save_fit_checkpoint(state, flat, X, fit_complete=True)
        finally:
            self._unregister_checkpoint_signal_handler()
        return self

    def _transform_backend_resolved(self) -> str:
        """``"jax"`` only when ``transform_backend="jax"``; otherwise NumPy/LSODA."""
        tb = getattr(self, "transform_backend", None)
        return "jax" if tb == "jax" else "numpy"

    def _transform_trajectories_numpy(self) -> list:
        """Per-subtype (B, T) LSODA trajectories at the fitted parameters."""
        n_biomarkers = np.ravel(self.cluster_f[0]).shape[0]
        return [
            solve_system(
                np.zeros(n_biomarkers),
                np.ravel(self.cluster_f[z]),
                self.K,
                self.t_span,
                self.final_scalar_K,
                self.final_kappa,
                ode_method=self.ode_method,
                gate=gate_for_subtype(self._gate(), z),
            )
            for z in range(self.n_subtypes)
        ]

    def _score_trajectories(self, cluster_f=None, scalar_K=None, kappa=None) -> list:
        """Per-subtype (B, T) trajectories for scoring (SSE, sigma, BIC, CVIC, cv_lse, val_*).

        JAX RK4 on ``t_span`` (the solver the fit uses) when ``transform_backend="jax"``,
        NumPy/LSODA otherwise, so fits without the option score exactly as before.
        Defaults to the fitted ``cluster_f`` / ``final_scalar_K`` / ``final_kappa``.
        """
        cluster_f = self.cluster_f if cluster_f is None else cluster_f
        scalar_K = self.final_scalar_K if scalar_K is None else scalar_K
        kappa = self.final_kappa if kappa is None else kappa
        n_biomarkers = np.ravel(cluster_f[0]).shape[0]
        if self._transform_backend_resolved() == "jax":
            from .optimizer_jax import solve_trajectories_jax

            kappa_arr = np.zeros(n_biomarkers) if kappa is None else np.ravel(kappa)
            traj = np.asarray(solve_trajectories_jax(
                cluster_f, kappa_arr, float(scalar_K), self.K, self.t_span, gate=self._gate(),
            ), dtype=np.float64)  # (Z, T, B)
            return [np.ascontiguousarray(traj[z].T) for z in range(traj.shape[0])]
        return [
            solve_system(
                np.zeros(n_biomarkers), np.ravel(f), self.K, self.t_span, scalar_K, kappa,
                ode_method=self.ode_method, gate=gate_for_subtype(self._gate(), z),
            )
            for z, f in enumerate(cluster_f)
        ]

    def transform(self, X: list, use_cognitive_prior: bool = True, _shifted: bool = False) -> np.ndarray:
        """
        Estimate beta (time-shift) and subtype assignment for each patient.

        Uses the JAX implementation (``_transform_jax``) when
        ``transform_backend="jax"`` and the NumPy/LSODA one otherwise.

        Returns a structured array with dtype [('beta', 'f8'), ('subtype', 'i4')].
        """
        if not hasattr(self, "cluster_f") or not hasattr(self, "cluster_cog_a"):
            raise RuntimeError("fit() must be called before transform()")
        if not _shifted:
            X = self._shift_patients(X)
        if self._transform_backend_resolved() == "jax":
            return self._transform_jax(X, use_cognitive_prior)
        return self._transform_numpy(X, use_cognitive_prior)

    def _transform_numpy(
        self, X: list, use_cognitive_prior: bool = True, *, _trajectories=None
    ) -> np.ndarray:
        """NumPy ``transform``. ``_trajectories`` (list of (B, T)) replaces the LSODA solve."""
        lam_cog = self.lambda_cog if use_cognitive_prior else 0.0
        results = np.zeros(len(X), dtype=[("beta", "f8"), ("subtype", "i4")])

        X_preds = (
            self._transform_trajectories_numpy() if _trajectories is None
            else [np.asarray(x, dtype=float) for x in _trajectories]
        )
        beta_grid = make_beta_grid(self.t_max, self.n_beta_grid)
        caps = self._transform_beta_caps(X, beta_grid)

        for idx, p in enumerate(tqdm(X, desc="Estimating beta and subtype assignments")):
            X_obs_i, obs_weight_i = self._split_weighted(p["X_obs"])
            dt_i = p["dt"]
            cog_i = p["cog"]
            if cog_i.ndim == 1:
                cog_i = cog_i.reshape(-1, 1)

            sse_grid = np.zeros((self.n_beta_grid, self.n_subtypes))
            for z in range(self.n_subtypes):
                cog_pred_z = cog_i @ self.cluster_cog_a[z] + self.cluster_cog_b[z]
                for gi, beta_g in enumerate(beta_grid):
                    sse_grid[gi, z] = reconstruction_sse(
                        beta_g, X_obs_i, dt_i, X_preds[z], self.t_span, self.final_s,
                        obs_weight_i=obs_weight_i,
                    )
                    if lam_cog > 0:
                        sse_grid[gi, z] += lam_cog * np.sum(
                            (dt_i + beta_g - cog_pred_z) ** 2
                        )
            if caps is not None:
                sse_grid[beta_grid > caps[idx], :] = np.inf

            best_gi, best_z = np.unravel_index(np.argmin(sse_grid), sse_grid.shape)

            beta_vec, _ = estimate_beta(
                beta_all=np.array([beta_grid[best_gi]], dtype=float),
                X_obs=X_obs_i,
                dt=dt_i,
                ids=np.zeros(len(dt_i), dtype=int),
                cog=cog_i,
                t_span=self.t_span,
                cluster_f=self.cluster_f,
                scalar_K=self.final_scalar_K,
                s=self.final_s,
                assignments=np.array([best_z], dtype=int),
                K=self.K,
                cog_a=self.cluster_cog_a,
                cog_b=self.cluster_cog_b,
                lambda_cog=lam_cog,
                lambda_jsd=0.0,
                lambda_beta=0.0,
                beta_mean=None,
                beta_var=None,
                t_max=self.t_max,
                kappa=self.final_kappa,
                obs_weight=obs_weight_i,
                beta_upper=None if caps is None else caps[idx:idx + 1],
                X_preds=None if _trajectories is None else X_preds,
                gate=self._gate(),
            )
            results[idx]["beta"] = float(beta_vec[0])
            results[idx]["subtype"] = best_z

        self.beta_val = results["beta"]
        self.transform_assignments = results["subtype"]
        return results

    def transform_soft(
        self,
        X: list,
        use_cognitive_prior: bool = True,
        temperature: float = 1.0,
        per_timepoint: bool = False,
    ) -> np.ndarray:
        """
        Per-patient beta under each subtype, plus softmax probabilities from LSE.

        For every patient and subtype ``z``:
          1. Grid-search beta for that fixed subtype
          2. Refine with ``estimate_beta`` (assignment locked to ``z``)
          3. Record reconstruction (+ optional cog) LSE at the refined beta

        Probabilities are ``softmax(-LSE / temperature)``. ``subtype_best`` is
        the argmax over those probabilities. ``beta`` / ``subtype`` match the
        regular ``transform`` joint grid-search path (best subtype after refine).

        If ``per_timepoint`` is True, beta is still estimated from all visits
        (one shift per subject, so observed ``dt`` spacing is preserved). The
        return array is then expanded to one row per visit. ``t_obs`` is
        ``beta + dt`` at that visit. Visit-level ``proba_*`` use only that
        visit's residual against each subtype trajectory at ``t_obs`` (optional
        cog term uses that visit only). Each visit's ``proba_*`` sum to 1.

        Returns a structured array with fields:
          beta, subtype, subtype_best,
          beta_1 .. beta_K, proba_1 .. proba_K
        (1-indexed subtype columns). With ``per_timepoint=True`` also:
          patient_idx, visit, t_obs, id.

        Uses the JAX implementation (``_transform_soft_jax``) when
        ``transform_backend="jax"`` and the NumPy/LSODA one otherwise.
        """
        if not hasattr(self, "cluster_f") or not hasattr(self, "cluster_cog_a"):
            raise RuntimeError("fit() must be called before transform_soft()")
        if temperature <= 0:
            raise ValueError(f"temperature must be > 0, got {temperature}")
        X = self._shift_patients(X)
        impl = (
            self._transform_soft_jax
            if self._transform_backend_resolved() == "jax"
            else self._transform_soft_numpy
        )
        return impl(X, use_cognitive_prior, temperature, per_timepoint)

    def _soft_cog_lists(self):
        """Per-subtype cognitive slopes and intercepts as lists."""
        n_subtypes = self.n_subtypes
        if isinstance(self.cluster_cog_a, list):
            return self.cluster_cog_a, self.cluster_cog_b
        return (
            [np.asarray(self.cluster_cog_a[z], dtype=float) for z in range(n_subtypes)],
            [float(self.cluster_cog_b[z]) for z in range(n_subtypes)],
        )

    def _soft_results(self, X: list, per_timepoint: bool) -> np.ndarray:
        """Empty structured output array for ``transform_soft``."""
        dtype = [
            ("beta", "f8"),
            ("subtype", "i4"),
            ("subtype_best", "i4"),
        ]
        if per_timepoint:
            dtype.extend([
                ("patient_idx", "i4"),
                ("visit", "i4"),
                ("t_obs", "f8"),
                ("id", "O"),
            ])
        for z in range(self.n_subtypes):
            dtype.append((f"beta_{z + 1}", "f8"))
        for z in range(self.n_subtypes):
            dtype.append((f"proba_{z + 1}", "f8"))
        n_rows = (
            sum(np.asarray(p["dt"]).reshape(-1).size for p in X)
            if per_timepoint else len(X)
        )
        return np.zeros(n_rows, dtype=dtype)

    @staticmethod
    def _softmax_from_lse(lse, temperature):
        log_p = -np.asarray(lse, dtype=float) / temperature
        log_p -= np.max(log_p)
        proba = np.exp(log_p)
        proba /= proba.sum()
        return proba

    @staticmethod
    def _write_soft_row(results, row, beta, subtype, subtype_best, beta_by_z, proba,
                        patient_idx=None, visit=None, t_obs=None, pid=None):
        results[row]["beta"] = float(beta)
        results[row]["subtype"] = int(subtype)
        results[row]["subtype_best"] = int(subtype_best)
        for z in range(len(beta_by_z)):
            results[row][f"beta_{z + 1}"] = float(beta_by_z[z])
            results[row][f"proba_{z + 1}"] = float(proba[z])
        if patient_idx is not None:
            results[row]["patient_idx"] = int(patient_idx)
            results[row]["visit"] = int(visit)
            results[row]["t_obs"] = float(t_obs)
            results[row]["id"] = pid

    def _transform_soft_numpy(
        self,
        X: list,
        use_cognitive_prior: bool = True,
        temperature: float = 1.0,
        per_timepoint: bool = False,
        *,
        _trajectories=None,
    ) -> np.ndarray:
        """NumPy ``transform_soft``. ``_trajectories`` (list of (B, T)) replaces the LSODA solve."""
        n_patients = len(X)
        n_subtypes = self.n_subtypes
        lam_cog = self.lambda_cog if use_cognitive_prior else 0.0

        # estimate_beta expects list-of-per-subtype arrays (not a stacked ndarray).
        cluster_f = [
            np.ravel(self.cluster_f[z]) for z in range(n_subtypes)
        ]
        cluster_cog_a, cluster_cog_b = self._soft_cog_lists()

        results = self._soft_results(X, per_timepoint)
        beta_val = np.zeros(n_patients, dtype=float)
        transform_assignments = np.zeros(n_patients, dtype=np.int32)

        X_preds = (
            self._transform_trajectories_numpy() if _trajectories is None
            else [np.asarray(x, dtype=float) for x in _trajectories]
        )
        given_preds = None if _trajectories is None else X_preds
        beta_grid = make_beta_grid(self.t_max, self.n_beta_grid)
        caps = self._transform_beta_caps(X, beta_grid)

        def _softmax_from_lse(lse):
            return self._softmax_from_lse(lse, temperature)

        def _write_row(row, *args, **kwargs):
            self._write_soft_row(results, row, *args, **kwargs)

        row = 0
        for idx, p in enumerate(
            tqdm(X, desc="Estimating per-subtype beta and probabilities")
        ):
            X_obs_i, obs_weight_i = self._split_weighted(p["X_obs"])
            dt_i = np.asarray(p["dt"], dtype=float).reshape(-1)
            cog_i = p["cog"]
            if cog_i.ndim == 1:
                cog_i = cog_i.reshape(-1, 1)

            sse_grid = np.zeros((self.n_beta_grid, n_subtypes))
            for z in range(n_subtypes):
                cog_pred_z = cog_i @ cluster_cog_a[z] + cluster_cog_b[z]
                for gi, beta_g in enumerate(beta_grid):
                    sse_grid[gi, z] = reconstruction_sse(
                        beta_g, X_obs_i, dt_i, X_preds[z], self.t_span, self.final_s,
                        obs_weight_i=obs_weight_i,
                    )
                    if lam_cog > 0:
                        sse_grid[gi, z] += lam_cog * np.sum(
                            (dt_i + beta_g - cog_pred_z) ** 2
                        )
            if caps is not None:
                sse_grid[beta_grid > caps[idx], :] = np.inf
            upper_i = None if caps is None else caps[idx:idx + 1]

            beta_by_z = np.zeros(n_subtypes, dtype=float)
            lse_by_z = np.zeros(n_subtypes, dtype=float)
            for z in range(n_subtypes):
                best_gi = int(np.argmin(sse_grid[:, z]))
                beta_vec, lse_z = estimate_beta(
                    beta_all=np.array([beta_grid[best_gi]], dtype=float),
                    X_obs=X_obs_i,
                    dt=dt_i,
                    ids=np.zeros(len(dt_i), dtype=int),
                    cog=cog_i,
                    t_span=self.t_span,
                    cluster_f=cluster_f,
                    scalar_K=self.final_scalar_K,
                    s=self.final_s,
                    assignments=np.array([z], dtype=int),
                    K=self.K,
                    cog_a=cluster_cog_a,
                    cog_b=cluster_cog_b,
                    lambda_cog=lam_cog,
                    lambda_jsd=0.0,
                    lambda_beta=0.0,
                    beta_mean=None,
                    beta_var=None,
                    t_max=self.t_max,
                    kappa=self.final_kappa,
                    ode_method=self.ode_method,
                    obs_weight=obs_weight_i,
                    beta_upper=upper_i,
                    X_preds=given_preds,
                    gate=self._gate(),
                )
                beta_by_z[z] = float(beta_vec[0])
                lse_by_z[z] = float(lse_z)

            # Regular transform: joint best (grid) then refine under that subtype.
            best_gi, best_z = np.unravel_index(np.argmin(sse_grid), sse_grid.shape)
            beta_vec, _ = estimate_beta(
                beta_all=np.array([beta_grid[best_gi]], dtype=float),
                X_obs=X_obs_i,
                dt=dt_i,
                ids=np.zeros(len(dt_i), dtype=int),
                cog=cog_i,
                t_span=self.t_span,
                cluster_f=cluster_f,
                scalar_K=self.final_scalar_K,
                s=self.final_s,
                assignments=np.array([best_z], dtype=int),
                K=self.K,
                cog_a=cluster_cog_a,
                cog_b=cluster_cog_b,
                lambda_cog=lam_cog,
                lambda_jsd=0.0,
                lambda_beta=0.0,
                beta_mean=None,
                beta_var=None,
                t_max=self.t_max,
                kappa=self.final_kappa,
                ode_method=self.ode_method,
                obs_weight=obs_weight_i,
                beta_upper=upper_i,
                X_preds=given_preds,
                gate=self._gate(),
            )
            beta_joint = float(beta_vec[0])
            best_z = int(best_z)
            beta_val[idx] = beta_joint
            transform_assignments[idx] = best_z
            pid = p.get("id", idx)

            if per_timepoint:
                n_t = len(dt_i)
                t_obs = dt_i + beta_joint
                for t in range(n_t):
                    lse_t = np.zeros(n_subtypes, dtype=float)
                    for z in range(n_subtypes):
                        lse_t[z] = reconstruction_sse(
                            beta_joint,
                            X_obs_i[t:t + 1],
                            dt_i[t:t + 1],
                            X_preds[z],
                            self.t_span,
                            self.final_s,
                            obs_weight_i=obs_weight_i[t:t + 1],
                        )
                        if lam_cog > 0:
                            cog_pred_tz = float(
                                cog_i[t] @ cluster_cog_a[z] + cluster_cog_b[z]
                            )
                            lse_t[z] += lam_cog * (t_obs[t] - cog_pred_tz) ** 2
                    proba = _softmax_from_lse(lse_t)
                    _write_row(
                        row,
                        beta_joint,
                        best_z,
                        int(np.argmax(proba)),
                        beta_by_z,
                        proba,
                        patient_idx=idx,
                        visit=t,
                        t_obs=t_obs[t],
                        pid=pid,
                    )
                    row += 1
            else:
                proba = _softmax_from_lse(lse_by_z)
                _write_row(
                    idx,
                    beta_joint,
                    best_z,
                    int(np.argmax(proba)),
                    beta_by_z,
                    proba,
                )

        self.beta_val = beta_val
        self.transform_assignments = transform_assignments
        self.assignment_probabilities_ = np.column_stack(
            [results[f"proba_{z + 1}"] for z in range(n_subtypes)]
        )
        return results

    def _transform_jax_setup(self, X: list, use_cognitive_prior: bool, _trajectories):
        """Stack and pack new patients, solve trajectories, and build the beta grid."""
        from . import jax_core as jc
        from .optimizer_jax import _stack_cog, solve_trajectories_jax, trajectories_to_jax

        n_patients = len(X)
        dts = [np.asarray(p["dt"], dtype=float).reshape(-1) for p in X]
        X_raw = np.vstack([np.asarray(p["X_obs"], dtype=float) for p in X])
        dt = np.concatenate(dts)
        ids = np.concatenate([np.full(len(d), i) for i, d in enumerate(dts)])
        cog = np.vstack([ensure_2d_cog(p["cog"], len(d)) for p, d in zip(X, dts)])
        X_obs, obs_weight = self._split_weighted(X_raw)
        data, meta = jc.pack_data(
            X_raw, None if self._sqrt_weights(X_raw.shape[1]) is None else obs_weight,
            dt, ids, cog, n_patients,
            pad_rows=getattr(self, "transform_pad_rows", None),
            pad_patients=getattr(self, "transform_pad_patients", None),
        )
        if _trajectories is None:
            traj = solve_trajectories_jax(
                self.cluster_f, self.final_kappa, self.final_scalar_K, self.K, self.t_span,
                gate=self._gate(),
            )
        else:
            traj = trajectories_to_jax(_trajectories)
        cog_a, cog_b = self._soft_cog_lists()
        A, b = _stack_cog(cog_a, cog_b, self.n_subtypes, data.cog.shape[1])
        beta_grid = make_beta_grid(self.t_max, self.n_beta_grid)
        _, h, _ = jc.grid_from_t_span(self.t_span)
        return dict(
            n_patients=n_patients, n_rows=len(dt), dts=dts,
            X_obs=X_obs, obs_weight=obs_weight, dt=dt, ids=ids, cog=cog,
            packed=(data, meta), traj=traj, cog_a=cog_a, cog_b=cog_b,
            A=jc.f64(A), b=jc.f64(b), s=jc.f64(np.ravel(self.final_s)), h=jc.f64(h),
            lam_cog=self.lambda_cog if use_cognitive_prior else 0.0,
            beta_grid=beta_grid, caps=self._transform_beta_caps(X, beta_grid),
        )

    def _transform_jax_select(self, st: dict):
        """Joint (grid beta, subtype) selection with ``joint_grid_select`` (grid only)."""
        from . import jax_core as jc
        from .optimizer_jax import _grid_candidates, _pad_upper

        data, meta = st["packed"]
        n, P = st["n_patients"], meta["P"]
        best_beta, best_z = jc._joint_grid_select_jit(
            st["traj"], st["s"], _grid_candidates(st["beta_grid"], P), data,
            st["A"], st["b"], jc.f64(st["lam_cog"]),
            _pad_upper(st["caps"], n, P, self.t_max), st["h"],
        )
        return (
            np.asarray(best_beta, dtype=np.float64)[:n].copy(),
            np.asarray(best_z)[:n].astype(np.int32),
        )

    def _transform_jax_refine(self, st: dict, beta0: np.ndarray, assignments: np.ndarray):
        """One joint L-BFGS-B refinement of every new patient's beta, subtypes fixed."""
        from .optimizer_jax import estimate_beta_jax

        beta, _ = estimate_beta_jax(
            beta_all=beta0,
            X_obs=st["X_obs"],
            dt=st["dt"],
            ids=st["ids"],
            cog=st["cog"],
            t_span=self.t_span,
            trajectories=st["traj"],
            s=self.final_s,
            assignments=assignments,
            cog_a=st["cog_a"],
            cog_b=st["cog_b"],
            lambda_cog=st["lam_cog"],
            lambda_jsd=0.0,
            lambda_beta=0.0,
            beta_mean=None,
            beta_var=None,
            t_max=self.t_max,
            strict_tol=True,
            obs_weight=st["obs_weight"],
            beta_upper=st["caps"],
            packed=st["packed"],
            maxiter=500,
        )
        return beta

    def _transform_jax(
        self, X: list, use_cognitive_prior: bool = True, *, _trajectories=None
    ) -> np.ndarray:
        """
        JAX ``transform``: joint grid selection, then one joint beta refinement.

        Subtype and starting beta come from ``jax_core.joint_grid_select`` over
        ``make_beta_grid(t_max, n_beta_grid)`` (candidates above a patient's
        cap are skipped when ``cap_beta_by_followup``). Every patient's beta is
        then refined in a single L-BFGS-B call with subtypes fixed,
        ``lambda_jsd = lambda_beta = 0``, bounds ``(0, cap_i)`` (or
        ``(0, t_max)``), strict tolerances and ``maxiter = 500``. That loss is
        a sum of independent per-patient terms, so the joint call is
        equivalent to per-patient refinement up to the stopping tolerance; it
        replaces n separate scipy calls with one.

        ``_trajectories`` (list of (B, T) or a (Z, T, B) array) replaces the
        RK4 solve, so tests can compare backends on identical trajectories.
        """
        st = self._transform_jax_setup(X, use_cognitive_prior, _trajectories)
        beta0, best_z = self._transform_jax_select(st)
        beta = self._transform_jax_refine(st, beta0, best_z)

        results = np.zeros(len(X), dtype=[("beta", "f8"), ("subtype", "i4")])
        results["beta"] = beta
        results["subtype"] = best_z
        self.beta_val = results["beta"]
        self.transform_assignments = results["subtype"]
        return results

    def _transform_soft_jax(
        self,
        X: list,
        use_cognitive_prior: bool = True,
        temperature: float = 1.0,
        per_timepoint: bool = False,
        *,
        _trajectories=None,
    ) -> np.ndarray:
        """
        JAX ``transform_soft`` with Z + 1 joint refinements instead of n * (Z + 1).

        For each subtype z, every patient is assigned to z and refined jointly
        (as in ``_transform_jax``) from that subtype's best grid point; the
        per-patient reconstruction LSE at the refined betas is column z of
        ``sse_matrix_jax`` (no cognitive term, as ``estimate_beta``'s returned
        LSE in the NumPy version). ``beta`` / ``subtype`` come from the same
        joint selection and refinement as ``_transform_jax``. Output fields,
        probabilities, ``subtype_best`` and the ``per_timepoint`` expansion
        match ``_transform_soft_numpy``; per-visit probabilities use
        ``sse_rows_jax`` at the joint beta.
        """
        from . import jax_core as jc
        from .optimizer_jax import _grid_candidates

        st = self._transform_jax_setup(X, use_cognitive_prior, _trajectories)
        data, meta = st["packed"]
        n, P, Z = st["n_patients"], meta["P"], self.n_subtypes
        beta_grid = st["beta_grid"]

        losses = np.array(jc._joint_grid_losses_jit(
            st["traj"], st["s"], _grid_candidates(beta_grid, P), data,
            st["A"], st["b"], jc.f64(st["lam_cog"]), st["h"],
        ), dtype=np.float64)[:, :n, :]
        if st["caps"] is not None:
            losses[beta_grid[:, None] > st["caps"][None, :], :] = np.inf
        best_gi = np.argmin(losses, axis=0)  # (n, Z)

        beta_by_z = np.zeros((n, Z))
        lse_by_z = np.zeros((n, Z))
        for z in range(Z):
            beta_z = self._transform_jax_refine(
                st, beta_grid[best_gi[:, z]], np.full(n, z, dtype=np.int32)
            )
            beta_by_z[:, z] = beta_z
            lse = jc._sse_matrix_jit(
                st["traj"], st["s"], jc.pad_beta(beta_z, P), data,
                st["A"], st["b"], jc.f64(0.0), st["h"],
            )
            lse_by_z[:, z] = np.asarray(lse, dtype=np.float64)[:n, z]

        beta0, best_z = self._transform_jax_select(st)
        beta_joint = self._transform_jax_refine(st, beta0, best_z)

        results = self._soft_results(X, per_timepoint)
        if per_timepoint:
            row_sse = np.asarray(jc._sse_rows_jit(
                st["traj"], st["s"], jc.pad_beta(beta_joint, P), data,
                st["A"], st["b"], jc.f64(st["lam_cog"]), st["h"],
            ), dtype=np.float64)[: st["n_rows"]]
            row = 0
            for idx, (p, dt_i) in enumerate(zip(X, st["dts"])):
                pid = p.get("id", idx)
                for t in range(len(dt_i)):
                    proba = self._softmax_from_lse(row_sse[row], temperature)
                    self._write_soft_row(
                        results, row, beta_joint[idx], best_z[idx], int(np.argmax(proba)),
                        beta_by_z[idx], proba, patient_idx=idx, visit=t,
                        t_obs=dt_i[t] + beta_joint[idx], pid=pid,
                    )
                    row += 1
        else:
            for idx in range(n):
                proba = self._softmax_from_lse(lse_by_z[idx], temperature)
                self._write_soft_row(
                    results, idx, beta_joint[idx], best_z[idx], int(np.argmax(proba)),
                    beta_by_z[idx], proba,
                )

        self.beta_val = beta_joint
        self.transform_assignments = best_z.astype(np.int32)
        self.assignment_probabilities_ = np.column_stack(
            [results[f"proba_{z + 1}"] for z in range(Z)]
        )
        return results

    def _transform_beta_caps(self, X: list, beta_grid: np.ndarray):
        """Per-patient beta caps for ``transform``, or None when the cap is off."""
        if not getattr(self, "cap_beta_by_followup", False):
            return None
        caps = beta_upper_from_followup([p["dt"] for p in X], self.t_max)
        check_beta_grid_within_cap(beta_grid, caps)
        return caps

    def score(
        self, X: list, y=None, per_value: bool = True, weighted: bool = True
    ) -> float:
        """Negative held-out reconstruction error on X (higher = better).

        This is the number scikit-learn's ``cross_val_score`` / ``cross_validate``
        report for each held-out fold. ``transform`` estimates each patient's
        beta and subtype, and the patient is scored on that subtype's trajectory.

        per_value=True (default): minus the mean squared residual per OBSERVED
            value (NaN cells are not counted), so folds and data sets with
            different sizes or amounts of missing data are comparable.
        per_value=False: minus the total sum of squared residuals (the old
            behaviour).
        weighted=True (default): each squared residual is multiplied by its
            biomarker's ``biomarker_weights`` entry, as in the fit. The
            per-value denominator stays the number of observed cells. No-op
            without weights.
        """
        X = self._shift_patients(X)
        transformed = self.transform(X, _shifted=True)
        sse = self._compute_val_score(
            X, transformed["beta"], transformed["subtype"], weighted=weighted
        )
        if not per_value:
            return -sse
        n_obs = int(sum(np.isfinite(np.asarray(p["X_obs"], dtype=float)).sum() for p in X))
        return -sse / max(n_obs, 1)

    def sse_per_biomarker(self, X: list, transformed=None):
        """Unweighted held-out SSE and observed-cell count per biomarker.

        Places every patient with ``transform`` (weighted as in the fit) unless
        ``transformed`` (the output of ``transform`` on the same ``X``) is given.

        Returns
        -------
        sse : (B,) float
        n_obs : (B,) int
        """
        X = self._shift_patients(X)
        if transformed is None:
            transformed = self.transform(X, _shifted=True)
        beta = np.asarray(transformed["beta"], dtype=float)
        assignments = np.asarray(transformed["subtype"], dtype=int)
        X_preds = self._score_trajectories()
        s = np.asarray(self.final_s, dtype=float).ravel()
        B = s.size
        sse = np.zeros(B)
        n_obs = np.zeros(B, dtype=int)
        for i, p in enumerate(X):
            X_obs_i, w_i = split_observed(p["X_obs"])
            t = np.asarray(p["dt"], dtype=float) + float(beta[i])
            pred = np.array(
                [np.interp(t, self.t_span, s[b] * X_preds[int(assignments[i])][b]) for b in range(B)]
            ).T
            sse += np.sum(((X_obs_i - pred) * w_i) ** 2, axis=0)
            n_obs += w_i.sum(axis=0).astype(int)
        return sse, n_obs

    def score_blocks(self, X: list, groups: dict, transformed=None) -> dict:
        """Unweighted per-value MSE per biomarker group (positive, lower = better).

        ``groups`` maps a name (e.g. ``"imaging"``, ``"clinical"``) to the
        biomarker indices (or a boolean mask) in that group. A group with no
        observed cells gets NaN. Weighting each block's MSE by its observed-cell
        count recombines to ``-score(X, weighted=False)`` when the groups
        partition the biomarkers.
        """
        sse, n_obs = self.sse_per_biomarker(X, transformed=transformed)
        out = {}
        for name, idx in groups.items():
            idx = np.asarray(idx)
            if idx.dtype == bool:
                idx = np.flatnonzero(idx)
            n = int(n_obs[idx].sum())
            out[name] = float(sse[idx].sum() / n) if n > 0 else float("nan")
        return out

    def compute_subtype_mapping(self, true_f_list, verbose=True):
        """Compute fitted→true subtype mapping by nearest-f matching."""
        from .utils import get_subtype_mapping_from_f

        self.subtype_mapping = get_subtype_mapping_from_f(self.cluster_f, true_f_list)
        if verbose:
            print(f"\nSubtype mapping (fitted → true): {self.subtype_mapping}")
            for fitted in range(len(self.subtype_mapping)):
                print(
                    f"  Fitted subtype {fitted} → True subtype "
                    f"{int(self.subtype_mapping[fitted])}"
                )
        return self.subtype_mapping

    def _prepare_data(self, X):
        """Flatten patient dicts into stacked numpy arrays."""
        n_patients = len(X)
        n_biomarkers = X[0]["X_obs"].shape[1]

        X_obs_list, dt_list, ids_list, cog_list, ibeta_list = [], [], [], [], []
        for i, patient in enumerate(X):
            n = len(patient["dt"])
            X_obs_list.append(patient["X_obs"])
            dt_list.append(patient["dt"])
            ids_list.append(np.full(n, i))
            cog_list.append(ensure_2d_cog(patient["cog"], n))
            if "initial_beta" in patient:
                ibeta_list.append(patient["initial_beta"])

        X_obs_raw = np.vstack(X_obs_list)
        dt = np.concatenate(dt_list)
        ids = np.concatenate(ids_list)
        cog = np.vstack(cog_list)

        if not (len(dt) == len(ids) == X_obs_raw.shape[0] == cog.shape[0]):
            raise ValueError(
                f"Stacked shapes disagree: X_obs={X_obs_raw.shape}, dt={dt.shape}, "
                f"ids={ids.shape}, cog={cog.shape}"
            )
        if cog.ndim == 1:
            cog = np.atleast_2d(cog).T

        n_obs_per_b = np.sum(np.isfinite(X_obs_raw), axis=0)
        if np.any(n_obs_per_b < 2):
            bad = np.where(n_obs_per_b < 2)[0]
            raise ValueError(
                f"Biomarker(s) {bad.tolist()} have fewer than 2 observed values "
                f"cohort-wide; null variance for BIC cannot be estimated."
            )
        var_per_biomarker_null = np.maximum(
            np.nanvar(X_obs_raw, axis=0, ddof=1), 1e-12
        )
        s_lower = None
        if self.s_lower_value is not None:
            s_lower = np.full(n_biomarkers, float(self.s_lower_value))
        elif self.s_lower_percentile is not None:
            s_lower = np.maximum(
                np.nanpercentile(X_obs_raw, float(self.s_lower_percentile), axis=0), 0.0
            )
        X_obs, obs_mask = split_observed(X_obs_raw)
        n_obs = int(obs_mask.sum())
        # obs_weight (sqrt of the biomarker weights times the 0/1 mask) enters
        # every fitting step; obs_mask stays 0/1 for BIC and per-biomarker SSE.
        sw = self._sqrt_weights(n_biomarkers)
        obs_weight = obs_mask if sw is None else obs_mask * sw[None, :]

        for i in range(n_patients):
            if obs_mask[ids == i].sum() == 0:
                warnings.warn(
                    f"Patient index {i} has zero observed biomarker entries; "
                    f"beta is unidentified from reconstruction alone.",
                    RuntimeWarning,
                    stacklevel=2,
                )

        if self.initial_beta is not None:
            beta = np.asarray(self.initial_beta, dtype=float).copy()
            if beta.shape != (n_patients,):
                raise ValueError(
                    f"initial_beta must have shape ({n_patients},), got {beta.shape}"
                )
        elif ibeta_list:
            if len(ibeta_list) != n_patients:
                raise ValueError(
                    f"initial_beta on patients: {len(ibeta_list)} values, "
                    f"expected {n_patients}"
                )
            beta = np.array(ibeta_list)
        else:
            beta = initialize_beta(
                ids=np.arange(n_patients), beta_range=(0, self.t_max), rng=self.rng
            )

        max_val = np.max(beta)
        beta[(beta > max_val - 1) & (beta < max_val)] -= 2

        if self.cap_beta_by_followup:
            beta_upper = beta_upper_from_followup(dt_list, self.t_max)
            clipped = (beta < 0) | (beta > beta_upper)
            n_clipped = int(np.sum(clipped))
            if n_clipped > 0:
                warnings.warn(
                    f"cap_beta_by_followup: clipped the initial beta of {n_clipped} "
                    f"patient(s) to [0, t_max - max(dt_i)].",
                    RuntimeWarning,
                    stacklevel=2,
                )
                beta = np.clip(beta, 0.0, beta_upper)
        else:
            beta_upper = np.full(n_patients, float(self.t_max))

        beta_mean = np.mean(beta)
        beta_var = max(np.var(beta), 1e-8)

        return dict(
            X_obs=X_obs,
            dt=dt,
            ids=ids,
            cog=cog,
            n_patients=n_patients,
            n_biomarkers=n_biomarkers,
            initial_beta=beta,
            beta_upper=beta_upper,
            s_lower=s_lower,
            beta_mean=beta_mean,
            beta_var=beta_var,
            n_obs=n_obs,
            var_per_biomarker_null=var_per_biomarker_null,
            obs_weight=obs_weight,
            obs_mask=obs_mask,
        )

    def _initialize_state(self, flat, X):
        """Build initial EM state dict (params, histories, loop control)."""
        n_patients = flat["n_patients"]
        n_biomarkers = flat["n_biomarkers"]
        n_cog = flat["cog"].shape[1]
        rng = self.rng

        if self.initial_s is not None:
            s = np.asarray(self.initial_s, dtype=float).ravel().copy()
            if s.shape != (n_biomarkers,):
                raise ValueError(f"initial_s must have shape ({n_biomarkers},), got {s.shape}")
        elif self._is_zsym():
            s = np.full(n_biomarkers, self._zsym_s0())
        else:
            s = rng.uniform(0.1, 3, size=n_biomarkers)

        s_mask_bool = resolve_s_mask(n_biomarkers, self.fit_s, self.s_mask)
        if flat["s_lower"] is not None:
            s = np.maximum(s, flat["s_lower"])
        if self.s_upper is not None:
            s_up = np.asarray(self.s_upper, dtype=float).ravel()
            if s_up.size == 1:
                s_up = np.full(n_biomarkers, float(s_up[0]))
            s = np.minimum(s, s_up)
        s[~s_mask_bool] = 1.0
        self.s_mask_ = s_mask_bool
        self.s_lower_ = None if flat["s_lower"] is None else flat["s_lower"].copy()

        scalar_K = (
            float(self.initial_scalar_K)
            if self.initial_scalar_K is not None
            else 1.0
        )

        if self.initial_kappa is not None:
            kappa = np.asarray(self.initial_kappa, dtype=float).ravel().copy()
            if kappa.shape != (n_biomarkers,):
                raise ValueError(
                    f"initial_kappa must have shape ({n_biomarkers},), got {kappa.shape}"
                )
        else:
            kappa = rng.uniform(0.0, 1.0, size=n_biomarkers)

        cluster_f, cluster_cog_a, cluster_cog_b = [], [], []
        for z in range(self.n_subtypes):
            if self.initial_f is not None:
                f0 = np.asarray(self.initial_f)
                if f0.ndim == 2 and f0.shape[0] == self.n_subtypes:
                    cluster_f.append(np.ravel(f0[z]).copy())
                else:
                    cluster_f.append(
                        np.ravel(f0).copy() + rng.uniform(-0.01, 0.01, size=n_biomarkers)
                    )
            else:
                cluster_f.append(rng.uniform(0, 0.1, size=n_biomarkers))

            if self.initial_cluster_cog_a is not None:
                src = np.asarray(self.initial_cluster_cog_a, dtype=float)
                cluster_cog_a.append(np.ravel(src[z] if src.ndim == 2 else src).copy())
            else:
                cluster_cog_a.append(np.ones(n_cog))

            if self.initial_cluster_cog_b is not None:
                src_b = np.asarray(self.initial_cluster_cog_b, dtype=float).ravel()
                cluster_cog_b.append(float(src_b[0] if src_b.size == 1 else src_b[z]))
            else:
                cluster_cog_b.append(0.0)

        if self.initial_assignments is not None:
            if len(self.initial_assignments) != n_patients:
                raise ValueError(
                    f"initial_assignments length ({len(self.initial_assignments)}) "
                    f"must match number of patients ({n_patients})"
                )
            if np.any(self.initial_assignments < 0) or np.any(
                self.initial_assignments >= self.n_subtypes
            ):
                raise ValueError(
                    f"initial_assignments must be in [0, {self.n_subtypes})"
                )
            assignments = self.initial_assignments.copy()
        elif all("initial_subtype" in p for p in X):
            assignments = np.array([p["initial_subtype"] for p in X], dtype=int)
            if np.any(assignments < 0) or np.any(assignments >= self.n_subtypes):
                raise ValueError(
                    f"initial_subtype values must be in [0, {self.n_subtypes})"
                )
        else:
            assignments = rng.integers(0, self.n_subtypes, size=n_patients)

        kappa, scalar_K, cluster_f = self._conform_network(kappa, scalar_K, cluster_f)
        # Pulse gate: every pulse centre starts at _pulse_offset_center() (pulse_start)
        # and is fitted with f.
        pulse_offsets = (
            np.full((self.n_subtypes, n_biomarkers), self._pulse_offset_center())
            if self._is_pulse() else None
        )
        # Fitted shape: every log-width starts at log w(gate_sigma).
        pulse_log_w = (
            np.full(int(self._pulse_scope_index().max()) + 1, float(np.log(self._gate_tau_eff())))
            if self._pulse_shape_fitted() else None
        )

        beta = flat["initial_beta"]
        c = self._initial_c(n_biomarkers)
        if self.fit_intercept:
            cb = self._resolve_c_bounds(n_biomarkers)
            c = np.clip(c, cb[:, 0], cb[:, 1])
        s_clip = None
        if self._is_zsym():
            # s is the clipping level; the shared c + s * x path gets 2 s and -s.
            s_clip = s.copy()
            s = 2.0 * s_clip
            c = -s_clip.copy()
        X_preds = precompute_trajectories(
            cluster_f, self.K, self.t_span, scalar_K, kappa,
            ode_method=self.ode_method, gate=self._gate(pulse_offsets, pulse_log_w),
        )
        sse_mat = sse_matrix(
            flat["X_obs"] - c[None, :],
            flat["dt"],
            flat["ids"],
            beta,
            X_preds,
            s,
            self.t_span,
            cog=flat["cog"],
            cluster_cog_a=cluster_cog_a,
            cluster_cog_b=cluster_cog_b,
            lambda_cog=self.lambda_cog,
            obs_weight=flat["obs_weight"],
        )
        initial_lse = float(np.sum(sse_mat[np.arange(n_patients), assignments]))

        rep_theta = np.concatenate([np.ravel(cluster_f[0]), s, [scalar_K]])
        T = self.max_iter + 1

        theta_hist = np.zeros((rep_theta.shape[0], T))
        beta_hist = np.zeros((n_patients, T))
        kappa_hist = np.zeros((n_biomarkers, T))
        lse_hist = np.zeros(T)
        cog_reg_hist = np.zeros((self.n_subtypes, n_cog + 1, T))
        assign_hist = np.zeros((n_patients, T), dtype=int)

        theta_hist[:, 0] = rep_theta
        beta_hist[:, 0] = beta
        kappa_hist[:, 0] = kappa
        lse_hist[0] = initial_lse
        assign_hist[:, 0] = assignments
        for z in range(self.n_subtypes):
            cog_reg_hist[z, :, 0] = np.concatenate(
                [cluster_cog_a[z], [cluster_cog_b[z]]]
            )

        iter_time_hist = np.zeros(T, dtype=float)
        solver_hist = [""] * T
        assign_change_hist = np.zeros(T, dtype=int)

        beta_upper = flat["beta_upper"]
        subtype_counts_hist = np.zeros((self.n_subtypes, T), dtype=int)
        beta_at_upper_hist = np.zeros(T, dtype=float)
        estep_moves_hist = np.zeros(T, dtype=int)
        f_step_nit_hist = np.full(T, -1, dtype=int)
        f_step_message_hist = np.empty(T, dtype=object)
        f_step_message_hist[:] = ""
        subtype_counts_hist[:, 0] = np.bincount(assignments, minlength=self.n_subtypes)
        beta_at_upper_hist[0] = np.mean(beta >= beta_upper - _AT_UPPER_TOL)

        return dict(
            current_beta=beta.copy(),
            current_s=s,
            current_c=c,
            current_s_clip=s_clip,
            c_hist=[c.copy()],
            current_kappa=kappa,
            current_scalar_K=scalar_K,
            cluster_f=cluster_f,
            pulse_offsets=pulse_offsets,
            pulse_log_w=pulse_log_w,
            cluster_cog_a=cluster_cog_a,
            cluster_cog_b=cluster_cog_b,
            assignments=assignments,
            beta_mean=flat["beta_mean"],
            beta_var=flat["beta_var"],
            solver_phases=list(self.theta_solver_stages),
            theta_hist=theta_hist,
            beta_hist=beta_hist,
            kappa_hist=kappa_hist,
            lse_hist=lse_hist,
            cog_reg_hist=cog_reg_hist,
            assign_hist=assign_hist,
            iter_time_hist=iter_time_hist,
            solver_hist=solver_hist,
            assign_change_hist=assign_change_hist,
            subtype_counts_hist=subtype_counts_hist,
            beta_at_upper_hist=beta_at_upper_hist,
            estep_moves_hist=estep_moves_hist,
            f_step_nit_hist=f_step_nit_hist,
            f_step_message_hist=f_step_message_hist,
            f_step_nit=-1,
            f_step_message="",
            estep_beta_moves=0,
            beta_upper=beta_upper,
            best_lse=np.inf,
            loop_iter=0,
            final_lse=initial_lse,
            n_biomarkers=n_biomarkers,
        )

    def _run_em_loop(self, state, flat, X):
        """Outer EM loop with checkpointing and θ-solver escalation."""
        if self.backend == "jax":
            state["solver_phases"] = ["jax"]
        if self.verbose >= 1:
            pbar = tqdm(total=self.max_iter)
        else:

            class _NoPbar:
                def update(self, n=1):
                    pass

            pbar = _NoPbar()

        state["n_small"] = 0
        state["stop_reason"] = None
        while state["loop_iter"] < self.max_iter:
            iter_start = time.perf_counter()
            hist_idx = state["loop_iter"] + 1
            ck = self._checkpoint(state)
            solver_phase_idx = 0

            while True:
                self._restore_checkpoint(state, ck)
                current_solver = state["solver_phases"][solver_phase_idx]
                lse = self._em_step(state, flat, current_solver)

                acceptable = _lse_improvement_acceptable(
                    state["best_lse"],
                    lse,
                    self.epsilon,
                    self.relative_tolerance,
                )
                last_stage = solver_phase_idx >= len(state["solver_phases"]) - 1

                if acceptable or last_stage:
                    if not acceptable and last_stage and self.verbose >= 2:
                        print(
                            f"EM iter {state['loop_iter']}: LSE improvement still below "
                            f"threshold after {current_solver}; accepting anyway."
                        )
                    break

                solver_phase_idx += 1
                if self.verbose >= 2:
                    print(
                        f"EM iter {state['loop_iter']}: LSE gain too small with "
                        f"{state['solver_phases'][solver_phase_idx - 1]}; "
                        f"retrying with {state['solver_phases'][solver_phase_idx]}"
                    )

            if np.isfinite(state["best_lse"]) and lse >= state["best_lse"]:
                if self.verbose >= 1:
                    print(
                        f"EM: LSE did not improve vs best ({state['best_lse']:.6g}); "
                        f"trial={lse:.6g}. Exiting early at outer iter "
                        f"{state['loop_iter']}."
                    )
                self._restore_checkpoint(state, ck)
                state["final_lse"] = float(state["best_lse"])
                state["stop_reason"] = "no_improvement"
                break

            state["iter_time_hist"][hist_idx] = time.perf_counter() - iter_start
            state["solver_hist"][hist_idx] = current_solver
            state["assign_change_hist"][hist_idx] = int(
                np.sum(state["assignments"] != ck["assignments"])
            )

            prev_best = state["best_lse"]
            self._record_history(state, lse, hist_idx)
            state["best_lse"] = (
                lse
                if not np.isfinite(state["best_lse"])
                else min(state["best_lse"], lse)
            )
            state["final_lse"] = lse
            state["loop_iter"] += 1
            stop, state["n_small"] = em_relative_stop(
                prev_best, lse, state["n_small"], state["loop_iter"],
                self.stop_rel_tol, self.stop_patience, self.min_iter,
            )
            if stop:
                state["stop_reason"] = "converged"
                break
            pbar.update(1)
            if self.n_anneal_iters > 0 and state["loop_iter"] <= self.n_anneal_iters:
                decay = self.anneal_decay ** (state["loop_iter"] - 1)
                kappa_noise = self.rng.uniform(
                    0, self.kappa_anneal_strength * decay,
                    size=state["current_kappa"].shape,
                )
                state["current_kappa"] = state["current_kappa"] + kappa_noise
                state["current_kappa"], _, _ = self._conform_network(
                    state["current_kappa"], state["current_scalar_K"], []
                )
                for z in range(self.n_subtypes):
                    f_scale = 1.0 + self.rng.uniform(
                        -self.f_anneal_strength * decay,
                        self.f_anneal_strength * decay,
                        size=state["cluster_f"][z].shape,
                    )
                    state["cluster_f"][z] = np.maximum(
                        state["cluster_f"][z] * f_scale, 0.0
                    )
            self._save_fit_checkpoint(state, flat, X, fit_complete=False)

        if state.get("stop_reason") is None:
            state["stop_reason"] = "max_iter"
        self.n_iter_ = int(state["loop_iter"])
        self.stop_reason_ = state["stop_reason"]

    def _em_step(self, state, flat, current_solver):
        """One EM iteration (global θ, E-step, cog regression, cluster f, beta)."""
        if self.backend == "jax":
            return self._em_step_jax(state, flat)
        X_obs = flat["X_obs"]
        dt = flat["dt"]
        ids = flat["ids"]
        cog = flat["cog"]
        unique_ids = np.unique(ids)
        state["estep_beta_moves"] = 0

        # globals_trajectories is solved at the converged globals with this same
        # cluster_f, so the E-step below (hard, jittered or joint-grid) can reuse
        # it. Ordering dependency: the per-subtype fit_theta_cluster loop must
        # stay AFTER the E-step, or this cache goes stale silently (wrong
        # assignments, not a crash).
        (
            state["current_s"],
            state["current_kappa"],
            state["current_scalar_K"],
            globals_trajectories,
        ) = (
            fit_theta_globals(
                X_obs=X_obs,
                dt_obs=dt,
                ids=ids,
                K=self.K,
                t_span=self.t_span,
                method=current_solver,
                beta_pred=state["current_beta"],
                s_guess=state["current_s"],
                kappa_guess=state["current_kappa"],
                scalar_K_guess=state["current_scalar_K"],
                lambda_s=0.0,
                lambda_scalar=self.lambda_scalar,
                lambda_kappa=self.lambda_kappa,
                scalar_K_center=self.scalar_K_center,
                fit_s=self.fit_s,
                s_mask=self.s_mask_,
                s_lower=flat["s_lower"],
                s_upper=self.s_upper,
                assignments=state["assignments"],
                cluster_f=state["cluster_f"],
                strict_tol=self.strict_tol,
                ode_method=self.ode_method,
                obs_weight=flat["obs_weight"],
            )
        )

        loop_iter = state["loop_iter"]
        use_jitter = self._use_jitter(loop_iter)
        if use_jitter:
            state["assignments"], probs = update_assignments_jitter(
                X_obs,
                dt,
                ids,
                cog,
                state["current_beta"],
                state["cluster_f"],
                state["current_scalar_K"],
                state["current_kappa"],
                state["current_s"],
                self.K,
                self.t_span,
                state["cluster_cog_a"],
                state["cluster_cog_b"],
                self.lambda_cog,
                temperature=self.jitter_temperature,
                rng=self.rng,
                ode_method=self.ode_method,
                obs_weight=flat["obs_weight"],
                X_preds=globals_trajectories,
            )
            self.assignment_probabilities_ = probs
        elif self.estep_mode == "joint_grid":
            state["assignments"], beta_start = update_assignments_joint_grid(
                X_obs,
                dt,
                ids,
                cog,
                state["current_beta"],
                state["cluster_f"],
                state["current_scalar_K"],
                state["current_kappa"],
                state["current_s"],
                self.K,
                self.t_span,
                state["cluster_cog_a"],
                state["cluster_cog_b"],
                self.lambda_cog,
                self._estep_beta_grid(),
                beta_upper=flat["beta_upper"],
                ode_method=self.ode_method,
                obs_weight=flat["obs_weight"],
                X_preds=globals_trajectories,
            )
            self._apply_beta_start(state, beta_start)
        else:
            state["assignments"] = update_assignments_hard(
                X_obs,
                dt,
                ids,
                cog,
                state["current_beta"],
                state["cluster_f"],
                state["current_scalar_K"],
                state["current_kappa"],
                state["current_s"],
                self.K,
                self.t_span,
                state["cluster_cog_a"],
                state["cluster_cog_b"],
                self.lambda_cog,
                ode_method=self.ode_method,
                obs_weight=flat["obs_weight"],
                X_preds=globals_trajectories,
            )

        self._update_cog_regression(state, flat)

        for z in range(self.n_subtypes):
            cl_idx = np.where(state["assignments"] == z)[0]
            if len(cl_idx) == 0:
                if self.verbose >= 2:
                    print(f"Warning: Cluster {z} is empty at iteration {loop_iter}")
                continue

            cl_pids = unique_ids[cl_idx]
            obs_mask = np.isin(ids, cl_pids)
            ids_local = self._reindex_ids(ids[obs_mask])

            state["cluster_f"][z] = np.ravel(
                fit_theta_cluster(
                    X_obs=X_obs[obs_mask, :],
                    dt_obs=dt[obs_mask],
                    ids=ids_local,
                    K=self.K,
                    t_span=self.t_span,
                    s=state["current_s"],
                    scalar_K=state["current_scalar_K"],
                    lambda_f=self.lambda_f,
                    method=current_solver,
                    beta_pred=state["current_beta"][cl_idx],
                    f_guess=np.ravel(state["cluster_f"][z]),
                    rng=self.rng,
                    kappa=state["current_kappa"],
                    strict_tol=self.strict_tol,
                    ode_method=self.ode_method,
                    obs_weight=flat["obs_weight"][obs_mask, :],
                )
            )

        state["current_beta"], lse = estimate_beta(
            beta_all=state["current_beta"],
            X_obs=X_obs,
            dt=dt,
            ids=ids,
            cog=cog,
            t_span=self.t_span,
            cluster_f=state["cluster_f"],
            scalar_K=state["current_scalar_K"],
            s=state["current_s"],
            assignments=state["assignments"],
            K=self.K,
            cog_a=state["cluster_cog_a"],
            cog_b=state["cluster_cog_b"],
            lambda_cog=self.lambda_cog,
            lambda_jsd=self.lambda_jsd,
            lambda_beta=self.lambda_beta,
            beta_mean=state["beta_mean"],
            beta_var=state["beta_var"],
            t_max=self.t_max,
            kappa=state["current_kappa"],
            strict_tol=self.strict_tol,
            ode_method=self.ode_method,
            obs_weight=flat["obs_weight"],
            beta_upper=flat["beta_upper"],
        )

        return lse

    @staticmethod
    def _apply_beta_start(state, beta_start):
        """Adopt the joint-grid E-step's beta before cog regression, f and beta steps."""
        state["estep_beta_moves"] = int(np.sum(beta_start != state["current_beta"]))
        state["current_beta"] = np.asarray(beta_start, dtype=float).copy()

    def _use_jitter(self, loop_iter):
        """Whether this outer iteration uses the jittered (sampled) E-step."""
        return (
            self.assignments_jitter
            and self.jitter_iter > 0
            and (loop_iter % self.jitter_iter == 0)
            and loop_iter > 0
        )

    def _update_cog_regression(self, state, flat):
        """Per-subtype cognitive regression on the current assignments and beta."""
        dt = flat["dt"]
        ids = flat["ids"]
        cog = flat["cog"]
        unique_ids = np.unique(ids)
        for z in range(self.n_subtypes):
            cl_idx = np.where(state["assignments"] == z)[0]
            if len(cl_idx) == 0:
                continue
            cl_pids = unique_ids[cl_idx]
            obs_mask = np.isin(ids, cl_pids)
            cog_a, cog_b = fit_linear_cog_regression_multi(
                cog[obs_mask],
                dt[obs_mask],
                state["current_beta"][cl_idx],
                ids[obs_mask],
            )
            state["cluster_cog_a"][z] = cog_a
            state["cluster_cog_b"][z] = cog_b

    def _em_step_jax(self, state, flat):
        """One EM iteration on the JAX backend (same step order as ``_em_step``)."""
        from .optimizer_jax import (
            estimate_beta_jax,
            fit_theta_cluster_all_jax,
            fit_theta_globals_jax,
            solve_trajectories_jax,
            update_assignments_hard_jax,
            update_assignments_joint_grid_jax,
            update_assignments_jitter_jax,
        )

        X_obs = flat["X_obs"]
        dt = flat["dt"]
        ids = flat["ids"]
        cog = flat["cog"]
        packed = flat["jax"]["packed"]
        state["estep_beta_moves"] = 0

        if self.fit_intercept:
            return self._em_step_jax_intercept(state, flat)
        if self._is_zsym():
            return self._em_step_jax_zsym(state, flat)

        # globals_trajectories is solved at the converged globals with this same
        # cluster_f, so the E-step below (hard, jittered or joint-grid) can reuse
        # it. Ordering dependency: the joint fit_theta_cluster_all_jax call must
        # stay AFTER the E-step, or this cache goes stale silently (wrong
        # assignments, not a crash).
        (
            state["current_s"],
            state["current_kappa"],
            state["current_scalar_K"],
            globals_trajectories,
        ) = fit_theta_globals_jax(
            X_obs=X_obs,
            dt_obs=dt,
            ids=ids,
            K=self.K,
            t_span=self.t_span,
            beta_pred=state["current_beta"],
            s_guess=state["current_s"],
            kappa_guess=state["current_kappa"],
            scalar_K_guess=state["current_scalar_K"],
            lambda_s=0.0,
            lambda_scalar=self.lambda_scalar,
            lambda_kappa=self.lambda_kappa,
            scalar_K_center=self.scalar_K_center,
            fit_s=self.fit_s,
            s_mask=self.s_mask_,
            s_lower=flat["s_lower"],
            s_upper=self.s_upper,
            assignments=state["assignments"],
            cluster_f=state["cluster_f"],
            strict_tol=self.strict_tol,
            ftol=self.inner_ftol,
            obs_weight=flat["obs_weight"],
            packed=packed,
            **self._network_kwargs(state),
        )

        return self._em_step_jax_after_globals(state, flat, globals_trajectories)

    def _em_step_jax_after_globals(self, state, flat, globals_trajectories):
        """E-step, cog regression, cluster f and beta steps of a JAX EM iteration."""
        from .optimizer_jax import (
            estimate_beta_jax,
            fit_theta_cluster_all_jax,
            fit_theta_cluster_pulse_jax,
            fit_theta_cluster_pulse_shape_jax,
            solve_trajectories_jax,
            update_assignments_hard_jax,
            update_assignments_joint_grid_jax,
            update_assignments_jitter_jax,
        )

        X_obs = flat["X_obs"]
        dt = flat["dt"]
        ids = flat["ids"]
        cog = flat["cog"]
        packed = flat["jax"]["packed"]
        loop_iter = state["loop_iter"]
        estep_args = (
            X_obs,
            dt,
            ids,
            cog,
            state["current_beta"],
            state["cluster_f"],
            state["current_scalar_K"],
            state["current_kappa"],
            state["current_s"],
            self.K,
            self.t_span,
            state["cluster_cog_a"],
            state["cluster_cog_b"],
            self.lambda_cog,
        )
        if self._use_jitter(loop_iter):
            state["assignments"], probs = update_assignments_jitter_jax(
                *estep_args,
                temperature=self.jitter_temperature,
                rng=self.rng,
                obs_weight=flat["obs_weight"],
                X_preds=globals_trajectories,
                packed=packed,
                gate=self._gate_state(state),
            )
            self.assignment_probabilities_ = probs
        elif self.estep_mode == "joint_grid":
            state["assignments"], beta_start = update_assignments_joint_grid_jax(
                *estep_args,
                self._estep_beta_grid(),
                beta_upper=flat["beta_upper"],
                obs_weight=flat["obs_weight"],
                X_preds=globals_trajectories,
                packed=packed,
                gate=self._gate_state(state),
            )
            self._apply_beta_start(state, beta_start)
        else:
            state["assignments"] = update_assignments_hard_jax(
                *estep_args,
                obs_weight=flat["obs_weight"],
                X_preds=globals_trajectories,
                packed=packed,
                gate=self._gate_state(state),
            )

        self._update_cog_regression(state, flat)

        if self.verbose >= 2:
            for z in range(self.n_subtypes):
                if not np.any(state["assignments"] == z):
                    print(f"Warning: Cluster {z} is empty at iteration {loop_iter}")

        f_info = {}
        cluster_kwargs = dict(
            cluster_f=state["cluster_f"],
            assignments=state["assignments"],
            s=state["current_s"],
            scalar_K=state["current_scalar_K"],
            lambda_f=self.lambda_f,
            beta_pred=state["current_beta"],
            kappa=state["current_kappa"],
            strict_tol=self.strict_tol,
            ftol=self.inner_ftol,
            obs_weight=flat["obs_weight"],
            packed=packed,
            info=f_info,
            f_mask=getattr(self, "f_mask", None),
        )
        if self._is_pulse():
            if getattr(self, "pulse_search_step", None) is not None:
                from .pulse_search import search_pulse_centres, search_starts

                state["cluster_f"], state["pulse_offsets"], n_jumped = search_pulse_centres(
                    self.K, self.t_span,
                    starts=search_starts(self.pulse_search_step, self.t_max, loop_iter),
                    cluster_f=state["cluster_f"],
                    offsets=state["pulse_offsets"],
                    gate=self._gate(state["pulse_offsets"]),
                    assignments=state["assignments"],
                    s=state["current_s"],
                    scalar_K=state["current_scalar_K"],
                    kappa=state["current_kappa"],
                    beta_pred=state["current_beta"],
                    lambda_f=self.lambda_f,
                    lambda_offset=float(self.lambda_offset),
                    offset_bounds=self._pulse_offset_bounds(),
                    offset_center=self._pulse_offset_center(),
                    packed=packed,
                    f_mask=getattr(self, "f_mask", None),
                )
                state.setdefault("pulse_search_jumps", []).append(n_jumped)
                cluster_kwargs["cluster_f"] = state["cluster_f"]
            if self._pulse_shape_fitted():
                # Pulse magnitudes, centres and half-widths are fitted jointly.
                state["cluster_f"], state["pulse_offsets"], state["pulse_log_w"] = (
                    fit_theta_cluster_pulse_shape_jax(
                        X_obs, dt, ids, self.K, self.t_span,
                        offsets=state["pulse_offsets"],
                        log_w=state["pulse_log_w"],
                        **self._pulse_shape_kwargs(state),
                        **cluster_kwargs,
                    )
                )
            else:
                # Pulse magnitudes and centres are fitted jointly.
                state["cluster_f"], state["pulse_offsets"] = fit_theta_cluster_pulse_jax(
                    X_obs, dt, ids, self.K, self.t_span,
                    offsets=state["pulse_offsets"],
                    gate=self._gate(state["pulse_offsets"]),
                    lambda_offset=float(self.lambda_offset),
                    offset_bounds=self._pulse_offset_bounds(),
                    offset_center=self._pulse_offset_center(),
                    **cluster_kwargs,
                )
        else:
            state["cluster_f"] = fit_theta_cluster_all_jax(
                X_obs, dt, ids, self.K, self.t_span, gate=self._gate(), **cluster_kwargs,
            )
        state["f_step_nit"] = int(f_info.get("nit", -1))
        state["f_step_message"] = str(f_info.get("message", ""))

        # Solve once at the new cluster_f; the beta step reuses these trajectories.
        beta_trajectories = solve_trajectories_jax(
            state["cluster_f"],
            state["current_kappa"],
            state["current_scalar_K"],
            self.K,
            self.t_span,
            gate=self._gate_state(state),
        )

        state["current_beta"], lse = estimate_beta_jax(
            beta_all=state["current_beta"],
            X_obs=X_obs,
            dt=dt,
            ids=ids,
            cog=cog,
            t_span=self.t_span,
            trajectories=beta_trajectories,
            s=state["current_s"],
            assignments=state["assignments"],
            cog_a=state["cluster_cog_a"],
            cog_b=state["cluster_cog_b"],
            lambda_cog=self.lambda_cog,
            lambda_jsd=self.lambda_jsd,
            lambda_beta=self.lambda_beta,
            beta_mean=state["beta_mean"],
            beta_var=state["beta_var"],
            t_max=self.t_max,
            strict_tol=self.strict_tol,
            obs_weight=flat["obs_weight"],
            beta_upper=flat["beta_upper"],
            packed=packed,
        )

        return lse

    def _em_step_jax_intercept(self, state, flat):
        """
        One JAX EM iteration with a fitted intercept ``c`` (prediction ``c + s * x``).

        The globals step fits (s, kappa, scalar_K, c) on the unshifted data. All
        later steps of the iteration run unchanged on ``X - c``.
        """
        from . import jax_core as jc
        from .optimizer_jax import fit_theta_globals_intercept_jax

        raw_data, meta = flat["jax"]["packed_raw"]
        B = flat["n_biomarkers"]
        c_bounds = self._resolve_c_bounds(B)
        if self.c_mask is not None:
            fixed = ~np.asarray(self.c_mask, dtype=bool)
            c_bounds[fixed, 0] = c_bounds[fixed, 1] = state["current_c"][fixed]
        (
            state["current_s"],
            state["current_kappa"],
            state["current_scalar_K"],
            state["current_c"],
            globals_trajectories,
        ) = fit_theta_globals_intercept_jax(
            X_obs=flat["X_obs"],
            dt_obs=flat["dt"],
            ids=flat["ids"],
            K=self.K,
            t_span=self.t_span,
            cluster_f=state["cluster_f"],
            assignments=state["assignments"],
            beta_pred=state["current_beta"],
            s_guess=state["current_s"],
            scalar_K_guess=state["current_scalar_K"],
            kappa_guess=state["current_kappa"],
            c_guess=state["current_c"],
            c_bounds=c_bounds,
            c_center=self.c_center,
            lambda_c=self.lambda_c,
            lambda_scalar=self.lambda_scalar,
            lambda_kappa=self.lambda_kappa,
            scalar_K_center=self.scalar_K_center,
            fit_s=self.fit_s,
            strict_tol=self.strict_tol,
            ftol=self.inner_ftol,
            obs_weight=flat["obs_weight"],
            s_mask=self.s_mask_,
            s_lower=flat["s_lower"],
            s_upper=self.s_upper,
            packed=(raw_data, meta),
            **self._network_kwargs(state),
        )
        c = state["current_c"]
        shifted_flat = dict(flat)
        shifted_flat["X_obs"] = flat["X_obs"] - c[None, :]
        shifted_flat["jax"] = dict(
            flat["jax"], packed=(jc._shift_data_jit(raw_data, jc.f64(c)), meta)
        )
        return self._em_step_jax_after_globals(state, shifted_flat, globals_trajectories)

    def _em_step_jax_zsym(self, state, flat):
        """
        One JAX EM iteration of ``obs_model="zsym"`` (prediction ``s * (2 x - 1)``).

        The globals step fits (s, kappa, scalar_K) with ``s`` the clipping level
        on the unshifted data. The state then holds ``current_s = 2 s`` and
        ``current_c = -s``, and the rest of the iteration runs on ``X + s``
        exactly as in the free-intercept path.
        """
        from . import jax_core as jc
        from .optimizer_jax import fit_theta_globals_zsym_jax

        raw_data, meta = flat["jax"]["packed_raw"]
        (
            s_clip,
            state["current_kappa"],
            state["current_scalar_K"],
            globals_trajectories,
        ) = fit_theta_globals_zsym_jax(
            X_obs=flat["X_obs"],
            dt_obs=flat["dt"],
            ids=flat["ids"],
            K=self.K,
            t_span=self.t_span,
            cluster_f=state["cluster_f"],
            assignments=state["assignments"],
            beta_pred=state["current_beta"],
            s_guess=state["current_s_clip"],
            scalar_K_guess=state["current_scalar_K"],
            kappa_guess=state["current_kappa"],
            lambda_scalar=self.lambda_scalar,
            lambda_kappa=self.lambda_kappa,
            scalar_K_center=self.scalar_K_center,
            fit_s=self.fit_s,
            strict_tol=self.strict_tol,
            ftol=self.inner_ftol,
            obs_weight=flat["obs_weight"],
            s_mask=self.s_mask_,
            s_lower=flat["s_lower"],
            s_upper=self.s_upper,
            packed=(raw_data, meta),
            **self._network_kwargs(state),
        )
        state["current_s_clip"] = s_clip
        state["current_s"] = 2.0 * s_clip
        state["current_c"] = -s_clip
        c = state["current_c"]
        shifted_flat = dict(flat)
        shifted_flat["X_obs"] = flat["X_obs"] - c[None, :]
        shifted_flat["jax"] = dict(
            flat["jax"], packed=(jc._shift_data_jit(raw_data, jc.f64(c)), meta)
        )
        return self._em_step_jax_after_globals(state, shifted_flat, globals_trajectories)

    def _finalize_fit(self, state, flat, X):
        """Trim history arrays and copy fitted attributes onto self."""
        _h = state["loop_iter"] + 1

        self.theta_history = state["theta_hist"][:, :_h]
        self.beta_history = state["beta_hist"][:, :_h]
        self.final_beta_ = np.asarray(self.beta_history, dtype=float)[:, -1].copy()
        self.kappa_history = state["kappa_hist"][:, :_h]
        self.lse_history = state["lse_hist"][:_h]
        self.lse_final = state["final_lse"]
        self.cog_regression_history = state["cog_reg_hist"][:, :, :_h]
        self.assignment_history = state["assign_hist"][:, :_h]

        self.iter_times = state["iter_time_hist"][1:_h]
        self.accepted_solver_stages = state["solver_hist"][1:_h]
        self.assign_changes = state["assign_change_hist"][1:_h]
        self.subtype_counts_history_ = state["subtype_counts_hist"][:, :_h]
        self.beta_at_upper_fraction_history_ = state["beta_at_upper_hist"][:_h]
        self.estep_beta_moves_history_ = state["estep_moves_hist"][:_h]
        self.f_step_nit_ = np.asarray(state["f_step_nit_hist"][:_h], dtype=int)
        self.f_step_message_ = np.asarray(state["f_step_message_hist"][:_h], dtype=object)

        self.cluster_f = state["cluster_f"]
        # Pulse gate: fitted centres (Z, B); every later self._gate() reads them.
        self.pulse_offsets_ = (
            None if state.get("pulse_offsets") is None
            else np.array(state["pulse_offsets"], dtype=float)
        )
        jumps = state.get("pulse_search_jumps")
        self.pulse_search_jumps_ = None if jumps is None else np.asarray(jumps, dtype=int)
        lw = state.get("pulse_log_w")
        self.pulse_log_w_ = None if lw is None else np.array(lw, dtype=float)
        self.pulse_widths_ = None if lw is None else self._pulse_widths(lw)
        self.final_scalar_K = state["current_scalar_K"]
        self.final_s = state["current_s"]
        self.final_c = np.copy(state["current_c"])
        # zsym: the fitted clipping level s (final_s = 2 s, final_c = -s).
        # None for obs_model="scale".
        s_clip = state.get("current_s_clip")
        self.final_s_clip = None if s_clip is None else np.copy(s_clip)
        self.c_history_ = np.array(state["c_hist"])
        self.final_kappa = state["current_kappa"]
        self.final_assignments = state["assignments"]
        self.beta_upper_ = np.copy(flat["beta_upper"])
        self.subtype_mapping = None

        has_true = X is not None and len(X) > 0 and "subtype_true" in X[0]
        true_labels = (
            np.array([p.get("subtype_true", -1) for p in X])
            if has_true
            else np.full(flat["n_patients"], -1)
        )
        if np.all(true_labels >= 0):
            try:
                self.final_assignments_matched = match_labels_best_overlap(
                    state["assignments"], true_labels
                )
                self.label_mapping_applied = True
            except Exception as exc:
                if self.verbose >= 1:
                    print(f"Warning: could not match labels: {exc}")
                self.final_assignments_matched = state["assignments"].copy()
                self.label_mapping_applied = False
        else:
            self.final_assignments_matched = state["assignments"].copy()
            self.label_mapping_applied = False

        self.theta = np.concatenate(
            [np.ravel(state["cluster_f"][0]), state["current_s"], [state["current_scalar_K"]]]
        )
        self.cog_a = state["cluster_cog_a"][0]
        self.cog_b = state["cluster_cog_b"][0]
        self.cluster_cog_a = state["cluster_cog_a"]
        self.cluster_cog_b = state["cluster_cog_b"]
        self.final_f = np.ravel(state["cluster_f"][0]).copy()
        self.scalar_K_ = state["current_scalar_K"]

        n_biomarkers = flat["n_biomarkers"]
        self.X_pred = solve_system(
            np.zeros(n_biomarkers),
            self.final_f,
            self.K,
            self.t_span,
            state["current_scalar_K"],
            self.final_kappa,
            ode_method=self.ode_method,
            gate=gate_for_subtype(self._gate(), 0),
        )

        self.n_obs_ = flat["n_obs"]
        self._var_per_biomarker_null = flat["var_per_biomarker_null"]
        self._n_obs_rows = flat["X_obs"].shape[0]
        self._sse_per_biomarker = compute_sse_per_biomarker(
            flat["X_obs"] - self.final_c[None, :],
            flat["dt"],
            flat["ids"],
            state["current_beta"],
            state["assignments"],
            state["cluster_f"],
            state["current_s"],
            state["current_scalar_K"],
            state["current_kappa"],
            self.K,
            self.t_span,
            ode_method=self.ode_method,
            obs_weight=flat["obs_mask"],
            trajectories=self._score_trajectories(
                state["cluster_f"], state["current_scalar_K"], state["current_kappa"]
            ),
        )
        k = count_bic_params(
            self.final_s,
            self.final_kappa,
            self.cluster_f,
            self.n_subtypes,
            self.lambda_cog,
            self.cluster_cog_a,
            fit_s=self.fit_s,
            s_mask=getattr(self, "s_mask_", self.s_mask),
        )
        k += self._n_free_c(n_biomarkers)
        k += self._network_param_adjust(self.final_kappa)
        k += self._pulse_param_adjust(self.cluster_f)
        self.bic_n_params_ = k
        self.bic_ = compute_bic(
            self._sse_per_biomarker,
            self._var_per_biomarker_null,
            self.n_obs_,
            k,
        )
        self._store_cvic_empirical(state, flat)

    def _store_cvic_empirical(self, state, flat):
        """Residual σ̂, subtype frequencies, and training β's for held-out CVIC."""
        n_obs_b = np.asarray(flat["obs_mask"], dtype=np.float64).sum(axis=0)
        sse = np.asarray(self._sse_per_biomarker, dtype=np.float64)
        self.sigma_sq_ = np.maximum(sse / np.maximum(n_obs_b, 1.0), 1e-12)
        self.sigma_ = np.sqrt(self.sigma_sq_)
        counts = np.bincount(
            np.asarray(state["assignments"], dtype=int),
            minlength=self.n_subtypes,
        ).astype(np.float64)
        total = float(counts.sum())
        self.subtype_prior_ = counts / total if total > 0 else np.full(self.n_subtypes, np.nan)
        self.log_subtype_prior_ = np.full(self.n_subtypes, -np.inf, dtype=np.float64)
        pos = self.subtype_prior_ > 0
        self.log_subtype_prior_[pos] = np.log(self.subtype_prior_[pos])
        self.beta_train_ = np.asarray(state["current_beta"], dtype=np.float64).copy()
        self.beta_var_ = float(max(np.var(self.beta_train_), 1e-8))
        self.beta_kde_bandwidth_ = silverman_bandwidth(self.beta_train_)
        self._cvic_trajs_, self._cvic_dxdts_ = subtype_trajs_and_dxdt(
            self.cluster_f, self.K, self.t_span, self.final_scalar_K,
            self.final_kappa, ode_method=self.ode_method,
            trajs=self._score_trajectories(), gate=self._gate(),
        )

    def subject_loglik_cvic(self, X: list, n_gh: int = 15) -> np.ndarray:
        """
        Predictive log density of each subject in ``X``, β and z marginalized.

        Uses the training residual σ̂, empirical subtype prior, and KDE of
        training time-shifts stored by ``fit``. Does not mutate ``X``. A
        subject with no observed entries scores 0.

        Returns
        -------
        ndarray, shape (len(X),)
        """
        if not hasattr(self, "sigma_sq_") or not hasattr(self, "cluster_f"):
            raise RuntimeError("fit() must be called before subject_loglik_cvic()")
        if getattr(self, "_cvic_trajs_", None) is None:
            # Loaded models: rebuild from the scoring trajectories, as fit() does.
            self._cvic_trajs_, self._cvic_dxdts_ = subtype_trajs_and_dxdt(
                self.cluster_f, self.K, self.t_span, self.final_scalar_K,
                self.final_kappa, ode_method=self.ode_method,
                trajs=self._score_trajectories(), gate=self._gate(),
            )
        return subject_logliks_cvic(
            X,
            cluster_f=self.cluster_f,
            s=self.final_s,
            c=self._final_c_or_zero(np.ravel(self.final_s).shape[0]),
            scalar_K=self.final_scalar_K,
            kappa=self.final_kappa,
            K=self.K,
            t_span=self.t_span,
            sigma=self.sigma_,
            log_pi=self.log_subtype_prior_,
            beta_train=self.beta_train_,
            kde_bandwidth=self.beta_kde_bandwidth_,
            beta_var=self.beta_var_,
            t_max=self.t_max,
            n_beta_grid=self.n_beta_grid,
            ode_method=self.ode_method,
            n_gh=n_gh,
            cap_beta_by_followup=self.cap_beta_by_followup,
            verbose=self.verbose,
            trajs=getattr(self, "_cvic_trajs_", None),
            dxdts=getattr(self, "_cvic_dxdts_", None),
            gate=self._gate(),
        )

    def score_cvic(self, X: list, n_gh: int = 15) -> float:
        """``-2 * sum of subject_loglik_cvic(X)``. Lower is better."""
        return float(-2.0 * np.sum(self.subject_loglik_cvic(X, n_gh=n_gh)))

    def polish_cluster_f(self, X: list) -> dict:
        """One extra cluster-f step with beta, assignments, kappa, s_t, s and c held.

        Uses the same ``lambda_f`` and the same shifted observations the last
        f-step used. Updates ``cluster_f`` and recomputes BIC / per-biomarker SSE.
        """
        from .optimizer_jax import (
            fit_theta_cluster_all_jax,
            fit_theta_cluster_pulse_jax,
            fit_theta_cluster_pulse_shape_jax,
        )
        from . import jax_core as jc

        if not hasattr(self, "cluster_f"):
            raise RuntimeError("fit() must be called before polish_cluster_f()")
        flat = self._prepare_data(X)
        n_patients = flat["n_patients"]
        packed, meta = jc.pack_data(
            flat["X_obs"],
            flat["obs_weight"],
            flat["dt"],
            flat["ids"],
            flat["cog"],
            n_patients,
            pad_rows=self.jax_pad_rows,
            pad_patients=self.jax_pad_patients,
        )
        c = self._final_c_or_zero(flat["n_biomarkers"])
        if self._uses_shift() and getattr(self, "final_c", None) is not None:
            packed = jc.shift_data(packed, jc.f64(np.asarray(self.final_c, dtype=float)))
            X_obs = flat["X_obs"] - np.asarray(self.final_c, dtype=float)[None, :]
        else:
            X_obs = flat["X_obs"]
        beta = np.asarray(self.beta_history, dtype=float)[:, -1]
        assignments = np.asarray(self.final_assignments, dtype=int)
        F_pre = np.stack([np.ravel(f) for f in self.cluster_f]).astype(float)
        info: dict = {}
        cluster_kwargs = dict(
            cluster_f=self.cluster_f,
            assignments=assignments,
            s=np.asarray(self.final_s, dtype=float),
            scalar_K=float(self.final_scalar_K),
            lambda_f=float(self.lambda_f),
            beta_pred=beta,
            kappa=np.asarray(self.final_kappa, dtype=float),
            strict_tol=self.strict_tol,
            ftol=self.inner_ftol,
            obs_weight=flat["obs_weight"],
            packed=(packed, meta),
            info=info,
            f_mask=getattr(self, "f_mask", None),
        )
        if self._pulse_shape_fitted():
            # Pulse magnitudes, centres and half-widths are polished together, as in the EM.
            new_f, self.pulse_offsets_, self.pulse_log_w_ = fit_theta_cluster_pulse_shape_jax(
                X_obs, flat["dt"], flat["ids"], self.K, self.t_span,
                offsets=self.pulse_offsets_,
                log_w=self.pulse_log_w_,
                **self._pulse_shape_kwargs(None),
                **cluster_kwargs,
            )
            self.pulse_widths_ = self._pulse_widths(self.pulse_log_w_)
        elif self._is_pulse():
            # Pulse magnitudes and centres are polished together, as in the EM.
            new_f, self.pulse_offsets_ = fit_theta_cluster_pulse_jax(
                X_obs, flat["dt"], flat["ids"], self.K, self.t_span,
                offsets=self.pulse_offsets_,
                gate=self._gate(),
                lambda_offset=float(self.lambda_offset),
                offset_bounds=self._pulse_offset_bounds(),
                offset_center=self._pulse_offset_center(),
                **cluster_kwargs,
            )
        else:
            new_f = fit_theta_cluster_all_jax(
                X_obs, flat["dt"], flat["ids"], self.K, self.t_span, gate=self._gate(),
                **cluster_kwargs,
            )
        F_post = np.stack([np.ravel(f) for f in new_f]).astype(float)
        self.cluster_f = new_f
        self.final_f = np.ravel(new_f[0]).copy()
        self._sse_per_biomarker = compute_sse_per_biomarker(
            flat["X_obs"] - c[None, :],
            flat["dt"],
            flat["ids"],
            beta,
            assignments,
            new_f,
            self.final_s,
            self.final_scalar_K,
            self.final_kappa,
            self.K,
            self.t_span,
            ode_method=self.ode_method,
            obs_weight=flat["obs_mask"],
            trajectories=self._score_trajectories(new_f),
        )
        k = count_bic_params(
            self.final_s,
            self.final_kappa,
            self.cluster_f,
            self.n_subtypes,
            self.lambda_cog,
            self.cluster_cog_a,
            fit_s=self.fit_s,
            s_mask=getattr(self, "s_mask_", self.s_mask),
        )
        k += self._n_free_c(flat["n_biomarkers"])
        k += self._network_param_adjust(self.final_kappa)
        k += self._pulse_param_adjust(self.cluster_f)
        self.bic_n_params_ = k
        self.bic_ = compute_bic(
            self._sse_per_biomarker,
            self._var_per_biomarker_null,
            self.n_obs_,
            k,
        )
        sw = self._sqrt_weights(flat["n_biomarkers"])
        if sw is None:
            self.lse_final = float(np.nansum(self._sse_per_biomarker))
        else:
            self.lse_final = float(np.nansum(sw ** 2 * self._sse_per_biomarker))
        n_exact_zero = int(np.sum(F_post == 0.0))
        n_zeroed = int(np.sum((F_pre > 0.0) & (F_post == 0.0)))
        self.f_polish_info_ = dict(
            nit=info.get("nit"),
            message=info.get("message"),
            n_f_exactly_zero=n_exact_zero,
            n_f_zeroed=n_zeroed,
        )
        return dict(F_pre=F_pre, F_post=F_post, info=info, n_f_exactly_zero=n_exact_zero, n_f_zeroed=n_zeroed)

    def _n_free_c(self, n_biomarkers: int) -> int:
        """Number of free intercept entries counted in BIC."""
        if not self.fit_intercept:
            return 0
        bounds = self._resolve_c_bounds(n_biomarkers)
        free = bounds[:, 0] < bounds[:, 1]
        if self.c_mask is not None:
            free &= np.asarray(self.c_mask, dtype=bool)
        return int(free.sum())

    def _bic_n_params(self):
        """Backward-compatible BIC parameter count (same as ``bic_n_params_`` after ``fit``)."""
        if hasattr(self, "bic_n_params_"):
            return int(self.bic_n_params_)
        return count_bic_params(
            self.final_s,
            self.final_kappa,
            self.cluster_f,
            self.n_subtypes,
            self.lambda_cog,
            self.cluster_cog_a,
            fit_s=self.fit_s,
            s_mask=getattr(self, "s_mask_", self.s_mask),
        )

    @staticmethod
    def _reindex_ids(ids_global):
        """Remap patient IDs to contiguous 0..n_unique-1 for cluster θ fit."""
        unique = np.unique(ids_global)
        id_map = {orig: local for local, orig in enumerate(unique)}
        return np.array([id_map[i] for i in ids_global])

    @staticmethod
    def _checkpoint(state):
        """Snapshot mutable EM params (not histories)."""
        return dict(
            s=np.copy(state["current_s"]),
            c=np.copy(state["current_c"]),
            s_clip=(
                None if state.get("current_s_clip") is None
                else np.copy(state["current_s_clip"])
            ),
            kappa=np.asarray(state["current_kappa"], dtype=float).copy(),
            scalar_K=float(state["current_scalar_K"]),
            cluster_f=[np.ravel(fc).copy() for fc in state["cluster_f"]],
            pulse_offsets=(
                None if state.get("pulse_offsets") is None
                else np.copy(state["pulse_offsets"])
            ),
            pulse_log_w=(
                None if state.get("pulse_log_w") is None
                else np.copy(state["pulse_log_w"])
            ),
            beta=np.copy(state["current_beta"]),
            assignments=np.copy(state["assignments"]),
            cog_a=[np.copy(a) for a in state["cluster_cog_a"]],
            cog_b=list(state["cluster_cog_b"]),
        )

    @staticmethod
    def _restore_checkpoint(state, ck):
        state["current_s"] = np.copy(ck["s"])
        state["current_c"] = np.copy(ck["c"])
        if ck.get("s_clip") is not None:
            state["current_s_clip"] = np.copy(ck["s_clip"])
        state["current_kappa"] = np.copy(ck["kappa"])
        state["current_scalar_K"] = ck["scalar_K"]
        state["cluster_f"] = [fc.copy() for fc in ck["cluster_f"]]
        if ck.get("pulse_offsets") is not None:
            state["pulse_offsets"] = np.copy(ck["pulse_offsets"])
        if ck.get("pulse_log_w") is not None:
            state["pulse_log_w"] = np.copy(ck["pulse_log_w"])
        state["current_beta"] = np.copy(ck["beta"])
        state["assignments"] = np.copy(ck["assignments"])
        state["cluster_cog_a"] = [np.copy(a) for a in ck["cog_a"]]
        state["cluster_cog_b"] = list(ck["cog_b"])

    def _register_checkpoint_signal_handler(self):
        """Save latest checkpoint on SIGTERM (e.g. PBS walltime warning)."""
        if not self._checkpoint_path:
            return

        def _on_term(signum, frame):
            del signum, frame
            snap = self._checkpoint_snapshot
            if snap is None:
                return
            st, fl, x_list = snap
            try:
                self._save_fit_checkpoint(st, fl, x_list, fit_complete=False)
            except Exception as exc:
                print(f"Checkpoint on SIGTERM failed: {exc}")

        self._checkpoint_term_handler = _on_term
        signal.signal(signal.SIGTERM, _on_term)

    def _unregister_checkpoint_signal_handler(self):
        if getattr(self, "_checkpoint_term_handler", None) is not None:
            signal.signal(signal.SIGTERM, signal.SIG_DFL)
            self._checkpoint_term_handler = None

    def _save_fit_checkpoint(self, state, flat, X, *, fit_complete: bool):
        """Atomically overwrite ``checkpoint_path`` with warm-startable progress."""
        path = self._checkpoint_path
        if not path:
            return

        self._checkpoint_snapshot = (state, flat, X)
        _h = state["loop_iter"] + 1
        train_ids = np.array([p["id"] for p in X])

        payload = dict(
            fit_complete=fit_complete,
            loop_iter=int(state["loop_iter"]),
            best_lse=float(state["best_lse"]),
            final_lse=float(state["final_lse"]),
            n_subtypes=int(self.n_subtypes),
            train_ids=train_ids,
            train_assignments=np.copy(state["assignments"]),
            cluster_f=np.array(state["cluster_f"], dtype=float),
            pulse_offsets=(
                np.zeros(0) if state.get("pulse_offsets") is None
                else np.copy(state["pulse_offsets"])
            ),
            pulse_log_w=(
                np.zeros(0) if state.get("pulse_log_w") is None
                else np.copy(state["pulse_log_w"])
            ),
            cluster_cog_a=np.array(state["cluster_cog_a"], dtype=float),
            cluster_cog_b=np.array(state["cluster_cog_b"], dtype=float),
            final_s=np.copy(state["current_s"]),
            final_c=np.copy(state["current_c"]),
            final_s_clip=(
                np.zeros(0) if state.get("current_s_clip") is None
                else np.copy(state["current_s_clip"])
            ),
            obs_model=str(getattr(self, "obs_model", "scale")),
            final_kappa=np.copy(state["current_kappa"]),
            final_scalar_K=float(state["current_scalar_K"]),
            beta_history=np.copy(state["beta_hist"][:, :_h]),
            assignment_history=np.copy(state["assign_hist"][:, :_h]),
            lse_history=np.copy(state["lse_hist"][:_h]),
            kappa_history=np.copy(state["kappa_hist"][:, :_h]),
            cog_history=np.copy(state["cog_reg_hist"][:, :, :_h]),
            theta_history=np.copy(state["theta_hist"][:, :_h]),
            iter_times=np.copy(state["iter_time_hist"][1:_h]),
            accepted_solver_stages=np.array(state["solver_hist"][1:_h], dtype=object),
            assign_changes=np.copy(state["assign_change_hist"][1:_h]),
            theta_solver_stages=np.array(self.theta_solver_stages, dtype=object),
            max_iter=int(self.max_iter),
            beta_upper=np.copy(flat["beta_upper"]),
            subtype_counts_history=np.copy(state["subtype_counts_hist"][:, :_h]),
            beta_at_upper_fraction_history=np.copy(state["beta_at_upper_hist"][:_h]),
            estep_beta_moves_history=np.copy(state["estep_moves_hist"][:_h]),
            sigma_sq=np.copy(getattr(self, "sigma_sq_", np.array([]))),
            subtype_prior=np.copy(getattr(self, "subtype_prior_", np.array([]))),
            beta_train=np.copy(state["current_beta"]),
            beta_kde_bandwidth=float(getattr(self, "beta_kde_bandwidth_", np.nan)),
        )

        # np.savez appends ".npz"; use a .tmp stem so the temp file is <path>.tmp.npz
        tmp_base = (path[:-4] + ".tmp") if path.endswith(".npz") else (path + ".tmp")
        tmp_npz = tmp_base + ".npz"
        out_dir = os.path.dirname(path)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        np.savez(tmp_base, **payload)
        os.replace(tmp_npz, path)
        if self.verbose >= 1:
            tag = "complete" if fit_complete else "progress"
            print(
                f"Checkpoint ({tag}): {path}  "
                f"(outer iter {state['loop_iter']}, LSE {state['final_lse']:.6g})"
            )

    def _record_history(self, state, lse, hist_idx):
        state["beta_hist"][:, hist_idx] = state["current_beta"]
        state["assign_hist"][:, hist_idx] = state["assignments"]
        state["theta_hist"][:, hist_idx] = np.concatenate(
            [
                np.ravel(state["cluster_f"][0]),
                state["current_s"],
                [state["current_scalar_K"]],
            ]
        )
        state["kappa_hist"][:, hist_idx] = state["current_kappa"]
        state["c_hist"].append(np.copy(state["current_c"]))
        state["lse_hist"][hist_idx] = lse
        state["subtype_counts_hist"][:, hist_idx] = np.bincount(
            state["assignments"], minlength=self.n_subtypes
        )
        state["beta_at_upper_hist"][hist_idx] = np.mean(
            state["current_beta"] >= state["beta_upper"] - _AT_UPPER_TOL
        )
        state["estep_moves_hist"][hist_idx] = state["estep_beta_moves"]
        state["f_step_nit_hist"][hist_idx] = int(state.get("f_step_nit", -1))
        state["f_step_message_hist"][hist_idx] = str(state.get("f_step_message", ""))
        for z in range(self.n_subtypes):
            state["cog_reg_hist"][z, :, hist_idx] = np.concatenate(
                [state["cluster_cog_a"][z], [state["cluster_cog_b"][z]]]
            )

    def _compute_val_score(self, X, beta, assignments=None, weighted: bool = False):
        """Reconstruction LSE on X. Each patient uses their assigned subtype trajectory.

        ``assignments`` indexes ``cluster_f``. If omitted, the assignments stored by
        the most recent ``transform`` call are used. ``weighted`` applies
        ``biomarker_weights`` to each squared residual.
        """
        if assignments is None:
            assignments = getattr(self, "transform_assignments", None)
        if assignments is None:
            raise ValueError(
                "assignments are required. Pass them explicitly, or call transform() first."
            )
        assignments = np.asarray(assignments, dtype=int)
        beta = np.asarray(beta, dtype=float)
        if len(assignments) != len(X) or len(beta) != len(X):
            raise ValueError(
                f"beta and assignments must have one entry per patient "
                f"(len(X)={len(X)}, len(beta)={len(beta)}, len(assignments)={len(assignments)})"
            )

        X_preds = self._score_trajectories()
        lse = 0.0
        for i, p in enumerate(X):
            z = int(assignments[i])
            if weighted:
                X_obs_i, obs_weight_i = self._split_weighted(p["X_obs"])
            else:
                X_obs_i, obs_weight_i = split_observed(p["X_obs"])
            lse += reconstruction_sse(
                float(beta[i]),
                X_obs_i,
                np.asarray(p["dt"]),
                X_preds[z],
                self.t_span,
                self.final_s,
                obs_weight_i=obs_weight_i,
            )
        return lse
