"""Helpers for 2026_12_08_pulse_recovery.ipynb: simulate pulse-forced subtypes, fit them, compare with the truth.

A parameter set ``p`` is a dict: K (B, B), f and o (Z, B), sigma, kappa (B,), scalar_K, s (B,). The model is the one
in COMIND_transformer, dx/dt = (1 - x)(scalar_K K x + kappa x + f g(t)) with x(0) = 0 and a triweight pulse g of mean 1
over [0, T], centre o and half-width w = T sigma / (1 - sigma). An observation is s x(beta + dt) + noise.
"""
import contextlib
import io
import os
import time
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from COMIND_transformer import jax_core as jc
from COMIND_transformer.model_generator import get_adjacency_matrix
from COMIND_transformer.subtyping_em_transformer import SubtypingEM
from COMIND_transformer.utils import fit_mixedlm_beta_from_clinical, get_subtype_mapping, make_gate_spec

T, STEP = 7.0, 0.02
N_STEPS = int(round(T / STEP))
GRID = np.linspace(0, T, N_STEPS + 1)


def width(sigma):
    return T * sigma / (1 - sigma)


def norm(w):
    """Mean over [0, T] of a triweight bump of half-width w (as COMIND_transformer.utils.pulse_norm, differentiable)."""
    rho = jnp.minimum(1.0, 0.5 * T / w)
    return jnp.where(w <= 0.5 * T, 32 * w / (35 * T), 1 - rho ** 2 + 0.6 * rho ** 4 - rho ** 6 / 7)


def forcing(p, t=GRID):
    """f g(t) of every subtype and region, shape (Z, len(t), B)."""
    w = width(p["sigma"])
    r = (np.asarray(t)[None, :, None] - np.asarray(p["o"])[:, None, :]) / w
    return np.asarray(p["f"])[:, None, :] * np.where(np.abs(r) < 1, (1 - r ** 2) ** 3, 0.0) / float(norm(w))


def solve(p):
    """Trajectories on GRID, shape (Z, n_t, B); differentiable in every entry of p."""
    o = jnp.asarray(p["o"])
    w = width(p["sigma"])
    gate = jc.to_jax_gate(make_gate_spec("pulse", 1.0, np.ones(o.shape[1]), offsets=np.zeros(o.shape), norm=1.0))
    gate = gate._replace(tau=w, norm=norm(w), offsets=o)
    return jc.solve_trajectories(jnp.asarray(p["f"]), jnp.asarray(p["kappa"]), jnp.asarray(p["scalar_K"]),
                                 jnp.asarray(p["K"]), STEP, N_STEPS, gate)


def simulate(p, n_per_subtype=100, beta_range=(0.0, 4.0), n_visits=3, noise=0.1, missing=0.15, seed=75):
    """Patients in the format of ``create_patient_list``: yearly visits, MCAR missing entries, noise not clipped."""
    rng = np.random.default_rng(seed)
    X, (Z, B) = np.asarray(solve(p)), np.asarray(p["f"]).shape
    z = np.repeat(np.arange(Z), n_per_subtype)
    beta = rng.uniform(*beta_range, len(z))
    dt = np.arange(n_visits, dtype=float)
    patients = []
    for i in range(len(z)):
        y = np.stack([p["s"][b] * np.interp(beta[i] + dt, GRID, X[z[i]][:, b]) for b in range(B)], 1)
        y = y + noise * rng.standard_normal(y.shape)
        y[rng.uniform(size=y.shape) < missing] = np.nan
        if np.isnan(y).all():
            y[0, 0] = p["s"][0] * np.interp(beta[i], GRID, X[z[i]][:, 0])
        cog = 3.0 * (beta[i] + dt + rng.normal(0, 1, n_visits)) + 5.0
        patients.append(dict(id=i, X_obs=y, dt=dt.copy(), cog=cog, subtype_true=int(z[i]), beta_true=float(beta[i])))
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        b0, _, _ = fit_mixedlm_beta_from_clinical(ids=np.repeat(np.arange(len(z)), n_visits), dt=np.tile(dt, len(z)),
                                                  cog=np.concatenate([q["cog"] for q in patients]), t_max=T,
                                                  verbose=False, rng=np.random.default_rng(75))
    for q, b in zip(patients, b0):
        q["initial_beta"] = float(b)
    return patients


def random_truth(seed, sigma=0.125):
    """A random 3-region, 3-subtype system: two pulsed regions per subtype, 0 to 2.5 years apart."""
    rng, B = np.random.default_rng(seed), 3
    K = get_adjacency_matrix("random_offdiag", B, np.random.RandomState(seed))
    np.fill_diagonal(K, 0.0)
    f, o, first = np.zeros((3, B)), np.full((3, B), np.nan), rng.permutation(B)
    for k in range(3):
        a = first[k]
        b = rng.choice([j for j in range(B) if j != a])
        o[k, a] = rng.uniform(1.1, 1.8)
        o[k, b] = o[k, a] + rng.uniform(0.0, 2.5)
        f[k, [a, b]] = rng.uniform(0.03, 0.08, 2)
    return dict(K=K, f=f, o=np.where(np.isnan(o), width(sigma), o), sigma=sigma, kappa=rng.uniform(0.1, 0.9, B),
                scalar_K=float(rng.uniform(0.05, 0.35)), s=rng.uniform(0.8, 1.2, B))


# ---- fitting ---------------------------------------------------------------------------------------------------
class PulseEM(SubtypingEM):
    """SubtypingEM with given starting centres (None: the model's own onset start, min(w, T / 2)).

    A single number also moves the centre of the ridge there, so runs from different starts differ in nothing else.
    """
    start_centres = None

    def _pulse_offset_center(self):
        return float(self.start_centres) if np.ndim(self.start_centres) == 0 and self.start_centres is not None else super()._pulse_offset_center()

    def _prepare_data(self, X):
        """Start the patients at their given disease times.

        The model moves every patient within 1 y of the latest starting time 2 y earlier. On this 7-year timeline that
        would move a quarter of the patients (all of them when they are seen within one year of each other).
        """
        flat = super()._prepare_data(X)
        b = np.clip([q["initial_beta"] for q in X], 0.0, flat["beta_upper"])
        flat.update(initial_beta=b, beta_mean=np.mean(b), beta_var=max(np.var(b), 1e-8))
        return flat

    def _initialize_state(self, flat, X):
        state = super()._initialize_state(flat, X)
        if self.start_centres is not None:
            state["pulse_offsets"] = np.broadcast_to(self.start_centres, state["pulse_offsets"].shape).astype(float).copy()
        self.centres_at_start_ = np.array(state["pulse_offsets"], float)
        return state


SETTINGS = dict(t_max=T, step=STEP, backend="jax", transform_backend="jax", gate_kind="pulse", gate_scope="all",
                pulse_start="onset", lambda_offset=1e-3, lambda_f=0.01, lambda_kappa=0.01, lambda_scalar=0.01,
                init="kmeans", n_init=2, max_iter=150, min_iter=20, stop_rel_tol=1e-5, stop_patience=5, inner_ftol=1e-8,
                verbose=0, random_state=75)


def fit(patients, p, sigma=None, start=None, from_truth=False, **kw):
    """Fit Z = 3 subtypes. The fit is given K and the pulse shape (``sigma``, default the true one); ``start`` sets the
    starting centres, ``from_truth`` starts every parameter, subtype and disease time at the truth."""
    a = dict(SETTINGS, n_subtypes=len(p["f"]), K=np.asarray(p["K"]), gate_sigma=float(p["sigma"] if sigma is None else sigma),
             rng=np.random.default_rng(75))
    a.update(kw)
    if from_truth:
        a.update(init="given", n_init=1, initial_f=np.asarray(p["f"]), initial_kappa=np.asarray(p["kappa"]),
                 initial_s=np.asarray(p["s"]), initial_scalar_K=float(p["scalar_K"]),
                 initial_assignments=np.array([q["subtype_true"] for q in patients]))
        patients = [dict(q, initial_beta=q["beta_true"]) for q in patients]
        start = np.asarray(p["o"])
    PulseEM.start_centres = start                  # on the class: SubtypingEM fits copies of the estimator
    em = PulseEM(**a)
    t0 = time.time()
    em.fit(patients)
    em.seconds_ = time.time() - t0
    return em


def fitted(em, K):
    """Fitted parameters as a parameter set (subtypes in fitted order)."""
    return dict(K=K, f=np.stack([np.ravel(f) for f in em.cluster_f]), o=np.asarray(em.pulse_offsets_, float),
                sigma=float(em.gate_sigma), kappa=np.ravel(em.final_kappa).astype(float),
                scalar_K=float(em.final_scalar_K), s=np.ravel(em.final_s).astype(float))


def compare(em, patients, p):
    """Fit vs truth: subtypes matched by overlap, and each subtype's free time shift removed."""
    q = fitted(em, p["K"])
    z = np.array([r["subtype_true"] for r in patients])
    beta, beta_fit = np.array([r["beta_true"] for r in patients]), np.asarray(em.final_beta_, float)
    to_true = get_subtype_mapping(em.final_assignments, z)
    z_fit = to_true[em.final_assignments]
    order = [int(np.where(to_true == k)[0][0]) if np.any(to_true == k) else k for k in range(len(p["f"]))]
    onset = np.where(np.asarray(p["f"]) > 0, p["o"], np.inf).min(1) - width(p["sigma"])
    seen = beta + np.array([r["dt"].max() for r in patients]) > onset[z]        # some visit after the first pulse starts
    shift = np.array([np.median((beta_fit - beta)[(z == k) & (z_fit == k) & seen]) if np.any((z == k) & (z_fit == k) & seen)
                      else np.nan for k in range(len(p["f"]))])
    return dict(q=dict(q, f=q["f"][order], o=q["o"][order] - shift[:, None]), shift=shift, z_fit=z_fit, seen=seen,
                beta=beta, beta_fit=beta_fit - shift[z_fit], ari=float(adjusted_rand_score(z, z_fit)),
                sse=float(em.lse_final), n_iter=int(em.n_iter_), stop=str(em.stop_reason_), sec=float(em.seconds_))


def sse_at(p, patients, beta=None):
    """Sum of squared errors of the data at parameters p (true subtypes; true disease times unless beta is given)."""
    X, tot = np.asarray(solve(p)), 0.0
    for i, r in enumerate(patients):
        t = (r["beta_true"] if beta is None else beta[i]) + r["dt"]
        pred = np.stack([p["s"][b] * np.interp(t, GRID, X[r["subtype_true"]][:, b]) for b in range(X.shape[2])], 1)
        tot += np.nansum((r["X_obs"] - pred) ** 2)
    return float(tot)


def run_job(job):
    """Simulate, fit and compare. ``job``: p, sim (simulate arguments), fit (fit arguments), fold = (i, n) to hold out 1/n."""
    warnings.filterwarnings("ignore")
    patients = simulate(job["p"], **job.get("sim", {}))
    train, test = patients, []
    if job.get("fold"):
        i, n = job["fold"]
        test = [q for j, q in enumerate(patients) if j % n == i]
        train = [q for j, q in enumerate(patients) if j % n != i]
    em = fit(train, job["p"], **job.get("fit", {}))
    r = compare(em, train, job["p"])
    r.update(start=em.centres_at_start_, lse_history=np.asarray(em.lse_history, float), sse_truth=sse_at(job["p"], train),
             cvic=float(-2 * np.sum(em.subject_loglik_cvic(test))) if test else np.nan)
    return r


def run_jobs(jobs, n_jobs):
    """{name: result} for {name: job}, in parallel processes of one thread each."""
    from joblib import Parallel, delayed
    out = Parallel(n_jobs=n_jobs, verbose=5)(delayed(run_job)(j) for j in jobs.values())
    return dict(zip(jobs, out))


# ---- what the data can tell at best ----------------------------------------------------------------------------
def best_possible_sd(p, patients, noise=0.1, sigma_free=True):
    """Smallest standard errors these data allow (Cramer-Rao bound, at the truth).

    All parameters and every subject's disease time are unknown; subtypes are known. Centres are measured relative to
    the subtype's subjects, because shifting all centres and disease times of a subtype together changes nothing.
    Returns a table with one row per parameter: true value and standard error (inf = not determined by the data).
    """
    f, o = np.asarray(p["f"], float), np.asarray(p["o"], float)
    Z, B = f.shape
    act = f > 0
    names = ([("f", k, b) for k in range(Z) for b in range(B)] + [("centre", k, b) for k in range(Z) for b in range(B) if act[k, b]]
             + [("kappa", -1, b) for b in range(B)] + [("scalar_K", -1, -1)] + [("s", -1, b) for b in range(B)]
             + ([("sigma", -1, -1)] if sigma_free else []))
    idx_o = np.array([(k, b) for n, k, b in names if n == "centre"])
    x0 = np.concatenate([f.ravel(), o[act], p["kappa"], [p["scalar_K"]], p["s"], [p["sigma"]] if sigma_free else []])

    def curves(v):
        n = Z * B
        m = n + len(idx_o)
        O = jnp.asarray(o).at[idx_o[:, 0], idx_o[:, 1]].set(v[n:m])
        q = dict(K=p["K"], f=v[:n].reshape(Z, B), o=O, kappa=v[m:m + B], scalar_K=v[m + B],
                 sigma=v[-1] if sigma_free else p["sigma"])
        return v[m + B + 1:m + 2 * B + 1] * solve(q)

    Y, J = np.asarray(curves(jnp.asarray(x0))), np.asarray(jax.jacfwd(curves)(jnp.asarray(x0)))   # (Z,T,B), (Z,T,B,P)
    dY = np.gradient(Y, STEP, axis=1)
    P, N = len(x0), len(patients)
    I = np.zeros((P + N, P + N))
    for i, r in enumerate(patients):
        k, u = r["subtype_true"], (r["beta_true"] + r["dt"]) / STEP
        j, b = np.nonzero(np.isfinite(r["X_obs"]))
        i0 = np.minimum(u[j].astype(int), N_STEPS - 1)
        a = (u[j] - i0)[:, None]
        Jt = (1 - a) * J[k, i0, b] + a * J[k, i0 + 1, b]
        Jb = (1 - a[:, 0]) * dY[k, i0, b] + a[:, 0] * dY[k, i0 + 1, b]
        I[:P, :P] += Jt.T @ Jt
        I[:P, P + i] = I[P + i, :P] = Jt.T @ Jb
        I[P + i, P + i] = Jb @ Jb
    I /= noise ** 2
    z = np.array([r["subtype_true"] for r in patients])
    info = np.diag(I)[P:] > 1e-3 * np.median(np.diag(I)[P:])           # subjects whose disease time the data bear on
    keep = np.concatenate([np.ones(P, bool), info])
    I = I[np.ix_(keep, keep)]
    zi, pos = z[info], np.arange(P, len(I))
    A = np.zeros((P, len(I)))                              # what is reported: centres minus their subjects' mean disease time
    A[np.arange(P), np.arange(P)] = 1.0
    for c, (n, k, b) in enumerate(names):
        if n == "centre":
            A[c, pos[zi == k]] = -1.0 / np.sum(zi == k)
    diag = np.diag(I)
    scale = 1 / np.sqrt(np.where(diag > 1e-12 * diag.max(), diag, np.inf))       # 0: no effect on any observation
    lam, U = np.linalg.eigh(I * scale[:, None] * scale)
    W = (A * scale) @ U
    free = lam < 1e-8 * lam[-1]                             # directions the data say nothing about (one is the time shift)
    sd = np.sqrt(np.sum(W[:, ~free] ** 2 / lam[~free], axis=1))
    sd[(np.sum(W[:, free] ** 2, axis=1) > 1e-6 * np.sum(W ** 2, axis=1)) | (scale[:P] == 0)] = np.inf
    return pd.DataFrame([dict(parameter=n, subtype=k, region=b, true=v, sd=e) for (n, k, b), v, e in zip(names, x0, sd)])
