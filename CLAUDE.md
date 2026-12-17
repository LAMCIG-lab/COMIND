# COMIND: notes for Claude Code sessions

COMIND fits disease-progression subtypes with an EM model whose trajectories solve a network ODE,
`dx/dt = (1 - x)(s K x + kappa x + f g(t))`, one forcing vector f per subtype. Code lives in
`COMIND_transformer/`; experiments are driven by YAML configs in `experiments/<date>_<name>/`.

## Setup

- `pip install -e .` into a conda env named `comind`; job scripts activate it. Run scripts with
  that env's python, never the system one (it lacks optuna / jax).
- Data is not in git (DUA). Set `COMIND_DATA` to the data root; configs expand `$COMIND_DATA`.
  Never commit subject-level data, results, journals, logs or notebooks; `.gitignore` tracks only
  each experiment folder's `config.yaml` and `NOTES.md` (`tests/test_repo_privacy.py` checks).

## Running an experiment

Each config defines arms (hyperparameter search spaces); one Optuna study per (arm, Z), stored as
a journal in `<experiment>/<arm>/k<Z>/`. Workers join a study and stop at `n_trials`.

    python scripts/run_experiment.py <config> --arm P --n-subtypes 2 --smoke      # 1 short trial first
    python scripts/submit_arms.py <config> --n-subtypes 1 2 3 4 5 --workers 3 8 10 11 13
    python scripts/rescore_cvic.py experiments/<dated> --arm P --n-subtypes 1 2 3 4 5  # after studies finish
    python scripts/select_z.py experiments/<dated> --arms P
    python scripts/build_analysis_notebook.py ADNI|PPMI_POOLED <arm> <experiment> [--compare <other experiment>]

- Schedulers: `--scheduler pbs` (default, `scripts/submit.pbs`, orpheus: Torque + Maui) or
  `--scheduler sge` (`scripts/submit.sge`, LONI: `compute.q`, h_vmem 6G, h_rt 24h). On a new
  cluster, check the queue, memory and runtime limits in the job script before submitting.
- Fit time grows about linearly with Z (Z=5 is ~8x Z=1), so give larger Z more workers. Keep the
  worker counts of the runs you compare against (3 8 10 11 13 ADNI, 2 6 7 8 10 PPMI for the gate
  runs): many more parallel workers than that turn the TPE search close to random.
- More workers can join a running study by submitting the same config / arm / Z again.
  `scripts/requeue_failed.py` re-enqueues FAIL trials.
- Workers import `COMIND_transformer` from the working tree (`COMIND_ROOT`), so do not edit it
  while jobs run; each study saves `uncommitted.patch` for provenance.
- Shared clusters: ask before filling every node; `submit_arms.py --hosts` pins arrays to nodes
  (PBS).

## Conventions

- Compare fits and choose Z by held-out CVIC: fresh-fold rescoring plus the ordered Tukey test
  (`select_z.py`), paired per-subject differences between arms run on the same data, seed and
  folds. BIC is not used.
- JAX RK4 everywhere: fit, transform and scoring (`backend: jax`, `transform_backend: jax`).
  Gradients are reverse-mode autodiff through the RK4 solve; `tests/test_pulse.py` checks them
  against forward sensitivity equations.

## Gated / pulse forcing (branch gated_f)

`gate_kind` sets g(t): `None` (constant f), `"exp"`, `"step"` or `"pulse"`.

- Pulse (current model): `f_zb phi((t - o_zb) / w) / m(w)`, triweight phi, w = T sigma /
  (1 - sigma) with T = t_max. `gate_sigma` is an Optuna dimension (log, 0.01-0.95); centres
  `o_zb` (`pulse_offsets_`) are fitted with f (ridge `lambda_offset`; bounds +-t_max with
  `pulse_start: peak`, 0 to t_max with `onset`).
- Use `gate_scope: all` (clinical scores gated like imaging regions) and keep kappa free per
  region on every node (default kappa_mode, `lambda_kappa` searched). No kappa = 0 arms unless
  asked.
- Pulse fits start from the ungated (dense) init. `pulse_start` sets where the centres start and
  where the `lambda_offset` ridge pulls them: `peak` (default, used by the 2026_12_03 ADNI / PPMI
  runs) = 0, so half of each pulse lies before t = 0; `onset` = min(w, t_max / 2), so a pulse up to
  w = t_max / 2 lies wholly on the timeline with g(0) = 0 and a wider one is centred on it. Use
  `onset` for new runs (why: the ENIGMA-PD pulse NOTES). The gradient step moves the centres less
  than about 1 y from their start either way (`experiments/2026_12_08_pulse_recovery/NOTES.md`).
  The sparse seed init (`n_seeds`, `seed_dose`) applies only to exp / step gates (arms A / B of
  2026_12_01).
- Reference experiments: `experiments/2026_12_01_*_gate_params` (G0 ungated, G1, A, B) and
  `experiments/2026_12_03_*_pulse` (arm P); each NOTES.md has the design and notebook command.
  `experiments/2026_12_03_ENIGMAPD_pulse` (arm P, onset start) is the template for a new dataset:
  copy that dataset's latest config and add the pulse keys and search dimensions.

## Tests

    python -m pytest tests -q

`tests/test_repo_privacy.py::test_no_new_data_files_tracked` fails on `scripts/brain_views.npz`
(committed 2026-11-05); that failure predates the gating work.
