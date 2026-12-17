# ENIGMA-PD: time-localized (pulse) forcing, arm P — run guide

Hand-off for a Claude Code session that will launch this on LONI (SGE). Read `CLAUDE.md` at the repo root
first (setup, conventions). Branch: `gated_f`. Config: `config.yaml` in this folder.

**Status (2026-12-03): ready to submit (pull `gated_f` first: it needs the `pulse_start` option). Not yet run.**

## Experiment

- **Data, cohort, split, seed:** copied from `2026_11_19_ENIGMAPD_zsym_cvic_s1to4_ppmistrat_nohypo`: sites
  ppmi_pd, ppmi_prodromal, singapore, stanford, oxford; 82 DK regions + clinical; Hyposmia excluded before the
  split; PPMI PD + prodromal split 50 / 50 stratified on final NSD stage x subgroup. Train 628, val 193 at the
  11-19 dry run. Seed 75 and the same CV folds, so P pairs with that run's W0 (constant forcing).
- **Model:** `dx/dt = (1 - x)(s K x + kappa x + f g(t))` with the pulse

      f_zb g_zb(t) = f_zb * phi((t - o_zb) / w) / m(w),   phi(r) = (1 - r^2)^3 on |r| < 1, else 0
      w = T sigma / (1 - sigma),  T = t_max = 40,  m(w) = mean of phi over a T-window

  so f_zb is the mean forcing rate over a T-window. sigma -> 1 gives constant forcing (W0's model), sigma -> 0 a
  narrow seeding pulse at o_zb. Centres o_zb (one per subtype and node) are fitted with f in the cluster step,
  with ridge `0.5 * lambda_offset * sum((o - o_0)^2)`, o_0 = min(w, 20) (`pulse_start: onset`), and bounds
  0 to 40 y. `gate_scope: all`: clinical scores are pulsed
  like regions. kappa free per region on every node.
- **Observation model and solver:** zsym, s fitted in [1, 4]; JAX RK4 (fit, transform and scoring), step
  0.05 y on t in [0, 40]; gradients by reverse-mode autodiff.

## Initial conditions

- **x(0) = 0** in every node (as in the professor's note; growth starts only through f).
- **f:** the ungated dense k-means init, 2 restarts: restart 0 = data-driven f (0.002 - 0.03 per node, from
  k-means on the imaging patterns), restart 1 = small random f (0.005 - 0.02). No sparse seeds (`n_seeds` /
  `seed_dose` are for exp / step gates only). The restart with the lower penalized objective is kept.
- **Pulse centres o_zb = min(w, 20)** for every subtype and node (`pulse_start: onset`): a pulse with w <= 20 y
  lies wholly on the timeline, so the forcing is 0 at t = 0, peaks at t = w and is 0 again from t = 2w; a wider
  one is centred on the timeline (constant forcing as w grows). (The ADNI / PPMI
  pulse runs used the default `pulse_start: peak`: centres at 0, forcing at its maximum at t = 0, with half of
  each pulse cut off before the timeline.)
- **kappa = 0** at the start (both restarts).
- **scalar_K** starts at min(scalar_K_center, init_scalar_k_cap); both are Optuna dimensions (below).
- **sigma** comes from Optuna; initial subject stages come from the patient dicts (`initial_beta`).

## Optuna setup

TPE, 200 trials per Z, Z = 1..5 (one study per Z, journal in `P/k<Z>/journal.log`), first 15 trials random.
Objective: `cv_lse` (3-fold CV loss on the training set); `cvic: true` stores per-subject held-out log
densities for the fresh-fold CVIC rescoring. `polish_f: true`.

| Searched (log scale) | Range | Role |
|---|---|---|
| `lambda_f` | 0.01 - 1e6 | penalty on forcing size, `lambda_f * sum(f)` |
| `lambda_kappa` | 0.01 - 1e4 | penalty on per-region kappa |
| `lambda_scalar` | 0.01 - 1e3 | pulls log(scalar_K) toward log(scalar_K_center) |
| `scalar_K_center` | 0.15 - 0.4 | centre of that penalty (fixed 0.25 in all earlier runs) |
| `init_scalar_k_cap` | 0.02 - 0.25 | starting scalar_K = min(scalar_K_center, cap) (W0 fixed 0.02; ADNI / PPMI P used 0.25) |
| `gate_sigma` | 0.01 - 0.95 | pulse width: w = 0.40 y .. 760 y (effectively constant) |

Fixed: `lambda_offset` 1.0 (ridge centred on o = w), `pulse_start` onset, centre bounds +-40, `gate_scope` all, `lambda_jsd` / `lambda_cog` / `lambda_beta` /
`lambda_c` 0, s in [1, 4], step 0.05, t_max 40, EM 25 - 80 iterations (stop at rel. change < 1e-4 for 5
iterations), inner L-BFGS ftol 1e-7, n_init 2, seed 75.

## Running on LONI (SGE)

    git fetch && git checkout gated_f && git pull
    export COMIND_DATA=/ifs/loni/faculty/thompson/four_d/dsemchin/data
    python scripts/run_experiment.py experiments/2026_12_03_ENIGMAPD_pulse/config.yaml --arm P --dry-run
    python scripts/run_experiment.py experiments/2026_12_03_ENIGMAPD_pulse/config.yaml --arm P --n-subtypes 2 --smoke
    python scripts/submit_arms.py experiments/2026_12_03_ENIGMAPD_pulse/config.yaml --scheduler sge \
        --n-subtypes 1 2 3 4 5 --workers 6 12 20 28 30
    # after every study has 200 complete trials:
    python scripts/rescore_cvic.py experiments/2026_12_03_ENIGMAPD_pulse --scheduler sge --arm P --n-subtypes 1 2 3 4 5
    python scripts/select_z.py experiments/2026_12_03_ENIGMAPD_pulse --arms P
    python scripts/build_analysis_notebook.py ENIGMAPD P 2026_12_03_ENIGMAPD_pulse

Use the `comind` conda env's python (the job script sources `/usr/local/bin/.anaconda3-bashrc`).

Check before submitting:
- `scripts/submit.sge`: queue `compute.q`, `h_vmem=6G` (virtual memory; JAX reserves a lot; earlier ENIGMA-PD W0
  runs fit in it, but the pulse adds Z x B centres; check `qacct -j <id> | grep maxvmem` on the smoke or first
  tasks), `h_rt=24:00:00`. `worker_hours: 23.5` stops workers cleanly before h_rt; a study not done in 24 h
  needs the same `submit_arms.py` line again for that Z (new workers rejoin the journal and stop at 200).
- Worker counts 6 12 20 28 30 match the earlier ENIGMA-PD runs. Do not use hundreds of workers per study: with
  200 trials, TPE then samples almost every trial before earlier ones finish (close to random search).
- The 11-19 run used a launch chain (`launch.sh`: workers -> rescore -> select_z -> `figures/postrun.sge`) kept
  in that experiment folder on LONI, not in git; it can be adapted (arm W0 -> P, this folder).
- Do not edit `COMIND_transformer/` while workers run (they import the working tree; each study saves
  `uncommitted.patch`).

## Pulse centres: why `pulse_start: onset` (resolved 2026-12-03)

In the ADNI / PPMI pulse runs (default `pulse_start: peak`, centres start at 0) the fitted centres stayed within
about 0 - 2 y of 0 (best ADNI Z=3 trial: all 0.0). Test on that trial (one cluster step, everything else held):
- the production solve stops after 35 L-BFGS iterations on its relative-improvement rule (ftol 1e-7 of a loss of
  ~1.6e5); the centres' gradient is small (1 - 10 per year), so the data barely pin the timing;
- forced to continue (ftol 1e-14, 5000 iterations) the centres drift later (median +1.1 y, max 2.6 y, toward
  o = w = 3.1 y) while the data fit gets slightly worse (SSE +39): the gain is a lower f penalty, because with
  o = 0 half of each pulse lies before t = 0 and is wasted, so f has to be about twice as large;
- rescaling f and the centres for the optimizer changed nothing.

So the stopping rule works as intended; the start at 0 was the problem (a truncated pulse and a ridge pulling
toward it). `pulse_start: onset` starts every centre at o = min(w, t_max / 2) and centres the ridge there, so the pulse
lies wholly on the timeline and moving a centre changes only the timing, not the share of the pulse that counts.

**Correction (2026-12-08):** the start was only part of it. On simulated ADNI data whose centres the data do determine,
this optimizer moves them only 0.5-0.8 y (median) from either start, even with almost no ridge, and at the finished ADNI Z = 3
settings the onset start scored worse than the start at 0 (CVIC +1878, SE 311): `../2026_12_08_pulse_recovery/NOTES.md`.

## Results

(to fill in)
