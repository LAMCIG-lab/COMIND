# ENIGMA-PD, 8 sites: arm WNJ with the Gaussian process sampler

**Status: finished on LONI, 2026-12-18 02:28** (submitted 2026-12-17 16:10 with `launch.sh`; job IDs in `jobs_chain.txt`: workers 131078 / 131080 /
131082 / 131084 / 131086 for Z = 5 / 4 / 3 / 2 / 1, rescore 131079 - 131087, select_z 131088, notebook 131089). All 53
worker tasks started at once. Env `comind-optuna` = clone of `comind` (torch 2.13.0+cpu already there); note that
`import torch` before `optuna` fails in both envs (system libstdc++ loaded first), the workers import optuna first.
Set up on LONI from `../2026_12_17_ENIGMAPD_W_gp` (the run guide: read its NOTES
for the steps, memory and what to report). Dan chose the 8-site data of the latest LONI runs instead of the guide's 5 sites.

## Differences from the 5-site guide

Model, search space, estimator settings, 100 trials per Z, Z = 1 - 5 and alpha 0.005: unchanged. Only the data differ:

| | guide (5 sites) | here (8 sites) |
|---|---|---|
| data | `$COMIND_DATA/enigma_pd` (live link to the DPMoSt folder; Oxford re-saved 2026-12-08) | `$COMIND_DATA/enigma_pd_frozen_2026_12_08` (read-only, `SHA256SUMS`) |
| sites | PPMI PD, PPMI prodromal, Singapore, Stanford, Oxford | + Christchurch, Graz (train), Stellenbosch (val) |
| clinical scores > 3 months from an MRI | MRI time + gap (the wrong side) | their own date, MRI time - gap (`clinical_timing: by_date`) |
| subjects | 628 train / 193 val at 11-19 | 891 train / 207 val (193 PPMI + 14 Stellenbosch) |

The PPMI val half is the same 193 subjects in both. Same data, split and folds as
`2026_12_08_ENIGMAPD_zsym_cvic_s1to4_8sites_narrow` and `2026_12_12_..._8sites_jsd` (constant forcing, W0; both on LONI,
configs and notes on branch `optuna_grid`), so WNJ pairs per subject with them. CVIC is not comparable with the 5-site runs.

Code: the 8-site loader options (`extra_val_sites`, `clinical_timing`, sites lacking columns, `cv_n_init`) came from
`optuna_grid` (commit 6898487). `cv_n_init` is left at 1 here (the guide's setting; 12-08 / 12-12 used 2).

## Loss cap: 1.0

No pulse run exists on these 8 sites. `search_status.py` (largest "95% below" over Z; best losses):

| run | data | search | 95% below, max over Z | best loss per Z |
|---|---|---|---|---|
| 2026_12_07 8sites_Kcenter W0 | 8 sites | wide (lambda_f 1e-2 - 1e6) | 0.873 (Z = 1) | 0.737 - 0.814 |
| 2026_12_12 8sites_jsd W0 | 8 sites | narrow | 0.780 | 0.736 - 0.811 |
| 2026_11_19 nohypo W0 | 5 sites | wide | 0.844 | 0.747 - 0.816 |
| 2026_12_03 ENIGMAPD_pulse P | 5 sites | wide, pulse | 0.957 (Z = 5) | 0.748 - 0.812 |

Losses are on the same scale on 5 and 8 sites; the pulse widens the bad tail. 1.0 is above every best loss, and 1 - 4% of
the trials of the two wide references lay above it. WNJ fixes lambda_kappa / lambda_scalar / lambda_offset, unlike those
runs: check "at cap" in `search_status.py` once the first ~20 trials per Z are done (tell Dan if it is over a third).

## Checks on LONI (2026-12-17)

- Dry run: 891 train / 207 val, per-site counts and visit counts as the 12-12 run; train and val subject IDs equal, in
  order, those of 12-12 trial files (so the CV folds match).
- Smoke (max_iter 3, n_init 1) under `ulimit -v 12 GB` on c2001: Z = 2 6 min, peak virtual 10.54 GB (resident 0.88 GB);
  Z = 5 6 min, 10.56 GB (0.85 GB). Z = 5 loss 1.509 was passed to the sampler as 1.0 (cap works).
- Tests: `test_enigma_pd_loader`, `test_experiment_runner`, `test_sampler_option` pass (GP test included: `comind` already
  has torch 2.13.0+cpu; optuna 5.0.0 here, 4.9.0 on orpheus).
- The GP workers activate conda env `comind-optuna` (`submit_arms.py`); it must exist before `launch.sh`.

## Chain

`launch.sh` (not in git): workers (6 10 10 12 15 for Z = 1 - 5; the guide's 3 6 10 12 15 raised at Z = 1, 2 for time) ->
fresh-fold rescore per Z -> select_z -> `figures/postrun.sge` (notebook `analyze_results_WNJ.ipynb`, PNGs in
`figures/notebook/`). Job IDs: `jobs_chain.txt`.

## Commands (LONI, from this checkout)

    export PYTHONPATH=$PWD COMIND_DATA=/ifs/loni/faculty/thompson/four_d/dsemchin/data
    export X=experiments/2026_12_17_ENIGMAPD_8sites_W_gp
    python scripts/run_experiment.py $X/config.yaml --arm WNJ --dry-run       # expect 891 train, 207 val
    python scripts/run_experiment.py $X/config.yaml --arm WNJ --n-subtypes 2 --smoke
    python scripts/submit_arms.py $X/config.yaml --scheduler sge --n-subtypes 1 2 3 4 5 --workers 3 6 10 12 15
    python scripts/search_status.py $X

Then steps 7 - 8 of the guide with `$X`, arm WNJ. Notebook: `build_analysis_notebook.py ENIGMAPD WNJ
2026_12_17_ENIGMAPD_8sites_W_gp` (no `--compare`: the 8-site W0 runs are in the `comind` checkout, not here).

## Results

(to fill in)
