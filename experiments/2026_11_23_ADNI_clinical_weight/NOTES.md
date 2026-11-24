# 2026_11_23 ADNI: clinical weight x t_max x obs model, Z = 1-5

ADNI twin of ../2026_11_23_PPMI_clinical_weight, so the same choices can be judged on both
data sets. Everything as 2026_11_04_ADNI_zsym_cvic W0 (data, CN A+ in the main split, seed,
folds, estimator settings, search space lambda_f / lambda_kappa / lambda_scalar, lambda_jsd 0);
30 trials, 10 startup, 2 restarts.

Grid:
- obs_model: zsym, scale
- clinical_weight_share: W0 (equal), W25 (13.7 on each of MOCA, ADAS13), W50 (41)
- t_max: 30, 40, 60 (cap_beta_by_followup off, as in the references)
- Z = 1-5

Reused, not rerun: zsym W0 t_max 40 = 2026_11_04_ADNI_zsym_cvic/W0 (80 trials per Z);
scale W0 t_max 40 Z = 4 = 2026_11_19_ADNI_scale/W0/k4 (29 trials). The partial
2026_11_04 W50 study (6-20 trials per Z) is not used: zsym_W50 here replaces it.
Arms: {obs}_W25 / {obs}_W50 / scale_W0 (t_max 40) and {obs}_W{0,25,50}_t{30,60}.
Queued 2026-11-23 15:01 (jobs 24700-24783, jobs.txt), Z = 2-4 first, behind the PPMI grid.
Estimated ~1,100 CPU-hours; expected done around 3-6 am 2026-11-24.

Read out: held-out stage agreement (ADNI external checks), slope of disease time on years to
dementia conversion and the age checks (../2026_11_23_ADNI_age_checks/age_checks_adni.py),
beta at the bounds, unweighted val_lse, imaging / clinical MSE, cv_cvic, f exact zeros,
scalar_K, and the per-Z paired dCVIC.

## Results (2026-11-24; all 84 studies complete, no failed jobs; `summarize.py`, `--z-steps`)

Stage checks are on the training fit of the best-CVIC trial: the slope of beta on years to
dementia conversion (expect -1), and rho with DX_bl. MOCA and ADAS13 are fitted, so at high
weight rho with DX / CDR-SB is partly circular. Conversion is the cleaner check.

Z = 3 (slope +- SE / rho DX_bl / r(beta, subject-mean z) / unweighted CVIC / imaging MSE / clinical MSE):

| | t30 | t40 | t60 |
|---|---|---|---|
| zsym W0 | -0.93+-0.12 / 0.59 / 0.89 / 456,975 / 0.954 / 0.93 | -1.13+-0.16 / 0.54 / 0.96 / 455,039 / 0.948 / 0.94 | -1.29+-0.20 / 0.53 / 0.94 / 454,549 / 0.943 / 0.93 |
| zsym W25 | -1.09+-0.09 / 0.74 / 0.72 / 458,839 / 1.024 / 0.43 | -1.18+-0.11 / 0.73 / 0.76 / 457,959 / 1.018 / 0.42 | -1.19+-0.11 / 0.72 / 0.75 / 457,835 / 1.015 / 0.43 |
| zsym W50 | -1.10+-0.09 / 0.74 / 0.71 / 460,543 / 1.041 / 0.40 | -1.14+-0.09 / 0.74 / 0.71 / 459,856 / 1.038 / 0.39 | -1.16+-0.10 / 0.72 / 0.70 / 459,782 / 1.040 / 0.39 |
| scale W0 | -1.00+-0.16 / 0.59 / 0.61 / 464,340 / 1.003 / 1.11 | -1.01+-0.17 / 0.58 / 0.60 / 464,084 / 1.001 / 1.10 | -1.08+-0.18 / 0.58 / 0.65 / 464,171 / 1.002 / 1.09 |
| scale W25 | -1.03+-0.17 / 0.35 / 0.70 / 465,133 / 1.043 / 0.78 | -1.22+-0.23 / 0.33 / 0.86 / 465,330 / 1.036 / 0.81 | -1.15+-0.16 / 0.50 / 0.76 / 465,339 / 1.046 / 0.77 |
| scale W50 | -0.87+-0.19 / 0.27 / 0.59 / 466,015 / 1.064 / 0.72 | -0.92+-0.12 / 0.55 / 0.70 / 466,422 / 1.072 / 0.72 | -1.00+-0.14 / 0.57 / 0.69 / 466,541 / 1.070 / 0.73 |

- zsym W25 is the sweet spot:
  - rho with DX rises from 0.54-0.59 to 0.72-0.74 at every Z and t_max, and the conversion slope
    stays at -1.1 to -1.2 with the SE down to 0.09-0.11.
  - r with subject-mean z falls from 0.96 to ~0.76, so disease time is less the global imaging level.
  - Cost: +2,900 unweighted CVIC (0.6%), imaging MSE +7%, and clinical MSE halves.
  - W50 adds nothing over W25 and costs a further ~1,900.
- Scale with clinical weight is unstable. At Z = 3 and 5 rho drops to 0.24-0.35 in several cells,
  the slope flattens (-0.6 to -0.9 at W50, Z >= 3), and 12-30% of subjects sit at beta = 0.
- t_max:
  - zsym: CVIC improves slightly with t_max (W0 Z = 3: 456,975 / 455,039 / 454,549), and the share
    at t_max is <= 3% everywhere. t60 stretches the clock at W0 (slope -1.29 to -1.37); with
    clinical weight it holds (-1.16 to -1.22).
  - scale: t_max is irrelevant (+-250 CVIC, ~0% at t_max).
- Z-steps: every step up to Z = 5 is significant (-600 to -2,400, 2.5-6 SE). The exceptions are
  zsym W0 t40 / t60 4->5 (-462 +- 399, -449 +- 394). CVIC does not stop at Z <= 4 on ADNI, so the
  choice of Z has to rest on stability (seed ARI 0.91 / 0.57 / 0.41 at Z = 2 / 3 / 4) and the prior.
