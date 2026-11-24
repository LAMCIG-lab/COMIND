# 2026_11_23 PPMI pooled: clinical weight x t_max x obs model, Z = 1-5

Why: on PPMI imaging, disease time is the subject's global imaging level, not disease stage
(../2026_11_23_PPMI_age_checks/NOTES.md: Spearman with NSD ~0, PD not later than prodromal,
r with subject-mean z 0.5-0.7, 7-13% piled at t_max = 40). Question: does a larger clinical
weight tie disease time to stage, and does t_max change anything?

Grid (everything else as 2026_11_17_PPMI_pooled_cvic: data, hyposmia hold-out, split, folds,
seed, estimator settings, search space incl. lambda_jsd; 30 trials, 10 startup, 2 restarts):
- obs_model: zsym, scale
- clinical_weight_share: W0 (equal, clinical ~3.5% of the loss), W25 (9.1 per clinical
  biomarker), W50 (27.3)
- t_max: 30, 40, 60 (cap_beta_by_followup off, as in the references)
- Z = 1-5
W0 at t_max 40 = the 100-trial reference studies (2026_11_17 zsym, 2026_11_19 scale).
Arms here: {obs}_W25 / {obs}_W50 (t_max 40) and {obs}_W{0,25,50}_t{30,60}.
Queued 2026-11-23 13:39-14:05 (jobs 24620-24699, jobs.txt), Z = 2-4 first.

Read out (summarize.py; summarize.py --z-steps for the per-Z paired dCVIC):
- held-out Spearman of disease time with NSD (Not NSD = 0) and H&Y, PD vs prodromal AUC
- beta_near_tmax_frac, unweighted val_lse, imaging / clinical MSE, cv_cvic (unweighted, so
  comparable across the grid), f exact zeros, scalar_K
- then ../2026_11_23_PPMI_age_checks/age_checks.py --fits ... on the chosen cells

W0 t_max 40 baseline (held-out): rho(beta, NSD0) -0.23 to -0.34 for Z = 1-3 (both obs models),
PD vs prodromal AUC 0.34-0.44 (PD placed earlier), clinical MSE ~1.4-1.6.

## Results (2026-11-24; all 80 studies complete, no failed jobs)

Caveat: the PPMI clinical biomarkers are MoCA, TD_mean and PIGD_mean. H&Y, PD vs prodromal and
NSD stage >= 3 are defined from motor signs, so with a large clinical weight, stage agreement is
partly fitting those same signs. The one anchor that is not fitted, age at PD diagnosis, has no
power: 95% of PD subjects are within 4.9 years of diagnosis at baseline.

Held-out stage agreement, Z = 3 (rho NSD0 / rho H&Y / PD-vs-prodromal AUC):

| | t30 | t40 | t60 |
|---|---|---|---|
| zsym W0 | -0.31 / -0.17 / 0.36 | -0.33 / -0.18 / 0.34 | -0.35 / -0.18 / 0.36 |
| zsym W25 | -0.09 / +0.05 / 0.50 | -0.01 / +0.12 / 0.54 | -0.09 / +0.07 / 0.51 |
| zsym W50 | +0.12 / +0.23 / 0.64 | +0.25 / +0.35 / 0.70 | +0.03 / +0.23 / 0.62 |
| scale W0 | -0.32 / -0.16 / 0.39 | -0.30 / -0.14 / 0.40 | -0.30 / -0.14 / 0.40 |
| scale W25 | +0.22 / +0.40 / 0.70 | +0.15 / +0.32 / 0.66 | +0.19 / +0.36 / 0.68 |
| scale W50 | +0.26 / +0.39 / 0.70 | +0.41 / +0.59 / 0.83 | +0.21 / +0.42 / 0.72 |

- W0: disease time runs backwards against stage (PD placed earlier) at every t_max, under both obs
  models and for Z = 1-3. t_max does not fix it.
- Clinical weight turns the ordering positive. Scale reaches this at W25; zsym needs W50 and is
  not stable across t_max (t40 +0.25, t60 +0.03).
- Scale W50 is the strongest and most stable cell: positive at every t_max and Z (+0.03 to +0.44).
  On the training fit, rho with NSD is +0.50, median beta is 4.7 for prodromal vs 21.6 for PD,
  r with subject-mean z falls from 0.69 to 0.30, and 18 subjects sit at t_max (62 at W0).
- Cost at Z = 3, t40 (unweighted held-out CVIC; imaging MSE; clinical MSE):
  - zsym: W0 169,580; 0.830; 1.49. W50 174,591 (+5,011); 0.978 (+18%); 0.96.
  - scale: W0 178,031; 0.926; 1.49. W50 180,948 (+2,917); 1.100 (+19%); 0.76.
- t_max:
  - Under zsym it binds. CVIC improves with every increase: Z = 3 W0 gives 170,201 / 169,580 /
    168,815 at t30 / t40 / t60. The share of subjects at t_max falls from 18% to 13% to 3%.
  - Under scale it barely matters (+-300 CVIC). The ~13% at t_max stays even at t60, so it is a
    saturation plateau (high mean z subjects), not the bound.
- Age at PD diagnosis: SD of disease time at diagnosis is 6.7-12.9 years and no tighter than beta;
  slope 0.5-1.5 +- 0.3-0.5 (no power, see caveat).
- Z-steps (paired dCVIC, `--z-steps`):
  - scale W0 3->4 is n.s. at every t_max (-53 to -125 +- 107-192), so it supports Z = 3.
  - zsym W0 3->4 is -500 to -670 +- 150-195 and 4->5 is n.s., so it supports Z = 4.
  - With clinical weight the steps are mixed: scale W25 3->4 is ~-1,000 +- 195.
