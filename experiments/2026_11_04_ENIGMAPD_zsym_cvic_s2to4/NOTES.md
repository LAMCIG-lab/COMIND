# 2026_11_04 ENIGMA-PD zsym, s bounds [2, 4]

The same experiment as `2026_11_04_PPMI_zsym_cvic_s2to4`, run on multi-site ENIGMA-PD (PPMI, Singapore,
Stanford and Oxford). Oxford is new; the October runs used 3 sites. Arms: W0 (equal weights) and W50 (the 3
clinical scores together carry half of the loss). Z = 1..5, 200 trials per study, then fresh-fold CVIC
re-scoring and the ordered Tukey test to choose Z.

Why: to see whether the subtypes and staging found in PPMI hold up across sites, and to compare with the
October ENIGMA-PD min-shift runs (`experiment_pipeline/pd_all/2026_10_27_comind_minshift`, not in git).

## Decisions

| Topic | Decision |
|---|---|
| Sites | ppmi, singapore, stanford, oxford |
| Missing data | mask mode: `\|z\| > 5` imaging and out-of-range clinical cells become NaN, the visit stays; imaging-only and clinical-only visits allowed |
| Pairing | clinical stays on the MRI row when `\|timedif_clinical\| <= 3` months, otherwise it becomes its own visit |
| Split | **No longer the DPMoSt split.** Val = a 50 / 50 half, stratified by stage (seed 75), of the PPMI subjects with an NSD label at their last labelled visit, **Not NSD included** (stratum 0; 2a / 2b -> 2). Train = everyone else: the other sites and the PPMI subjects with no NSD label |
| Granularity | full, no lobe averaging |
| Imaging | ENIGMA `*_Z_predict` z as they are (no /5, no min-shift), flipped so atrophy is positive; 82 connected regions |
| Ventricles | kept, unflipped (enlargement positive), as disconnected nodes in K: 84 imaging biomarkers |
| Clinical | MoCA, TD_mean, PIGD_mean (OFF, else ON), placeholder z against the training subjects' first visits, worse = positive |
| Beta start | seeded random uniform(0, t_max / 2 = 20) on each training subject, the same for every Z and CV fold. Not MixedLM: on this cohort severity rises ~0.02 SD / year against ~1.3 SD between subjects, so the MixedLM start spread betas over +-60 years and put 85% at t_max = 40 |
| Model | zsym, no intercept, `fit_s` for every biomarker, s in [2, 4] starting at 3 |
| Search | as the PPMI s2to4 config: step 0.05, inner_ftol 1e-7, cv_lse objective, 3 CV folds, CVIC, polish_f, 15 startup trials, lambda_f / lambda_kappa / lambda_scalar searched |

## Cohort (dry run, 2026-11-04)

- Subjects: 527 train, 110 val (all PPMI).
  Train by site: Oxford 125, PPMI 138, Singapore 127, Stanford 137.
- NSD strata (subjects in pool -> val): Not NSD 22 -> 11, stage 2: 32 -> 16, stage 3: 124 -> 62,
  stage 4: 37 -> 19, stage 5: 5 -> 2. 28 PPMI subjects have no NSD label (train).
- Visits: train 542 paired, 305 imaging-only, 293 clinical-only; val 194 paired, 2 imaging-only, 2 clinical-only.
- Missing cells: imaging 22%, clinical 28%. 167 imaging cells masked at `|z| > 5`.
- Clinical z reference (training first visits): MoCA 26.1 (SD 3.2), TD_mean 0.38 (SD 0.34),
  PIGD_mean 0.33 (SD 0.42).

Results: (to fill in)

## Z floor (2026-11-05)

W50 at 100 trials picked Z = 2 (Z=2 vs larger p = 0.44), so no alpha can push it to 3. Added
`select_z.py --min-z 3`: the same ordered Tukey test over Z = 3..5 only (Bonferroni alpha 0.05 / 2), written to
`<arm>/z_selection_minz3.json`; the default `z_selection.json` is kept. W0 gives Z = 3 either way.
`analyze_results_W50.ipynb` reads the min-Z file (job selz_W50_minz3, held on the W50 200-trial selection).
