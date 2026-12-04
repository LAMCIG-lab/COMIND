# 2026_11_17 PPMI pooled PD + prodromal, zsym + CVIC

Goal: subtypes and disease time on PD and prodromal PPMI together; choose Z = 1-5 with
the ordered Tukey test on fresh-fold CVIC; check against NSD stage, H&Y, cohort and
genetic / prodromal subgroup.

Settings decided 2026-11-17:
- Data: `$COMIND_DATA/ppmi/z_score/data_ppmi_{pd,prodro}.csv` (82 connectome `*_Z_predict`
  columns, flipped, |z| > 5 masked, no min shift). The HC file has raw FreeSurfer values, no
  z-scores, so HCs are only the clinical reference.
- Hyposmia (190 subjects) held out completely: never fitted or tuned on; `val_hyposmia_lse`
  is reported per trial for information.
- Remaining PD + prodromal subjects, single-visit included: 80/20 train/test stratified on
  cohort x subgroup x baseline NSD bin (none / 1-2 / 3 / 4+; strata < 5 fall back to
  cohort x subgroup, then cohort). The 3 CV folds are stratified the same way.
- Clinical: MoCA (flipped), TD_mean, PIGD_mean, centred on the HC first-visit mean and
  scaled by the training first-visit SD. HC SDs are unusable (84% / 95% of HC TD / PIGD
  are 0, which put PD PIGD at z ~ 36).
- Subjects with no baseline row (time missing on every row): time from visit_date.
- One arm, W0 (equal biomarker weights). 100 trials per Z, 15 random startup, 2 restarts,
  3 CV folds. Searched: lambda_f, lambda_kappa, lambda_scalar, lambda_jsd (0.1-1000, log).
  Fixed: scalar_K_center 0.25 (as in 11_04).

External checks per trial (never used for selection): Spearman of disease time with NSD
stage (positive only, and with Not NSD = 0), H&Y; PD vs prodromal AUC of disease time;
subtype x subgroup and subtype x cohort Cramer's V.

Results: (to fill in)
