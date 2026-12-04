# 2026_11_23 PPMI pooled: age and clinical-event checks of disease time

Read-only, on the best-CVIC fits of 2026_11_17_PPMI_pooled_cvic (zsym) and
2026_11_19_PPMI_pooled_cvic_scale (scale), Z = 3 and 4, training subjects (276 PD, 208
prodromal). `age_checks.py` (checks 1-4); `age_checks.py --stages` (disease time by cohort / NSD).
Ages joined per visit from the CSVs (`age`, `agediag`, `ageonset`). Disease time is in years,
so subject i is age_bl + (t - beta_i) years old at disease time t.

## Results

| fit | SD beta, PD (within subtype) | slope beta ~ years since PD dx | median beta PD / prodromal | Spearman(beta, NSD) | Spearman(beta, age) | r(beta, subject mean z) | at beta = 0 / at t_max |
|---|---|---|---|---|---|---|---|
| zsym Z=3 | 8.8 (8.6) | 0.88 +- 0.35 | 25.0 / 23.4 | +0.02 | +0.02 | 0.61 | 0 / 63 |
| zsym Z=4 | 8.0 (7.5) | 0.27 +- 0.32 | 24.1 / 21.0 | +0.12 | +0.09 | 0.52 | 0 / 34 |
| scale Z=3 | 13.0 (13.1) | 1.03 +- 0.52 | 15.3 / 16.4 | -0.04 | +0.01 | 0.69 | 42 / 62 |
| scale Z=4 | 13.8 (12.8) | 0.95 +- 0.55 | 14.6 / 13.7 | -0.00 | +0.04 | 0.67 | 34 / 65 |

- PD subjects are de novo: median 0.5 years since diagnosis at baseline (95th pct 4.9), yet
  the model spreads them over SD 8-14 years of disease time. tau at diagnosis is as spread as
  beta (the event barely moves anything), so diagnosis does not land at a common disease time.
- The slope test has no power here (years-since-diagnosis range ~0-5): SE 0.3-0.55.
- Prodromal subjects are not placed earlier than PD; NSD stage is unrelated to disease time.
- Disease time does not track age (age-adjusted z, so this is expected), but it tracks the
  subject-mean imaging z (r 0.52-0.69).
- The t_max pile-up (34-65 subjects, 7-13%) is not late disease: median age 65-66, NSD mostly
  3 or Not NSD, PD and prodromal mixed, subject-mean imaging z +0.56 to +1.01 (others ~+0.12).
  Under scale the beta = 0 group is the mirror image (mean z -0.42 / -0.46, mostly prodromal).
- Implied age at t = 0 spans ~18-69 (5th-95th pct): t = 0 is not a shared event.

## Reading

On PPMI imaging, disease time is the subject's global imaging level, not disease stage, under
both observation models. The clinical anchors fail before t_max matters, so choosing t_max on
physiological grounds has nothing to act on for PPMI yet. Raising t_max would only spread the
high-mean-z subjects further. Consistent with PPMI imaging changing little within subject
(-0.05 z/yr, 2026_11_19_PPMI_pooled_cvic_scale/NOTES.md).

Not yet checked: the same table for ADNI (MCI -> dementia conversion as the event), and whether
a larger clinical weight (W50) ties PPMI disease time to NSD / H&Y.
