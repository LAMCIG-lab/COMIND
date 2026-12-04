# 2026_11_23 ADNI: age and clinical-event checks of disease time

Read-only twin of ../2026_11_23_PPMI_age_checks. Best-CVIC fits of 2026_11_04_ADNI_zsym_cvic
W0 (zsym, Z = 3, 4) and 2026_11_19_ADNI_scale W0 (scale, Z = 4); 534 training subjects
(CN 74, EMCI 92, LMCI 219, AD 149). Anchor: first Dementia visit in 204 subjects not demented
at baseline (years to conversion 0.6 / 2.1 / 8.2 at the 5th / 50th / 95th pct). `AGE` is
baseline age on every visit, so age at a visit is AGE + dt. Script: `age_checks_adni.py`.

## Results

| fit | slope beta ~ years to conversion (expect -1) | SD at conversion vs SD beta (converters) | median beta CN / EMCI / LMCI / AD | Spearman beta vs DX_bl, CDR-SB | r(beta, subject mean z) | age at t=0, median (5th pct) | at 0 / at t_max |
|---|---|---|---|---|---|---|---|
| zsym Z=3 | -1.13 +- 0.16 | 5.4 vs 6.0 | 14.2 / 16.2 / 19.7 / 22.6 | +0.54, +0.54 | 0.96 | 55 (36) | 0 / 5 |
| zsym Z=4 | -1.19 +- 0.15 | 5.2 vs 5.9 | 14.0 / 16.5 / 20.4 / 23.8 | +0.59, +0.59 | 0.95 | 54 (35) | 0 / 5 |
| scale Z=4 | -1.18 +- 0.17 | 5.8 vs 6.5 | 3.6 / 5.6 / 11.8 / 16.9 | +0.62, +0.60 | 0.75 | 64 (45) | 79 / 0 |

- The clock runs in real years: disease time falls ~1.1-1.2 years per year-to-conversion
  (SE 0.16), consistent with -1. Conversion is clinical DX, not fitted directly (MOCA and
  ADAS13 are 2 of 84 equally weighted biomarkers), so this is close to an external check.
- Disease time orders diagnosis and CDR-SB (rho 0.54-0.62); scale slightly better.
- Disease time at conversion is only ~10% tighter than beta itself: SD ~5 years. Conversion
  happens over a 5-year band of model time (reserve, rate differences within subtype).
- Model time from t = 0 to conversion: scale median 15.0 (IQR 11.7-18.5), i.e. first imaging
  change ~15 years before dementia; zsym 23-24, of which ~11 are the climb to normal (so ~12-13).
  Both in the 10-15 year range reported for atrophy before symptom onset.
- Ages: the age at which the subtype's mean predicted z reaches +0.5 is ~77 (median), close to
  the observed age at conversion (76.6). zsym puts t = 0 implausibly early for some AD subjects
  (5th pct 29); scale 39.
- Bounds: zsym has 5 subjects at t_max = 40 (mean z ~ +2, mostly AD); scale none (99th pct
  beta 28), and 79 at beta = 0 (mostly CN / EMCI, mean z -0.26: the healthy floor).

## ADNI vs PPMI

| | ADNI | PPMI |
|---|---|---|
| disease time vs clinical stage | rho 0.54-0.62 | -0.04 to +0.12 |
| clinical-event anchor | slope -1.1 to -1.2 +- 0.16 | no power (de novo PD, 1 converter) |
| r(beta, subject mean z) | 0.95 zsym / 0.75 scale | 0.52-0.61 zsym / 0.67-0.69 scale |
| at t_max = 40 | 0-1% | 7-13% (high mean z, not late stage) |

On ADNI disease time is a disease clock and t_max = 40 does not bind under scale (30-35 would
do). On PPMI the same model gives a disease time that is the global imaging level.
