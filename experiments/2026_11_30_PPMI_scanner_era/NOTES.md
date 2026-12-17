# 2026_11_30 PPMI: structural MRI jumps between the original protocol and PPMI 2.0

Read-only exploration of the raw FreeSurfer measures in `$COMIND_DATA/ppmi/z_score/*.csv` (PD, prodromal, HC;
1,469 scans, 1,011 subjects). `explore_scanner_era.ipynb` is built by `build_notebook.py`. Aggregates only.

Why: PPMI flipped imaging z falls over follow-up (-0.046 z/yr), the fitted disease time does not track NSD / H&Y,
and the subjects parked at t_max are exactly those with falling z. The sign flip is correct (raw thickness / volume
vs `*_Z_predict`: median rho +0.83, all 105 regions positive).

## Eras and protocols
- early <= 2017: original PPMI (MRI Operations Manual v7, 2015): >= 1.5 T, any vendor, manufacturer-default 3D T1
  (ADNI sequences at non-DTI sites), 1.5 T sites "encouraged" to upgrade to 3 T. No same-scanner rule.
- 2018-19: few scans (111 over three years).
- late >= 2020: PPMI 2.0 (MRI TOM v1.0 May 2020 ... v4.0 Nov 2022): 3 T required, prescribed sagittal 1 mm 3D T1
  (192 slices, 256 matrix), "all scans for each participant must be acquired on the same scanner". Original-cohort
  participants continue "at the equivalent visit" without a new baseline MRI.
- No scanner / field-strength / FreeSurfer-version column in our CSVs. All within-subject pairs are at the same
  SITE, so the change is a new scanner or protocol at the same centre.
- Normative z (`2_predict_Zscores_ppmi.ipynb`): `site` is set from SITE and then overwritten with `'ppmi'`, so all
  PPMI scans were adapted as one site; covariates Age, Sex only. The z-scores carry the protocol offset unchanged.

## Results (executed 2026-11-30)
Consecutive scan pairs >= 0.5 y apart; change in % of the first scan.

| pair | n | median years | thickness %/yr | thickening | area %/yr | subcortical %/yr | ventricles %/yr | eTIV % total | abs(eTIV) > 2% |
|---|---|---|---|---|---|---|---|---|---|
| within one era | 352 | 1.1 | -0.02 | 49% | -0.37 | -0.67 | +2.73 | +0.03 | 16% |
| early -> late | 62 | 4.0 | **+0.88** | **84%** | **-1.02** | **+0.26** | +2.63 | **-5.71** | **76%** |
| 2018-19 -> late | 36 | 4.0 | +0.31 | 64% | -0.26 | -0.45 | +3.32 | -0.36 | 42% |

- Same interval: 3-5 y pairs within one era +0.58 % total (n = 6) vs early -> late +3.28 % (n = 61), p = 0.03.
- Ventricles keep enlarging at the same rate across the boundary (+2.6 vs +2.7 %/yr, p = 0.98): the brain is still
  atrophying; only grey-matter boundary estimates (thickness up, area down) and eTIV move.
- Regions: thickness higher across the boundary in 90% of the 68 regions, most in occipital (+1.35 %/yr extra)
  and parietal (+1.29), least in insula (+0.12) and cingulate (+0.34); area lower in 75% (occipital -1.04,
  parietal -0.82); subcortical volume higher in 13 of 14.
- Age: no dependence of the boundary jump on age (slope +0.006 %/yr per year, p = 0.76); within era no age slope
  either (-0.004, p = 0.6), i.e. 1-2 y thickness change is below measurement noise. PD jump looks larger than
  prodromal (n = 11 PD only).
- Scanner changes inside the original protocol: 56 of 352 within-era pairs move eTIV by > 2% (thickness +0.14 vs
  -0.03 %/yr for the rest). Thickness change vs eTIV change, all pairs: rho -0.24. FreeSurfer grey/white
  contrast-to-noise does not change with era and does not track the jump (rho -0.02).
- Cross-sectional first scans, adjusted for age / sex / cohort: late-era cortex thicker by 0.077 mm (3.2%,
  p < 1e-6); within site (26 sites scanning in both eras, site fixed effect) 0.056 mm (2.3%, p < 1e-6); HC only
  0.051 mm (2.1%, p = 0.09, 45 late-era HC). Subcortical +2.5% (p = 1e-6); area and eTIV not different.
- Model input: flipped z falls in 89% of early -> late pairs (median -0.12 z/yr) vs 47% within era.

## Reading
Not biology: adult eTIV cannot change by 5.7%, ventricles still enlarge, and real thinning would show within an era
at the same interval. It is FreeSurfer reacting to different input images (field strength, sequence, voxel size,
vendor distortion correction) at the protocol change, plus scanner changes inside the original era. Which
subjects went 1.5 T -> 3 T cannot be told from these CSVs; the LONI IDA image metadata (field strength,
manufacturer, model per scan) would.

Keeping all scans means modelling or removing the offset rather than dropping data:
1. Scanner metadata from LONI, then harmonise with batch = scanner (or field strength x vendor x protocol era),
   e.g. longitudinal ComBat; the 26 sites that scanned in both eras and the HC in both eras anchor it.
2. Redo the normative adaptation with site = SITE x protocol era instead of one PPMI site.
3. In the model: a per-region offset for PPMI 2.0-protocol scans (like the subject shift, but per scan), identified
   by the cross-sectional baselines of both eras and the crossing subjects.
