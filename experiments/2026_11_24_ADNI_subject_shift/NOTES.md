# 2026_11_24 ADNI: integrated per-subject shift on imaging, W0, Z = 1-5

Why: ~23% of imaging variance is a stable per-subject offset (trait anatomy after the normative
correction). With independent noise the only per-subject freedom is beta, so the offset ends up in
disease time (ADNI zsym r(beta, subject-mean z) 0.95) and, under zsym, in the climb that f has to do
(../2026_11_19_zsym_healthy_offset/NOTES.md). Question: with the offset in the noise model, does f get
sparser, does the zsym-scale CVIC gap close, and do disease time and curve shape change?

Model (branch subject_shift): y_ijb = pred_ijb + u_i + e_ijb on the imaging columns, u_i ~ N(0, tau^2),
e ~ N(0, sigma_b^2). u_i is integrated out, never estimated:
- fit: per-patient loss sum r^2 - lam S_i^2 / (1 + lam N_i), with S_i / N_i the patient's summed
  imaging residual / count and lam = tau^2 / sigma^2 = subject_shift = 0.3 (fixed; with 82 regions
  per visit lam N_i >> 1, so the value matters little);
- CVIC: tau^2 and sigma_b^2 re-estimated by ML on the training residuals (random-intercept EM),
  held-out density with covariance diag(sigma^2) + tau^2 a a^T (log-det included);
- BIC counts tau as one parameter. No per-subject parameters.
Objective cvic (cv_lse is the unshifted SSE). transform_backend jax (the shift is JAX only).

Arms: zsym_shift, scale_shift. 30 trials, 10 startup, 2 restarts, everything else as the reference.
References (no shift, cv_lse objective):
zsym 2026_11_04_ADNI_zsym_cvic/W0 (80 trials), scale 2026_11_23_ADNI_clinical_weight/scale_W0
(30 trials; Z = 4 from 2026_11_19_ADNI_scale/W0).

Queued 2026-11-24 15:16-15:17 (jobs.txt), Z = 2-4 first, workers 5 / 8 / 10 / 3 / 10 for Z = 2 / 3 / 4 / 1 / 5.
Smoke trials (Z = 3, max_iter 3) ran clean; the shift adds no visible fit cost.

Results (2026-11-24, all 10 studies 30/30 trials, no failures). Best cv_cvic trial per study;
`python experiments/2026_11_24_PPMI_subject_shift/summarize.py [--z-steps]` (covers both datasets).
d = paired per-subject held-out -2 log density, shift minus reference, +- SE over subjects.
Stage checks on the training fit, aggregates only.

    Z | zsym ref  zsym shift  d             | scale ref  scale shift  d
    1 | 466256    458179       -8077 +- 900 | 470781     455149      -15631 +- 1242
    2 | 459499    452804       -6695 +- 636 | 466682     451457      -15225 +- 1219
    3 | 455039    449424       -5616 +- 570 | 464084     448749      -15335 +- 1291
    4 | 452886    447516       -5369 +- 637 | 462738     447923      -14815 +- 1357
    5 | 452423    445987       -6436 +- 644 | 461798     446648      -15150 +- 1321

- The shift wins at every Z under both obs models, by 8 SE or more (zsym ref had 80 trials, shift 30).
- The zsym-scale gap closes: zsym ahead by 4,500-9,900 without the shift; with it scale is ahead
  at Z = 1-3 (3,030 / 1,347 / 675) and zsym at Z = 4-5 (407 / 661).
- tau^2 zsym 0.89-1.44 (ML tau^2 / sigma^2 ~ 1.0 at Z = 3), scale 0.31-0.36 (~0.37). Under zsym the
  level is as large as the noise: it takes up the trait offset and also the mismatch of the
  c = -s anchoring. Median imaging sigma 0.97-1.03 -> 0.95-1.01.
- f gets sparser under zsym: f = 0 for 18-63 of 84 (ref 0-16). Scale is mixed, 5-85 (ref 33-118).
- Curves under zsym change: convex fraction inside the data window 0.70-0.77 (ref 0.16-0.23),
  concave-only share 0 (ref 0.01-0.11), sigmoid share 0.79-0.92 (ref 0.89-0.99). The data now sit
  on the accelerating part of the curves instead of the slowing part. Scale was already convex in
  the window (~0.8) and stays 0.67-0.78.
- Stage, zsym: conversion slope -0.96 to -1.13 +- 0.12-0.18 (ref -1.08 to -1.19, expect -1);
  rho(beta, DX_bl) +0.65 to +0.69 (ref +0.52 to +0.59). Scale: slope -1.08 to -1.29 (ref -1.01 to
  -1.66), rho DX +0.55 to +0.60 (ref +0.55 to +0.62).
- r(beta, subject-mean imaging z): zsym 0.96 -> 0.59-0.68, scale 0.60-0.91 -> 0.47-0.60. Beta is no
  longer mostly a mean-atrophy score, and its agreement with clinical stage held (zsym: improved).
- Z steps with the shift: zsym 2->3 -3380 +- 546, 3->4 -1907 +- 407, 4->5 -1530 +- 459 (all >= 3.3 SE);
  scale 2->3 -2708 +- 395, 3->4 -826 +- 345 (2.4 SE), 4->5 -1275 +- 466 (2.7 SE). ADNI zsym still keeps
  adding subtypes; scale shift stops at Z = 3 under a 3-SE rule.

Ended 2026-11-30: back to the optuna_grid code (6fc8864). The shift code is saved as
../2026_11_24_PPMI_subject_shift/subject_shift_code.patch (git apply it; tests in test_subject_shift.py.orig);
these configs need it to run.
