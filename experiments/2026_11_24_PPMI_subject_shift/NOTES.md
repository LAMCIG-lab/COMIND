# 2026_11_24 PPMI: integrated per-subject shift on imaging, W0, Z = 1-5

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
zsym 2026_11_17_PPMI_pooled_cvic/W0, scale 2026_11_19_PPMI_pooled_cvic_scale/W0 (100 trials).

Smoke (Z = 3, max_iter 3): tau^2 = 0.34 zsym / 0.29 scale, median imaging sigma 0.87 (tau^2 / (tau^2 + sigma^2)
~ 0.31).

Queued 2026-11-24 15:16-15:17 (jobs.txt), Z = 2-4 first, workers 5 / 8 / 10 / 3 / 10 for Z = 2 / 3 / 4 / 1 / 5.
Smoke trials (Z = 3, max_iter 3) ran clean; the shift adds no visible fit cost.

Results (2026-11-24, all 10 studies 30/30 trials, no failures). Best cv_cvic trial per study;
`python experiments/2026_11_24_PPMI_subject_shift/summarize.py [--z-steps]` (covers ADNI too).
d = paired per-subject held-out -2 log density, shift minus reference, +- SE over subjects.

    Z | zsym ref  zsym shift  d             | scale ref  scale shift  d
    1 | 174419    170545       -3874 +- 471 | 180680     170354      -10326 +- 1182
    2 | 171516    167998       -3518 +- 370 | 179285     168525      -10759 +- 1252
    3 | 169580    166683       -2897 +- 358 | 178031     166348      -11683 +- 1306
    4 | 168910    166136       -2774 +- 369 | 177906     166434      -11471 +- 1306
    5 | 168758    165806       -2952 +- 370 | 177485     166089      -11396 +- 1324

- The shift wins at every Z under both obs models, by 8 SE or more, with 30 trials against the
  references' 100 (any budget effect favours the references).
- The zsym-scale gap closes: 6,300-9,000 without the shift, within 600 with it (scale ahead by
  335 at Z = 3, zsym ahead by 283 at Z = 5). The per-subject level does the job the zsym offset
  c = -s did for scale, and more.
- tau^2 0.35-0.44 zsym (0.73 at Z = 1), 0.41-0.70 scale; ML tau^2 / sigma^2 ~ 0.55-0.6 at Z = 3,
  so ~35-38% of imaging residual variance is a per-subject level. Median imaging sigma
  0.88-0.94 -> 0.84-0.88. Fit lam 0.3 vs ML 0.55-0.6 does not matter: lam N_i >> 1.
- f is not sparser: zsym f = 0 for 1-4 of 85 (ref 0-2); scale 13-37 (ref 31-134). The per-subject
  level is not what keeps f dense on PPMI. s at its lower bound: zsym 13-18% (ref 5-20%), unchanged.
- Curve shape (share sigmoid over [0, t_max] / convex fraction inside the data window):
  zsym Z = 3 0.74 / 0.25 (ref 0.50 / 0.09), Z = 4 0.57 / 0.23 (ref 0.69 / 0.16). Z = 5 is all concave
  under both obs models (0.00 sigmoid); check that fit before using it. Scale stays mostly
  sigmoid, convex share in the window 0.47-0.71 (ref 0.71-0.78).
- Stage, held-out 20%: rho(beta, NSD0) moves toward 0, zsym -0.33 -> -0.18 at Z = 3 (-0.11 to
  -0.18 over Z >= 2), scale -0.26..-0.31 -> -0.16..+0.01; AUC PD vs prodromal zsym 0.37-0.49 (ref
  0.34-0.50), scale 0.47-0.53 (ref 0.39-0.44). W0 beta's weak (and wrong-sign) link to clinical stage was partly the per-subject
  imaging level; with the level in the noise model W0 beta carries almost no stage signal.
- Z steps with the shift: zsym 2->3 -1315 +- 303, 3->4 -547 +- 218 (2.5 SE), 4->5 -330 +- 184;
  scale 2->3 -2177 +- 273, 3->4 +86 +- 149. Scale shift picks Z = 3 cleanly; zsym shift Z = 3
  (3->4 is under 3 SE) or 4.

Ended 2026-11-30: back to the optuna_grid code (6fc8864). The shift code is saved as
../2026_11_24_PPMI_subject_shift/subject_shift_code.patch (git apply it; tests in test_subject_shift.py.orig);
these configs need it to run.
