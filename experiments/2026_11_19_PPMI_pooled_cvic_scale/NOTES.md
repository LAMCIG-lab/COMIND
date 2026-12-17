# 2026_11_19 PPMI pooled PD + prodromal, scale + CVIC

Rerun of `2026_11_17_PPMI_pooled_cvic` with one change: `obs_model: scale` instead of `zsym`.

Why (decided 2026-11-19):
- The zsym fits were concave. The Z=5 best trial has kappa = 0 in all 82 regions, and its network
  term is 0.31 x f at t = 20, so x ~ 1 - exp(-f t). 87% of the (region, time) curve is concave.
- zsym puts x = 0 at z = -s (healthier than the normative mean) and healthy z = 0 at x = 0.5,
  the inflection point. PPMI imaging barely changes within subject (-0.05 z/yr vs ADNI +0.13),
  so nothing in the data holds up a lag phase that sits below healthy.
- scale predicts s*x, so x = 0 is z = 0 (normative mean). This is Boris's map clipped one-sided,
  z_t = clip(z, 0, s) / s. The residual is still on raw z with |z| > 5 masked, and there is no
  min shift (the same as ADNI 2026_10_28 S0, `cnmean` + `--input zscore`).

Everything else is identical to 2026_11_17: data, hyposmia hold-out, 80/20 stratified split,
stratified 3-fold CV, HC-centred clinical z, search space (lambda_jsd included), 100 trials per Z,
15 startup, 2 restarts, Z = 1-5, rescore + ordered Tukey test. Both models score the same raw z
with the same Gaussian likelihood, so CVIC is comparable with 2026_11_17.

Results: (to fill in)
