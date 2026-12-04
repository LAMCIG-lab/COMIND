# 2026_11_19 Why f is dense under zsym: the climb to normal

Read-only diagnostics on saved best fits (no new fits here). Scripts in this folder:
diag_cn.py (where healthy subjects sit), decompose.py (f / kappa / network share of the rise),
resid_by_z.py (zsym vs scale residuals by observed z, per-subject offset), offset_gain.py
(post-hoc per-subject random offset).

## 1. Healthy subjects sit at x ~ 0.5, the earliest subjects at x ~ 0.3

zsym predicts s (2x - 1): x = 0 is z = -s (median s 2.1 ADNI, 1.6 PPMI), z = 0 is x = 0.5.
ADNI 11_04 W0 k4 trial 27, first visits, imaging:

| DX_bl | obs z median | fitted x median | x < 0.1 |
|---|---|---|---|
| CN | -0.12 | 0.41 | 2% |
| EMCI | 0.10 | 0.47 | 1% |
| LMCI | 0.29 | 0.57 | 0% |
| AD | 0.53 | 0.65 | 0% |

At the 5th-percentile disease time of each subtype (t ~ 11-12 of 40) regions are already at
x ~ 0.27-0.36. PPMI pooled 11_17 W0 k4: every NSD stage at fitted x ~ 0.50-0.56, earliest
subjects at x ~ 0.14-0.43. Only 4% (ADNI) / 7% (PPMI) of observed z are below -s.

## 2. f does the climb; the network share of the observed rise is not identified

Share of the summed rise in x (imaging), before the data (t = 0 to 5th pct beta) and in the
observed window (5th to 95th pct):

| fit | sK | before data: f / kappa / net | observed: f / kappa / net | cv_cvic vs baseline |
|---|---|---|---|---|
| ADNI ref (11_04 t27) | 0.010 | .67 / .28 / .05 | .32 / .58 / .09 | -370 |
| ADNI prior_fixed | 0.046 | .59 / .21 / .20 | .24 / .40 / .36 | +119 +- 92 |
| ADNI kappa_off | 0.037 | .87 / 0 / .13 | .63 / 0 / .37 | +872 +- 283 |
| ADNI sK_0.1 | 0.100 | .58 / .02 / .40 | .23 / .03 / .74 | +1013 +- 213 |
| PPMI ref (11_17 t53) | 0.007 | .81 / .16 / .03 | .52 / .40 / .08 | |
| PPMI prior_fixed | 0.037 | .79 / .02 / .19 | .49 / .04 / .47 | |

Each region climbs ~0.3 before anyone is observed, mostly by f. Within the data, the network's
share ranges 9% to 47% among fits CVIC cannot tell apart.

## 3. zsym's CVIC edge over scale comes from below-normal values (PPMI, k4)

Training squared residuals, zsym (11_17 t53) vs scale (2026_11_19_PPMI_pooled_cvic_scale, best
so far, t0) by observed z: z < -0.5 (26% of values): zsym 21.4k vs scale 34.0k; z >= -0.5:
zsym 28.3k vs scale 22.4k. Totals 49.7k vs 56.4k.

23% of imaging-z variance (both data sets) is a per-subject offset shared by all regions
(subject-mean z sd 0.56 PPMI, 0.62 ADNI). zsym models below-mean subjects as early disease:
corr(beta, subject mean z) = 0.52.

## 4. A per-subject offset closes the gap (post hoc)

u_i ~ N(0, tau^2) added to every imaging value of subject i, marginalized:
- PPMI scale t0: SSE 56.4k -> 49.1k (tau 0.32), approx -2 loglik -7.1k, i.e. at or below zsym
- PPMI zsym t53 and ADNI zsym t27: tau -> 0, no gain (disease time already absorbs it)

Reading: under zsym the climb from x = 0 to the healthy level is how the model represents
healthy between-subject variation; it costs dense f and mixes "lower than average brain" into
disease time. Scale (x = 0 = normal) gives sparse f but cannot represent below-normal subjects.
Scale + a per-subject offset is the candidate: x(0) = 0 means normal, one extra hyperparameter
(tau).

Caveats: post-hoc on fixed fits, in-sample tau; scale study still running (28/100 trials at k4);
no ADNI scale fit yet (2026_11_19_ADNI_scale launched 17:32).

## 5. Finished scale studies (2026_11_19_PPMI_pooled_cvic_scale, 2026_11_19_ADNI_scale)

Paired cv_cvic, scale minus zsym (same subjects and folds):

| | trials zsym/scale | dCVIC | scalar_K zsym/scale | exact f = 0 zsym/scale | f >= .01 zsym/scale |
|---|---|---|---|---|---|
| ADNI Z=4 | 80/29 | +9852 +- 1441 | 0.010/0.063 | 0/118 | 298/80 |
| PPMI Z=1 | 100/100 | +6261 +- 1242 | 0.004/0.005 | 0/11 | 84/6 |
| PPMI Z=2 | 101/100 | +7769 +- 1287 | 0.023/0.002 | 1/31 | 158/27 |
| PPMI Z=3 | 101/100 | +8451 +- 1302 | 0.022/0.000 | 2/37 | 230/52 |
| PPMI Z=4 | 101/99 | +8996 +- 1317 | 0.007/0.022 | 1/134 | 260/84 |
| PPMI Z=5 | 103/99 | +8727 +- 1347 | 0.018/0.001 | 1/98 | 388/54 |

Post-hoc offset on the best scale fits: ADNI SSE 158.0k -> 148.8k (zsym 148.6k), approx
-2 loglik -7.5k (tau 0.22); PPMI k4 56.6k -> 49.5k (zsym 49.7k), -6.9k (tau 0.32). In SSE the
offset matches zsym; in (in-sample, approximate) likelihood it recovers ~75-80% of the held-out
CVIC gap. ADNI zsym disease time correlates 0.95 with the subject-mean imaging z (scale 0.75).
ADNI residuals by observed z repeat the PPMI pattern: zsym wins only below z = -0.5 (51.2k vs
71.2k), scale wins above (~12.8k lower).

## 6. Curve shape (curve_shape.py) and Z (2026-11-23)

Best-CVIC fit per study and Z; imaging curves, weighted by subtype size. "window" = each
subtype's 5th-95th pct disease time; "span" = 0 to t_max.

| study | Z | sK | kappa med | convex share of window | inflection inside window | span: sigmoid / concave-only / convex-only / flat |
|---|---|---|---|---|---|---|
| ADNI zsym | 2 | 0.101 | 0.000 | 0.23 | 0.78 | .99 / .01 / 0 / 0 |
| ADNI zsym | 3 | 0.048 | 0.037 | 0.18 | 0.57 | .94 / .06 / 0 / 0 |
| ADNI zsym | 4 | 0.010 | 0.070 | 0.16 | 0.43 | .94 / .06 / 0 / 0 |
| ADNI zsym | 5 | 0.011 | 0.092 | 0.21 | 0.64 | .96 / .03 / .01 / 0 |
| ADNI scale | 4 | 0.063 | 0.091 | 0.82 | 0.45 | .88 / .03 / .09 / 0 |
| PPMI zsym | 2 | 0.023 | 0.001 | 0.07 | 0.01 | .58 / .41 / .01 / 0 |
| PPMI zsym | 3 | 0.022 | 0.000 | 0.09 | 0.01 | .50 / .48 / .02 / 0 |
| PPMI zsym | 4 | 0.007 | 0.036 | 0.16 | 0.04 | .69 / .30 / .01 / 0 |
| PPMI zsym | 5 | 0.018 | 0.000 | 0.04 | 0.00 | .34 / .65 / .01 / 0 |
| PPMI scale | 2 | 0.002 | 0.107 | 0.77 | 0.41 | .53 / .01 / .25 / .21 |
| PPMI scale | 3 | 0.000 | 0.122 | 0.71 | 0.43 | .49 / .02 / .30 / .20 |
| PPMI scale | 4 | 0.022 | 0.050 | 0.76 | 0.19 | .33 / .07 / .52 / .08 |
| PPMI scale | 5 | 0.001 | 0.117 | 0.78 | 0.29 | .38 / .03 / .32 / .28 |

Under zsym the data sit on the decelerating half: healthy z = 0 is x = 0.5, the inflection of
a logistic, so the accelerating phase is in the unobserved climb. ADNI keeps a sigmoid over the
span; PPMI zsym is concave in the window (kappa = 0 at Z = 2, 3, 5). Under scale the window is
mostly the accelerating half; PPMI scale leaves 8-28% of region curves flat (f = 0, never rise).

The 2026_10_27 ADNI min-shift run (old driver, attrs only) has the zsym signature: f_active
143-334 of 2Z..4Z x 84, no exact zeros, scalar_K 0.003-0.014, kappa inactive in W_z3 / W_z4.
Pooled PPMI was never run with min shift (ppmi_pooled.py has no shift option).

Paired cv_cvic change per added subtype (search folds, not the fresh-fold rescore):
- PPMI zsym: -2903 +- 296, -1936 +- 244, -670 +- 184, -152 +- 170 (Z 1->2 ... 4->5)
- PPMI scale: -1395 +- 191, -1253 +- 216, -125 +- 192, -420 +- 136
- ADNI zsym: -6757 +- 529, -4459 +- 495, -2154 +- 419, -462 +- 399

### 6b. zsym shape across t_max and clinical weight (2026-11-24)

Best-CVIC fits of 2026_11_23_*_clinical_weight (plus the W0 t40 references), Z = 2-4. Mean x at
each subtype's window edges (5th / 95th pct beta) is ~0.30 / ~0.80 everywhere: the data start
below healthy (z ~ -0.4 s) and stop short of saturation.

| cell | convex share of window | inflection inside window | span sigmoid / concave-only |
|---|---|---|---|
| ADNI W0, t30 / t40 / t60 | .09-.14 / .16-.23 / .08-.14 | .30-.47 / .43-.78 / .21-.43 | .73-.94 / .27-.06 |
| ADNI W25-W50 | .02-.14 | .03-.36 | .37-.98 / .63-.02 (mostly ~.5 / .5) |
| PPMI W0, t30 / t40 / t60 | .15-.20 / .07-.16 / .03-.13 | .09-.15 / .01-.04 / .00-.06 | .28-.81 / .72-.17 |
| PPMI W25 | .09-.30 | .02-.29 | .52-.93 |
| PPMI W50 | .07-.32 | .02-.71 (t60: .47-.71) | .51-1.00 (t60: 1.00) |

W0 zsym: ADNI curves are sigmoid over [0, t_max] but the acceleration is mostly at x < 0.3,
below the healthy level, so it is the climb to normal; in the data they decelerate. PPMI W0 has
kappa ~ 0 and is close to a saturating exponential (inflection inside the window in <= 15% of
curves; at t60 only 28-35% are sigmoid even over the span for Z = 2, 3). Clinical weight
makes ADNI less sigmoid and PPMI more (W50 t60: kappa 0.05-0.11, inflection inside the window
for half the curves or more).
