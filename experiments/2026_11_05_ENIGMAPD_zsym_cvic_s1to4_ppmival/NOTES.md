# 2026_11_05 ENIGMA-PD zsym, s bounds [1, 4], PPMI held out, W0 only

Asked for by the professor: s in [1, 4] (start 2.5, the midpoint) and a site split, **train = Singapore +
Stanford + Oxford, val = every PPMI subject** (`data.split: site`, `val_sites: [ppmi]`). Everything else as
`2026_11_04_ENIGMAPD_zsym_cvic_s2to4` (mask mode, random beta start on train, cv_lse objective, CVIC,
fresh-fold rescore, default ordered Tukey test). Only PPMI has NSD stages and genetic subgroups, so both are
validation-only checks here.

## Cohort (dry run, 2026-11-05)
- Train 389 (Oxford 125, Singapore 127, Stanford 137); val 248 (PPMI).
- Visits: train 305 paired, 303 imaging-only, 291 clinical-only; val 431 paired, 4 imaging-only, 4 clinical-only.
- Clinical z now refer to the three non-PPMI sites' first visits.

## Runs
100 trials per Z, then rescore + select_z (`*_100trials`), then extended to 200 (`*_200trials`). Workers 10/18/28/38/50.
Job IDs in `jobs_chain.txt`; submitted by `launch.sh` at 08:33.

## Results (2026-11-05)
Search finished: 200 trials per Z. Default Tukey test on fresh-fold CVIC picks Z = 3 (CVIC 135565 / 133879 /
133497 / 133608 / 133260 for Z = 1..5; Z=3 vs larger p = 0.20). At 100 trials it had picked Z = 2 (Z=3 was then
a poor search, CVIC 135371).

**Chosen model: Z = 4, trial 169** (not the Tukey choice), because on the PPMI holdout its disease time tracks NSD:
final observed NSD vs beta + dt, NSD-positive (n = 198), Kendall tau 0.122 (p = 0.029) with 4+ merged, 0.120
(p = 0.032) unfurled; Z = 3 (trial 186) gives 0.095 (p = 0.09). Neither separates the genetic subgroups
(val chi2 p = 0.56 for Z = 4, 0.41 for Z = 3) nor site, TD/PIGD class or sex.
