# 2026_11_05 ENIGMA-PD zsym, s bounds [1, 3], W0 only

Same data, split, random beta start, model and search as `2026_11_04_ENIGMAPD_zsym_cvic_s2to4`, except s in
[1, 3] (start 2, the midpoint) as in the 2026_11_04_*_zsym_cvic PPMI/ADNI runs, and only the W0 arm.
200 trials per Z (1..5), cv_lse objective, fresh-fold CVIC rescore, default ordered Tukey test
(alpha 0.05, Bonferroni, no Z floor). Job IDs in `jobs_chain.txt`; submitted by `launch.sh` 2026-11-05.

**Stopped 2026-11-05 08:40** (superseded by 2026_11_05_ENIGMAPD_zsym_cvic_s1to4_ppmival). Completed trials: Z1 200, Z2 71, Z3 100, Z4 101, Z5 101. No rescore or selection was run.
