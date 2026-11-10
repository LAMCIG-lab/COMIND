# 2026_11_09 ENIGMA-PD + PPMI prodromal, zsym, s bounds [1, 4], PPMI split on NSD x subgroup, W0 only

Sites: **ppmi_pd** (`analysis_ppmi/data_ppmi_pd.csv`), **ppmi_prodromal** (`analysis_ppmi/data_ppmi_prodro.csv`,
Emile's DPMoSt folder, read-only), singapore, stanford, oxford. Split `ppmi_strat` (`enigma_pd.ppmi_strat_split`):
PPMI PD + prodromal split 50 / 50 stratified on final observed NSD stage (Not NSD / 1 / 2a / 2b / 3 / 4+, 2a and 2b
apart) x `subgroup`. Train only: Hyposmia (a symptom group, not genetic), PPMI without any NSD label, strata of one
subject, and the three non-PPMI sites. Model and search as `2026_11_05_ENIGMAPD_zsym_cvic_s1to4_ppmival` (zsym, s in
[1, 4] start 2.5, mask mode, random beta start, cv_lse objective, CVIC, fresh-fold rescore, default ordered Tukey).
Clinical z now refers to all training subjects' first visits, prodromal included.

## Cohort (dry run, 2026-11-09)
- Train 739: Oxford 125, Singapore 127, Stanford 137, PPMI PD 139, PPMI prodromal 211.
- Val 193: PPMI PD 109, PPMI prodromal 84.
- PPMI to train by rule: Hyposmia 95, no NSD label 57, singleton strata 6
  (1|GBA, 2a|LRRK2, 2a|LRRK2+GBA, 2b|PARK7+RBD, 3|RBD, Not NSD|PRKN).
- Largest strata (total / val): 3|Sporadic PD 104/52, Not NSD|GBA 74/37, Not NSD|LRRK2 60/30,
  4+|Sporadic PD 26/13, 2b|Sporadic PD 24/12, 2a|RBD 13/7.
- Visits: train 805 paired, 306 imaging-only, 294 clinical-only; val 296 paired, 5 imaging-only, 5 clinical-only.
- Smoke trial (Z=3): 315 s, about 1.9x the PPMI-held-out run per trial (739 vs 389 training subjects).

## Runs
200 trials per Z (1-5) in one pass, then rescore + select_z (no 100-trial snapshot, to finish overnight).
Workers 10/18/28/38/50. `launch.sh`; job IDs in `jobs_chain.txt`.
Submitted 2026-11-09 20:45: workers 170673-170677, rescore 170678-170682, select_z 170683.
