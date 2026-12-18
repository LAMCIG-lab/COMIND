# ENIGMA-PD, 8 sites, narrower search, more starts, K = 1-5 on one frozen dataset

Same model, cohort, split and CV folds as `2026_12_07_ENIGMAPD_zsym_cvic_s1to4_8sites_Kcenter` (891 train, 207 val; all 84
imaging measures + MoCA, TD, PIGD). Replaces its K = 1 and 2, which were fitted partly on a changed Oxford file.

| | 12-07 | here |
|---|---|---|
| lambda_f | 1e-2 - 1e6 | 1 - 1e3 |
| lambda_kappa | 1e-2 - 1e4 | 1 - 1e4 (K = 4 wanted it high, K = 3 and 5 low) |
| lambda_scalar | 1e-2 - 1e3 | 1 - 300 |
| scalar_K_center | 1e-2 - 1 | fixed 0.25 (as 11-19) |
| trials per K | 200 | 80 |
| starts, full fit (`n_init`) | 2 | 4 |
| starts, CV folds and rescore (`cv_n_init`, new option) | 1 | 2 |

- scalar_K itself is fitted in every trial, not searched.
- The ranges come from the 12-07 top trials for K = 3-5 (same training subjects and folds), not from the val set.
- CVIC differs from 12-07 also because each CV fold keeps the better of 2 starts.

## Data

`$COMIND_DATA/enigma_pd_frozen_2026_12_08`: link to an owner-only, read-only copy in the home folder (`SHA256SUMS` inside).
Oxford is the file rebuilt by `rebuild_oxford.py` (12-07 folder); the rest are Emile's files as of 12-08. Checked: every
subject's values and times equal the 12-07 rebuilt dataset.

## Chain

`launch.sh`: workers -> fresh-fold CVIC rescore per K -> select_z -> `figures/postrun.sge` (builds and runs
`analyze_results_W0.ipynb`). Job IDs: `jobs_chain.txt`.
