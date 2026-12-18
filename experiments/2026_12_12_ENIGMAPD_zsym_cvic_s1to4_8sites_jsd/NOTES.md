# ENIGMA-PD, 8 sites, lambda_jsd searched, on top of the 12-08 trials

Same data, model, split, CV folds and starts as `2026_12_08_ENIGMAPD_zsym_cvic_s1to4_8sites_narrow`. Added: `lambda_jsd`
(penalty on the Jensen-Shannon divergence between the subtypes' disease-time distributions; it pushes subtypes to
cover the same range of disease time) in [0, 10000], linear.

- `import_trials.py`: the 80 12-08 trials per K go into each study unchanged, at lambda_jsd = 0 (as fitted); trial
  npz files are linked. Then 16 queued trials per K (best 4 12-08 settings x lambda_jsd 1000 / 2500 / 5000 / 10000),
  then TPE, to 160 trials per K. K = 1: imported only, no new trials (JSD needs two subtypes); its 12-08 rescore is reused.
- `_jsd_check/`: Dec 8 K = 4 trial 34 refitted at lambda_jsd 0 / 1 / 10 / 100 / 1000 / 10000. 1-100: no systematic
  change (between-subtype beta JSD 0.14-0.15, as at 0). 1000: 0.10. 10000: 0.06, subtype betas no longer differ
  (Kruskal p = 0.75; subtype 4 median 22.1 -> 16.3 y). Hence the wider range (asked for 0-10).

## Chain

`launch.sh`: import -> workers (K = 2-5) -> fresh-fold CVIC rescore -> select_z -> `figures/postrun.sge` (builds the
notebook, adds the beta-by-site section, runs it). Job IDs: `jobs_chain.txt`.
