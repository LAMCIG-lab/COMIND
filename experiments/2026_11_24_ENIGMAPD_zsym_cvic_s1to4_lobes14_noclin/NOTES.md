# ENIGMA-PD zsym CVIC, s in [1, 4], 14 SuStaIn-style composites, clinical = noclin

For comparison with SuStaIn (Shawa et al. 2025, Brain Comms fcaf146: 6 cortical + 8 subcortical features,
L / R averaged). Sister run: `2026_11_24_ENIGMAPD_zsym_cvic_s1to4_lobes14_clin`.

- **Biomarkers:** 14 imaging composites only (no clinical biomarkers; MoCA / TD / PIGD kept as metadata).
- **Composites** (`scripts/build_enigma_composites.py` -> `$COMIND_DATA/enigma_pd_composite/data_<site>_z.csv`,
  slim files with only participant_id, session_id, time, the regional z and the composites):
  - frontal (11 DK regions), parietal (5), temporal (9), occipital (4), cingulate (4): per hemisphere the
    surface-area-weighted mean of the regional normative z (as Emile's `3_merge_lobes_ppmi.ipynb`), then L / R mean;
  - insula, putamen, caudate, thalamus, pallidum, hippocampus, amygdala, accumbens, lateral ventricles: L / R mean;
  - |z| > 5 cells masked before averaging (weights re-normalised over the regions present).
- **Not re-standardised** (option 3): no healthy-control z exists, so a composite keeps mean 0 but its SD is < 1 in
  controls. In patients, composite SD / mean regional SD: cortical lobes 0.66-0.84, insula 0.91, subcortical and
  ventricles 0.91-0.98. Magnitudes across composites are therefore not on one common z scale.
- **Connectome:** `K_13_composite_log_row.csv` from the raw IIT streamline counts (`IIT_connectivity_matrix.txt`,
  88 nodes): summed over member-region pairs (both hemispheres), within-group edges dropped, log1p, row-normalised;
  no kNN (13 nodes, all 78 edges nonzero). Lateral ventricles disconnected.
- **Cohort and split:** as `2026_11_19_ENIGMAPD_zsym_cvic_s1to4_ppmistrat_nohypo` (Hyposmia excluded; PPMI PD +
  prodromal 50 / 50 on NSD x subgroup). Train 628 (Oxford 125, Singapore 127, Stanford 137, PPMI PD 139,
  prodromal 100), val 193 (PPMI PD 109, prodromal 84). Same subjects as the regional run.
- **Search:** W0, 200 trials per Z, Z = 1..5, workers 5 / 9 / 14 / 19 / 25. Chain: workers -> fresh-fold CVIC
  rescore -> select_z (Tukey) -> `figures/postrun.sge` (both notebooks with the K=2 -> 3 / 4 rule, all figures;
  no brain maps, which need the 82 DK regions). Job IDs: `jobs_chain.txt`.

## Smoke 2026-11-24
Smoke 278934 failed: single-visit subtype hit the `fit_linear_cog_regression_multi` transpose bug (fixed, see
tests/test_cog_regression_single_obs.py). Re-smoke 282530 -> smoke2.log; launch.sh runs automatically only on SMOKE_OK.
Re-smoke 282530: SMOKE_OK. Launched 2026-11-24 16:00: workers 282546-282550, rescore 282551-282555,
select_z 282556, postrun 282557 (see jobs_chain.txt).

## Result
select_z (Tukey, Bonferroni 0.0125): **K=4** (4 -> 5 p = 0.12, not rejected).
CVIC K1-5: 32657 / 30621 / 30682 / 30203 / 30085. First postrun failed (builder divided by N_CLIN = 0);
fixed and re-run as job 1330 -> figures/postrun2.log, POSTRUN_OK.
