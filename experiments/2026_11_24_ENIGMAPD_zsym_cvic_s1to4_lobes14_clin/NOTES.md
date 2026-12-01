# ENIGMA-PD zsym CVIC, s in [1, 4], 14 SuStaIn-style composites, clinical = clin

For comparison with SuStaIn (Shawa et al. 2025, Brain Comms fcaf146: 6 cortical + 8 subcortical features,
L / R averaged). Sister run: `2026_11_24_ENIGMAPD_zsym_cvic_s1to4_lobes14_noclin`.

- **Biomarkers:** 14 imaging composites + MoCA, TD_mean, PIGD_mean (17 biomarkers).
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

## Launched 2026-11-24 15:56
Smoke 278933: SMOKE_OK (trial 0 cv_lse 0.544, 112 s). Jobs: workers 282518-282522, rescore 282523-282527,
select_z 282528, postrun 282529 (see jobs_chain.txt).
Code fix before launch: `fit_linear_cog_regression_multi` transposed a single-visit (1, n_cog) cog array,
crashing any trial where a subtype got exactly one visit (it also killed 2 workers in 11_19 and 8 in 11_09).

## Result
select_z (Tukey, Bonferroni 0.0125): **K=5**, every step rejected (4 -> 5 p = 0.004).
CVIC K1-5: 40622 / 38586 / 38675 / 38515 / 38193. Notebooks + figures built (POSTRUN_OK).
