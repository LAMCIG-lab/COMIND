# ENIGMA-PD zsym CVIC, s in [1, 4], PPMI PD + prodromal stratified split, Hyposmia excluded

Same as `2026_11_09_ENIGMAPD_zsym_cvic_s1to4_ppmistrat`, except the PPMI prodromal **Hyposmia** subgroup is
dropped entirely (`exclude_subgroups: [Hyposmia]`): before the split, so they are in neither train nor val and
do not enter the clinical z reference. In the 11-09 run they were train-only.

- Sites: ppmi_pd, ppmi_prodromal, singapore, stanford, oxford. W0 only, 200 trials per Z, Z = 1..5.
- Split: PPMI PD + prodromal 50 / 50 stratified on final NSD stage (2a / 2b apart, 4+) x subgroup; PPMI without
  an NSD label and strata of 1 go to train; the other three sites are all train. Same seed as 11-09.

## Cohort (dry run, 2026-11-19)
| | train | val |
|---|---|---|
| Oxford | 125 | |
| Singapore | 127 | |
| Stanford | 137 | |
| PPMI PD | 139 | 109 |
| PPMI prodromal | 100 | 84 |
| **Total** | **628** | **193** |

- Hyposmia subjects excluded after cleaning: 111 (190 in the raw prodromal file; Hyposmia only occurs there).
- Val is the same 193 subjects as in the 11-09 run (Hyposmia was never in val); train lost the 111 Hyposmia.
- Train only by rule: 41 PPMI without an NSD label, 6 singleton strata.

## Chain
`launch.sh`: workers -> fresh-fold CVIC rescore -> select_z (Tukey) -> `figures/postrun.sge`, which builds
`analyze_results_W0.ipynb` and `analyze_prodromal.ipynb` (`--bump-k2`: if Tukey picks Z=2, use Z=3, or Z=4 if
Z=3 has a higher CVIC than Z=2) and saves every figure into `figures/notebook/` and `figures/prodromal/`.
Job IDs: `jobs_chain.txt`.

Launched 2026-11-19 09:57: workers 249837-249841, rescore 249842-249846, select_z 249847, postrun 249848.

## PPMI feature export (2026-12-03)
`export_ppmi_comind_features.py` -> `ppmi_comind_features/`: the PPMI PD and prodromal CSVs with COMIND columns
appended (hard placement, `transform_soft` per-subtype beta / proba / LSE, CVIC posterior, disease time per row),
for NSD-stage prediction models. Hyposmia placed out-of-sample. Column guide: `ppmi_comind_features/COLUMNS.md`.
