# ENIGMA-PD, 8 sites, scalar_K_center searched: K = 3, 4, 5 on the original Oxford file

Same trials as `2026_12_07_ENIGMAPD_zsym_cvic_s1to4_8sites_Kcenter` (`trials/` are links to it). Made because Emile re-saved
`data_oxford_pd.csv` on 2026-12-08 at 03:30, mid-run: 49 scans and 2 subjects fewer, and `timedif_clinical` is now
clinical - MRI (was MRI - clinical), which puts Oxford scores on the wrong side of the MRI under `clinical_timing: by_date`.

- **Read the new file:** K = 1 (all), K = 2 (tasks 29-36; tasks 16-28 crashed during the re-save), the first K = 4 rescore.
- **Read the original file:** the K = 3, 4, 5 searches (200 trials each) and the K = 3 and 5 rescores.
- **Data here:** `$COMIND_DATA/enigma_pd_2026_12_07`, Oxford rebuilt by `rebuild_oxford.py` (parent folder); other sites are
  links to Emile's folders. Same subjects and scans; training error within 0.03% of the saved one. One clinical assessment
  of each of 2 Oxford subjects is missing.
- **K = 4 rescore** redone on the rebuilt data (job 35822).
- K = 2 (34933) and its rescore, select_z and postrun were cancelled on 12-08. Requeue on the rebuilt data; K = 1 too.

## Result (preliminary: K = 1 and 2 not compared)

| K | trial | fresh-fold CVIC | cv_lse | val_lse |
|---|---|---|---|---|
| 3 | 106 | 295803.7 | 0.7581 | 0.8083 |
| **4** | **177** | **294125.9** | **0.7443** | **0.8062** |
| 5 | 149 | 293955.9 | 0.7373 | 0.7909 |

Ordered Tukey: 3 vs larger p < 0.001; 4 vs 5 gap 170, SE 238, p = 0.31 -> K = 4. final scalar_K 0.0057 (centre 0.074).

- NSD-positive, disease time vs stage (4+ merged): val tau = 0.187, p = 0.011 (n = 115); train tau = 0.146, p = 0.043.
- Val subtype vs site p = 0.25, TD/PIGD class p = 0.64, genetic subgroup p = 0.58.
- Prodromal vs PPMI PD disease time: median 15.8 vs 15.4 in val, p = 0.52.

`analyze_best_model.ipynb` (K = 4, outputs saved), `quick_K5.ipynb` (K = 5, main figures), PNGs in `figures/`.
