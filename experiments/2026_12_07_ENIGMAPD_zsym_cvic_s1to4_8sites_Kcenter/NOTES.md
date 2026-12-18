# ENIGMA-PD, 8 sites, scalar_K_center searched

Based on `2026_11_19_ENIGMAPD_zsym_cvic_s1to4_ppmistrat_nohypo` (W0, zsym, s in [1, 4], Z = 1..5, 200 trials per Z). Changes:

- **Sites:** + Christchurch and Graz (train), + Stellenbosch (val, next to the same PPMI half as 11-19).
- **scalar_K_center** searched in [0.01, 1], log scale (was fixed at 0.25; the prior is on log(scalar_K), so 0 is not possible).
- **max_iter** 100 (was 80; 46 of 200 Z = 4 trials stopped at the limit on 11-19).
- **Clinical dates** (`clinical_timing: by_date`): scores > 3 months from their MRI go to their own date, MRI time - gap
  (DPMoSt defines the gap as MRI - assessment). Runs up to 11-24 used MRI time + gap, the wrong side of the MRI. MoCA and
  TD / PIGD use their own signed gap at Singapore and Stanford (Stanford's sign is assumed to be the same). An
  assessment matched to several MRIs is now used once (Oxford: 138 -> 92 clinical-only visits).

CVIC is not comparable with 11-19: different training subjects and clinical visits.

## Cohort

891 train, 207 val (193 PPMI + 14 Stellenbosch).

| site | subjects | split | scans | mean scans | max |
|---|---|---|---|---|---|
| PPMI PD | 248 | 139 / 109 | 435 | 1.75 | 4 |
| PPMI prodromal | 184 | 100 / 84 | 251 | 1.36 | 3 |
| Christchurch | 171 | train | 196 | 1.15 | 3 |
| Stanford | 137 | train | 214 | 1.56 | 5 |
| Singapore | 127 | train | 223 | 1.76 | 3 |
| Oxford | 125 | train | 171 | 1.37 | 3 |
| Graz | 92 | train | 133 | 1.45 | 3 |
| Stellenbosch | 14 | val | 14 | 1.00 | 1 |

- Imaging z: DPMoSt normative z, adapted on each site's controls (Stellenbosch: only 9 controls).
- Christchurch: time from age at session (0.1 y); clinical matched by session, no gap known, kept on the MRI. Only 214 of
  576 PD scans have z-scores (likely the rule that a scanner version needs >= 9 controls).
- Graz: clinical matched on the scan date; MoCA converted from MMSE.

## Chain

`launch.sh`: workers -> fresh-fold CVIC rescore per Z -> select_z -> `figures/postrun.sge`. Job IDs: `jobs_chain.txt`.
Launched 2026-12-07 11:49.
