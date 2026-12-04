# 2026_11_19 PPMI network role (pooled PD + prodromal, Z = 4, W0)

Goal: one network setting that holds on ADNI and PPMI. Runs the ADNI network-role arms
(../2026_11_19_ADNI_network_role) on the 2026_11_17_PPMI_pooled_cvic data, settings, seed
and folds (lambda_jsd searched, as there). 30 trials per arm; the reference W0 k4 had 100.

Arms: baseline, kappa_shared, kappa_off, prior_fixed (lambda_scalar 100), shared_prior
(shared kappa + lambda_scalar 100), sK_0.05 / 0.1 / 0.25 (scalar_K fixed), sK_0.1_Kperm1 /
sK_0.25_Kperm1 (node-permuted connectome), f_mtl (f only in entorhinal, hippocampus,
amygdala, parahippocampal), f_mtl_striatum (f_mtl + caudate, putamen, pallidum, accumbens;
also run on ADNI). Clinical f (MoCA, TD_mean, PIGD_mean) always free.



## Results (30/30, f_mtl_striatum 29; paired d vs best baseline trial, +- SE over 484 subjects)

| arm | d | scalar_K | f >= .01 | f = 0 |
|---|---|---|---|---|
| 11_17 W0 k4 (100 trials) | -17 +- 66 | 0.007 | 260 | 1 |
| baseline | 0 | 0.003 | 255 | 1 |
| shared_prior | +75 +- 77 | 0.034 | 274 | 3 |
| prior_fixed | +116 +- 68 | 0.037 | 259 | 3 |
| kappa_shared | +163 +- 91 | 0.014 | 280 | 1 |
| sK_0.05 | +459 +- 103 | 0.050 | 205 | 8 |
| kappa_off | +461 +- 134 | 0.026 | 290 | 3 |
| sK_0.1 | +1402 +- 204 | 0.100 | 175 | 61 |
| sK_0.1_Kperm1 | +1974 +- 221 | 0.100 | 199 | 48 |
| f_mtl_striatum | +5901 +- 423 | 0.177 | 21 | 300 |
| sK_0.25 | +6898 +- 440 | 0.250 | 0 | 309 |
| sK_0.25_Kperm1 | +7616 +- 462 | 0.250 | 170 | 117 |
| f_mtl | +7940 +- 430 | 0.077 | 4 | 301 |

Real K vs Kperm1 (paired): +571 +- 94 at sK 0.1, +718 +- 280 at sK 0.25.
shared_prior vs prior_fixed: -41 +- 65.

Same ordering as ADNI: the prior (alone or with one shared kappa) is free and settles scalar_K at
~0.035; scalar_K 0.1 costs ~1.4k, 0.25 ~6.9k; restricted f loses 5.9-7.9k; real wiring beats
shuffled. Seed stability (../2026_11_19_ADNI_network_role/seed_summary.py): ARI 0.57 / 0.79 /
0.82 / 0.58 for Z = 2-5, disease time r 0.82-0.91 (PPMI Z = 4 is the most stable, unlike ADNI).
