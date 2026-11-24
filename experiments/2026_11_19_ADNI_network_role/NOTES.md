# 2026_11_19 ADNI network role (Z = 4, W0)

Question: the 11_04 fits put almost all spread into f and per-region kappa
(trial 27: scalar_K = 0.010, kappa median 0.07, f > 0 in all 336 entries).
Is that what the data want, or where EM ends up? Each arm restricts the
network side of the model and searches the remaining penalties.

Code: branch `network_role_tests`. New SubtypingEM options (JAX only, defaults =
unchanged model): `kappa_mode` ("per_region" | "shared" | "off"),
`scalar_K_fixed`, `f_mask`; config key `f_free_regions` (name substrings,
clinical f always free). YAML: quote "off" (unquoted it parses as False).

Arms (30 trials each, same seed / folds / data as 2026_11_04_ADNI_zsym_cvic W0):
- baseline: unchanged model, same budget
- kappa_shared, kappa_off
- sK_0.05, sK_0.1, sK_0.25: scalar_K held fixed (profile)
- prior_fixed: lambda_scalar = 100 (center 0.25), not searched
- f_mtl: f only in entorhinal, parahippocampal, hippocampus, amygdala (+ clinical)
- f_mtl_kappa_off: f_mtl with kappa = 0

Compare: cv_cvic (lower is better; comparable with the 11_04 W0 k4 journal),
val_lse, final_scalar_K, n_f_active, f_kkt.

## Results (all arms 30/30 trials, no failures)

Best-cv_cvic trial per arm. dCVIC is the paired per-subject difference vs baseline
(534 training subjects, held-out log densities from the CV folds), SE = sqrt(n)*sd.

| arm | dCVIC | SE | cv_lse | val_lse | scalar_K | f >= .01 | f = 0 |
|---|---|---|---|---|---|---|---|
| 11_04 W0 k4 (80 trials) | -370 | 161 | 0.980 | 0.934 | 0.010 | 298 | 0 |
| baseline | 0 | - | 0.982 | 0.937 | 0.001 | 283 | 0 |
| prior_fixed | +119 | 92 | 0.983 | 0.942 | 0.046 | 265 | 6 |
| sK_0.05 | +179 | 145 | 0.984 | 0.938 | 0.050 | 267 | 7 |
| kappa_shared | +407 | 326 | 0.985 | 0.941 | 0.006 | 330 | 0 |
| kappa_off | +872 | 283 | 0.988 | 0.941 | 0.037 | 330 | 0 |
| sK_0.1 | +1013 | 213 | 0.988 | 0.947 | 0.100 | 248 | 29 |
| sK_0.25 | +9360 | 703 | 1.042 | 1.005 | 0.250 | 105 | 134 |
| f_mtl | +10461 | 702 | 1.058 | 1.064 | 0.147 | 30 | 299 |
| f_mtl_kappa_off | +20046 | 913 | 1.123 | 1.069 | 0.310 | 20 | 314 |

- scalar_K up to ~0.05 is free (prior_fixed, sK_0.05 within 1.3 SE of baseline);
  0.1 costs ~1000 (4.8 SE); 0.25 costs ~9400. The profile is flat at the bottom
  and then rises steeply.
- One shared kappa is as good as per-region kappa (1.2 SE); removing kappa costs ~900.
- Medial-temporal-only forcing is strongly rejected (+10k, +20k), even though
  scalar_K rises to 0.15-0.31 there.
- More network does sparsify f (zeros 0 -> 7 -> 29 -> 134 as scalar_K goes
  0.05 -> 0.25), but only where CVIC gets worse.
- The ref beats baseline by 370 (2.3 SE) with 80 vs 30 trials: search budget
  matters at about this scale.

Synthetic check (experiments/2026_11_19_network_role_synthetic, Z = 2, 400 subjects):
with a network truth (2 seeds per subtype, scalar_K 0.3), the unrestricted model also
lands at scalar_K ~0.02, but the true restriction (seed f mask + kappa off) wins by
~900 CVIC. So CVIC can detect a network-driven truth when the right restriction is
offered; on ADNI the MTL restriction loses by 10k+, the opposite of that signature.

## Follow-up 2 (all 30/30; summarize_arms.py now prints the paired d +- SE)

Null connectomes (make_null_K.py: node-label permutations, uniform 1/81). Paired, real K vs null
at the same fixed scalar_K or mask:

| comparison | dCVIC (null - real) | z |
|---|---|---|
| sK 0.1: Kperm1 / Kperm2 / Kunif | +579 / +619 / +316 | 3.6 / 3.7 / 1.9 |
| sK 0.25: Kperm1 / Kperm2 / Kunif | +1785 / +2296 / +2131 | 6.2 / 7.6 / 6.5 |
| f_mtl, Kperm1 | +2757 | 7.5 |
| f_top14, Kperm1 | +2459 | 5.6 |

The real wiring beats shuffled and uniform coupling whenever the network carries spread.

Seed sets (vs baseline): f_braak14 (28 regions) +7601, f_top26 (data-chosen) +7812,
f_mtl_striatum +10129, f_top14 +10758. Every restricted-f model loses by 7.6k+.
shared_prior +483 +- 310 vs baseline; shared_prior - prior_fixed = +365 +- 307 (paired).

Seed stability (seed_stability.py / seed_summary.py; best 11_04 W0 trial per Z, 8 k-means seeds):
ARI between seeds 0.91 (Z=2), 0.57 (Z=3), 0.41 (Z=4), 0.39 (Z=5); fits within ~1% of each
other; disease time r 0.96-0.995. scalar_K falls with Z: 0.10, 0.045, 0.013, 0.011.

Synthetic null-K power check (../2026_11_19_network_role_synthetic, jobs 48-57): network truth,
fit at sK 0.3: true K +3328 vs Kperm1/2/unif +7774/+7556/+7477 (vs best); seed mask + kappa off:
true K 0 vs Kperm1 +9564. Local truth: no consistent preference (Kperm within +-800).

Why f is dense at all: ../2026_11_19_zsym_healthy_offset/NOTES.md (zsym's climb to normal).
