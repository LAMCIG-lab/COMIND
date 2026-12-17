# ADNI: time-localized (pulse) forcing

Model (Prof.'s formulation, `gate_kind: pulse`): subtype z drives node b with

    f_zb(t) = f_zb * phi((t - o_zb) / w) / m(w),   phi(r) = (1 - r^2)^3 on |r| < 1 (C^2)
    w = T sigma / (1 - sigma),  T = t_max = 40,  m(w) = mean of phi over a T-window

so `f_zb` is the mean forcing rate over a T-window for every width. sigma -> 1 is constant
forcing, sigma -> 0 a seeding delta at `o_zb`. The centres `o_zb` (`pulse_offsets_`) are fitted
with f in the cluster step (ridge `0.5 * lambda_offset * sum(o^2)`, lambda_offset = 1, bounds
+-t_max). sigma is searched by Optuna (log, 0.01-0.95). `gate_scope: all`: clinical scores are
pulsed too. Pulse fits start from the ungated init with every centre at 0 (the default
`pulse_start: peak`: forcing at its maximum at t = 0, half of each pulse before the timeline) and
scalar_K starting at 0.25 (`init_scalar_k_cap` 0.25; G0 started at 0.02). New runs use
`pulse_start: onset`; see ../2026_12_03_ENIGMAPD_pulse/NOTES.md for why.

One arm, P: the pulse with a free per-region kappa on every node, imaging and clinical (nests G0
at sigma -> 1). No kappa = 0 arm (decided 2026-12-03). Same data, seed, CV folds and fresh
rescoring folds as ../2026_12_01_ADNI_gate_params, so P pairs with its G0, G1, A and B.

Notebooks: `python scripts/build_analysis_notebook.py ADNI P 2026_12_03_ADNI_pulse --compare 2026_12_01_ADNI_gate_params`
(DS = ADNI).

Gradient check (tests/test_pulse.py): autodiff through RK4 equals the forward sensitivity
equations integrated on the same RK4 grid to round-off (~1e-11), and differs from the
tight-tolerance continuous sensitivities by RK4's discretization error (1e-8 to 4e-7 at the
fit's step 0.05 y), shrinking with the step.

## Results (2026-12-04)

200 trials per Z (Z=4: 199 complete, 1 FAIL: trial 169's worker died, marked FAIL by hand; best trial
39). Fresh-fold CVIC rescoring, ordered Tukey test (alpha 0.0125):

| Z | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| CVIC P | 464771 | 459573 | 454563 | 453043 | 451774 |
| P - G0 (same Z) | -1458 | +479 | -227 | -563 | -845 |

- **Selected Z = 5**, the top of the range (Z=4 vs larger: gap 1269, SE 379, p = 0.009), so a Z = 6
  check would be needed to call it.
- **Against the other arms (each at its own Z, paired):** P is lower than G0 (Z=4) by 1832 (SE 411),
  G1 (Z=4) by 1635 (SE 442), B (Z=3) by 4154 (SE 549), A (Z=3) by 7938 (SE 754). Best CVIC of any arm.
- **Fit:** pulse w = 5.30 y (sigma 0.117); fitted scalar_K 0.003; growth share inside the data window
  (5th-95th percentile of disease time): local kappa 0.955, network 0.043, forcing 0.002 (G0: 0.583 /
  0.127 / 0.289). The forcing share is ~0 because the pulses are over by t = 5.3 y and 92% of subjects
  have their baseline after that (Z=3: over by 3.1 y, 97%): the pulse sets the starting levels. Accelerating share 0.333 (G0 0.226), but
  the steepest point sits at x ~ 0.002 (G0 0.36): curves are steepest during the pulse, not sigmoid
  in mid-range.
- **pTau:** Spearman(disease time, CSF pTau) 0.261 train (n 804 visits), 0.452 val (n 213).
- **Subtypes:** train latest DX p = 0.02, APOE4 alleles p = 0.02, amyloid p = 0.68; none significant
  in val (DX p = 0.14, APOE4 p = 0.09).

Notebook: `analyze_results_P.ipynb` (executed 2026-12-04).

Caveats: centres started at 0 (`pulse_start: peak`) and stayed within about 0 - 2 y of it, so the
pulses are timed by the start, not by the data (see the ENIGMA-PD NOTES). `lambda_offset` = 1 is not a
small ridge: its pull is o per year, against data gradients of 1.3 (median) to 10.5 (max) per year at the
Z=3 fit, so late pulses were in effect not allowed; scalar_K started at 0.25
(G0: 0.02), though it ends near 0 either way.
