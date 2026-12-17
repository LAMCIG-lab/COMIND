# PPMI: time-localized (pulse) forcing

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
rescoring folds as ../2026_12_01_PPMI_gate_params, so P pairs with its G0, G1, A and B.

Notebooks: `python scripts/build_analysis_notebook.py PPMI_POOLED P 2026_12_03_PPMI_pulse --compare 2026_12_01_PPMI_gate_params`
(DS = PPMI_POOLED).

Gradient check (tests/test_pulse.py): autodiff through RK4 equals the forward sensitivity
equations integrated on the same RK4 grid to round-off (~1e-11), and differs from the
tight-tolerance continuous sensitivities by RK4's discretization error (1e-8 to 4e-7 at the
fit's step 0.05 y), shrinking with the step.

## Results (2026-12-04)

200 complete trials per Z. Fresh-fold CVIC rescoring, ordered Tukey test (alpha 0.0125):

| Z | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| CVIC P | 173872 | 170887 | 169246 | 168827 | 168267 |
| P - G0 (same Z) | -571 | -431 | +36 | +261 | -43 |

- **Selected Z = 4** (Z=4 vs larger: gap 560, SE 199, p = 0.024 -> stop).
- **Against the other arms (each at its own Z, paired):** tied with G0 (Z=4; G0 lower by 261,
  SE 188); P lower than G1 (Z=5) by 331 (SE 265), B (Z=3) by 1906 (SE 275), A (Z=3) by 7750 (SE 479).
- **Fit:** pulse w = 0.69 y (sigma 0.017): a short kick, then autonomous growth; fitted scalar_K
  0.002; growth share inside the data window (after the pulse): local kappa 0.952, network 0.048, forcing ~0 (G0: 0.017 / 0.315 / 0.668).
  Accelerating share 0.373 (G0 0.055); steepest point at x ~ 0.
- **NSD (Kendall tau, NSD-positive):** train 0.154 (p = 0.002, n 247), val 0.194 (p = 0.06, n 61;
  PD only 0.312, p = 0.006), hyposmia 0.046 (p = 0.60). Not stable across Z: val tau is -0.16 to
  -0.03 at Z = 1, 2, 3, 5.
- **H&Y:** tau 0.098 train (p = 0.007), 0.016 val. PD vs prodromal AUC 0.57 train, 0.47 val.
- **Subtypes:** baseline NSD stage p = 0.008 train, 0.002 val; cohort p = 0.001 train, 0.03 val;
  genetic subgroup p = 0.12 train, 0.11 val; TD/PIGD p = 0.61 / 0.09.

Notebook: `analyze_results_P.ipynb` (executed 2026-12-04).

Caveats: centres started at 0 (`pulse_start: peak`) and stayed within about 0 - 2 y of it, so the
pulses are timed by the start, not by the data (see the ENIGMA-PD NOTES); scalar_K started at 0.25
(G0: 0.02), though it ends near 0 either way.
