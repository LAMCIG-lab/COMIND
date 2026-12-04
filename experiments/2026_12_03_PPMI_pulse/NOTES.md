# PPMI: time-localized (pulse) forcing

Model (Prof.'s formulation, `gate_kind: pulse`): subtype z drives node b with

    f_zb(t) = f_zb * phi((t - o_zb) / w) / m(w),   phi(r) = (1 - r^2)^3 on |r| < 1 (C^2)
    w = T sigma / (1 - sigma),  T = t_max = 40,  m(w) = mean of phi over a T-window

so `f_zb` is the mean forcing rate over a T-window for every width. sigma -> 1 is constant
forcing, sigma -> 0 a seeding delta at `o_zb`. The centres `o_zb` (`pulse_offsets_`) are fitted
with f in the cluster step (ridge `0.5 * lambda_offset * sum(o^2)`, lambda_offset = 1, bounds
+-t_max). sigma is searched by Optuna (log, 0.01-0.95). `gate_scope: all`: clinical scores are
pulsed too. Pulse fits start from the ungated init with every centre at 0.

One arm, P: the pulse with a free per-region kappa on every node, imaging and clinical (nests G0
at sigma -> 1). No kappa = 0 arm (decided 2026-12-03). Same data, seed, CV folds and fresh
rescoring folds as ../2026_12_01_PPMI_gate_params, so P pairs with its G0, G1, A and B.

Notebooks: `python scripts/build_analysis_notebook.py PPMI_POOLED P 2026_12_03_PPMI_pulse --compare 2026_12_01_PPMI_gate_params`
(DS = PPMI_POOLED).

Gradient check (tests/test_pulse.py): autodiff through RK4 equals the forward sensitivity
equations integrated on the same RK4 grid to round-off (~1e-11), and differs from the
tight-tolerance continuous sensitivities by RK4's discretization error (1e-8 to 4e-7 at the
fit's step 0.05 y), shrinking with the step.

## Results

(to fill in)
