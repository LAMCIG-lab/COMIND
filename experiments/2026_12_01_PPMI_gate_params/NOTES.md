# 2026_12_01 PPMI gated forcing, Phase 2: which parameters to fit

Plan: COMIND_gated_forcing_plan.md, Phase 2. Branch gated_f (commit d0ec3bf + gate_diagnostics,
uncommitted at launch; see each study's uncommitted.patch).

Data and estimator as 2026_11_17_PPMI_pooled_cvic (W0): PPMI pooled PD + prodromal, z-score inputs, 82 connected regions + MoCA / TD_mean / PIGD_mean (disconnected). Hyposmia (190) dropped from fitting and tuning; scored only as val_hyposmia_lse. zsym (s in [1, 3]), JAX backend, step 0.05,
inner_ftol 1e-7, 3 CV folds, 2 restarts, polish_f, seed 75. lambda_jsd searched (0.1-1000, log), as in 11_17.

Arms (2 x 2: gate x kappa on connected nodes; disconnected clinical nodes always keep a constant f
and their own free kappa):

| arm | gate | kappa (connected) | searched | start |
|---|---|---|---|---|
| G0 | none | free | lambda_f, lambda_kappa, lambda_scalar | init_scalar_k_cap 0.02 (current model) |
| G1 | none | 0 | lambda_f, lambda_scalar | scalar_K 0.25 |
| A | exp, tau searched 0.5-10 y (log) | 0 | lambda_f, lambda_scalar, gate_tau | scalar_K 0.25, sparse f: 3 seeds / subtype, dose 0.05 |
| B | exp, tau searched 0.5-10 y (log) | free | lambda_f, lambda_kappa, lambda_scalar, gate_tau | as A |

kappa 0 = kappa_mode "off" with kappa_scope connected. 200 trials per (arm, Z), Z = 1-5,
15 random startup. Workers per Z: 2 6 7 8 10. Launched 2026-12-01 13:33 (jobs.txt).

Readouts per trial (user_attrs, connected nodes only): f_frac_zero, f_n90, traj_inflection_frac,
traj_linear_r2, network_rate, gate_tau_effective; plus cv_cvic, cv_lse, val_lse, val_forecast.

Decision rule (plan 2.4): keep kappa = 0 unless B beats A on held-out CVIC by more than the
fold-to-fold spread (paired); A vs G1 = the gate's effect at kappa = 0 (CVIC, f_frac_zero,
traj_inflection_frac together).

Not run first: the synthetic recovery go / no-go (plan 1.9).

Results: (to fill in)
