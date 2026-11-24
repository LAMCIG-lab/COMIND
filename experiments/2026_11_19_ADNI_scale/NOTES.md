# 2026_11_19 ADNI scale (Z = 4, W0)

ADNI twin of 2026_11_19_PPMI_pooled_cvic_scale: 2026_11_04_ADNI_zsym_cvic W0 with obs_model
scale instead of zsym (x = 0 is the normative mean, z = 0). Z = 4, 30 trials, same seed and folds,
so cv_cvic is comparable with the 11_04 W0 k4 study and 2026_11_19_ADNI_network_role.
Why: see ../2026_11_19_zsym_healthy_offset/NOTES.md (under zsym, healthy z = 0 sits at x = 0.5, so
f has to lift every region half-way before any data; zsym's CVIC edge comes from z < -0.5 values).



Result (29 trials): best cv_cvic +9852 +- 1441 vs 11_04 W0 k4 (paired); scalar_K 0.063; f exact
zeros 118 / 336 (zsym 0); val_lse 0.997 vs 0.934. Details in ../2026_11_19_zsym_healthy_offset/NOTES.md.
