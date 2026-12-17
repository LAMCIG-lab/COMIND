# ADNI: s in [1, 4], alpha 0.005, and a constant-like pulse start (arms WNJ, GC; 2026-12-17)

The professor's notes of the 2026-12-17 meeting: bound the clipping level s to [1, 4] (it was [1, 3]) and lower the alpha of
the ordered Tukey test that chooses Z, and start the pulses as wide, constant-like curves. Same data, seed and folds as
`2026_12_15_ADNI_W_gp` (train 534, val 134), so both arms pair per subject with that run.

| arm | as | change |
|---|---|---|
| WNJ | WNJ of 2026_12_15_ADNI_W_gp | s in [1, 4] |
| GC | GR of 2026_12_15_ADNI_W_gp (one fitted width, RMS forcing penalty) | s in [1, 4]; centres start at and are pulled to t = 0 (`pulse_start: peak`); start width searched in sigma 0.5 - 0.95 (w = 40 - 760 y) |

Read pairwise: WNJ - WNJ of 2026_12_15 (the s bound), GC - GR of 2026_12_15 (s bound and start).

Why: in every arm and Z of 2026_12_15, 7 - 35 of the 84 clipping levels (typically about 20) sat at the upper bound 3.
Alpha: 0.05 was calibrated on Boris's synthetic runs with an older model, before zsym; lowered tenfold to 0.005
(0.00125 per test). On 2026_12_15 that changes only WN (4 -> 3); WNJ stays at 5 (p 0.0011 at Z = 4).

Why GC starts with `peak`: with `pulse_start: width` (GR) a wide pulse is centred far beyond the timeline, so on [0, 40] it
delivers almost nothing (sigma 0.9: g <= 0.009), not constant forcing. Centred at t = 0 a wide pulse is constant to within
1% (sigma 0.95) or 4% (sigma 0.9) over the timeline, the professor's sigma -> 1 limit. In GR the fitted width stayed near its
start (wide starts: start w 65 - 96 y, fitted 49 - 99 y), so the start range matters. A narrowed GC pulse peaks at t = 0;
the fixed-width arms of 2026_12_15 slid their largest pulses there anyway (median 5 - 8 y before t = 0).

Z is chosen at alpha 0.005: `select_z.py` default.

## Running it

Code: `/home/dsemchin/COMIND_s4` (a clone of gated_f at the commit that added this folder), env `comind-optuna`. Results
live in `/home/dsemchin/COMIND_experiments/2026_12_17_ADNI_s4` (linked from the checkouts). At most 100 cores: another
user runs FreeSurfer on orpheus over the winter break.

    python scripts/submit_arms.py $X/config.yaml --n-subtypes 1 2 3 4 5 --workers 3 6 10 12 15    # 46 jobs per arm, 92 in all

Afterwards, per arm: `scripts/rescore_cvic.py`, `scripts/select_z.py` (alpha 0.005), `scripts/build_analysis_notebook.py ADNI
<arm> 2026_12_17_ADNI_s4`.

## Results

(to fill in)
