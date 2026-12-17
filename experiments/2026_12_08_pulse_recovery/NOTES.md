# Can the fit find known pulse centres? (ADNI-size recovery test, 2026-12-08)

Why: in the finished ADNI / PPMI pulse runs the centres stayed at their start (0). Is the timing missing from the
data, or does the optimizer not look? Companion notebook for the small-system version, the summary tables and the
figures: `notebooks/synthetic-experiments/2026_12_08_pulse_recovery/2026_12_08_pulse_recovery.ipynb`.

## Design

`recover.py` simulates ADNI from the Z=3 pulse fit of `../2026_12_03_ADNI_pulse` (trial 148): its kappa, s,
scalar_K, subtypes and disease times, the real visit times and missing entries, half its f (there half of every pulse
was cut off at t = 0) and the noise of its residuals. The true pulse centres are

- **spread**: each region x subtype drawn from U(w, 20) years, w = 5.3 y (sigma 0.117), or
- **null**: all at w.

Each fit is given the true sigma and compared with the truth: subtypes (ARI), disease times, centres (after removing
each subtype's free time shift: moving all pulses and all subjects of a subtype together changes nothing), how far the
centres moved, and the range of centre values the gradient optimizer tried (`tried_span`). Noise x 1 and x 0.1, 3 seeds.

| method | start | what it does |
|---|---|---|
| `oracle`, `oracle_lm` | the truth | production step; `_lm` a well-scaled local solver. The best known fit. |
| `peak_r1` | centres at 0, ridge 1 | the finished ADNI / PPMI runs |
| `onset_r1`, `onset_r.01`, `onset_r.0001` | centres at min(w, 20), ridge 1 / 0.01 / 0.0001 | the running `../2026_12_08_ADNI_pulse_free_centres` searches this ridge between 0.001 and 1 |
| `wide_r.01` | near-constant pulses, centres mid-timeline | narrows sigma to its target over 15 iterations |
| `lm_r.01` | onset | (f, centre) of every region by Levenberg-Marquardt (`pulse_scan.py`), then the production step |
| `scan_r.01` | onset | `lm` plus a search: every region tries start centres 0, 2, ..., 40 y, keeps the best |
| `scanb_r.01` | onset | `scan`, and every subject tries disease times 0, 0.5, ..., 40 in every subtype (`estep_mode: joint_grid`) |

`real <fold> <method>` runs the same methods on real ADNI Z=3 (P's chosen hyperparameters, the three rescoring folds)
and scores the held-out CVIC; `@<sigma>` changes the pulse width and `+obj` stops the EM on the penalized objective it
minimizes instead of on the plain squared error (see the caveat below). `bounds.py` computes the smallest standard
errors the data allow (Cramer-Rao), at the ADNI fit and at the simulated truth. `converge.py` refits the chosen G0 and P
trials (Z = 3, 4, 5) on their rescoring folds until they really converge (up to 400 iterations, stopping on the
penalized objective).

Run: `qsub -t 0-17 -l nodes=<host>:ppn=1 -v COMIND_ROOT=$PWD,JOBS=jobs.txt recover.pbs` from the repo root's
`experiments/2026_12_08_pulse_recovery` (jobs.txt: the simulated and real fits; jobs2.txt: pulse widths and `+obj`;
jobs_converge.txt with `SCRIPT=converge.py`). Then `python summarize.py`.

## Results (2026-12-08)

### Simulated ADNI, true centres spread over 5-20 y (noise x 1, mean of 3 seeds)

"SSE above the truth" compares with the error at the true parameters and disease times; a fit should come out below it
(it follows some of the noise). "Moved" is the median distance of a centre from its start; "r" and "centre error"
compare the fitted centres with the true ones after removing each subtype's free time shift.

| fit | SSE above the truth | moved (y) | r | centre error (y) | ARI |
|---|---|---|---|---|---|
| start at 0, ridge 1 (the finished runs) | +11,588 | 0.5 | 0.15 | 3.1 | 0.82 |
| start at w, ridge 1 | +9,184 | 0.7 | 0.46 | 2.5 | 0.80 |
| start at w, ridge 0.01 | +6,418 | 0.6 | 0.53 | 2.5 | 0.97 |
| start at w, ridge 0.0001 | +5,764 | 0.8 | 0.48 | 2.4 | 0.95 |
| start wide, narrow over 15 iterations | +2,509 | 2.9 | 0.86 | 1.6 | 0.98 |
| + well-scaled local solver for (f, centre) | -28 | 5.3 | 0.57 | 1.8 | 0.98 |
| + every region tries 21 start centres | -461 | 5.4 | 0.65 | 1.4 | 0.99 |
| + every patient tries disease times 0-40 y | -870 | 3.5 | 0.89 | 0.7 | 0.99 |
| started at the truth (best known) | -1,274 | 0.3 | 0.99 | 0.4 | 0.99 |

- **The current optimizer only tries nearby values.** It moves a centre by about half a year from wherever it starts,
  even when the ridge is nearly off (0.0001), and leaves 5,800-11,600 of SSE on the table. The same holds at a tenth
  of the noise (moved 1-2.7 y, r 0.1-0.4): it is the optimizer, not the noise.
- **A better-scaled solver plus a search finds the pulses**: the full search gets r 0.89 and 0.7 y centre error, at about 1.5x
  the time per fit (20 vs 13 min). At a tenth of the noise it reaches 0.35 y and an SSE 198 above the truth.
- **Starting wide and narrowing** (change 3) gets the order of the centres right (r 0.86; 0.96 at a tenth of the noise) but still ends above the truth,
  is three times slower, and loses subtypes when all the true centres are equal (ARI 0.69 vs 0.98 for the full search).
- **With all true centres equal, the search still spreads them by about 1 y** (SD 1.0-1.4 y, where the truth has none):
  that is the uncertainty of the centres, so do not read order into differences below about a year.

### What the ADNI data can tell at best (`bounds.py`, Cramer-Rao)

- Simulated, pulses spread over 5-20 y: a centre to +-0.4 y (median; 91 % of them to within 1 y), f to +-9 %.
- At the finished Z=3 fit: a centre to +-4.5 y (median), none to within 1 y, and f not at all. The reason is when the
  pulses are over: by 1-8 y in every finished fit, while the median visit is at 15-16 y and only 0.2-9 % of the visits
  fall during a pulse (`adni_windows.py`). After a pulse is over only the state it left matters, one number per region,
  so f, centre and width cannot all be read off it.

### Real ADNI (Z=3, the finished run's hyperparameters, its three rescoring folds; paired by held-out subject)

| fit | training SSE | CVIC | minus the finished run (SE) | centres, 5 / 50 / 95 % (y) |
|---|---|---|---|---|
| finished run (start at 0, ridge 1; w = 3.1 y) | 316,300 | 454,563 | 0 | 0 / 0 / 0 |
| start at w, ridge 0.01 | 318,530 | 456,441 | +1,878 (311) | 2 / 3 / 5 |
| start wide, narrow (run to convergence) | 317,233 | 455,812 | +1,249 (308) | 3 / 13 / 19 |
| every region tries 21 start centres | 317,929 | 456,196 | +1,633 (311) | 1 / 2 / 6 |
| full search: centres and disease times | 308,964 | 454,491 | -73 (360) | 1 / 2 / 4 |
| full search, w = 10 y | 308,174 | 454,685 | +122 (415) | 1 / 3 / 11 |
| full search, w = 20 y | 344,850 | 466,514 | +11,951 (997), bad local optimum | 1 / 8 / 22 |
| full search, w = 40 y | 308,744 | 454,858 | +295 (500) | 0 / 12 / 28 |
| full search, w = 360 y (constant forcing) | 310,757 | 455,111 | +548 (451) | 19 / 20 / 21 |

- The full search fits the training data 2.3 % better than the finished run but predicts new subjects equally well. Where
  the pulses sit, or whether the forcing is a pulse at all, does not change the held-out score at Z=3 (every width that
  converged is within 1.3 SE of the finished run).
- The onset start of the running study (`../2026_12_08_ADNI_pulse_free_centres`) scores 1,878 worse than the start at 0 at
  these hyperparameters. That study tunes its own hyperparameters, so this is a warning, not its result.

### Is the pulse (P) better than constant forcing (G0)? (`converge.py`)

The finished G0 fits at Z >= 2 stopped at the 80-iteration cap, and P fits stopped as soon as the plain SSE stopped falling
although the EM minimizes SSE plus penalties. Refitted until converged, on the same folds:

| Z | CVIC G0 | CVIC P | P - G0 (SE), finished | P - G0 (SE), converged |
|---|---|---|---|---|
| 3 | 454,706 | 454,606 | -227 (379) | -101 (399) |
| 4 | 453,318 | 453,051 | -563 (354) | -267 (345) |
| 5 | 452,325 | 451,785 | -845 (392) | -540 (386) |

P is ahead at every Z, but by at most 1.4 SE, so it is not established that the pulse predicts better than constant
forcing. The reported lead of P (Z=5) over G0 (Z=4), 1,832 (SE 411), is mostly the extra subtype; converged it is 1,533
(SE 405). At the same Z it is 540 (SE 386).

## What this means for the model

- The EM stops on the plain SSE although its steps minimize SSE plus penalties. Stopping on the penalized objective
  instead changed P's scores by 0-42 CVIC, so it has not mattered so far. The 80-iteration cap did: run to convergence,
  G0 improved by 84 / 288 / 295 (Z = 3 / 4 / 5).
- The centres need a search (or a better-scaled solver), not a gradient step from one start. `pulse_scan.py` is the code
  that worked here; `estep_mode: joint_grid` is the existing option for the disease times.
- Identifiability limits what a search can buy on ADNI: the pulses end before the visits, so only the state they left is
  seen. To learn their timing the visits would have to cover the pulses, e.g. a cohort followed from before onset.
