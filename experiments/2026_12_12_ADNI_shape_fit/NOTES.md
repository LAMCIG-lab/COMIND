# ADNI: fitted pulse width and a width-centred ridge (arms W, G, S, R, SR; 2026-12-12)

The professor's note of 2026-12-11, on the free-centres run (`2026_12_08_ADNI_pulse_free_centres`, chosen Z = 4):
the fitted forcing came out nearly constant because the shape sigma was a hyperparameter set once per trial,
not a parameter fitted like s; and the ridge on the pulse centre pulled every centre to the middle of the timeline.
His to-do: (a) make the ridge target w, the pulse's half-width; (b) fit the shape. Both follow the handoff note
(`SUMMARY.md`, section 6: "If tau_i = 0 should mean 'full pulse starting at t = 0' ... centre the pulse at tau_i + w";
section 2: one more parameter "if sigma is estimated").

Why the old ridge pulled to the middle: with `pulse_start: onset` the centre's start and ridge target was
min(w, t_max / 2), so any pulse wider than 20 y was pulled to 20 y. At the 2026_12_08 Z = 4 fit (w = 185 y, ridge 0.90)
every centre stayed at 20.00 y. Where the ridge was weak and the pulse narrow (its Z = 5 fit: w = 7.4 y, ridge 0.003)
the centres did move, 316 of 420 by more than 1 y, mostly earlier.

## Model and arms

Code: the copy `/home/dsemchin/COMIND_shape_fit` (branch `shape_fit`, not committed; built on the centre-search copy,
whose centre search is not used here). Same data, seed, CV folds and fresh rescoring folds as the earlier ADNI runs,
so CVIC pairs by subject with them.

    f_zb(t) = a_zb phi((t - o_zb) / w_zb) / m(w_zb),   o_zb = onset_zb + w_zb,   ridge 0.5 lambda_offset sum(onset^2)

- (a) `pulse_start: width`: every centre starts at its own w and the ridge pulls it back to w, with no cap, so a
  pulse of any width starts at t = 0 unless the data move it. Bounds: onset `o - w` in [-40, 40] y.
- (b) `pulse_shape`: log w is fitted jointly with the magnitudes and centres in the cluster step (L-BFGS-B, JAX
  autodiff through RK4), no penalty, sigma kept in [0.01, 0.95] (w 0.4-760 y). The searched `gate_sigma` is the
  start.
- A consequence of (a) to keep in mind: with the centre held near w, a very wide pulse no longer looks constant on
  the timeline. Its onset sits at t = 0, so over 0-40 y it is the slowly rising first part of the bump (at w = 185 y
  and onset 0 the push at 40 y is about 6% of its peak). The family still holds a broad bump over the whole timeline
  (w about 20 y), but the near-constant forcing of 2026_12_08 is only reachable by moving the onset far before 0,
  against the ridge and the onset bound of -40 y.

| arm | pulse width | fitted widths |
|---|---|---|
| W | one w per trial from the search (a only) | 0 |
| G | fitted, one for every pulse (the handoff note's global sigma) | 1 |
| S | fitted per subtype | Z |
| R | fitted per region, shared by the subtypes | 84 |
| SR | fitted per subtype and region | 84 Z |

Everything else as 2026_12_08 P: zsym, kappa free per node, `gate_scope: all`, search over lambda_f, lambda_kappa,
lambda_scalar, gate_sigma and lambda_offset (log 1e-3 - 1), 200 trials per Z, Z = 1-5, CVIC on 3 folds.
W against 2026_12_08 P is the effect of (a); G-SR against W is the effect of fitting the width, and the arms
against each other say whether the width needs to differ by subtype, by region or both.

Tests: `tests/test_pulse_shape.py` (gradients of the magnitudes, onsets and log-widths against finite differences;
per-pulse widths against scalar-width solves; fits for every scope; save / load / transform / CVIC; recovery of two
subtype widths in one cluster step). 2026-12-12 on compute-1-6: `test_pulse_shape.py` 29 passed;
`test_pulse.py` + `test_gate.py` 55 passed, so the fixed-width path is unchanged (logs in `_tests/`).

## Running it

- `balance.py` (detached, `balance.log`) keeps the studies supplied with workers: every 3 min it gives each
  unfinished study a share of the free cores on compute-1-1, -2, -3, -4 and -6 in proportion to its remaining work
  (capped per Z at 4 8 10 14 16 workers) and submits the shortfall pinned to those nodes. compute-1-5 is never used.
- `chain.py` (detached, `chain.log`) handles each arm as soon as its five studies finish: fresh-fold rescoring,
  `select_z.py`, then `analyze_results_<arm>.ipynb` (compared with the other arms and 2026_12_08, 2026_12_09,
  2026_12_03, 2026_12_01). When all arms are done it rebuilds every notebook once more.
- Stop the balancer: `touch STOP` in this folder. Do not edit `/home/dsemchin/COMIND_shape_fit` while jobs run.
- Progress: `python status.py` in this folder (complete / running / failed trials, best error, median trial time,
  rough time left per study).

Run: started 2026-12-12 22:30 on orpheus (compute-1-5 down and left alone). Smoke trials of all five arms at Z = 3
passed first (`_smoke/`). The first round gave each arm 28 workers (Z = 1-5: 2 3 5 8 10), one node per arm; job
IDs in `jobs.txt`. Started with `setsid nohup python balance.py >> balance.log` and `... chain.py >> chain.log`.

## What to look at

- Did fitting the width stop the collapse to near-constant forcing? The new cell "Pulse widths, and the forcing at
  the start of the fit" in each notebook shows the start and fitted forcing, and the fitted width against the centre
  for every pushed node.
- CVIC: each arm against W, against each other, and against 2026_12_08 P (453688 at Z = 4), 2026_12_09 P (452475 at
  Z = 4) and 2026_12_03 P (451774 at Z = 5).
- Whether the widths go to the lower bound. Early look (2026-12-12 23:55, a test build of arm G's notebook at its
  only finished Z = 4 trial, a random start-up trial): the shared width went from its start, 7.1 y, to the bound,
  0.40 y (sigma 0.01), so every pulse became a seeding kick at t = 0 and kappa drove 95% of the growth. That is the
  same job the forcing did in 2026_12_03 (pulse centred at 0) and 2026_12_09 (1 y pulses near 0.8 y): setting each
  region's starting level per subtype. One trial, so a question for the finished arms, not a result.

## Results

Final, 2026-12-14 17:30 (CHAIN DONE; fresh-fold rescoring, ordered Tukey test). Every arm selects Z = 4. SR's Z = 4
study has 199 trials: trial 190 hung for 6 h and its worker was stopped. CVIC at the selected Z, and paired per-subject
difference against S (from `analyze_results_S.ipynb`, positive: S better):

| arm | Z | CVIC (fresh) | vs S (SE) |
|---|---|---|---|
| SR | 4 | 452717 | -13 (182) |
| S | 4 | 452730 | 0 |
| G | 4 | 452800 | +70 (273) |
| R | 4 | 453024 | +294 (274) |
| W | 4 | 453043 | +313 (191) |
| 2026_12_08 P (free centres) | 4 | 453688 | +958 (231) |
| 2026_12_09 P (centre search) | 4 | 452475 | -255 (336) |
| 2026_12_03 P (peak start) | 5 | 451774 | -956 (371) |

The four fitted-width arms tie with each other. They beat W by about 1.6 SE, which is not significant. They are
clearly better than the free-centres run (+958, z 4.2) and tie with the centre search. The 2026_12_03 run, at its
Z = 5, is still the lowest CVIC. The search-fold advantage of G at Z = 5 in the interim block did not survive
rescoring (G 451904, S 451566 at Z = 5 on fresh folds; Z = 5 was not significantly better than Z = 4 in any arm).
By parsimony, G (one shared width) is the arm to report.

Interim block below kept for the record; its numbers are search-fold numbers.

Interim, 2026-12-14 11:30. Search-fold numbers of each study's best trial (by CV LSE), before fresh-fold
rescoring, so a preview and not the result. All Z = 1 studies and W, G, S at Z = 4-5 had their 200 trials; the
others 155-193. (Provisional Z = 4 notebooks built then were deleted on 2026-12-15, once the final ones existed.)

- Widths. One shared width (G) or one per subtype (S) shrinks from its start (about 8-9 y) to the narrowest pulse
  allowed: best trials at 0.40-0.9 y, and 25-45% of the 20 best trials per Z at the 0.40 y floor. That is a one-off
  kick at t = 0 that sets each region's starting level, with kappa doing the growth after it. Per-region widths
  (R, SR) stay wider, medians 1.3-3.3 y. The onsets stay at 0 (the ridge target) in every fitted arm. W, whose width
  is the searched sigma, prefers wide pulses (best w 6-10 y at Z = 3-5) whose onset moved 1-5 y before t = 0. Both
  say the forcing wants to act early.
- Paired per-subject CVIC differences between best trials on the search folds (negative: first arm better):

  | | Z = 4 | Z = 5 |
  |---|---|---|
  | G - W | -375 (z -1.2) | -756 (z -3.2) |
  | S - W | -430 (z -2.5) | -646 (z -2.6) |
  | R - W | -281 (z -0.8) | -515 (z -2.7) |
  | SR - W | -244 (z -1.2) | -64 (z -0.3) |
  | SR - G | +131 (z 0.5) | +691 (z 3.3) |
  | G - 2026_12_03 P | -289 (z -1.2) | -373 (z -2.1) |
  | G - 2026_12_09 P | +331 (z 0.8) | -861 (z -1.8) |
  | G - 2026_12_08 P | -405 (z -1.1) | -1221 (z -3.5) |

  Fitting the width beats the searched sigma (W) when it is shared (G) or per subtype (S); per region (R) is no
  better than shared, and per subtype x region (SR) is worse. At Z = 5, G has the lowest search-fold CVIC of any
  ADNI pulse run so far (451185; 2026_12_03 P 451557 on the same folds); at Z = 4 the centre search (2026_12_09)
  is still ahead.

### Is W's early subtype a real pattern? (2026-12-15)

W at Z = 4 (trial 148): subtype 2 holds 49% CN + EMCI at baseline and 11% AD (holdout 54% / 11%), with the earliest
median stage and the longest follow-up; G has the same kind of group. Three checks (script kept out of git):

- Confidence: every subject's posterior for its subtype is close to 1 (median log-odds 9-20 over the runner-up),
  for early and late subjects alike. The likelihood over 84 biomarkers is too sharp for this to flag anything.
- Pattern: at matched mean imaging level (x = 0.1, 0.2, 0.3) subtype 2's regional pattern correlates -0.1 with
  subtype 1, about 0 with 3 and 0.4-0.6 with 4. It is its own spatial pattern, not a milder copy of the others.
- Switching: re-assigning subjects with >= 3 visits over >= 3 y from one visit alone. Subtype 2's CN / EMCI
  members stay in it (first and last visit both subtype 2 for 59 of 89). Its LMCI / AD members move to subtype 1
  at their last visit (33 of 79), and last visits in general drift to subtype 1, the AD-heavy subtype.

Reading: subtype 2 is mostly a real pattern, not a holding group, but subtypes 1 and 2 also carry stage: the
further along a visit is, the more it looks like subtype 1.
