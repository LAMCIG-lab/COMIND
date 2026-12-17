# ADNI: pulse forcing with freed centres (arm P, 2026-12-08)

Question: do the pulses help once their centres may be anywhere on the timeline? In the finished run
(`../2026_12_03_ADNI_pulse`) every centre started at 0 with a ridge of 1 and stayed within 0-2 y of it.

Same model, data, seed, CV folds and fresh rescoring folds as `../2026_12_03_ADNI_pulse` (arm P) and
`../2026_12_01_ADNI_gate_params` (G0, G1, A, B), so the scores pair by subject. Only the centres are treated differently:

| | finished run | this run |
|---|---|---|
| `pulse_start` | `peak`: centres start at 0, half of each pulse before t = 0 | `onset`: centres start at min(w, 20) |
| bounds of a centre | +-40 y | 0 to 40 y |
| `lambda_offset` (ridge pulling a centre to its start) | 1, fixed | searched, log 0.001 - 1 |

One width for everything, `gate_sigma` searched 0.01 - 0.95 (w = 0.4 y to nearly constant forcing), as in the professor's note.
The code changes (start at min(w, t_max / 2), bounds 0 to t_max with `onset`) are in the working tree, not yet committed.

Run (orpheus, 2026-12-08 16:12): 200 trials per Z, Z = 1-5, 45 workers (3 8 10 11 13), jobs 24925[]-24929[].
`chain.sh` waits for the studies, then rescores (`scripts/rescore_cvic.py`), selects Z (`scripts/select_z.py`), builds and executes
`analyze_results_P.ipynb` (compared with P and G0); `chain.log` ends in "CHAIN DONE" or "CHAIN FAILED: ...".

## What to expect

The recovery test (`../2026_12_08_pulse_recovery/NOTES.md`, 2026-12-08) says:

- The optimizer moves a centre by about half a year from its start, whatever the ridge. So this run mostly tests the new
  start (`onset`), not free centres. Finding the centres needs a search (`pulse_scan.py` there), which is not in the model yet.
- At the finished Z = 3 hyperparameters the onset start scored 1,878 worse on held-out CVIC than the start at 0 (SE 311), on
  the same folds; a full search tied with it (-73, SE 360).

Early look (2026-12-08 18:28, 35-44 of 200 trials per Z): the best cross-validated error so far is above the finished
run's at the same number of trials for every Z (Z=1 1.0758 vs 1.0743, Z=2 1.0294 vs 1.0274, Z=3 0.9983 vs 0.9958,
Z=4 0.9896 vs 0.9826, Z=5 0.9770 vs 0.9712; lower is better).

## Results

Studies done 2026-12-09 04:54: 200 of 200 trials at every Z, no FAIL. Fresh-fold rescoring and `select_z.py`
finished 05:15 (`chain.log`: CHAIN DONE); notebook `analyze_results_P.ipynb` (executed, no errors).

Fresh-fold CVIC (lower is better), against `../2026_12_03_ADNI_pulse` (centres start at 0, ridge 1):

| Z | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| CVIC this run | 465060 | 459114 | 454794 | 453688 | 452695 |
| CVIC 2026_12_03 P | 464771 | 459573 | 454563 | 453043 | 451774 |
| this run - 2026_12_03 | +289 | -459 | +231 | +645 | +921 |
| chosen trial | 176 | 151 | 198 | 144 | 142 |
| `gate_sigma` (w) | 0.019 (0.8 y) | 0.842 (212 y) | 0.204 (10.3 y) | 0.822 (185 y) | 0.156 (7.4 y) |
| `lambda_offset` | 0.79 | 0.15 | 0.003 | 0.90 | 0.003 |

- **Selected Z = 4** (ordered Tukey, alpha 0.0125): Z=3 vs larger gap 2099 (SE 464, p = 0.001), Z=4 vs larger gap 993
  (SE 489, p = 0.077) -> stop. The 2026_12_03 run selected Z = 5.
- **Against the other arms (each at its own Z, paired by subject, positive = this run better):** 2026_12_03 P (Z=5) -1914
  (SE 412), G0 (Z=4) -82 (SE 74), G1 (Z=4) -279 (SE 242), B (Z=3) +2240 (SE 388), A (Z=3) +6024 (SE 592). So it
  ties with the ungated G0 / G1 and is clearly worse than the finished pulse run.
- **The chosen Z = 4 fit is the ungated model.** sigma = 0.822 gives w = 185 y with the centre at 20 y, so g(t) changes by
  less than 4% over 0-40 y: constant forcing. Its summary matches G0 (push f g 0.276 vs 0.289, x at steepest 0.357 vs 0.360,
  accelerating share 0.224 vs 0.226; network 0.312 vs 0.127, kappa 0.412 vs 0.583). Every centre stayed at its start
  (clinical scores: 20.000 y in all four subtypes). The searches split between such wide pulses (Z = 2, 4) and narrow ones
  (Z = 1, 3, 5: w = 0.8-10 y, centres starting at w); neither beat starting the centres at 0.
- **Reading:** this matches the recovery test. The optimizer does not move the centres, so the run tested the onset start,
  and the onset start is worse than starting at 0 (there: 1,878 worse at the Z=3 hyperparameters). The 2026_12_03 fit got its
  gain from a w = 5.3 y pulse centred at 0, half before t = 0, which mainly sets the starting levels (push f g 0.002, x at
  steepest 0.002). A pulse that must lie on the timeline cannot do that, so the search either keeps it narrow at a start it
  cannot leave or widens it into constant forcing.
- External checks at Z = 4 (not used for fitting): subtype vs latest DX p = 1e-6 train / 0.049 holdout, APOE4 alleles
  p = 9e-6 / 0.016, amyloid p = 0.059 / 0.43; disease time vs baseline DX Kendall tau-b 0.42 train, 0.45 holdout.
- Next: `/home/dsemchin/COMIND_centre_search/experiments/2026_12_09_ADNI_centre_search` adds a centre search (start centres
  every 2 y over 0-40 y) to the same model, to test whether the centres can be found from the data.
