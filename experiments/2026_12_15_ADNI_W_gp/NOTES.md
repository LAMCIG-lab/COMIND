# ADNI W ladder and RMS penalty, searched with a Gaussian process sampler (arms WF, WN, WNJ, GR; 2026-12-15)

Replaces 2026_12_15_ADNI_W_network (TPE, halted after 20 min, 6 finished trials, not used) and
2026_12_15_ADNI_rms_width (never started). Same data, seed and folds as 2026_12_12_ADNI_shape_fit, so every arm pairs
per subject with its arm W. Code: `/home/dsemchin/COMIND_rms`, branch `rms_penalty`; env `comind-optuna`
(clone of `comind` + torch 2.5.1 CPU).

Why each arm: in W the network carried only 0.5% of growth, and holding lambda_scalar at 100 had brought it back at no clear
CVIC cost (2026_11_19_ADNI_network_role), hence WN. One W subtype held about half of the CN / EMCI people, so stage leaked
into subtype; lambda_jsd penalizes subtypes whose stage distributions differ, hence WNJ. A fitted pulse width collapsed to a
spike at t = 0 because the penalty charges only the dose; GR penalizes `lambda_f * sum f * max(1, RMS of the pulse)` instead.

| arm | change | searched |
|---|---|---|
| WF | 2026_12_12 W with lambda_kappa 1, lambda_offset 0.01 fixed | lambda_f, lambda_scalar, gate_sigma |
| WN | + lambda_scalar 100 around 0.25 (keeps the network in) | lambda_f, gate_sigma |
| WNJ | + stage-distribution penalty | lambda_f, gate_sigma, lambda_jsd |
| GR | WN with one fitted pulse width and the RMS forcing penalty | lambda_f, gate_sigma (start) |

Read pairwise: WF - W (2026_12_12), WN - WF, WNJ - WN, GR - WN. 100 trials per Z, Z = 1-5, 15 random starts.
WF - W also mixes in the sampler (GP against TPE) and the budget (100 against 200 trials).

## Sampler

`sampler: gp` (Optuna GPSampler; allows for trials still running elsewhere) and `loss_cap: 1.2` (worse losses are told
to the sampler as 1.2, raw loss in the trial attribute `raw_loss`). Benchmark without new fits: surfaces fitted to the
200 finished trials per Z of 2026_12_12 W, 10 parallel workers, the WF and WN spaces, CV LSE above the surface minimum:

| | TPE | GP - TPE | random - TPE |
|---|---|---|---|
| 50 trials | 0.0013 | +0.0005 +- 0.0002 | +0.0011 +- 0.0002 |
| 100 trials | 0.0004 | +0.0006 +- 0.0001 | +0.0013 +- 0.0002 |

(no trial noise; with noise GP and TPE tie). GP was the user's choice; no gain over TPE expected. The surfaces come
from trials TPE chose, which may favour TPE.

## Running it

Started 2026-12-15 17:26 with 292 workers, every free core. Detached scripts, each with its own .log:
- `balance.py`: hands out cores, ladder first, GR on what is left. From 2026-12-16 07:00 new jobs only up to 100 in
  total with 200 cores left for another user's FreeSurfer run. `touch STOP` ends it.
- `gp_guard.py`: if the GP fails, switches config.yaml to `sampler: tpe` once and keeps the finished trials.
- `chain.py`: per arm, fresh-fold rescoring, select_z.py and `analyze_results_<arm>.ipynb`; stops workers whose last
  trial has run over 3 h when only they hold an arm up.
- `python status.py`: progress. Do not edit `/home/dsemchin/COMIND_rms` while jobs run.

Environment check: pilot trial 0 refitted by calling COMIND directly in the old env `comind` gives the same raw loss,
CVIC and LSE to every digit. The first start on a node is slow (about 10 min): the server's link is 100 Mbit/s and each
node has to load the new env over it once.

`_pilot/`: 3-iteration fits with two workers, to test the shared journal. Not a result.

## What to look at

CVIC of the pairs above; network share; how often subtype curves cross (0 of 492 in 2026_12_12 W, G and S); diagnosis
and stage by subtype in WNJ; the fitted width in GR (0.4 y floor, a few years, or very wide).

## Results

Finished 2026-12-16 00:08 with the GP sampler throughout (fallback not used); 100 trials in each of the 20 studies.

Fresh-fold CVIC (lower is better) and the paired differences +- SE over subjects:

| | Z=1 | Z=2 | Z=3 | Z=4 | Z=5 | selected |
|---|---|---|---|---|---|---|
| W (2026_12_12) | 464,976 | 459,598 | 454,720 | 453,043 | 452,189 | 4 |
| WF | 465,035 | 459,645 | 454,642 | 453,935 | 452,063 | 5 |
| WN | 465,061 | 459,695 | 454,933 | 453,636 | 453,092 | 4 |
| WNJ | 465,088 | 460,511 | 454,743 | 454,252 | 452,282 | 5 |
| GR | 465,055 | 459,361 | 454,751 | 453,149 | 451,902 | 4 (Z=5 missed at p 0.0132, limit 0.0125) |

| | Z=4 | Z=5 |
|---|---|---|
| WF - W | +893 +- 363 | -126 +- 223 |
| WN - WF | -299 +- 362 | +1029 +- 328 |
| WNJ - WN | +616 +- 474 | -810 +- 287 |
| GR - WN | -487 +- 273 | -1190 +- 245 |
| GR - W | +106 +- 301 | -288 +- 226 |

The SEs cover subjects, not the luck of the search: WF and W are nearly the same model and still differ by 893 at Z=4.

Mechanism of the CVIC-best fits (growth shares; crossings = region x subtype-pair curves):

| | network Z=4 / Z=5 | pulse half-width w, y | crossings Z=4 | CN+SMC+EMCI % by subtype, Z=4 |
|---|---|---|---|---|
| W (2026_12_12) | 0.5% / 0.2% | 10.0 / 6.0 | 0 of 492 | 15-49 |
| WF | 0.0% / 0.4% | 6.9 / 8.1 | 13 (4 clear) | - |
| WN | 23% / 27% | 11.4 / 5.7 | 14 (3 clear) | 17-45 |
| WNJ | 25% / 22% | 1.7 / 7.4 | 0 | 17-39 |
| GR | 26% / 25% | 2.8 / 1.4 (fitted) | 1 (0 clear) | 22-39 |

- The network share comes from fixing lambda_scalar at 100 around 0.25 (WN, WNJ, GR). Left free (WF) it goes to zero.
- GR is the best new arm at Z = 4 and 5: level with W in CVIC, with the network in. Its fitted width left the 0.4 y
  floor that G sat on, but G and GR also differ in network prior and sampler, so the RMS penalty is not isolated.
- The JSD penalty did nothing consistent: worse at Z = 2 and 4, better at Z = 5; stage distributions closer at Z = 4,
  further apart at Z = 5.
- Keeping the network in did not make subtype curves cross (14 of 492 in WN, 13 in WF without a network).
- GP against TPE on nearly the same search (WF, W), tuning loss after 100 trials: GP lower at Z = 2, 3, higher at 1, 4, 5.
- More than 20% of trials hit the loss cap in WN Z=2 (42%) and WNJ Z=3 (23%). Best trials on a range edge: lambda_scalar
  0.01 (WF Z = 3, 4), lambda_f 0.01 (GR Z = 1, 2), gate_sigma 0.01 and lambda_jsd 0.1 (Z = 1, WNJ Z = 3).

## Clinical validation (added to the notebooks 2026-12-16)

Stage and subtype re-estimated from the first visit only; measures the model never saw. Validation split, GR Z=4
(WF, WN and WNJ agree at their chosen Z unless noted):

- Stage: FDG r = -0.54 (p 2e-8), CDR-SB r = +0.54 (p 2e-11); MCI to dementia HR 1.50 per SD in A+ only (p 0.003);
  CDR-SB decline +0.53 points/y per SD (p 1e-8). Beyond baseline cognition, age, sex and APOE4 stage adds to conversion in
  train (p 0.0001) but not in validation (p 0.24, n = 78).
- Subtype, once stage is in the model: no effect on conversion (p 0.64) or decline (p 0.39) in validation. The only
  p < 0.05 in any arm is WF decline in train (p 0.034; validation 0.22).
- First-visit and all-visit subtype agree for 64% (train) / 75% (validation). Subtypes differ in age in every arm.
- MCI subjects with unknown amyloid are in the cohort only if they later became demented: use the A+ only row.

## How far to trust Z, and what the network does (2026-12-16)

Agreement of subtype labels between the CVIC-best fits of nine arms (WF, WN, WNJ, GR; W, G, S, R, SR of 2026_12_12),
adjusted Rand index, 0 = chance, 1 = identical:

| Z | train, mean | train, range | validation, mean |
|---|---|---|---|
| 2 | 0.44 | - | 0.51 |
| 3 | 0.79 | 0.67-0.94 | 0.86 |
| 4 | 0.37 | 0.25-0.79 | 0.47 |
| 5 | 0.38 | - | 0.44 |

Z = 3 is the solution every arm finds. Larger Z lowers CVIC, but the arms split people differently, and Z = 5 is the
largest Z searched, so "selected 5" is a ceiling.

Network, on validation people, no refit (change in CVIC, + = worse):

| fit | network removed | replaced by extra kappa per region | regions shuffled in the connectome |
|---|---|---|---|
| GR Z=4 | +1346 +- 281 | +244 +- 64 | +97 |
| GR Z=5 | +2008 +- 370 | +91 +- 42 | +64 |
| WN Z=4 | +1606 +- 307 | +534 +- 91 | +93 |
| WNJ Z=5 | +940 +- 248 | +372 +- 88 | +77 |

The network term carries 30-38% of growth in the data window (kappa 61-68%), but mostly as extra local growth: a constant
added to kappa gives nearly the same curves (median change 0.01), and the wiring barely matters. No refit favours the
network; with a refit (WN - WF) it does not improve held-out CVIC.

## GR at Z = 3 (trial 79): runaway forcing (2026-12-16)

Notebook `analyze_results_GR_Z3.ipynb`. In subtype 1 the left hippocampus (f 0.22) and left amygdala (0.20) get 28x the
median forcing and sit at the ceiling (x = 1) from year 2, while their observed z keeps rising with stage. lambda_f is only
1.6 in this trial. No other arm's Z = 3 fit does this (largest f 3x the median). The pattern is in the data: in train and
validation subtype 1 is ahead of the others in both hippocampi and amygdalae. Do not read the size of that forcing.
Alternative: trial 85 (lambda_f 593) is tied on search-fold CVIC (+78 +- 188), puts people in nearly the same groups (ARI
0.79 train, 0.81 val; beta r 0.99), and its largest f is 3x the median. Not rescored on fresh folds yet.

Z = 3 is not unique either: trial 94 is also tied (+43 +- 51) but groups people differently (ARI 0.34 / 0.54). Among the
five best trials within a study the mean ARI is 0.68 at Z = 3, 0.71 at Z = 4 and 0.49 at Z = 5, so the advantage of Z = 3
is agreement between arms, not within a study.

## Amyloid-negative comparison group (2026-12-17)

`adni.load_amyloid_negative`: 328 A- people with at least 2 MRIs, without the W-score reference people. Placed by the
fitted model, never fitted or used for selection. Two groups (Dan, 2026-12-17):

- **MCI / AD** (245: 131 EMCI, 100 LMCI, 14 AD): own row / column in the pTau, subtype and clinical figures.
- **CN / SMC** (83: 31 CN, 52 SMC): only in the violin plots, with their own correlations printed after the clinical figure.

GR Z = 5 / WNJ Z = 5, MCI / AD group:

- Stage still tracks CDR-SB (r 0.37 / 0.33) and FDG (r -0.37 / -0.38) and predicts MCI to dementia (HR 2.17 / 2.22 per SD,
  p 2e-7), so it measures severity in general, not Alzheimer's specifically.
- pTau against beta: r 0.15 (p 0.03) / 0.04 (p 0.53), against 0.38 / 0.41 in validation; difference p 0.042 / 0.0013. The
  contrast is borderline in GR and clear in WNJ. pTau varies less in this group.

CN / SMC group: pTau against beta r 0.05 / 0.09 (p 0.68 / 0.46); CDR-SB and FAQ show nothing (little range). WNJ: FDG r -0.28
(p 0.018) and AV45 r 0.34 (p 0.007); GR: -0.19 (p 0.12) and 0.23 (p 0.08). Seven tests per arm, not corrected.
