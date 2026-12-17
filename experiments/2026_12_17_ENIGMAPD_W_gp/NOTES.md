# ENIGMA-PD: the ADNI arms WF, WN, WNJ, GR with the Gaussian process sampler: run guide

For the Claude Code session that runs this on LONI (SGE). Read `CLAUDE.md` at the repo root first. `config.yaml` in this
folder is complete except for `loss_cap` (step 4). No model code needs writing.

**Status (2026-12-17): not run.** The whole chain (search, rescoring, choosing Z, notebook) was rehearsed on orpheus with
made-up data in the DPMoSt file layout (arms WNJ and GR, Z = 1 - 3, shortened fits). Nothing has been run on the real ENIGMA-PD data or on LONI.

## What is run

The ADNI experiment `../2026_12_15_ADNI_W_gp` (its NOTES have the results) on ENIGMA-PD. One search per arm and Z,
Z = 1 - 5, 100 trials each: 20 searches.

| arm | change | searched |
|---|---|---|
| WF | pulse forcing, lambda_kappa 1, lambda_offset 0.01 | lambda_f, lambda_scalar, gate_sigma |
| WN | + lambda_scalar 100 around 0.25 (keeps the network in) | lambda_f, gate_sigma |
| WNJ | + penalty on differing stage distributions between subtypes | lambda_f, gate_sigma, lambda_jsd |
| GR | WN with one fitted pulse width and the RMS forcing penalty | lambda_f, gate_sigma (start) |

Read pairwise: WN - WF, WNJ - WN, GR - WN. If cores are short: WN, WNJ, GR first, WF last.

- **Model:** `dx/dt = (1 - x)(s K x + kappa x + f g(t))`, g a triweight pulse of half-width `w = T sigma / (1 - sigma)`,
  T = 40 y. Each centre starts at its own w and is pulled there (`pulse_start: width`), so every pulse starts at t = 0.
  All nodes are pulsed, clinical scores included; kappa is free per node.
- **GR's penalty:** `lambda_f * sum f * max(1, RMS of the pulse)` in place of `lambda_f * sum f`, so a tall narrow pulse costs
  more than the same dose spread out.
- **Data, cohort, split, seed (75), folds, s in [1, 4]:** as `../2026_12_03_ENIGMAPD_pulse` and
  `../2026_11_19_ENIGMAPD_zsym_cvic_s1to4_ppmistrat_nohypo` (train 628, val 193 there), so arms pair per subject with those
  runs. ADNI used s in [1, 3].
- **Carried over from ADNI, not checked on PD:** lambda_kappa 1, lambda_offset 0.01, lambda_scalar 100. Step 4 shows whether
  the earlier PD runs agree. If they clearly do not, tell Dan before changing anything.

## 1. Environment: torch for the GP sampler

Optuna's `GPSampler` needs torch, which `comind` does not have. Do not add it to `comind`; use a clone. The job scripts
expect the name `comind-optuna`.

    source /usr/local/bin/.anaconda3-bashrc
    conda create -y --name comind-optuna --clone comind
    conda activate comind-optuna
    pip freeze > ~/before.txt
    python -m pip install "torch==2.5.1" --index-url https://download.pytorch.org/whl/cpu
    pip freeze | diff ~/before.txt -      # only torch and its own dependencies may appear; numpy, jax, optuna unchanged

- **torch 2.5.1, CPU build.** It is the version the ADNI run used, and it runs on glibc 2.17 (CentOS 7; check with
  `ldd --version`). The official wheels from 2.6 on need glibc 2.28. Use the CPU index: the default one pulls several GB
  of CUDA libraries that the jobs never use.
- Versions next to it on orpheus: python 3.10.18, optuna 4.9.0, jax / jaxlib 0.4.38, numpy 2.2.6, scipy 1.15.3. If `comind` has an
  older optuna, tell Dan: the search and the rescoring (which runs in `comind`) read the same journal files.

## 2. Code

Use a checkout of its own, so that pulling does not change code under running jobs:

    git clone -b rms_penalty https://github.com/LAMCIG-lab/COMIND.git COMIND_gp && cd COMIND_gp
    export PYTHONPATH=$PWD      # the env's editable install points at another checkout
    export COMIND_DATA=/ifs/loni/faculty/thompson/four_d/dsemchin/data
    export X=experiments/2026_12_17_ENIGMAPD_W_gp
    python -m pytest tests/test_sampler_option.py tests/test_enigma_pd_loader.py -q     # none may be "skipped": a skip = no torch

## 3. Memory

SGE's `h_vmem` limits virtual memory, of which JAX and torch reserve a lot. Measured on orpheus with this config at Z = 5
(shortened fits, made-up data of similar shape): 9.6 GB with the GP sampler, 9.0 GB without it, under 1 GB really used. With
6 GB torch does not load; with 8 GB the first fit crashed. `scripts/submit.sge` and `scripts/rescore.sge` now ask for 12 GB.
Check the first finished tasks (`qacct -j <id> | grep -E "maxvmem|exit_status"`): LONI's system libraries differ and real fits
run longer. If they come close to 12 GB, raise the limit in both scripts; if the queue refuses 12 GB, ask Dan.

## 4. Loss cap (must be set)

A few very bad fits stretch the GP's scale, so losses above `loss_cap` are told to it as the cap (the raw loss stays in the
trial). ADNI used 1.2, where the best losses were 0.97 - 1.08 and about 95% of trials lay below. PD losses are on another
scale. Read them from the earlier PD run, which has the same data, folds and loss:

    python scripts/search_status.py <checkout with results>/experiments/2026_11_19_ENIGMAPD_zsym_cvic_s1to4_ppmistrat_nohypo

Set `loss_cap` in `config.yaml` to the largest "95% below" over Z, rounded up. It must lie above "best loss" of every Z.
Prefer `2026_12_03_ENIGMAPD_pulse` if it has finished: its model is closer. The last table there shows which
lambda_kappa, lambda_offset and lambda_scalar its best fits used. Set the cap once; do not change it during a search.

## 5. Dry run and smoke

    python scripts/run_experiment.py $X/config.yaml --arm GR --dry-run        # expect about 628 train, 193 val
    for a in WF WN WNJ GR; do python scripts/run_experiment.py $X/config.yaml --arm $a --n-subtypes 2 --smoke; done

Run at least one smoke trial at Z = 5 under the memory limit of the jobs (`qrsh -q compute.q -l h_vmem=12G`, or
`ulimit -v 12582912` in a subshell). A smoke trial does not reach the
GP (it starts after 15 random trials); the pytest line in step 2 does.

## 6. Submit

Show Dan the smoke result, the loss cap, the number of jobs and a time estimate first.

    python scripts/submit_arms.py $X/config.yaml --scheduler sge --n-subtypes 1 2 3 4 5 --workers 3 6 10 12 15

- That is 46 jobs per arm, 184 for all four; `--arms WN WNJ GR` picks arms, `--dry-run` prints the qsub lines.
- More than about 15 workers per search gains little: the first 15 trials are random, and so is every trial that starts before
  those 15 have finished.
- On ADNI (534 people, slower because of more visits per person) a trial took a median of 15 min at Z = 1 and 45 - 60 min at
  Z = 5 (up to 3.5 h), about 340 core-hours per arm. Take the PD estimate from the first finished trials.
- `worker_hours: 23.5` ends workers before the 24 h limit. If a search is short of 100 trials, submit the same line for that
  arm and Z again; the workers rejoin it.
- Do not edit `COMIND_transformer/` in this checkout while jobs run.

Progress:

    python scripts/search_status.py $X

Once a search has more than 15 finished trials, new trials must count in "from GP". If "from GP" stays 0, look at the worker
logs (`$X/<arm>/k<Z>/logs/`). If more than about a third of a search is "at cap", tell Dan. `python scripts/requeue_failed.py
$X/<arm>/k<Z>` re-queues failed trials.

**If torch cannot be made to work:** set `sampler: tpe` and say so in Results. In a benchmark on the ADNI losses the GP was no
better than TPE, so nothing is lost. A started search can continue with the other sampler in the same folder.

## 7. After all 20 searches have 100 finished trials

    for a in WF WN WNJ GR; do python scripts/rescore_cvic.py $X --scheduler sge --arm $a --n-subtypes 1 2 3 4 5; done
    python scripts/select_z.py $X --arms WF WN WNJ GR           # after the rescoring jobs
    for a in WF WN WNJ GR; do
      python scripts/build_analysis_notebook.py ENIGMAPD $a 2026_12_17_ENIGMAPD_W_gp \
          --compare 2026_12_03_ENIGMAPD_pulse                   # leave --compare out if that run is not in this checkout
      jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 $X/analyze_results_$a.ipynb
    done

Z is chosen by the ordered Tukey test on fresh-fold CVIC, not by BIC. The test asks at each Z whether any larger Z is better,
and 5 is the largest tried, so "selected 5" is a ceiling.

## 8. What to report

- Fresh-fold CVIC per arm and Z, the chosen Z, and the pairwise differences with their SE.
- Network share of growth, the pulse widths, and any region whose f is many times the median (GR at Z = 3 on ADNI had one).
- Staging (NSD, Hoehn & Yahr against disease time), and subtype against site: a strong site association would mean the
  subtypes partly encode scanners.
- How many trials hit the cap, and best settings on the edge of a range.

Write the results below. Results, journals, notebooks and figures stay on the server: git tracks only `config.yaml` and
`NOTES.md` here. Ask Dan before committing or pushing.

## Results

(to fill in)
