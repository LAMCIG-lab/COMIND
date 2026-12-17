# ADNI: pulse forcing with a search for the pulse centres (arm P)

Question: do the pulses help once the fit really can put them anywhere on the 0-40 y timeline?

In `../2026_12_08_ADNI_pulse_free_centres` the centres are allowed anywhere, but the optimizer only adjusts them by about half
a year from their start (`../2026_12_08_pulse_recovery/NOTES.md`). Here each fit searches for them:

| | 2026_12_08_ADNI_pulse_free_centres | this run |
|---|---|---|
| pulse centres | gradient step from min(w, 20) | every region also tries start centres 0, 2, ..., 40 y (`pulse_search_step: 2.0`) |
| disease times | gradient step from the current value | every patient also tries 0, 0.5, ..., 40 y in every subtype (`estep_mode: joint_grid`, 81 points) |

Everything else (data, seed, CV folds, fresh rescoring folds, search space, one global `gate_sigma`) is the same, so the scores
pair by subject with that run, with P (`../2026_12_03_ADNI_pulse`) and with G0 (`../2026_12_01_ADNI_gate_params`).

The search (`COMIND_transformer/pulse_search.py`) runs before the usual joint step for f and the centres. It solves each
(subtype, region) on its own with the network input held fixed, and is kept only if the full loss goes down. All start centres
are tried in the first 10 EM iterations and every third one after; in between only the current centres are refined.
It is off by default (`pulse_search_step: null`).

## What to expect

- Simulated ADNI (3 seeds, true centres spread over 5-20 y): error of the centres 0.7 y, against 2.5 y without the search.
- Real ADNI, Z = 3, P's hyperparameters: held-out CVIC tied with P (-73, SE 360), training error 2.3 % lower. Most visits come
  after the pulses, so ADNI says little about when they happened. Expect a tie with P, not a clear gain.
- One of the tested widths (w = 20 y) ended in a bad local optimum, so single trials can still fail to fit.

## Run

Code: branch `centre_search`, in the separate copy `/home/dsemchin/COMIND_centre_search` (the running
2026_12_08_ADNI_pulse_free_centres workers import the code in `/home/dsemchin/COMIND`). From the copy:

    export COMIND_DATA=/home/dsemchin/data
    python scripts/submit_arms.py experiments/2026_12_09_ADNI_centre_search/config.yaml --n-subtypes 1 2 3 4 5 --workers 3 8 10 11 13 \
        --hosts compute-1-1.local compute-1-2.local compute-1-3.local compute-1-4.local compute-1-6.local
    nohup bash experiments/2026_12_09_ADNI_centre_search/chain.sh > experiments/2026_12_09_ADNI_centre_search/chain.log 2>&1 &

`chain.sh` then rescores, selects Z and builds `analyze_results_P.ipynb`. The folder name keeps the job names (`ADNI_cen_...`)
apart from tonight's run (`ADNI_pul_...`), whose own chain waits until no job with its name is left.

Checked before the run (2026-12-08): the built-in search reproduces the prototype exactly on simulated ADNI (seed 0: SSE
157,796.15, 47 iterations) and on real fold 0 (held-out CVIC 149,723.31); one smoke trial at Z = 2 finished.

Submitted 2026-12-08 22:16: 200 trials per Z, Z = 1-5, 45 workers (3 8 10 11 13), jobs 24958[]-24962[], one node per Z
(compute-1-1, -2, -3, -4, -6; compute-1-5 left free). `chain.sh` started 22:16 (`chain.log`).
Do not edit `/home/dsemchin/COMIND_centre_search` while the workers run. `uncommitted.patch` leaves out the new, untracked
`COMIND_transformer/pulse_search.py`, so a copy of it is kept here as `pulse_search.py.snapshot`.
