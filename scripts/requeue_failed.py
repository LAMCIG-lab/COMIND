"""
Re-run the parameters of a study's FAIL trials: enqueue each as a new trial.

    python scripts/requeue_failed.py experiments/<dated>/<arm>/k<Z> [...]

Prints the new budget (COMPLETE + RUNNING + enqueued) per study; resubmit with
``submit_arms.py ... --n-subtypes Z --workers <n enqueued> --n-trials <budget>``.
Workers pick WAITING (enqueued) trials before sampling new ones, so do not run
this while workers on older code are still live in that study.
"""
import argparse
import os

import optuna
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend, JournalFileOpenLock
from optuna.trial import TrialState


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("study_dirs", nargs="+")
    args = ap.parse_args()
    for d in args.study_dirs:
        journal = os.path.join(d, "journal.log")
        storage = JournalStorage(JournalFileBackend(journal, lock_obj=JournalFileOpenLock(journal)))
        study = optuna.load_study(study_name=optuna.get_all_study_names(storage=storage)[0], storage=storage)
        trials = study.get_trials(deepcopy=False)
        waiting = {tuple(sorted(t.params.items())) for t in trials if t.state == TrialState.WAITING}
        failed = [t for t in trials if t.state == TrialState.FAIL]
        n_new = 0
        for t in failed:
            if tuple(sorted(t.params.items())) in waiting:
                continue
            study.enqueue_trial(t.params, user_attrs={"requeued_from": t.number})
            n_new += 1
        live = sum(t.state in (TrialState.COMPLETE, TrialState.RUNNING) for t in trials)
        n_wait = len(waiting) + n_new
        print(f"{d}: {len(failed)} failed, {n_new} enqueued, budget {live + n_wait} ({n_wait} waiting)")


if __name__ == "__main__":
    main()
