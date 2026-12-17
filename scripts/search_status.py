"""
Progress and losses of every (arm, Z) search in an experiment folder. Read-only.

    python scripts/search_status.py experiments/<dated>

done / running / failed trials, best loss, 95th percentile of the loss (a guide for ``loss_cap``), share of trials
at the cap, trials proposed by the Gaussian process (0 after the random start = the GP is not working), minutes per
trial, and the middle 80% of each searched setting over the 20 best trials.
"""
import argparse
import glob
import os
import re

import numpy as np
import optuna
import pandas as pd
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("exp_dir")
    args = ap.parse_args()
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    status, settings = [], []
    for journal in sorted(glob.glob(os.path.join(args.exp_dir, "*", "k*", "journal.log"))):
        arm, z = re.search(r"([^/]+)/k(\d+)/journal\.log$", journal).groups()
        storage = JournalStorage(JournalFileBackend(journal))
        (name,) = optuna.get_all_study_names(storage=storage)
        trials = optuna.load_study(study_name=name, storage=storage).trials
        done = [t for t in trials if t.state.name == "COMPLETE"]
        row = {"arm": arm, "Z": int(z), "done": len(done),
               **{s.lower(): sum(t.state.name == s for t in trials) for s in ("RUNNING", "FAIL")},
               "from GP": sum(any(k.startswith("gp:") for k in t.system_attrs) for t in trials)}
        if done:
            loss = np.array([t.user_attrs.get("raw_loss", t.value) for t in done], float)
            row.update({"best loss": loss.min(), "95% below": np.quantile(loss, 0.95),
                        "at cap": np.mean([bool(t.user_attrs.get("capped")) for t in done]),
                        "min/trial": np.median([t.user_attrs["fit_seconds"] for t in done]) / 60})
            best = pd.DataFrame([done[i].params for i in np.argsort(loss)[:20]])
            settings.append({"arm": arm, "Z": int(z),
                             **{c: "{:.3g} - {:.3g}".format(*np.quantile(best[c], [0.1, 0.9])) for c in best}})
        status.append(row)
    if not status:
        raise SystemExit(f"no <arm>/k<Z>/journal.log under {args.exp_dir}")
    print(pd.DataFrame(status).round(3).to_string(index=False))
    print("\nsettings of the 20 best trials (10th - 90th percentile)")
    print(pd.DataFrame(settings).fillna("").to_string(index=False))


if __name__ == "__main__":
    main()
