"""
qsub one worker array per (arm, n_subtypes) of an experiment config.

    python scripts/submit_arms.py experiments/<dated>/config.yaml --n-subtypes 3 4 --workers 16
    python scripts/submit_arms.py <config> --n-subtypes 1 2 3 4 5 --workers 6 12 16 20 24
    python scripts/submit_arms.py <config> --n-subtypes 4 --arms S1 S2 --dry-run   # print qsub lines
    python scripts/submit_arms.py <config> --arms W0 --n-subtypes 1 2 3 4 5 --workers 20 --n-trials 200  # extend
    python scripts/submit_arms.py <config> --scheduler sge --n-subtypes 1 2 3 4 5 --workers 6 12 20 28 30  # LONI
    python scripts/submit_arms.py <config> --n-subtypes 1 2 --workers 8 --hosts compute-1-1.local  # pin to a node

Fit time grows about linearly with Z (Z=5 is ~8x Z=1), so one worker count per Z
lets every study finish at about the same time. Arms are submitted in the order
given; with more jobs than free cores, the scheduler starts them first-come first-served
and a worker exits once its study has n_trials, freeing its core for the next.

Job IDs are appended to <experiment>/jobs.txt. Run a smoke trial first
(run_experiment.py --smoke) so a broken config fails in minutes, not on the queue.
"""
import argparse
import datetime as dt
import os
import re
import subprocess

from COMIND_transformer.experiment.config import arm_names, load_config

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def array_range(scheduler: str, n: int) -> str:
    if scheduler == "sge":
        return f"1-{n}"
    return "0" if n == 1 else f"0-{n - 1}"  # Torque rejects "0-0"


def job_id(qsub_stdout: str) -> str:
    """PBS prints the ID; SGE prints 'Your job-array 1234.1-20:1 ("name") has been submitted'."""
    out = qsub_stdout.strip()
    m = re.match(r"Your job(?:-array)? (\d+)", out)
    return m.group(1) if m else out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--n-subtypes", type=int, nargs="+", required=True)
    ap.add_argument("--arms", nargs="+", help="default: every arm in the config")
    ap.add_argument("--workers", type=int, nargs="+", default=[16],
                    help="array size per (arm, Z): one number, or one per --n-subtypes value")
    ap.add_argument("--n-trials", type=int, help="override the config's study budget, e.g. to extend finished studies")
    ap.add_argument("--scheduler", choices=["pbs", "sge"], default="pbs",
                    help="pbs: submit.pbs, tasks 0..n-1; sge (LONI): submit.sge, tasks 1..n")
    ap.add_argument("--hold-jid", help="SGE / PBS: start only after these job IDs finish (comma-separated)")
    ap.add_argument("--hosts", nargs="+",
                    help="pbs: run each (arm, Z) array on this node (-l nodes=<host>:ppn=1), one host or one per "
                         "--n-subtypes value, e.g. to pack the jobs and leave other nodes free")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    config = os.path.abspath(args.config)
    exp_dir = os.path.dirname(config)
    arms = args.arms or arm_names(config)
    workers = args.workers * len(args.n_subtypes) if len(args.workers) == 1 else args.workers
    if len(workers) != len(args.n_subtypes):
        ap.error("--workers needs one value, or one per --n-subtypes value")
    hosts = args.hosts or [None]
    hosts = hosts * len(args.n_subtypes) if len(hosts) == 1 else hosts
    if len(hosts) != len(args.n_subtypes):
        ap.error("--hosts needs one value, or one per --n-subtypes value")
    if args.hosts and args.scheduler != "pbs":
        ap.error("--hosts is only implemented for --scheduler pbs")
    # Jobs do not source the submitting shell, so forward the data root the configs expand.
    data_root = f",COMIND_DATA={os.environ['COMIND_DATA']}" if os.environ.get("COMIND_DATA") else ""
    for arm in arms:
        for z, n_workers, host in zip(args.n_subtypes, workers, hosts):
            env = f"CONFIG={config},ARM={arm},NSUB={z},COMIND_ROOT={ROOT}{data_root}"
            if args.n_trials:
                env += f",N_TRIALS={args.n_trials}"
            if load_config(config, arm=None if arm == "main" else arm, n_subtypes=z).sampler == "gp":  # also validates
                env += ",COMIND_ENV=comind-optuna"
            logs = os.path.join(exp_dir, arm, f"k{z}", "logs")
            cmd = ["qsub", *(["-hold_jid", args.hold_jid] if args.hold_jid else []), "-N", f"{os.path.basename(exp_dir).split('_', 3)[-1][:8]}_{arm}_k{z}", "-o", logs + "/",
                   "-t", array_range(args.scheduler, n_workers),
                   *(["-l", f"nodes={host}:ppn=1"] if host else []), "-v", env,
                   os.path.join(ROOT, "scripts", f"submit.{args.scheduler}")]
            if args.dry_run:
                print(" ".join(cmd))
                continue
            os.makedirs(logs, exist_ok=True)
            job = job_id(subprocess.run(cmd, capture_output=True, text=True, check=True).stdout)
            line = f"{dt.datetime.now():%Y-%m-%d %H:%M} {arm} k{z} {job}" + (f" {host}" if host else "")
            print(line)
            with open(os.path.join(exp_dir, "jobs.txt"), "a") as f:
                f.write(line + "\n")


if __name__ == "__main__":
    main()
