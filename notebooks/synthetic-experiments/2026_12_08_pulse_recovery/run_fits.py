"""Redo every fit of 2026_12_08_pulse_recovery.ipynb without Jupyter (e.g. on a compute node) and save results.joblib.

    python run_fits.py [number of processes]

Runs the notebook's own code cells up to and including the one that fits, with RUN_FITS = True.
"""
import json, os, sys


def main(n_jobs):
    os.environ["MPLBACKEND"] = "Agg"
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    nb = json.load(open("2026_12_08_pulse_recovery.ipynb"))
    cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    last = max(i for i, c in enumerate(cells) if "run_jobs(" in c)
    ns = {"__name__": "notebook", "display": print}
    for c in cells[:last + 1]:
        c = c.replace("RUN_FITS = False", "RUN_FITS = True").replace("N_JOBS = 16", f"N_JOBS = {n_jobs}")
        exec(compile(c, "<notebook cell>", "exec"), ns)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 16)
