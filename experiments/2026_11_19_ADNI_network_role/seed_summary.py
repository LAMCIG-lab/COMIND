"""Summarise seed_stability/*.json: per (data set, Z), spread of fit quality and pairwise ARI."""
import glob
import itertools
import json
import os

import numpy as np
from sklearn.metrics import adjusted_rand_score

HERE = os.path.dirname(os.path.abspath(__file__))
rows = [json.load(open(f)) for f in glob.glob(os.path.join(HERE, "seed_stability", "*.json"))]
for ds in ("adni", "ppmi"):
    for Z in range(2, 6):
        R = sorted([r for r in rows if r.get("dataset", "adni") == ds and r["Z"] == Z], key=lambda r: r["lse_final"])
        if len(R) < 2:
            continue
        lse = np.array([r["lse_final"] for r in R]); vll = np.array([r["val_loglik"] for r in R])
        ari = [adjusted_rand_score(a["assignments"], b["assignments"]) for a, b in itertools.combinations(R, 2)]
        vari = [adjusted_rand_score(a["val_subtype"], b["val_subtype"]) for a, b in itertools.combinations(R, 2)]
        # pairs whose training fit is within 0.2% of the best
        near = [r for r in R if r["lse_final"] <= lse[0] * 1.002]
        nari = [adjusted_rand_score(a["assignments"], b["assignments"]) for a, b in itertools.combinations(near, 2)]
        br = np.mean([np.corrcoef(a["beta"], b["beta"])[0, 1] for a, b in itertools.combinations(R, 2)])
        print(f"{ds} Z={Z} n={len(R)} train lse rel spread {(lse.max() - lse.min()) / lse.min() * 100:.2f}%  "
              f"val -2loglik spread {2 * (vll.max() - vll.min()):6.0f}  ARI train {np.mean(ari):.2f} "
              f"[{np.min(ari):.2f}-{np.max(ari):.2f}]  val {np.mean(vari):.2f}  near-best ({len(near)}) "
              f"{np.mean(nari) if nari else np.nan:.2f}  beta r {br:.3f}  sK {np.median([r['scalar_K'] for r in R]):.3f}")
