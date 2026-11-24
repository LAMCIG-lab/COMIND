"""Seed stability: refit the best 11_04 W0 trial of each Z with different random_state.

Same data, hyperparameters and settings; only the k-means initialisation seed changes.
If subtype assignments differ between seeds at about the same training fit, the partition
is not pinned down by the data; if the fits differ too, EM finds different local optima.

    python experiments/2026_11_19_ADNI_network_role/seed_stability.py <Z> <seed> [adni|ppmi]
    qsub -t 0-31 seed_stability.pbs                       # ADNI, Z = 2..5 x seeds 0..7
    qsub -t 0-31 -v DATASET=ppmi seed_stability.pbs       # PPMI pooled (2026_11_17 W0)
"""
import json
import os
import sys

import numpy as np
from sklearn.base import clone

ROOT = "/home/dsemchin/COMIND"
sys.path.insert(0, ROOT)
from COMIND_transformer.experiment.config import load_config  # noqa: E402
from COMIND_transformer.experiment.diagnostics import held_out_scores  # noqa: E402
from COMIND_transformer.experiment.runner import build_estimator, load_dataset  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REFS = {"adni": os.path.join(ROOT, "experiments", "2026_11_04_ADNI_zsym_cvic"),
        "ppmi": os.path.join(ROOT, "experiments", "2026_11_17_PPMI_pooled_cvic")}
sys.path.insert(0, HERE)
from summarize_arms import read  # noqa: E402


def main(Z, seed, dataset="adni"):
    REF = REFS[dataset]
    cfg = load_config(os.path.join(REF, "config.yaml"), arm="W0", n_subtypes=Z)
    t, params, attrs = min(read(os.path.join(REF, "W0", f"k{Z}", "journal.log")), key=lambda x: x[2]["cv_cvic"])
    data = load_dataset(cfg)
    est = clone(build_estimator(cfg, data)).set_params(random_state=seed, **params)
    est.fit(data.x_train)
    est.polish_cluster_f(data.x_train)
    val = held_out_scores(est, data.x_val, data.groups)
    out = dict(dataset=dataset, Z=Z, seed=seed, ref_trial=t, params=params, lse_final=float(est.lse_final),
               val_lse=float(val["lse"]), val_loglik=float(np.sum(est.subject_loglik_cvic(data.x_val))),
               scalar_K=float(est.final_scalar_K), n_iter=int(est.n_iter_),
               assignments=np.asarray(est.final_assignments).tolist(), beta=np.asarray(est.final_beta_).tolist(),
               val_subtype=np.asarray(val["subtype"]).tolist(),
               cluster_f=np.stack([np.ravel(f) for f in est.cluster_f]).tolist())
    d = os.path.join(HERE, "seed_stability")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, ("" if dataset == "adni" else dataset + "_") + f"k{Z}_seed{seed}.json"), "w") as f:
        json.dump(out, f)
    print({k: v for k, v in out.items() if k not in ("assignments", "beta", "val_subtype", "cluster_f")})


if __name__ == "__main__":
    if sys.argv[1] == "array":
        i = int(sys.argv[2])
        main(2 + i // 8, i % 8, sys.argv[3] if len(sys.argv) > 3 else "adni")
    else:
        main(int(sys.argv[1]), int(sys.argv[2]), sys.argv[3] if len(sys.argv) > 3 else "adni")
