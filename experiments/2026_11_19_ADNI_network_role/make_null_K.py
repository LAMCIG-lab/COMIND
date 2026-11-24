"""Null connectomes for the network-role follow-up: same labels, wrong wiring.

    python experiments/2026_11_19_ADNI_network_role/make_null_K.py

nullK/K_perm<seed>.csv  node-label permutation of K_82_log_knn8_row (same weights and
                        degree distribution, connections assigned to the wrong regions)
nullK/K_uniform.csv     every off-diagonal entry 1/81 (row sums 1, like the real K)
"""
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(os.environ.get("COMIND_DATA", "/home/dsemchin/data"), "iit_connectivity_matrix",
                   "connectome_experiment_10_19_2026", "K_82_log_knn8_row.csv")

if __name__ == "__main__":
    K = pd.read_csv(SRC, index_col=0)
    out = os.path.join(HERE, "nullK")
    os.makedirs(out, exist_ok=True)
    B = len(K)
    for seed in (1, 2):
        p = np.random.default_rng(seed).permutation(B)
        pd.DataFrame(K.to_numpy()[np.ix_(p, p)], index=K.index, columns=K.columns).to_csv(
            os.path.join(out, f"K_perm{seed}.csv"))
    U = np.full((B, B), 1.0 / (B - 1))
    np.fill_diagonal(U, 0.0)
    pd.DataFrame(U, index=K.index, columns=K.columns).to_csv(os.path.join(out, "K_uniform.csv"))
    print("diag max", np.abs(np.diag(K.to_numpy())).max(), "row sums", K.to_numpy().sum(1)[:3], "->", out)
