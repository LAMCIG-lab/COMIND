"""Grid summary: obs model x clinical weight x t_max x Z (best cv_cvic trial per study).

    python experiments/2026_11_23_PPMI_clinical_weight/summarize.py            # one row per study
    python experiments/2026_11_23_PPMI_clinical_weight/summarize.py --z-steps  # paired dCVIC per added subtype

W0 at t_max 40 comes from the 100-trial reference studies (2026_11_17 zsym, 2026_11_19 scale);
every other cell is a 30-trial study in this folder. Same data, split and folds everywhere, so
cv_cvic (unweighted held-out -2 log density) is comparable across all cells.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
E = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(E, "2026_11_19_ADNI_network_role"))
from summarize_arms import best_loglik, read  # noqa: E402

REFS = {("zsym", 0, 40): os.path.join(E, "2026_11_17_PPMI_pooled_cvic", "W0"),
        ("scale", 0, 40): os.path.join(E, "2026_11_19_PPMI_pooled_cvic_scale", "W0")}


def study(obs, w, T):
    if (obs, w, T) in REFS:
        return REFS[(obs, w, T)]
    return os.path.join(HERE, f"{obs}_W{w}" + ("" if T == 40 else f"_t{T}"))


def best(path, Z):
    j = os.path.join(path, f"k{Z}", "journal.log")
    tr = read(j) if os.path.exists(j) else []
    if not tr:
        return None
    t, p, a = min(tr, key=lambda x: x[2]["cv_cvic"])
    return len(tr), a, j


if __name__ == "__main__":
    cells = [(o, w, T) for o in ("zsym", "scale") for T in (30, 40, 60) for w in (0, 25, 50)]
    if "--z-steps" in sys.argv:
        for o, w, T in cells:
            L = {}
            for Z in range(1, 6):
                b = best(study(o, w, T), Z)
                if b:
                    L[Z] = best_loglik(b[2], b[1]["cv_cvic"])
            steps = []
            for Z in range(1, 5):
                if Z in L and Z + 1 in L and L[Z] is not None and L[Z + 1] is not None:
                    d = -2 * (L[Z + 1] - L[Z])
                    steps.append(f"{Z}->{Z + 1}: {d.sum():+6.0f} +- {np.sqrt(d.size) * d.std(ddof=1):3.0f}")
                else:
                    steps.append(f"{Z}->{Z + 1}: {'n/a':>13s}")
            print(f"{o:5s} W{w:<2d} t{T}  " + "  ".join(steps))
        sys.exit()
    print(f"{'cell':16s} Z  n  {'cv_cvic':>8s} {'val_lse_u':>9s} {'mse_img':>7s} {'mse_cli':>7s} {'sK':>6s} "
          f"{'f=0':>4s} {'rho_nsd0':>8s} {'rho_hy':>7s} {'auc_PD':>6s} {'near_tmax':>9s}  (val = held-out 20%)")
    for o, w, T in cells:
        for Z in range(1, 6):
            b = best(study(o, w, T), Z)
            if b is None:
                continue
            n, a, _ = b
            g = lambda k: a.get(k, np.nan)
            print(f"{o + f'_W{w}_t{T}':16s} {Z} {n:3d} {a['cv_cvic']:8.0f} {g('val_lse_unweighted'):9.4f} "
                  f"{g('val_mse_imaging'):7.4f} {g('val_mse_clinical'):7.4f} {g('final_scalar_K'):6.3f} "
                  f"{g('n_f_zero'):4.0f} {g('spearman_nsd0_val'):+8.2f} {g('spearman_nhy_val'):+7.2f} "
                  f"{g('cohort_auc_val'):6.2f} {g('beta_near_tmax_frac'):9.3f}")
