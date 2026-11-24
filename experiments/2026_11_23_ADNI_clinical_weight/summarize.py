"""ADNI grid summary: obs model x clinical weight x t_max x Z (best cv_cvic trial per study).

    python experiments/2026_11_23_ADNI_clinical_weight/summarize.py            # one row per study
    python experiments/2026_11_23_ADNI_clinical_weight/summarize.py --z-steps  # paired dCVIC per added subtype

The ADNI trials carry no held-out stage metrics, so stage agreement is computed on the training
fit of the best trial (as in ../2026_11_23_ADNI_age_checks): slope of beta on years to dementia
conversion (expect -1), Spearman of beta with DX_bl and CDR-SB, r(beta, subject-mean imaging z),
fraction of subjects at beta ~ 0 and beta ~ t_max. Aggregates only (DUA).
"""
import os
import sys
import warnings

import numpy as np
from scipy.stats import spearmanr

warnings.filterwarnings("ignore")
os.environ.setdefault("COMIND_DATA", "/home/dsemchin/data")
HERE = os.path.dirname(os.path.abspath(__file__))
E = os.path.dirname(HERE)
sys.path.insert(0, os.path.dirname(E))
for d in ("2026_11_19_ADNI_network_role", "2026_11_19_zsym_healthy_offset", "2026_11_23_PPMI_age_checks",
          "2026_11_23_ADNI_age_checks"):
    sys.path.insert(0, os.path.join(E, d))
from summarize_arms import best_loglik, read  # noqa: E402

REFS = {("zsym", 0, 40): os.path.join(E, "2026_11_04_ADNI_zsym_cvic", "W0")}


def study(obs, w, T):
    if (obs, w, T) in REFS:
        return REFS[(obs, w, T)]
    return os.path.join(HERE, f"{obs}_W{w}" + ("" if T == 40 else f"_t{T}"))


def best(path, Z):
    j = os.path.join(path, f"k{Z}", "journal.log")
    if not os.path.exists(j) and path == os.path.join(HERE, "scale_W0") and Z == 4:
        j = os.path.join(E, "2026_11_19_ADNI_scale", "W0", "k4", "journal.log")  # reused, not rerun
    tr = read(j) if os.path.exists(j) else []
    if not tr:
        return None
    t, p, a = min(tr, key=lambda x: x[2]["cv_cvic"])
    return len(tr), a, j


CELLS = [(o, w, T) for o in ("zsym", "scale") for T in (30, 40, 60) for w in (0, 25, 50)]

if __name__ == "__main__" and "--z-steps" in sys.argv:
    for o, w, T in CELLS:
        L = {}
        for Z in range(1, 6):
            b = best(study(o, w, T), Z)
            if b:
                L[Z] = best_loglik(b[2], b[1]["cv_cvic"])
        steps = []
        for Z in range(1, 5):
            if L.get(Z) is not None and L.get(Z + 1) is not None:
                d = -2 * (L[Z + 1] - L[Z])
                steps.append(f"{Z}->{Z + 1}: {d.sum():+6.0f} +- {np.sqrt(d.size) * d.std(ddof=1):3.0f}")
            else:
                steps.append(f"{Z}->{Z + 1}: {'n/a':>13s}")
        print(f"{o:5s} W{w:<2d} t{T}  " + "  ".join(steps))
    sys.exit()

if __name__ == "__main__":
    from age_checks import slope  # noqa: E402
    from age_checks_adni import STAGE, conversion_dt  # noqa: E402
    from curve_shape import SubtypingEM, best_npz  # noqa: E402
    from COMIND_transformer.experiment.config import load_config  # noqa: E402
    from COMIND_transformer.experiment.runner import load_dataset  # noqa: E402

    cfg = load_config(os.path.join(E, "2026_11_04_ADNI_zsym_cvic", "config.yaml"), arm="W0", n_subtypes=4)
    data = load_dataset(cfg)
    P = data.x_train
    img = np.asarray(data.groups["imaging"])
    dx_bl = np.array([str(p["DX_bl"][0]) for p in P])
    stage = np.array([STAGE.get(d, np.nan) for d in dx_bl], float)
    dt_conv = np.array([conversion_dt(p) for p in P])
    mean_z = np.array([np.nanmean(np.asarray(p["X_obs"], float)[:, img]) for p in P])
    cdr = np.array([float(np.ravel(p["CDRSB"]).astype(float)[0]) for p in P])
    ok = np.isfinite(stage)
    Zs = [int(z) for z in os.environ.get("ZS", "1,2,3,4,5").split(",")]
    print(f"{'cell':16s} Z  n  {'cv_cvic':>8s} {'val_lse_u':>9s} {'mse_img':>7s} {'mse_cli':>7s} {'sK':>6s} {'f=0':>4s} "
          f"{'slope_conv':>11s} {'rho_dx':>6s} {'rho_cdr':>7s} {'r_meanz':>7s} {'at0':>5s} {'at_tmax':>7s}")
    for o, w, T in CELLS:
        for Z in Zs:
            b = best(study(o, w, T), Z)
            if b is None:
                continue
            n, a, j = b
            g = lambda k: a.get(k, np.nan)
            npz, _ = best_npz(j)
            est = SubtypingEM.load(npz)
            beta = np.asarray(est.final_beta_, float)
            tm = est.t_span[-1]
            s, se, _ = slope(beta, dt_conv)
            print(f"{o + f'_W{w}_t{T}':16s} {Z} {n:3d} {a['cv_cvic']:8.0f} {g('val_lse_unweighted'):9.4f} "
                  f"{g('val_mse_imaging'):7.4f} {g('val_mse_clinical'):7.4f} {g('final_scalar_K'):6.3f} {g('n_f_zero'):4.0f} "
                  f"{s:+5.2f}+-{se:4.2f} {spearmanr(beta[ok], stage[ok]).correlation:+6.2f} "
                  f"{spearmanr(beta, cdr, nan_policy='omit').correlation:+7.2f} {np.corrcoef(beta, mean_z)[0, 1]:7.2f} "
                  f"{np.mean(beta < 0.5):5.2f} {np.mean(beta > tm - 0.5):7.3f}", flush=True)
