"""ADNI twin of ../2026_11_23_PPMI_age_checks/age_checks.py (read-only).

Best-CVIC fits: 2026_11_04_ADNI_zsym_cvic W0 (zsym, Z = 3, 4) and 2026_11_19_ADNI_scale W0 (Z = 4).
Anchor event: first visit with DX = Dementia in subjects not demented at baseline (MCI -> dementia,
or CN -> dementia). Disease time at conversion tau = beta + dt_conv. If disease time is a disease
clock, tau is tight within subtype and beta falls about 1 year per year-to-conversion (slope -1).

    python experiments/2026_11_23_ADNI_age_checks/age_checks_adni.py
"""
import os
import sys
import warnings

import numpy as np
from scipy.stats import spearmanr

warnings.filterwarnings("ignore")
os.environ.setdefault("COMIND_DATA", "/home/dsemchin/data")
ROOT = "/home/dsemchin/COMIND"
E = os.path.join(ROOT, "experiments")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(E, "2026_11_19_zsym_healthy_offset"))
sys.path.insert(0, os.path.join(E, "2026_11_23_PPMI_age_checks"))
from age_checks import q, slope, zhat  # noqa: E402
from curve_shape import SubtypingEM, best_npz  # noqa: E402
from COMIND_transformer.experiment.config import load_config  # noqa: E402
from COMIND_transformer.experiment.runner import load_dataset  # noqa: E402

FITS = [("zsym", "2026_11_04_ADNI_zsym_cvic/W0", 3), ("zsym", "2026_11_04_ADNI_zsym_cvic/W0", 4),
        ("scale", "2026_11_19_ADNI_scale/W0", 4)]
STAGE = {"CN": 0, "EMCI": 1, "LMCI": 2, "AD": 3}


def conversion_dt(p):
    """dt of the first Dementia visit if the subject was not demented at baseline, else nan."""
    dx = [str(v) for v in p["DX"]]
    if str(p["DX_bl"][0]) == "AD" or "Dementia" in dx[:1]:
        return np.nan
    for d, t in zip(dx, np.asarray(p["dt"], float)):
        if d == "Dementia":
            return t
    return np.nan


def tight(name, beta, z, tau, m):
    within = lambda v: np.sqrt(np.mean([np.var(v[m & (z == k)]) for k in np.unique(z[m]) if (m & (z == k)).sum() > 2]))
    print(f"   {name}: n={m.sum():3d}  SD tau {np.std(tau[m]):5.1f} (within subtype {within(tau):5.1f})  "
          f"vs SD beta {np.std(beta[m]):5.1f} (within {within(beta):5.1f})")


if __name__ == "__main__":
    cfg = load_config(os.path.join(E, "2026_11_04_ADNI_zsym_cvic", "config.yaml"), arm="W0", n_subtypes=4)
    data = load_dataset(cfg)
    P = data.x_train
    img = np.asarray(data.groups["imaging"])
    dx_bl = np.array([str(p["DX_bl"][0]) for p in P])
    stage = np.array([STAGE.get(d, np.nan) for d in dx_bl], float)
    age_bl = np.array([float(np.ravel(p["AGE"])[0]) for p in P])
    dt_conv = np.array([conversion_dt(p) for p in P])
    conv = np.isfinite(dt_conv)
    stable_mci = np.isin(dx_bl, ["EMCI", "LMCI"]) & ~conv
    mean_z = np.array([np.nanmean(np.asarray(p["X_obs"], float)[:, img]) for p in P])
    cdr = np.array([float(np.ravel(p["CDRSB"])[0]) if np.isfinite(np.ravel(p["CDRSB"]).astype(float)[0]) else np.nan for p in P])
    print(f"train {len(P)}: " + ", ".join(f"{d} {np.sum(dx_bl == d)}" for d in STAGE) +
          f"; converters to dementia {conv.sum()} (years to conversion {q(dt_conv[conv], (5, 50, 95))}); "
          f"stable MCI {stable_mci.sum()}; baseline age {q(age_bl)}")
    for model, path, Z in FITS:
        f, a = best_npz(os.path.join(E, path, f"k{Z}", "journal.log"))
        est = SubtypingEM.load(f)
        beta = np.asarray(est.final_beta_, float)
        z = np.asarray(est.final_assignments, int)
        t = est.t_span
        zh = zhat(est)
        on = np.array([t[np.argmax(zh[k].mean(1) >= 0.5)] if (zh[k].mean(1) >= 0.5).any() else np.nan for k in range(Z)])
        print(f"\n=== {model} Z={Z} ({os.path.relpath(f, E)}), t_max {t[-1]:.0f}; subtype onset (mean z_hat >= 0.5) {np.round(on, 1)}")
        tau = beta + dt_conv
        tight("disease time at dementia conversion", beta, z, tau, conv)
        b, se, n = slope(beta, dt_conv)
        print(f"   slope beta ~ years to conversion (expect -1): {b:+.2f} +- {se:.2f} (n {n})")
        med = " ".join(f"{d}:{np.median(beta[dx_bl == d]):4.1f}" for d in STAGE)
        print(f"   median beta by DX_bl {med} | converters {np.median(beta[conv]):4.1f}, stable MCI "
              f"{np.median(beta[stable_mci]):4.1f}, at conversion {np.median(tau[conv]):4.1f} (IQR {q(tau[conv], (25, 75))[6:]})")
        ok = np.isfinite(stage)
        print(f"   Spearman beta vs DX_bl stage {spearmanr(beta[ok], stage[ok]).correlation:+.2f}, vs CDR-SB "
              f"{spearmanr(beta, cdr, nan_policy='omit').correlation:+.2f}, vs age {spearmanr(beta, age_bl).correlation:+.2f}; "
              f"r(beta, subject mean z) {np.corrcoef(beta, mean_z)[0, 1]:.2f}")
        for lab, m in (("all", np.ones(len(P), bool)), ("CN", dx_bl == "CN"), ("AD", dx_bl == "AD")):
            print(f"   age at t=0 [{lab:3s}] {q(age_bl[m] - beta[m])} | age at subtype onset {q(age_bl[m] - beta[m] + on[z[m]])}")
        print(f"   implied age at dementia conversion (converters): {q(age_bl[conv] + dt_conv[conv])} (observed, for reference)")
        for lab, m in (("beta < 0.5", beta < 0.5), ("beta > t_max-0.5", beta > t[-1] - 0.5)):
            if m.any():
                print(f"   {lab}: n={m.sum():3d} age {q(age_bl[m], (25, 50, 75))} DX_bl " +
                      ",".join(f"{d}:{np.sum(dx_bl[m] == d)}" for d in STAGE) +
                      f" mean z {np.median(mean_z[m]):+.2f} (others {np.median(mean_z[~m]):+.2f})")
            else:
                print(f"   {lab}: none")
