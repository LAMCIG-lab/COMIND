"""Where do healthy subjects sit under zsym?  Read-only, on saved best fits.

For the best-CVIC trial of a study: observed z and fitted x at visits, by baseline
diagnosis, and how far each region's trajectory has climbed by the earliest disease time
any subject is placed at.

    python diag_cn.py adni|ppmi
"""
import glob
import os
import sys
import warnings

import numpy as np

warnings.filterwarnings("ignore")
os.environ.setdefault("COMIND_DATA", "/home/dsemchin/data")
ROOT = "/home/dsemchin/COMIND"
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "experiments", "2026_11_19_ADNI_network_role"))
from summarize_arms import read  # noqa: E402
from COMIND_transformer.subtyping_em_transformer import SubtypingEM  # noqa: E402
from COMIND_transformer.experiment.config import load_config  # noqa: E402
from COMIND_transformer.experiment.runner import load_dataset  # noqa: E402
from COMIND_transformer.experiment.diagnostics import model_x  # noqa: E402

STUDIES = {"adni": ("2026_11_04_ADNI_zsym_cvic", "W0", 4), "ppmi": ("2026_11_17_PPMI_pooled_cvic", "W0", 4)}


def best_fit(exp, arm, Z):
    j = os.path.join(ROOT, "experiments", exp, arm, f"k{Z}", "journal.log")
    t, p, a = min(read(j), key=lambda x: x[2]["cv_cvic"])
    for f in sorted(glob.glob(os.path.join(os.path.dirname(j), "trials", "*.npz"))):
        z = np.load(f, allow_pickle=True)
        if "cv_loglik" in z and abs(-2 * z["cv_loglik"].sum() - a["cv_cvic"]) < 1e-3:
            return f, p
    raise RuntimeError(j)


def group_of(p, ds):
    if ds == "adni":
        return str(p["DX_bl"][0])
    for k in ("NSD_STAGE", "cohort"):
        if k in p:
            return f"{k[:3]}:{np.ravel(p[k])[0]}"
    return "all"


if __name__ == "__main__":
    ds = sys.argv[1]
    exp, arm, Z = STUDIES[ds]
    cfg = load_config(os.path.join(ROOT, "experiments", exp, "config.yaml"), arm=arm, n_subtypes=Z)
    data = load_dataset(cfg)
    path, params = best_fit(exp, arm, Z)
    est = SubtypingEM.load(path)
    img = np.asarray(data.groups["imaging"])
    P = data.x_train
    print(ds, os.path.relpath(path, ROOT), params, "keys:", [k for k in P[0] if k not in ("X_obs", "dt", "cog")][:12])
    s = np.ravel(est.final_s_clip)
    X = np.vstack([p["X_obs"] for p in P])
    x = model_x(est, P, est.final_beta_, est.final_assignments)
    g = np.concatenate([[group_of(p, ds)] * len(p["dt"]) for p in P])
    first = np.concatenate([[True] + [False] * (len(p["dt"]) - 1) for p in P])
    print(f"s (clip level): median {np.median(s[img]):.2f}  range {s[img].min():.2f}-{s[img].max():.2f}; "
          f"x=0 maps to z=-s, x=0.5 to z=0")
    print(f"{'group':10s} {'n':>4s} {'obs z med':>9s} {'obs z IQR':>13s} {'fit x med':>9s} {'x<0.1':>6s} {'x>0.4':>6s}  (first visits, imaging)")
    for G in sorted(set(g)):
        m = (g == G) & first
        zz = X[m][:, img]; xx = x[m][:, img]
        q = np.nanpercentile(zz, [25, 75])
        print(f"{G:10s} {m.sum():4d} {np.nanmedian(zz):9.2f} [{q[0]:5.2f},{q[1]:5.2f}] {np.median(xx):9.3f} "
              f"{np.mean(xx < 0.1):6.2f} {np.mean(xx > 0.4):6.2f}")
    allz = X[first][:, img]
    print(f"all first visits: frac of z below -1: {np.nanmean(allz < -1):.3f}, below -s_b: "
          f"{np.nanmean(allz < -s[img]):.3f}")
    beta = np.asarray(est.final_beta_)
    t = est.t_span
    from COMIND_transformer.experiment.diagnostics import _trajectories
    traj = _trajectories(est)  # (Z, T, B)
    print(f"beta: min {beta.min():.1f}  5% {np.percentile(beta, 5):.1f}  median {np.median(beta):.1f}  t_max {t[-1]:.1f}")
    for z in range(traj.shape[0]):
        bz = beta[np.asarray(est.final_assignments) == z]
        if bz.size == 0:
            continue
        i0 = np.searchsorted(t, np.percentile(bz, 5))
        x0 = traj[z, i0, img]
        print(f"  subtype {z}: n={bz.size:3d}  5th pct beta {t[i0]:5.1f}: x there median {np.median(x0):.2f} "
              f"[min {x0.min():.2f}, max {x0.max():.2f}], z_hat median {np.median(s[img] * (2 * x0 - 1)):.2f}")
