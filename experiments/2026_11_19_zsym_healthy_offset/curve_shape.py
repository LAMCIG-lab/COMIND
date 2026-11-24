"""How sigmoidal are the fitted imaging trajectories?  Best-CVIC trial per study and Z.

Per subtype and imaging region, on the subtype's observed window (5th-95th pct disease time):
  convex   fraction of the window where x'' > 0 (accelerating)
  infl_in  share of curves with an inflection (x'' changes sign + to -) inside the window
  shape over the whole span [0, t_max]: sigmoid (convex then concave), concave only, convex only
Weighted by subtype size.  python curve_shape.py
"""
import glob
import os
import sys
import warnings

import numpy as np

warnings.filterwarnings("ignore")
ROOT = "/home/dsemchin/COMIND"
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "experiments", "2026_11_19_ADNI_network_role"))
from summarize_arms import read, best_loglik  # noqa: E402,F401
from COMIND_transformer.subtyping_em_transformer import SubtypingEM  # noqa: E402
from COMIND_transformer.experiment.diagnostics import _trajectories  # noqa: E402

E = os.path.join(ROOT, "experiments")
STUDIES = [("ADNI zsym", "2026_11_04_ADNI_zsym_cvic/W0", range(2, 6)),
           ("ADNI scale", "2026_11_19_ADNI_scale/W0", [4]),
           ("PPMI zsym", "2026_11_17_PPMI_pooled_cvic/W0", range(2, 6)),
           ("PPMI scale", "2026_11_19_PPMI_pooled_cvic_scale/W0", range(2, 6))]


def best_npz(j):
    t, p, a = min(read(j), key=lambda x: x[2]["cv_cvic"])
    for f in sorted(glob.glob(os.path.join(os.path.dirname(j), "trials", "*.npz"))):
        z = np.load(f, allow_pickle=True)
        if "cv_loglik" in z and abs(-2 * z["cv_loglik"].sum() - a["cv_cvic"]) < 1e-3:
            return f, a


def shape(est):
    traj = _trajectories(est)
    t = est.t_span
    img = np.asarray(est.init_pattern_cols, int)
    beta, za = np.asarray(est.final_beta_), np.asarray(est.final_assignments)
    tot = dict(convex=0.0, infl_in=0.0, sigmoid=0.0, concave=0.0, convex_only=0.0, flat=0.0, w=0.0)
    for z in range(traj.shape[0]):
        bz = beta[za == z]
        if bz.size == 0:
            continue
        x = traj[z][:, img]
        d2 = np.gradient(np.gradient(x, t, axis=0), t, axis=0)
        i0, i1 = np.searchsorted(t, np.percentile(bz, [5, 95]))
        win = slice(i0, i1 + 1)
        flat = (x[-1] - x[0]) < 0.05
        sgn = d2 > 1e-6
        cav = d2 < -1e-6
        # whole span: convex somewhere before being concave
        first_cv = np.where(sgn.any(0), np.argmax(sgn, 0), -1)
        last_cc = np.where(cav.any(0), len(t) - 1 - np.argmax(cav[::-1], 0), -1)
        sig = (first_cv >= 0) & (last_cc > first_cv) & ~flat
        conc = ~sgn.any(0) & ~flat
        conv = ~cav.any(0) & ~flat
        sw = sgn[win]
        infl = (sw[:-1] & cav[win][1:]).any(0) & ~flat
        w = bz.size
        tot["convex"] += w * sw[:, ~flat].mean() if (~flat).any() else 0
        for k, v in (("infl_in", infl), ("sigmoid", sig), ("concave", conc), ("convex_only", conv), ("flat", flat)):
            tot[k] += w * v.mean()
        tot["w"] += w
    return {k: v / tot["w"] for k, v in tot.items() if k != "w"}


if __name__ == "__main__":
    print(f"{'study':11s} Z {'cvic':>8s} {'sK':>6s} {'kap med':>7s} | window: {'convex':>6s} {'infl in':>7s} | span: {'sigmoid':>7s} {'concave':>7s} {'convex':>6s} {'flat':>5s}")
    for name, path, Zs in STUDIES:
        for Z in Zs:
            j = os.path.join(E, path, f"k{Z}", "journal.log")
            if not os.path.exists(j):
                continue
            f, a = best_npz(j)
            est = SubtypingEM.load(f)
            s = shape(est)
            kap = np.median(np.ravel(est.final_kappa)[np.asarray(est.init_pattern_cols, int)])
            print(f"{name:11s} {Z} {a['cv_cvic']:8.0f} {float(est.final_scalar_K):6.3f} {kap:7.3f} | "
                  f"{s['convex']:14.2f} {s['infl_in']:7.2f} | {s['sigmoid']:13.2f} {s['concave']:7.2f} {s['convex_only']:6.2f} {s['flat']:5.2f}")
