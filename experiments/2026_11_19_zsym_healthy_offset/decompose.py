"""Split each region's rise in x into f, kappa and network parts along the fitted trajectories.

dx/dt = (1 - x) (f + kappa x + sK (K x)), so x(t) = int (1-x) f + int (1-x) kappa x + int (1-x) sK Kx.
Reported separately for [0, t_early] (before the 5th-percentile disease time of the subtype:
essentially unobserved) and [t_early, t_late] (5th-95th percentile: where the data are).

    python decompose.py <path to trial .npz> [...]
"""
import sys
import warnings

import numpy as np

warnings.filterwarnings("ignore")
sys.path.insert(0, "/home/dsemchin/COMIND")
from COMIND_transformer.subtyping_em_transformer import SubtypingEM  # noqa: E402
from COMIND_transformer.experiment.diagnostics import _trajectories  # noqa: E402


def parts(est):
    traj = _trajectories(est)  # (Z, T, B)
    t = est.t_span
    K = np.asarray(est.K, float); kap = np.ravel(est.final_kappa); sK = float(est.final_scalar_K)
    F = np.stack([np.ravel(f) for f in est.cluster_f])
    beta = np.asarray(est.final_beta_); za = np.asarray(est.final_assignments)
    img = np.asarray(est.init_pattern_cols, int)
    out = {"pre": np.zeros(3), "obs": np.zeros(3)}
    xs = {"pre": [], "obs": []}
    for z in range(traj.shape[0]):
        bz = beta[za == z]
        if bz.size == 0:
            continue
        x = traj[z]
        r = np.stack([(1 - x) * F[z], (1 - x) * kap * x, (1 - x) * sK * (x @ K.T)])  # (3, T, B)
        cum = np.concatenate([np.zeros((3, 1, x.shape[1])), np.cumsum(0.5 * (r[:, 1:] + r[:, :-1]) * np.diff(t)[None, :, None], 1)], 1)
        i0, i1 = np.searchsorted(t, np.percentile(bz, [5, 95]))
        w = bz.size
        out["pre"] += w * cum[:, i0, img].sum(1)
        out["obs"] += w * (cum[:, i1, img] - cum[:, i0, img]).sum(1)
        xs["pre"].append(x[i0, img].mean()); xs["obs"].append(x[i1, img].mean() - x[i0, img].mean())
    return {k: v / v.sum() for k, v in out.items()}, {k: np.mean(v) for k, v in xs.items()}, sK


if __name__ == "__main__":
    for path in sys.argv[1:]:
        est = SubtypingEM.load(path)
        sh, dx, sK = parts(est)
        print(f"{path.split('experiments/')[-1]:62s} sK={sK:.3f}")
        for k, lab in (("pre", "before data (0 -> 5th pct)"), ("obs", "observed (5th -> 95th pct)")):
            print(f"   {lab:28s} mean x gain {dx[k]:.2f}:  f {sh[k][0]:.2f}  kappa {sh[k][1]:.2f}  network {sh[k][2]:.2f}")
