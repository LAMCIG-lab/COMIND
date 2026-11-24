"""Post-hoc: how much would a per-subject random offset u_i ~ N(0, tau^2), shared by all imaging
regions, add to each fit?  Gaussian marginal over u_i, per-biomarker sigma^2 from the fit's
residuals, tau^2 chosen on a grid (in-sample, one hyperparameter).

    python offset_gain.py <config.yaml> <arm> <Z> <fit .npz> [...]
"""
import os
import sys
import warnings

import numpy as np

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from resid_by_z import SubtypingEM, load_config, load_dataset, pred  # noqa: E402

if __name__ == "__main__":
    cfgp, arm, Z = sys.argv[1:4]
    data = load_dataset(load_config(cfgp, arm=arm, n_subtypes=int(Z)))
    P = data.x_train
    img = np.asarray(data.groups["imaging"])
    for f in sys.argv[4:]:
        e = SubtypingEM.load(f)
        x_all = pred(e, P)[:, img]
        X = np.vstack([p["X_obs"] for p in P])[:, img]
        r_all = X - x_all
        sig2 = np.nanmean(r_all ** 2, 0)  # per region
        idx = np.cumsum([0] + [len(p["dt"]) for p in P])
        best = None
        for tau2 in [0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.6]:
            tot, us = 0.0, []
            for i in range(len(P)):
                r = r_all[idx[i]:idx[i + 1]]
                m = np.isfinite(r)
                w = 1.0 / np.broadcast_to(sig2, r.shape)[m]
                rv = r[m]
                # -2 log marginal minus the tau = 0 value: log(1 + tau2 sum w) - tau2 (sum w r)^2 / (1 + tau2 sum w)
                a, b = w.sum(), (w * rv).sum()
                tot += np.log1p(tau2 * a) - tau2 * b ** 2 / (1 + tau2 * a)
                us.append(tau2 * b / (1 + tau2 * a))
            if best is None or tot < best[1]:
                best = (tau2, tot, np.array(us))
        tau2, d, u = best
        sse0 = np.nansum(r_all ** 2)
        sse1 = np.nansum((r_all - np.repeat(u, np.diff(idx))[:, None]) ** 2)
        print(f"{f.split('experiments/')[-1]:58s} obs={e.obs_model:5s} SSE {sse0:8.0f} -> {sse1:8.0f} "
              f"with offset (tau={np.sqrt(tau2):.2f}, sd(u)={u.std():.2f}); approx -2loglik change {d:8.0f}")
