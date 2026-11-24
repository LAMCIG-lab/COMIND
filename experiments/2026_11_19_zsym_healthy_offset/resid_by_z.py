"""Where does zsym beat scale?  Squared residuals of two fits on the same training data,
binned by the observed z; plus how much of imaging z is a stable per-subject offset.

    python resid_by_z.py <config.yaml> <arm> <Z> <fit A .npz> <fit B .npz>
"""
import os
import sys
import warnings

import numpy as np

warnings.filterwarnings("ignore")
os.environ.setdefault("COMIND_DATA", "/home/dsemchin/data")
sys.path.insert(0, "/home/dsemchin/COMIND")
from COMIND_transformer.subtyping_em_transformer import SubtypingEM  # noqa: E402
from COMIND_transformer.experiment.config import load_config  # noqa: E402
from COMIND_transformer.experiment.runner import load_dataset  # noqa: E402
from COMIND_transformer.experiment.diagnostics import model_x  # noqa: E402


def pred(est, P):
    x = model_x(est, P, est.final_beta_, est.final_assignments)
    if getattr(est, "obs_model", "scale") == "zsym":
        s = np.ravel(est.final_s_clip)
        return s * (2 * x - 1)
    c = np.ravel(est.final_c) if getattr(est, "final_c", None) is not None and est.fit_intercept else 0.0
    return np.ravel(est.final_s) * x + c


if __name__ == "__main__":
    cfgp, arm, Z, fa, fb = sys.argv[1:6]
    data = load_dataset(load_config(cfgp, arm=arm, n_subtypes=int(Z)))
    P = data.x_train
    img = np.asarray(data.groups["imaging"])
    X = np.vstack([p["X_obs"] for p in P])[:, img]
    sid = np.concatenate([[i] * len(p["dt"]) for i, p in enumerate(P)])
    ests = {os.path.basename(os.path.dirname(os.path.dirname(os.path.dirname(f)))) + ":" + os.path.basename(f): SubtypingEM.load(f) for f in (fa, fb)}
    R = {k: (X - pred(e, P)[:, img]) for k, e in ests.items()}
    bins = [-np.inf, -1, -0.5, 0, 0.5, 1, 2, np.inf]
    ok = np.isfinite(X)
    print(f"imaging values {ok.sum()}, z quantiles 10/50/90: {np.nanpercentile(X, [10, 50, 90]).round(2)}")
    print(f"{'observed z':>12s} {'share':>6s} " + " ".join(f"{k[:28]:>30s}" for k in R) + "   (sum of squared residuals)")
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = ok & (X >= lo) & (X < hi)
        print(f"[{lo:5.1f},{hi:4.1f}) {m.mean():6.3f} " + " ".join(f"{np.sum(r[m] ** 2):30.0f}" for r in R.values()))
    print("total            " + " ".join(f"{np.nansum(r ** 2):30.0f}" for r in R.values()))
    # per-subject offset: subject mean over all imaging values and visits
    smean = np.array([np.nanmean(X[sid == i]) for i in range(len(P))])
    tot = np.nanvar(X)
    within = np.nanmean((X - smean[sid][:, None]) ** 2)
    print(f"\nsubject-mean imaging z: sd {np.nanstd(smean):.2f}, quantiles 10/50/90 {np.nanpercentile(smean, [10, 50, 90]).round(2)}")
    print(f"variance of imaging z {tot:.3f}; left after removing each subject's mean {within:.3f} "
          f"({(1 - within / tot) * 100:.0f}% is a per-subject offset common to all regions)")
    for k, e in ests.items():
        b = np.asarray(e.final_beta_)
        print(f"{k[:40]:40s} corr(beta, subject mean z) = {np.corrcoef(b, smean)[0, 1]:.2f}")
