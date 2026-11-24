"""Age and clinical-event checks of disease time on the PPMI pooled fits (read-only).

Disease time is in years (visit gaps are), so along the disease axis subject i is
age_bl_i + (t - beta_i) years old. Checks, per fit:
  1. implied age at t = 0 and at the subtype's onset (mean predicted imaging z >= 0.5)
  2. disease time at PD diagnosis / symptom onset, tau = beta + (age_event - age_bl):
     spread within subtype vs the spread of beta itself; slope of beta on years since event
     (about 1 if the clock runs in real years)
  3. Spearman(beta, age_bl), overall and per cohort
  4. who sits at beta ~ 0 and beta ~ t_max

    python experiments/2026_11_23_PPMI_age_checks/age_checks.py
"""
import os
import sys
import warnings

import numpy as np
from scipy.stats import spearmanr

warnings.filterwarnings("ignore")
os.environ.setdefault("COMIND_DATA", "/home/dsemchin/data")
ROOT = "/home/dsemchin/COMIND"
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "experiments", "2026_11_19_zsym_healthy_offset"))
from COMIND_transformer.experiment import ppmi_pooled  # noqa: E402

EXTRA = ("age", "agediag", "ageonset", "duration_yrs", "Diagnosis", "PRIMDIAG")
ppmi_pooled.METADATA = tuple(ppmi_pooled.METADATA) + EXTRA  # carried per visit into the patient dicts

from COMIND_transformer.experiment.config import load_config  # noqa: E402
from COMIND_transformer.experiment.runner import load_dataset  # noqa: E402
from COMIND_transformer.experiment.diagnostics import _trajectories  # noqa: E402
from curve_shape import SubtypingEM, best_npz  # noqa: E402

E = os.path.join(ROOT, "experiments")
FITS = [("zsym", "2026_11_17_PPMI_pooled_cvic/W0", 3), ("zsym", "2026_11_17_PPMI_pooled_cvic/W0", 4),
        ("scale", "2026_11_19_PPMI_pooled_cvic_scale/W0", 3), ("scale", "2026_11_19_PPMI_pooled_cvic_scale/W0", 4)]
# override: --fits label,<study dir relative to experiments/>,Z ...  (e.g. scale_W50,2026_11_23_PPMI_clinical_weight/scale_W50,3)
if "--fits" in sys.argv:
    FITS = [(s.split(",")[0], s.split(",")[1], int(s.split(",")[2])) for s in sys.argv[sys.argv.index("--fits") + 1:]]


def num(v):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return np.nan
    return x if np.isfinite(x) else np.nan


def first_num(p, key):
    """First finite value of a per-visit field, moved to the baseline visit when it is an age."""
    vals = [num(v) for v in np.atleast_1d(np.asarray(p.get(key, []), dtype=object))]
    dt = np.asarray(p["dt"], float)
    for v, d in zip(vals, dt):
        if np.isfinite(v):
            return v - d if key == "age" else v
    return np.nan


def zhat(est):
    """Predicted imaging z per subtype and time, (Z, T, B_img)."""
    traj = _trajectories(est)
    img = np.asarray(est.init_pattern_cols, int)
    if getattr(est, "obs_model", "scale") == "zsym":
        s = np.ravel(est.final_s_clip)[img]
        return s * (2 * traj[:, :, img] - 1)
    return np.ravel(est.final_s)[img] * traj[:, :, img]


def q(a, ps=(5, 25, 50, 75, 95)):
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    return "n=%3d " % a.size + " ".join(f"{v:5.1f}" for v in np.percentile(a, ps)) if a.size else "n=  0"


def slope(y, x):
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 5:
        return np.nan, np.nan, int(m.sum())
    X = np.column_stack([np.ones(m.sum()), x[m]])
    b, res, *_ = np.linalg.lstsq(X, y[m], rcond=None)
    r = y[m] - X @ b
    se = np.sqrt(r @ r / (m.sum() - 2) * np.linalg.inv(X.T @ X)[1, 1])
    return b[1], se, int(m.sum())


def event_block(name, beta, z, age_bl, age_ev, mask):
    """Spread of tau = beta + (age_event - age_bl) vs spread of beta, overall and within subtype."""
    tau = beta + (age_ev - age_bl)
    m = mask & np.isfinite(tau)
    if m.sum() < 5:
        print(f"   {name}: too few subjects ({m.sum()})")
        return
    within_tau = np.sqrt(np.mean([np.var(tau[m & (z == k)]) for k in np.unique(z[m]) if (m & (z == k)).sum() > 2]))
    within_b = np.sqrt(np.mean([np.var(beta[m & (z == k)]) for k in np.unique(z[m]) if (m & (z == k)).sum() > 2]))
    b, se, n = slope(beta[m], (age_bl - age_ev)[m])
    print(f"   {name}: n={m.sum():3d}  SD tau {np.std(tau[m]):5.1f} (within subtype {within_tau:5.1f})  "
          f"vs SD beta {np.std(beta[m]):5.1f} (within {within_b:5.1f});  years since event at baseline: "
          f"{q(age_bl[m] - age_ev[m], (5, 50, 95))};  slope beta ~ years-since {b:5.2f} +- {se:4.2f}")


if __name__ == "__main__" and "--stages" not in sys.argv:
    cfg = load_config(os.path.join(E, "2026_11_17_PPMI_pooled_cvic", "config.yaml"), arm="W0", n_subtypes=4)
    data = load_dataset(cfg)
    P = data.x_train
    cohort = np.array([str(np.ravel(p["cohort"])[0]) for p in P])
    nsd = np.array([str(np.ravel(p["NSD_STAGE"])[0]) for p in P])
    age_bl = np.array([first_num(p, "age") for p in P])
    agediag = np.array([first_num(p, "agediag") for p in P])
    ageonset = np.array([first_num(p, "ageonset") for p in P])
    img = np.asarray(data.groups["imaging"])
    mean_z = np.array([np.nanmean(np.asarray(p["X_obs"], float)[:, img]) for p in P])
    print(f"train subjects {len(P)}: " + ", ".join(f"{c} {np.sum(cohort == c)}" for c in np.unique(cohort)))
    print(f"baseline age {q(age_bl)};  agediag present: PD {np.isfinite(agediag[cohort == 'PD']).sum()}, "
          f"prodromal {np.isfinite(agediag[cohort != 'PD']).sum()};  ageonset present {np.isfinite(ageonset).sum()}")
    for model, path, Z in FITS:
        f, a = best_npz(os.path.join(E, path, f"k{Z}", "journal.log"))
        est = SubtypingEM.load(f)
        beta = np.asarray(est.final_beta_, float)
        z = np.asarray(est.final_assignments, int)
        t = est.t_span
        zh = zhat(est)
        on_mean = np.array([t[np.argmax(zh[k].mean(1) >= 0.5)] if (zh[k].mean(1) >= 0.5).any() else np.nan for k in range(Z)])
        on_any = np.array([t[np.argmax((zh[k] >= 1.0).any(1))] if (zh[k] >= 1.0).any() else np.nan for k in range(Z)])
        print(f"\n=== {model} Z={Z} ({os.path.relpath(f, E)}), t_max {t[-1]:.0f}")
        print(f"   subtype onset time (mean z_hat >= 0.5): {np.round(on_mean, 1)};  first region z_hat >= 1: {np.round(on_any, 1)}")
        for c in np.unique(cohort):
            m = cohort == c
            print(f"   {c:10s} age at t=0: {q(age_bl[m] - beta[m])} | age at subtype onset: "
                  f"{q(age_bl[m] - beta[m] + on_mean[z[m]])} | onset age < 40: {np.nanmean(age_bl[m] - beta[m] + on_mean[z[m]] < 40):.2f}")
        pd_m = cohort == "PD"
        event_block("PD diagnosis   ", beta, z, age_bl, agediag, pd_m)
        event_block("PD symptom onset", beta, z, age_bl, ageonset, pd_m)
        event_block("prodromal->PD dx", beta, z, age_bl, agediag, ~pd_m)
        for c in ["all"] + list(np.unique(cohort)):
            m = np.ones(len(P), bool) if c == "all" else cohort == c
            r = spearmanr(beta[m], age_bl[m], nan_policy="omit")
            print(f"   Spearman(beta, baseline age) {c:10s}: {r.correlation:+.2f} (p {r.pvalue:.1g})", end="")
        print()
        for lab, m in (("beta < 0.5", beta < 0.5), ("beta > t_max-0.5", beta > t[-1] - 0.5)):
            if not m.any():
                print(f"   {lab}: none")
                continue
            vals, cnt = np.unique(nsd[m], return_counts=True)
            print(f"   {lab}: n={m.sum():3d}  age {q(age_bl[m], (25, 50, 75))}  cohort "
                  + ",".join(f"{c}:{np.sum(cohort[m] == c)}" for c in np.unique(cohort))
                  + f"  mean imaging z {np.median(mean_z[m]):+.2f} (others {np.median(mean_z[~m]):+.2f})  NSD "
                  + ",".join(f"{v}:{n}" for v, n in zip(vals, cnt)))


def stage_summary():
    """Disease time by cohort and NSD stage, and how much of it is the subject-mean imaging z."""
    cfg = load_config(os.path.join(E, "2026_11_17_PPMI_pooled_cvic", "config.yaml"), arm="W0", n_subtypes=4)
    data = load_dataset(cfg)
    P = data.x_train
    img = np.asarray(data.groups["imaging"])
    cohort = np.array([str(np.ravel(p["cohort"])[0]) for p in P])
    stage = np.array([ppmi_pooled.nsd_stage(np.ravel(p["NSD_STAGE"])[0]) for p in P], dtype=object)
    mean_z = np.array([np.nanmean(np.asarray(p["X_obs"], float)[:, img]) for p in P])
    for model, path, Z in FITS:
        f, a = best_npz(os.path.join(E, path, f"k{Z}", "journal.log"))
        beta = np.asarray(SubtypingEM.load(f).final_beta_, float)
        by = " ".join(f"{c}:{np.median(beta[cohort == c]):4.1f}" for c in np.unique(cohort))
        st = " ".join(f"{s}:{np.median(beta[stage == s]):4.1f}(n{np.sum(stage == s)})" for s in (0, 2, 3, 4))
        ok = np.array([s is not None for s in stage])
        r_st = spearmanr(beta[ok], stage[ok].astype(float)).correlation
        print(f"{model:5s} Z={Z}  median beta by cohort {by} | by NSD stage {st} | Spearman(beta, NSD) {r_st:+.2f} | "
              f"r(beta, subject mean z) {np.corrcoef(beta, mean_z)[0, 1]:.2f}")


if __name__ == "__main__" and "--stages" in sys.argv:
    stage_summary()
