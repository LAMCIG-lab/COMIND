"""Build analyze_results[_W50].ipynb for a zsym + CVIC experiment folder (+ an optional test script).

    python scripts/build_analysis_notebook.py ADNI|PPMI|ENIGMAPD W0|W50 <experiment folder name> [--out nb.ipynb]
    python scripts/build_analysis_notebook.py PPMI W0 2026_11_04_PPMI_zsym_cvic --out /tmp/t.ipynb --test /tmp/t.py

The notebook reads the experiment's z_selection.json (fresh-fold CVIC, from rescore_cvic.py +
select_z.py) and loads the chosen trial through COMIND_transformer.experiment.results. ``--test``
also writes the code cells as a plain script that saves every figure next to it (headless check).
The dataset-specific validation sections exist for ADNI, PPMI and ENIGMAPD; add a branch for a new dataset.
"""
import argparse
import json
import os

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

ap = argparse.ArgumentParser()
ap.add_argument("ds")
ap.add_argument("arm")
ap.add_argument("exp_name")
ap.add_argument("--out")
ap.add_argument("--test")
ap.add_argument("--n-subtypes", type=int, help="open the notebook on this Z instead of the Tukey choice")
ap.add_argument("--selection", default="z_selection.json", help="e.g. z_selection_minz3.json")
ap.add_argument("--bump-k2", action="store_true",
                help="if Tukey picks Z=2, open on Z=3, unless Z=3 has a higher CVIC than Z=2, then Z=4")
ap.add_argument("--prodromal-only", action="store_true",
                help="ENIGMAPD with a ppmi_prodromal site: write only the setup, selection and prodromal cells")
ap.add_argument("--slim", action="store_true",
                help="ENIGMAPD: setup + selection, every-biomarker spaghettis (train, val), final NSD vs disease "
                     "time, subgroup x subtype (n >= 5)")
ap.add_argument("--prodromal-csv", help="ENIGMAPD: a DPMoSt-format CSV to transform with the loaded model "
                "(e.g. analysis_ppmi/data_ppmi_prodro.csv)")
args = ap.parse_args()
DS, ARM, EXP_NAME, TEST = args.ds, args.arm, args.exp_name, args.test
SELECTION = args.selection
N_SUB = args.n_subtypes
PRODRO_CSV = args.prodromal_csv
BUMP_K2 = args.bump_k2
PRODRO_ONLY = args.prodromal_only
SLIM = args.slim
EXP =os.path.join(ROOT, "experiments", EXP_NAME)
COMIND_DATA = os.environ.get("COMIND_DATA", "/home/dsemchin/data")
OUT = args.out or (f"{EXP}/analyze_results.ipynb" if ARM == "W0" else f"{EXP}/analyze_results_{ARM}.ipynb")
CFG = yaml.safe_load(open(f"{EXP}/config.yaml"))
COMPOSITE = CFG.get("data", {}).get("biomarkers", "regional") == "composite"   # 14 bilateral composites
NO_CLIN = not CFG.get("data", {}).get("include_clinical", True)
S_LO, S_HI = float(CFG["estimator"]["s_lower_value"]), float(CFG["estimator"]["s_upper"])
S_MID = 0.5 * (S_LO + S_HI)
N_TRIALS_TEXT = ("80 trials per Z, extended overnight to 200" if "s2to4" in EXP_NAME and DS != "ENIGMAPD"
                 else f"{int(CFG['n_trials'])} trials per Z")
N_CLIN = 0 if NO_CLIN else {"ADNI": 2, "PPMI": 3, "ENIGMAPD": 3}[DS]
N_IMG = 14 if COMPOSITE else {"ADNI": 82, "PPMI": 82, "ENIGMAPD": 84}[DS]
WEIGHTS = {
    "W0": "**Weights (W0):** every biomarker counts equally in the loss.",
    "W50": f"**Weights (W50):** the {N_CLIN} clinical scores together carry half of the loss, so each one weighs "
           f"{N_IMG / max(N_CLIN, 1):.1f}x an imaging region. CV LSE and val LSE below are weighted (the fitted loss); "
           "the unweighted val LSE is shown next to them. CVIC does not use the weights.",
}[ARM]
COHORT = {
    "ADNI": "CN A+, MCI A+ (and A? who became demented), AD A+ / A?; at least 2 MRI visits. "
            "CN A+ are in the main train / val split.",
    "PPMI": "PD only. Train = subjects with >= 2 MRI visits; val = exactly 1 MRI (cross-sectional imaging).",
    "ENIGMAPD": "PD (ENIGMA-PD sites); imaging-only and clinical-only visits allowed. "
                + ("Val = every subject of " + " / ".join(CFG.get("data", {}).get("val_sites", ["ppmi"]))
                   + "; train = the other sites."
                   if CFG.get("data", {}).get("split") == "site" else
                   "Sites: " + ", ".join(CFG.get("data", {}).get("sites", [])) + ". PPMI PD + PPMI prodromal are "
                   "split 50/50 into train / val, stratified on final NSD stage x subgroup (2a and 2b apart); "
                   + " / ".join(CFG.get("data", {}).get("train_subgroups", ["Hyposmia"])) + ", subjects without an "
                   "NSD label and strata of < 2 subjects all go to training. Val = one half of PPMI"
                   + "".join(f" + all of {s}" for s in CFG.get("data", {}).get("extra_val_sites", []))
                   + "; train = the other half plus every other site."
                   if CFG.get("data", {}).get("split") == "ppmi_strat" else
                   "Val = a half of the PPMI subjects with an NSD label (Not NSD included), stratified by NSD stage; "
                   "train = everyone else (other sites and PPMI without an NSD label)."),
}[DS]
INPUTS = {
    "ADNI": "imaging = flipped W-scores (|z| > 5 masked); MoCA / ADAS13 = placeholder z vs training first visits.",
    "PPMI": "imaging = flipped normative z (`*_Z_predict`, |z| > 5 masked); MoCA / TD / PIGD = placeholder z "
            "vs training first visits.",
    "ENIGMAPD": ("imaging = 14 bilateral composites (area-weighted lobe means of the ENIGMA normative z, L / R "
                 "averaged; not re-standardised, so SD < 1; `scripts/build_enigma_composites.py`), flipped, "
                 "lateral ventricles disconnected; 13-node IIT connectome"
                 + ("; no clinical biomarkers (MoCA / TD / PIGD kept as metadata only)." if NO_CLIN else
                    "; MoCA / TD_mean / PIGD_mean = placeholder z vs training first visits.")) if COMPOSITE else
                "imaging = flipped ENIGMA normative z (`*_Z_predict`, |z| > 5 masked; lateral ventricles kept "
                "unflipped as disconnected nodes); MoCA / TD_mean / PIGD_mean = placeholder z vs training first visits.",
}[DS]
CLINICAL = {"ADNI": '["MOCA", "ADAS13"]', "PPMI": '["MCATOT", "TD_score", "PIGD_score"]',
            "ENIGMAPD": '["MoCA", "TD_mean", "PIGD_mean"]'}[DS]
RAW_LABEL = {"ADNI": "imaging W-scores", "PPMI": "imaging normative z", "ENIGMAPD": "imaging normative z"}[DS]

cells = []


def md(s):
    cells.append(("markdown", s.strip("\n")))


def code(s):
    cells.append(("code", s.strip("\n")))


md(f"""
# {DS} zsym + CVIC: results ({ARM}, s in [{S_LO:g}, {S_HI:g}])

Experiment `{EXP_NAME}` (see `config.yaml` / `NOTES.md` in this folder).

- **Model:** zsym. The ODE state x(t) is in [0, 1]; the prediction on the z scale is `s (2x - 1)`,
  with `s` the clipping level in [{S_LO:g}, {S_HI:g}], starting at {S_MID:g} (the only scale parameter; `c = -s`).
- **Inputs:** {INPUTS}
- {WEIGHTS}
- **Cohort:** {COHORT}
- **Search:** Optuna on CV LSE, {N_TRIALS_TEXT}, Z = 1..5. Each trial also records held-out CVIC.
- **Selection:** within each Z the trial with the lowest search-fold CVIC; that trial is re-scored on fresh
  folds, and Z is chosen by the ordered Tukey test on the fresh-fold CVIC (`z_selection.json`).

**Plots are in ODE space, x in [0, 1],** unless a section says "raw z scale". Model curves are x(t).
Observations are mapped with the inverse of the observation model, `x_obs = (z + s) / (2 s)`, and clipped to
[0, 1] (values beyond +-s sit on the plateaus). The fit itself uses the raw z; the clipping is only for display
(`CLIP_OBS`). The raw-z-scale sections repeat the spaghetti plots without any clipping or mapping.
""")

code(f'''
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.lines import Line2D
from scipy.stats import chi2_contingency, kendalltau, spearmanr
from sklearn.metrics import adjusted_mutual_info_score

try:
    from IPython.display import display
except ImportError:
    display = print

os.environ.setdefault("COMIND_DATA", "{COMIND_DATA}")
from COMIND_transformer.experiment import results as R

EXP_DIR = "{EXP}"
COMIND_ROOT = "{ROOT}"
ARM = "{ARM}"
N_SUBTYPES = {N_SUB}    # None = the Tukey choice below; set an int to inspect another Z
BUMP_K2 = {BUMP_K2}   # Tukey picks Z=2 -> use Z=3, or Z=4 if Z=3 has a higher CVIC than Z=2
TRIAL = None         # None = the chosen (lowest search-CVIC) trial of that Z
CLIP_OBS = True      # clip observations to [0, 1] in ODE space
MAX_PATIENTS = 500   # spaghetti plots: patients sampled per split
TOP_N = 10           # regions in the "top trajectories" panels
CLINICAL = {CLINICAL}
S_MID = {S_MID:g}            # middle of the s bounds (the starting s)
SELECTION = "{SELECTION}"   # Z selection file in <arm>/ (z_selection_minz3.json = Tukey over Z >= 3)
rng = np.random.default_rng(75)
''')

md("## Choosing Z: ordered Tukey test on fresh-fold CVIC\n\n"
   "For each Z, the search picks its trial (lowest CVIC on the 3 search folds). That trial is then refit on a "
   "fresh 3-fold split never used for picking, and those fresh-fold scores are what is shown and tested here.")

code('''
import re

path = os.path.join(EXP_DIR, ARM, SELECTION)
LIVE = not os.path.exists(path)   # runs still going: no rescore / Tukey yet
if LIVE:
    print(f"LIVE / PROVISIONAL: {SELECTION} does not exist yet. Showing each Z's best trial so far by in-study "
          "(search-fold) CVIC; no fresh-fold rescore and no Tukey test. Re-run the notebook for newer trials.")
    zs = sorted(int(d[1:]) for d in os.listdir(os.path.join(EXP_DIR, ARM))
                if re.fullmatch(r"k\\d+", d) and os.path.exists(os.path.join(EXP_DIR, ARM, d, "journal.log")))
    best, cvic = {}, {}
    for z in zs:
        df_z = R.trials_table(os.path.join(EXP_DIR, ARM, f"k{z}"))
        if len(df_z) and "cv_cvic" in df_z and df_z["cv_cvic"].notna().any():
            best[z] = {"trial": int(df_z["cv_cvic"].idxmin())}
            cvic[z] = float(df_z["cv_cvic"].min())
    zs = [z for z in zs if z in best]
    if not zs:
        raise RuntimeError("no completed trials yet")
    selection = {"selected_n_subtypes": min(cvic, key=cvic.get), "tests": [], "alpha_per_test": float("nan")}
else:
    with open(path) as f:
        selection = json.load(f)
    if not selection.get("rescored"):
        raise RuntimeError(f"{path} is not from fresh-fold scores; run scripts/rescore_cvic.py, then scripts/select_z.py")
    zs = [int(z) for z in selection["candidates"]]
    best = {int(z): v for z, v in selection["best_trials"].items()}
    cvic = {int(z): v for z, v in selection["cvic"].items()}

rows = []
for z in zs:
    df_z = R.trials_table(os.path.join(EXP_DIR, ARM, f"k{z}"))
    b = best[z]
    r = df_z.loc[b["trial"]]
    rows.append({"Z": z, "trials": len(df_z), "chosen trial": b["trial"], "CVIC": cvic[z],
                 "cv_lse": r["cv_lse"], "val_lse": r["val_lse"],
                 **({"val_lse unweighted": r["val_lse_unweighted"]} if ARM != "W0" else {})})
z_table = pd.DataFrame(rows).set_index("Z")
display(z_table.round(4))
for t_ in selection["tests"]:
    verdict = "go larger" if t_["rejected"] else "stop"
    print(f"Z={t_['z']} vs larger: CVIC gap {t_['gap']:.1f} (SE {t_['se']:.1f}), "
          f"p={t_['p']:.4g} vs alpha {selection['alpha_per_test']:.4g} -> {verdict}")
print(("Provisional (lowest in-study CVIC so far)" if LIVE else "Tukey choice") + f": Z = {selection['selected_n_subtypes']}")

fig, ax = plt.subplots(figsize=(6, 3.5))
ax.plot(z_table.index, z_table["CVIC"], "o-")
ax.axvline(selection["selected_n_subtypes"], color="C3", linestyle="--", alpha=0.6,
           label="provisional (lowest so far)" if LIVE else "Tukey choice")
ax.set_xlabel("Z (number of subtypes)")
ax.set_ylabel(("CVIC, search folds, live" if LIVE else "CVIC, fresh folds") + " (lower is better)")
ax.set_xticks(zs)
ax.grid(True, alpha=0.3)
ax.legend(fontsize=8)
plt.tight_layout()
plt.show()
''')

code('''
Z = int(N_SUBTYPES or selection["selected_n_subtypes"])
if BUMP_K2 and not N_SUBTYPES and Z == 2:
    # Rule for this run: Z=2 is too coarse, so take Z=3, unless Z=3 scores worse (higher CVIC) than Z=2, then Z=4.
    Z = 3 if cvic.get(3, float("inf")) <= cvic[2] else 4
    print(f"Tukey picked Z=2; bump rule -> Z={Z}")
STUDY = os.path.join(EXP_DIR, ARM, f"k{Z}")
trials = R.trials_table(STUDY)
if TRIAL is None:
    TRIAL = int(best[Z]["trial"]) if Z in best else int(trials["cv_cvic"].idxmin())
t = R.load_trial(STUDY, TRIAL)   # rebuilds the dataset from the study manifest (~20 s)
est = t.est
names = t.data.x_cols
subjects = t.subjects
img_idx = t.data.groups["imaging"]
clin_idx = t.data.groups["clinical"]
row = trials.loc[TRIAL]
print(f"Z={Z} trial {TRIAL}: CVIC ({'search folds, live' if LIVE else 'fresh folds'})={cvic.get(Z, float('nan')):.1f}  cv_lse={row.cv_lse:.4f}  "
      f"val_lse={row.val_lse:.4f}")
print("penalties:", {k: f"{row[k]:.3g}" for k in ("lambda_f", "lambda_kappa", "lambda_scalar", "scalar_K_center") if k in row})
print(f"train n={int((subjects.split == 'train').sum())}, val n={int((subjects.split == 'val').sum())}, "
      f"{len(names)} biomarkers")
''')

N_CORE = len(cells)   # setup + selection + load: the head of a --prodromal-only notebook
md("## Search progress\n\nThe search minimises CV LSE (the Optuna objective" + ("" if ARM == "W0" else ", weighted") + ").")

code('''
fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
order = trials.sort_index()
axes[0].scatter(order.index, order["cv_lse"], s=12, alpha=0.4, label="trials")
axes[0].plot(order.index, order["cv_lse"].cummin(), color="C3", lw=2, label="best so far")
axes[0].scatter([TRIAL], [row.cv_lse], color="C3", s=80, zorder=5, label=f"chosen #{TRIAL}")
axes[0].set(xlabel="Optuna trial", ylabel="CV LSE", title=f"CV LSE by trial (Z={Z})")
axes[0].legend(fontsize=8)

sc = axes[1].scatter(order["lambda_f"], order["cv_lse"], c=np.log10(order["lambda_kappa"]), s=14, cmap="viridis")
axes[1].set_xscale("log")
axes[1].set(xlabel="lambda_f", ylabel="CV LSE", title="CV LSE vs lambda_f")
plt.colorbar(sc, ax=axes[1], label="log10 lambda_kappa")

lse = np.asarray(est.lse_history, float).ravel()
lse = lse[np.isfinite(lse)]
axes[2].plot(np.arange(len(lse)), lse, marker="o", ms=3)
axes[2].set(xlabel="EM iteration", ylabel="training LSE", title=f"Trial {TRIAL}: EM ({est.stop_reason_})")
for ax in axes:
    ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
''')

md("## Fitted parameters")

code('''
F = np.stack([np.ravel(f) for f in est.cluster_f]).astype(float)
kappa = np.ravel(est.final_kappa).astype(float)
s_par = np.ravel(est.final_s_clip if getattr(est, "final_s_clip", None) is not None else est.final_s).astype(float)


def describe(a, name):
    a = np.asarray(a, float).ravel()
    q = np.percentile(a, [25, 50, 75, 95])
    return pd.Series({"n": a.size, "frac < 1e-8": np.mean(a < 1e-8), "frac >= 0.01": np.mean(a >= 0.01),
                      "mean": a.mean(), "min": a.min(), "p25": q[0], "median": q[1], "p75": q[2],
                      "p95": q[3], "max": a.max()}, name=name)


table = pd.DataFrame([describe(F[k], f"f subtype {k + 1}") for k in range(Z)]
                     + [describe(kappa, "kappa"), describe(s_par[img_idx], "s imaging")]
                     + ([describe(s_par[clin_idx], "s clinical")] if len(clin_idx) else [])).T
print(f"scalar_K = {float(est.final_scalar_K):.4g}")
display(table.round(4))

fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
for k in range(Z):
    axes[0].hist(F[k], bins=30, alpha=0.55, edgecolor="white", label=f"subtype {k + 1}")
axes[0].set(xlabel="f (forcing)", ylabel="count", title="f by subtype")
axes[0].legend(fontsize=8)
axes[1].hist(kappa, bins=30, color="#55A868", edgecolor="white")
axes[1].set(xlabel="kappa", title="kappa")
axes[2].hist(s_par[img_idx], bins=30, color="#C44E52", edgecolor="white", label="imaging")
axes[2].scatter(s_par[clin_idx], np.zeros(len(clin_idx)), color="k", zorder=5, label="clinical")
axes[2].set(xlabel="s (clipping level, z units)", title="s")
axes[2].legend(fontsize=8)
for ax in axes:
    ax.grid(True, alpha=0.3)
plt.suptitle(f"Fitted parameters, trial {TRIAL}", y=1.02)
plt.tight_layout()
plt.show()
''')

md("## Patient disease time (beta)")

code('''
bins = np.linspace(0, est.t_max, 31)
fig, axes = plt.subplots(1, Z + 1, figsize=(4 * (Z + 1), 3.4), sharey=True)
axes = np.atleast_1d(axes)
groups = [("all", subjects)] + [(f"subtype {k + 1}", subjects[subjects.subtype == k]) for k in range(Z)]
for ax, (label, sub) in zip(axes, groups):
    for split, color in (("train", "#4C72B0"), ("val", "#DD8452")):
        b = sub.loc[sub.split == split, "beta"]
        ax.hist(b, bins=bins, density=True, alpha=0.6, color=color, edgecolor="white", label=f"{split} n={len(b)}")
    ax.set(title=label, xlabel="beta (years)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7)
axes[0].set_ylabel("density")
plt.tight_layout()
plt.show()
''')

md("## Fitted trajectories (ODE space, x in [0, 1])")

code('''
t_span, traj = R.trajectories(est)          # (Z, T, B): ODE state x(t) in [0, 1]
B = traj.shape[2]
colors = [plt.cm.tab10(k % 10) for k in range(Z)]


def clean(name):
    if name in CLINICAL:
        return name
    name = name.removesuffix("_wscore").removesuffix("_Z_predict").removesuffix("_comp")
    for side, pre in (("L", "ctx-lh-"), ("R", "ctx-rh-"), ("L", "lh_"), ("R", "rh_")):
        if name.startswith(pre):
            return f"{side} " + name[len(pre):].removesuffix("_z").replace("-", " ").replace("_", " ")
    return (name.removesuffix("_etivnorm_z").removesuffix("_z").replace("Left-", "L ")
            .replace("Right-", "R ").replace("-Proper", "").replace("-area", "").replace("-", " ").replace("_", " "))


labels = [clean(n) for n in names]
fig, axes = plt.subplots(Z, 1, figsize=(12, max(3.5, 3.0 * Z)), sharex=True, squeeze=False)
for k, ax in enumerate(axes[:, 0]):
    for b in img_idx:
        ax.plot(t_span, traj[k, :, b], lw=0.7, alpha=0.35)
    for b in clin_idx:
        ax.plot(t_span, traj[k, :, b], lw=2, color="k", ls="--")
    n_k = int(((subjects.split == "train") & (subjects.subtype == k)).sum())
    ax.set(title=f"Subtype {k + 1} (n train = {n_k}); dashed = clinical", ylabel="x(t)", ylim=(-0.02, 1.02))
    ax.grid(True, alpha=0.25)
axes[-1, 0].set_xlabel("disease time (years)")
plt.tight_layout()
plt.show()
''')

md("## Top regional trajectories\n\nImaging regions ranked by the largest pairwise L2 distance between subtype curves of x(t) "
   "(range of the curve for Z = 1).")

code('''
w = np.gradient(t_span)
if Z > 1:
    score = np.array([max(np.sqrt(np.sum((traj[i, :, b] - traj[j, :, b]) ** 2 * w))
                          for i in range(Z) for j in range(i + 1, Z)) for b in range(B)])
else:
    score = np.ptp(traj[0], axis=0)
top = [b for b in np.argsort(score)[::-1] if b in set(img_idx)][:TOP_N]
for rank, b in enumerate(top, 1):
    print(f"{rank:2d}. {labels[b]:30s} score={score[b]:.3f}  s={s_par[b]:.2f}")

n_cols, n_rows = 2, int(np.ceil(len(top) / 2))
fig, axes = plt.subplots(n_rows, n_cols, figsize=(12, 2.6 * n_rows), sharex=True, squeeze=False)
for ax, b in zip(axes.ravel(), top):
    for k in range(Z):
        ax.plot(t_span, traj[k, :, b], color=colors[k], lw=2, label=f"subtype {k + 1}")
    ax.set(title=labels[b], ylabel="x(t)", ylim=(-0.02, 1.02))
    ax.grid(True, alpha=0.25)
for ax in axes.ravel()[len(top):]:
    ax.set_visible(False)
axes[0, 0].legend(fontsize=8)
plt.tight_layout()
plt.show()
''')

md("## Observed data on disease time (spaghetti, ODE space)\n\n"
   "Each line is one patient (a dot when it has one visit), placed at its fitted / inferred beta and coloured by "
   "subtype; observations are `x_obs = (z + s) / (2 s)`. Thick lines are the model x(t).")

code('''
V = R.visits(t, clip=CLIP_OBS)   # id, split, subtype, time = beta + dt, biomarker, value (z), x (ODE space)
raw = R.visits(t, clip=False) if CLIP_OBS else V
for split in ("train", "val"):
    r = raw[raw.split == split]
    print(f"{split}: {len(r)} observations; x < 0: {np.mean(r.x < 0):.1%}, x > 1: {np.mean(r.x > 1):.1%} "
          f"(beyond the -s / +s plateaus{', clipped' if CLIP_OBS else ''})")


def spaghetti(split, cols, title):
    sv = V[V.split == split]
    ids = sv.id.unique()
    if len(ids) > MAX_PATIENTS:
        ids = rng.choice(ids, MAX_PATIENTS, replace=False)
    sv = sv[sv.id.isin(set(ids))]
    n_cols, n_rows = 2, int(np.ceil(len(cols) / 2))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(12, 2.8 * n_rows), sharex=True, squeeze=False)
    for ax, b in zip(axes.ravel(), cols):
        for pid, g in sv[sv.biomarker == names[b]].groupby("id"):
            g = g.sort_values("time")
            ax.plot(g.time, g.x, color=colors[int(g.subtype.iloc[0])], lw=0.8, alpha=0.5,
                    marker="." if len(g) == 1 else None, ms=3)
        for k in range(Z):
            ax.plot(t_span, traj[k, :, b], color=colors[k], lw=2.8)
        ax.set(title=f"{labels[b]} (s={s_par[b]:.2f})", ylabel="x", ylim=(-0.03, 1.03))
        ax.grid(True, alpha=0.25)
    for ax in axes.ravel()[len(cols):]:
        ax.set_visible(False)
    for ax in axes[-1, :]:
        ax.set_xlabel("disease time = beta + follow-up (years)")
    axes[0, 0].legend(handles=[Line2D([0], [0], color=colors[k], lw=2, label=f"subtype {k + 1}") for k in range(Z)],
                      fontsize=7)
    fig.suptitle(f"{title} (n = {len(ids)} patients)", y=1.005)
    plt.tight_layout()
    plt.show()


spaghetti("val", top, "Holdout: top regions")
spaghetti("train", top, "Train: top regions")
''')

code('''
clin_cols = [names.index(c) for c in CLINICAL if c in names]   # empty when clinical scores are not biomarkers
if clin_cols:
    spaghetti("val", clin_cols, "Holdout: clinical (placeholder z, ODE space)")
    spaghetti("train", clin_cols, "Train: clinical (placeholder z, ODE space)")
''')

md("### Regions by fitted s (ODE space)")

code('''
SPLIT = "both"   # "train", "val", or "both"

img = np.asarray(img_idx)
cols = img[np.argsort(s_par[img])[::-1]][:10]
print("largest s")
for rank, b in enumerate(cols, 1):
    print(f"{rank:2d}. {labels[b]:30s} s={s_par[b]:.2f}")

splits = ("train", "val") if SPLIT == "both" else (SPLIT,)
if set(splits) - {"train", "val"}:
    raise ValueError("SPLIT must be 'train', 'val', or 'both'")
for split in splits:
    spaghetti(split, cols, f"{split}: largest s")
''')

code('''
SPLIT = "both"   # "train", "val", or "both"

img = np.asarray(img_idx)
cols = img[np.argsort(np.abs(s_par[img] - S_MID))][:10]
print(f"closest to s = {S_MID:g}")
for rank, b in enumerate(cols, 1):
    print(f"{rank:2d}. {labels[b]:30s} s={s_par[b]:.2f}  |s-{S_MID:g}|={abs(s_par[b] - S_MID):.3f}")

splits = ("train", "val") if SPLIT == "both" else (SPLIT,)
if set(splits) - {"train", "val"}:
    raise ValueError("SPLIT must be 'train', 'val', or 'both'")
for split in splits:
    spaghetti(split, cols, f"{split}: s closest to {S_MID:g}")
''')

md("## Observed data on the raw z scale (no clipping)\n\n"
   f"Observations are the z values the model is fitted on ({RAW_LABEL} and clinical placeholder z, sign-flipped "
   "so worse is positive); curves are the model prediction `s (2 x(t) - 1)`; dotted lines are its plateaus at "
   "+-s; the grey line is 0. Each title gives the share of observations beyond +-s, which is the share clipped "
   "in the ODE-space plots.")

code('''
SHOW_ORIGINAL_SIGN = False   # True: plot the original sign (imaging atrophy negative); curves are flipped to match

_sign = -1.0 if SHOW_ORIGINAL_SIGN else 1.0
_t_span, _z_traj = R.trajectories(t.est, z_scale=True)    # (Z, T, B)
_V_raw = R.visits(t, clip=False)                          # "value" = z as fitted, never clipped
_rng_raw = np.random.default_rng(75)


def spaghetti_raw(split, cols, title, max_patients=MAX_PATIENTS):
    sv = _V_raw[_V_raw.split == split]
    ids = sv.id.unique()
    if len(ids) > max_patients:
        ids = _rng_raw.choice(ids, max_patients, replace=False)
    sv = sv[sv.id.isin(set(ids))]
    n_rows = int(np.ceil(len(cols) / 2))
    fig, axes = plt.subplots(n_rows, 2, figsize=(12, 2.8 * n_rows), sharex=True, squeeze=False)
    for ax, b in zip(axes.ravel(), cols):
        obs = sv[sv.biomarker == names[b]]
        for pid, g in obs.groupby("id"):
            g = g.sort_values("time")
            ax.plot(g.time, _sign * g.value, color=colors[int(g.subtype.iloc[0])], lw=0.8, alpha=0.5,
                    marker="." if len(g) == 1 else None, ms=3)
        for k in range(Z):
            ax.plot(_t_span, _sign * _z_traj[k, :, b], color=colors[k], lw=2.8)
        for level in (-s_par[b], s_par[b]):
            ax.axhline(_sign * level, color="k", ls=":", lw=1)
        ax.axhline(0, color="0.6", lw=0.8)
        beyond = np.mean(np.abs(obs.value) > s_par[b]) if len(obs) else np.nan
        ax.set_title(f"{labels[b]}  (s={s_par[b]:.2f}, {beyond:.0%} of obs beyond +/-s)", fontsize=10)
        ax.set_ylabel("z (original sign)" if SHOW_ORIGINAL_SIGN else "z (worse positive)")
        ax.grid(True, alpha=0.25)
    for ax in axes.ravel()[len(cols):]:
        ax.set_visible(False)
    for ax in axes[-1, :]:
        ax.set_xlabel("disease time = beta + follow-up (years)")
    handles = [Line2D([0], [0], color=colors[k], lw=2, label=f"subtype {k + 1}") for k in range(Z)]
    handles.append(Line2D([0], [0], color="k", ls=":", lw=1, label="model plateau (+/- s)"))
    axes[0, 0].legend(handles=handles, fontsize=7)
    fig.suptitle(f"{title}: raw z scale, unclipped (n = {len(ids)} patients)", y=1.005)
    plt.tight_layout()
    plt.show()


spaghetti_raw("val", top, "Holdout: top regions")
spaghetti_raw("train", top, "Train: top regions")
''')

code('''
if clin_cols:
    spaghetti_raw("val", clin_cols, "Holdout: clinical (placeholder z)")
    spaghetti_raw("train", clin_cols, "Train: clinical (placeholder z)")
''')

code('''
SPLIT = "both"   # "train", "val", or "both"

img = np.asarray(img_idx)
cols = img[np.argsort(s_par[img])[::-1]][:10]
splits = ("train", "val") if SPLIT == "both" else (SPLIT,)
for split in splits:
    spaghetti_raw(split, cols, f"{split}: largest s")
''')

code('''
SPLIT = "both"   # "train", "val", or "both"

img = np.asarray(img_idx)
cols = img[np.argsort(np.abs(s_par[img] - S_MID))][:10]
splits = ("train", "val") if SPLIT == "both" else (SPLIT,)
for split in splits:
    spaghetti_raw(split, cols, f"{split}: s closest to {S_MID:g}")
''')

if DS == "ADNI":
    md("## CSF pTau vs disease time\n\nPer visit: CSF pTau against disease time (beta + follow-up). Per subject: "
       "baseline pTau (`PTAU_bl`) against beta. Values like `<8` are read as 8.")
    code('''
VM = R.visit_metadata(t)


def csf(x):
    return pd.to_numeric(pd.Series(x).astype(str).str.strip().str.lstrip("<>"), errors="coerce").to_numpy()


VM["PTAU_num"] = csf(VM["PTAU"])
base = VM.sort_values("time").groupby(["split", "id"]).first().reset_index()
base["PTAU_bl_num"] = csf(base["PTAU_bl"])

fig, axes = plt.subplots(2, 2, figsize=(12, 8))
for i, split in enumerate(("train", "val")):
    v = VM[(VM.split == split) & np.isfinite(VM.PTAU_num)]
    b = base[(base.split == split) & np.isfinite(base.PTAU_bl_num)]
    for k in range(Z):
        axes[i, 0].scatter(v.time[v.subtype == k], v.PTAU_num[v.subtype == k], s=10, alpha=0.5, color=colors[k],
                           label=f"subtype {k + 1}")
        axes[i, 1].scatter(b.beta[b.subtype == k], b.PTAU_bl_num[b.subtype == k], s=12, alpha=0.6, color=colors[k])
    rv = spearmanr(v.time, v.PTAU_num) if len(v) > 2 else None
    rb = spearmanr(b.beta, b.PTAU_bl_num) if len(b) > 2 else None
    axes[i, 0].set(title=f"{split}: pTau per visit vs disease time" + (f"  rho={rv.correlation:.2f} (n={len(v)})" if rv else ""),
                   xlabel="disease time (years)", ylabel="CSF pTau")
    axes[i, 1].set(title=f"{split}: baseline pTau vs beta" + (f"  rho={rb.correlation:.2f} (n={len(b)})" if rb else ""),
                   xlabel="beta (years)", ylabel="CSF pTau (baseline)")
axes[0, 0].legend(fontsize=8)
for ax in axes.ravel():
    ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

rows = []
for split in ("train", "val"):
    for k in list(range(Z)) + [None]:
        v = VM[(VM.split == split) & np.isfinite(VM.PTAU_num) & ((VM.subtype == k) if k is not None else True)]
        if len(v) > 2:
            rows.append({"split": split, "subtype": "all" if k is None else k + 1, "n visits": len(v),
                         "spearman(time, pTau)": spearmanr(v.time, v.PTAU_num).correlation})
display(pd.DataFrame(rows).round(3))
''')
    md("## Subtype associations\n\nLatest-visit DX, baseline DX, APOE4 and amyloid label against subtype, for train and "
       "holdout. External checks only: none of these were used to fit or select.")
    code('''
first_valid = lambda s: s.dropna().iloc[0] if s.notna().any() else np.nan
per = VM.sort_values("time").groupby(["split", "id"]).agg(
    subtype=("subtype", "first"), latest_dx=("DX", lambda s: s.dropna().iloc[-1] if s.notna().any() else np.nan),
    dx_bl=("DX_bl", first_valid), APOE4=("APOE4", first_valid), amyloid=("amyloid", first_valid)).reset_index()
per["APOE4"] = pd.to_numeric(per["APOE4"], errors="coerce")
sub_names = [f"subtype {k + 1}" for k in range(Z)]
per["subtype_name"] = per.subtype.map(lambda k: f"subtype {k + 1}")


def heat(ct, title, ax, pct=False):
    sns.heatmap(ct, ax=ax, annot=True, fmt=".1f" if pct else "d", cmap="YlOrRd" if pct else "Blues",
                vmin=0 if pct else None, vmax=100 if pct else None, linewidths=0.5, linecolor="white")
    ax.set_title(title, fontsize=10)
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0)


def chi2_text(ct):
    ct = ct.loc[ct.sum(axis=1) > 0, ct.sum(axis=0) > 0]
    if ct.shape[0] < 2 or ct.shape[1] < 2:
        return "n/a"
    chi2, pval, dof, _ = chi2_contingency(ct)
    return f"chi2={chi2:.1f}, dof={dof}, p={pval:.3g}"


for split in ("train", "val"):
    p = per[per.split == split]
    cts = {
        "latest DX": pd.crosstab(p.latest_dx, p.subtype_name).reindex(index=["CN", "MCI", "Dementia"], columns=sub_names, fill_value=0),
        "DX_bl": pd.crosstab(p.dx_bl, p.subtype_name).reindex(columns=sub_names, fill_value=0),
        "APOE4 alleles": pd.crosstab(p.APOE4.dropna().astype(int), p.loc[p.APOE4.notna(), "subtype_name"]).reindex(columns=sub_names, fill_value=0),
        "amyloid": pd.crosstab(p.amyloid, p.subtype_name).reindex(columns=sub_names, fill_value=0),
    }
    for name, ct in cts.items():
        print(f"{split:5s} {name:13s} {chi2_text(ct)}")
    dxm = p.dropna(subset=["latest_dx"])
    if Z > 1 and len(dxm):
        print(f"{split:5s} AMI(subtype, latest DX) = {adjusted_mutual_info_score(dxm.latest_dx, dxm.subtype):.4f}")
    fig, axes = plt.subplots(1, 5, figsize=(22, 3.6))
    heat(cts["latest DX"], f"{split}: latest DX (counts)", axes[0])
    heat(cts["DX_bl"], f"{split}: DX_bl (counts)", axes[1])
    heat(cts["APOE4 alleles"], f"{split}: APOE4 (counts)", axes[2])
    apoe_pct = (100 * cts["APOE4 alleles"].div(cts["APOE4 alleles"].sum(axis=1).replace(0, np.nan), axis=0)).fillna(0)
    heat(apoe_pct, f"{split}: APOE4 (row %)", axes[3], pct=True)
    heat(cts["amyloid"], f"{split}: amyloid (counts)", axes[4])
    plt.tight_layout()
    plt.show()
''')
    code('''
SPLIT = "both"   # "train", "val", or "both"

p = per.dropna(subset=["APOE4"]).copy()
p["APOE"] = np.where(p["APOE4"] >= 1, "1+", "0")
splits = ("train", "val") if SPLIT == "both" else (SPLIT,)
if set(splits) - {"train", "val"}:
    raise ValueError("SPLIT must be 'train', 'val', or 'both'")

fig, axes = plt.subplots(len(splits), 2, figsize=(9, 3.2 * len(splits)), squeeze=False)
for i, split in enumerate(splits):
    g = p[p.split == split]
    ct = pd.crosstab(g.APOE, g.subtype_name).reindex(index=["0", "1+"], columns=sub_names, fill_value=0)
    pct = (100 * ct.div(ct.sum(axis=0).replace(0, np.nan), axis=1)).fillna(0)
    print(f"{split:5s} APOE 0 vs 1+  {chi2_text(ct)}  n={len(g)}")
    heat(ct, f"{split}: APOE (counts)", axes[i, 0])
    heat(pct, f"{split}: APOE (% within subtype)", axes[i, 1], pct=True)
plt.tight_layout()
plt.show()
''')
    code('''
SPLIT = "both"   # "train", "val", or "both"

dx_order = ["CN", "SMC", "EMCI", "LMCI", "MCI", "AD", "Dementia"]
d = subjects.dropna(subset=["DX_bl", "beta"]).copy()
d["DX_bl"] = d["DX_bl"].astype(str)
splits = ("train", "val") if SPLIT == "both" else (SPLIT,)
if set(splits) - {"train", "val"}:
    raise ValueError("SPLIT must be 'train', 'val', or 'both'")

fig, axes = plt.subplots(1, len(splits), figsize=(5.5 * len(splits), 4.2), sharey=True, squeeze=False)
for ax, split in zip(axes[0], splits):
    g = d[d.split == split]
    present = [c for c in dx_order if c in set(g.DX_bl)]
    present += [c for c in sorted(g.DX_bl.unique()) if c not in present]
    sns.violinplot(data=g, x="DX_bl", y="beta", order=present, ax=ax, inner="box", cut=0, color="#4C72B0")
    sns.stripplot(data=g, x="DX_bl", y="beta", order=present, ax=ax, color="k", size=2, alpha=0.25, jitter=0.25)
    counts = g.DX_bl.value_counts()
    ax.set_xticks(range(len(present)))
    ax.set_xticklabels([f"{c}\\n(n={int(counts.get(c, 0))})" for c in present])
    ax.set(title=split, xlabel="DX_bl", ylabel="beta (years)")
    ax.grid(True, axis="y", alpha=0.3)
plt.tight_layout()
plt.show()

dx_rank = {"CN": 0, "SMC": 1, "EMCI": 2, "LMCI": 3, "MCI": 4, "AD": 5, "Dementia": 6}

for split in splits:
    g = d[d.split == split]
    x = g["DX_bl"].map(dx_rank)
    ok = x.notna() & np.isfinite(g["beta"])
    n_drop = int((~ok).sum())
    x, y = x[ok].to_numpy(float), g.loc[ok, "beta"].to_numpy(float)
    if np.unique(x).size < 2:
        print(f"{split}: not enough DX_bl levels")
        continue
    kt, sp = kendalltau(x, y), spearmanr(x, y)
    extra = f", dropped {n_drop} unlabeled" if n_drop else ""
    print(f"{split}: n={len(x)}{extra}  Kendall tau-b={kt.correlation:.3f} (p={kt.pvalue:.3g})  "
          f"Spearman rho={sp.correlation:.3f} (p={sp.pvalue:.3g})")
''')
elif DS == "PPMI":
    md("## Staging: NSD and Hoehn & Yahr vs disease time\n\n"
       "Train: disease time at the final visit (beta + follow-up) against the stage at that visit. "
       "Val (one MRI): disease time at the first visit against the stage there. "
       "NSD: `Not NSD` = 0, 2a / 2b = 2, 5 / 6 merged into 4+. H&Y: 0 dropped, 4 / 5 merged into 4+. "
       "Kendall tau on the ordinal stage.")
    code('''
VM = R.visit_metadata(t)


def nsd_value(v):
    s = str(v).strip().lower()
    if s in ("nan", "", "none"):
        return np.nan
    if s == "not nsd":
        return 0
    if s in ("2a", "2b"):
        return 2
    try:
        n = int(float(s))
    except ValueError:
        return np.nan
    return min(n, 4) if n >= 0 else np.nan


def nhy_value(v):
    x = pd.to_numeric(v, errors="coerce")
    return np.nan if not np.isfinite(x) or int(round(x)) == 0 else min(int(round(x)), 4)


VM["NSD"] = [nsd_value(v) for v in VM["NSD_STAGE"]]
VM["NHY_ord"] = [nhy_value(v) for v in VM["NHY"]]
VM = VM.sort_values("time")
stage_rows = pd.concat([
    VM[VM.split == "train"].groupby("id").tail(1),   # final visit
    VM[VM.split == "val"].groupby("id").head(1),     # first visit
])
label = {"NSD": lambda n: "Not NSD" if n == 0 else ("4+" if n >= 4 else str(int(n))),
         "NHY_ord": lambda n: "4+" if n >= 4 else str(int(n))}
axis_order = {"NSD": ["Not NSD", "2", "3", "4+"], "NHY_ord": ["1", "2", "3", "4+"]}

fig, axes = plt.subplots(2, 2, figsize=(12, 9))
tau_rows = []
for i, stage in enumerate(("NSD", "NHY_ord")):
    for j, split in enumerate(("train", "val")):
        d = stage_rows[(stage_rows.split == split)].dropna(subset=[stage]).copy()
        d["cat"] = d[stage].map(label[stage])
        order_ = [c for c in axis_order[stage] if c in set(d.cat)]
        ax = axes[i, j]
        if len(d) > 1:
            sns.violinplot(data=d, x="cat", y="time", order=order_, ax=ax, cut=0, inner="box", color="0.85")
            for k in range(Z):
                dk = d[d.subtype == k]
                xs = np.array([order_.index(c) for c in dk.cat]) + rng.uniform(-0.15, 0.15, len(dk))
                ax.scatter(xs, dk.time, s=10, alpha=0.7, color=colors[k], label=f"subtype {k + 1}", zorder=3)
            tau, pv = kendalltau(d[stage], d.time)
        else:
            tau, pv = np.nan, np.nan
        name = "NSD" if stage == "NSD" else "H&Y"
        ax.set(title=f"{split}: {name} vs disease time  tau={tau:.3f}, p={pv:.3g} (n={len(d)})",
               xlabel=f"{name} ({'final' if split == 'train' else 'first'} visit)", ylabel="disease time (years)")
        ax.grid(True, alpha=0.3)
        for k in [None] + list(range(Z)):
            dk = d if k is None else d[d.subtype == k]
            if len(dk) > 2 and dk[stage].nunique() > 1:
                tk, pk = kendalltau(dk[stage], dk.time)
                tau_rows.append({"stage": name, "split": split, "subtype": "all" if k is None else k + 1,
                                 "n": len(dk), "kendall tau": tk, "p": pk})
axes[0, 0].legend(fontsize=7)
plt.tight_layout()
plt.show()
display(pd.DataFrame(tau_rows).round(4))
''')
    md("## Subtype associations\n\nTD / PIGD class (Stebbins, from raw TD and PIGD item sums at the first visit) and "
       "genetic subgroup against subtype, for train and holdout. External checks only: none of these were used to "
       "fit or select.")
    code('''
def td_pigd(td_sum, pigd_sum):
    td, pigd = td_sum / 10.0, pigd_sum / 3.0
    ratio = np.inf if pigd == 0 else td / pigd
    if ratio >= 1.5 or (td > 0 and pigd == 0):
        return "TD"
    if ratio <= 1.0 or (td == 0 and pigd > 0):
        return "PIGD"
    return "Indeterminate"


place = subjects.set_index(["split", "id"])
rows = []
for split, patients in (("train", t.data.x_train), ("val", t.data.x_val)):
    for p in patients:
        cog = np.asarray(p["cog"], float)          # raw MCATOT, TD, PIGD per visit
        first = int(np.argmin(np.asarray(p["dt"], float)))
        sub = np.atleast_1d(np.asarray(p.get("subgroup"), dtype=object))
        sub = next((x for x in sub if isinstance(x, str)), np.nan)
        rows.append({"split": split, "id": str(p["id"]), "subtype": int(place.loc[(split, str(p["id"])), "subtype"]),
                     "TD/PIGD": td_pigd(cog[first, 1], cog[first, 2]) if np.isfinite(cog[first, 1:3]).all() else np.nan,
                     "genetic subgroup": sub})
per = pd.DataFrame(rows)
per["carrier"] = per["genetic subgroup"].map(lambda g: np.nan if pd.isna(g) else ("sporadic" if g == "Sporadic PD" else "carrier"))
sub_names = [f"subtype {k + 1}" for k in range(Z)]
per["subtype_name"] = per.subtype.map(lambda k: f"subtype {k + 1}")


def heat(ct, title, ax, pct=False):
    sns.heatmap(ct, ax=ax, annot=True, fmt=".1f" if pct else "d", cmap="YlOrRd" if pct else "Blues",
                vmin=0 if pct else None, vmax=100 if pct else None, linewidths=0.5, linecolor="white")
    ax.set_title(title, fontsize=10)
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0)


def chi2_text(ct):
    ct = ct.loc[ct.sum(axis=1) > 0, ct.sum(axis=0) > 0]
    if ct.shape[0] < 2 or ct.shape[1] < 2:
        return "n/a"
    chi2, pval, dof, _ = chi2_contingency(ct)
    return f"chi2={chi2:.1f}, dof={dof}, p={pval:.3g}"


for split in ("train", "val"):
    p = per[per.split == split]
    fig, axes = plt.subplots(1, 4, figsize=(20, 3.8))
    for ax_i, col in enumerate(("TD/PIGD", "genetic subgroup", "carrier")):
        d = p.dropna(subset=[col])
        ct = pd.crosstab(d[col], d.subtype_name).reindex(columns=sub_names, fill_value=0)
        ami = adjusted_mutual_info_score(d[col], d.subtype) if Z > 1 and len(d) else np.nan
        print(f"{split:5s} {col:16s} n={len(d):3d}  AMI={ami:.4f}  {chi2_text(ct)}")
        heat(ct, f"{split}: {col} (counts)", axes[ax_i])
        if col == "genetic subgroup":
            pct = (100 * ct.div(ct.sum(axis=1).replace(0, np.nan), axis=0)).fillna(0)
            heat(pct, f"{split}: genetic subgroup (row %)", axes[3], pct=True)
    plt.tight_layout()
    plt.show()
''')
else:  # ENIGMAPD
    md("## Cohort: subjects by site and split\n\n" + COHORT)
    code('''
VM = R.visit_metadata(t)
per_subj = VM.sort_values("time").groupby(["split", "id"]).first().reset_index()
display(pd.crosstab(per_subj["SITE"], per_subj["split"], margins=True))
''')
    md("## Staging: NSD (PPMI only) and Hoehn & Yahr vs disease time\n\n"
       "Per subject, the **final observed** stage (last visit where it is recorded) against disease time at "
       "that visit (beta + dt), for train and val alike. Only PPMI has NSD stages. "
       "NSD: `Not NSD` = 0, 2a / 2b = 2, 5 / 6 merged into 4+. H&Y: 0 dropped, 4 / 5 merged into 4+. "
       "Kendall tau on the ordinal stage. H&Y is shown for all sites and for PPMI alone.")
    code('''
def nsd_value(v):
    s = str(v).strip().lower()
    if s in ("nan", "", "none"):
        return np.nan
    if s == "not nsd":
        return 0
    if s in ("2a", "2b"):
        return 2
    try:
        n = int(float(s))
    except ValueError:
        return np.nan
    return min(n, 4) if n >= 0 else np.nan


def hy_value(v):
    x = pd.to_numeric(v, errors="coerce")
    return np.nan if not np.isfinite(x) or int(round(x)) == 0 else min(int(round(x)), 4)


VM["NSD"] = [nsd_value(v) for v in VM["NSD_STAGE"]]
VM["HY_ord"] = [hy_value(v) for v in VM["HY"]]
VM = VM.sort_values("time")
# Final observed stage per subject: the last visit at which that stage is recorded.
final_obs = {st: VM.dropna(subset=[st]).groupby(["split", "id"]).tail(1) for st in ("NSD", "HY_ord")}
label = {"NSD": lambda n: "Not NSD" if n == 0 else ("4+" if n >= 4 else str(int(n))),
         "HY_ord": lambda n: "4+" if n >= 4 else str(int(n))}
axis_order = {"NSD": ["Not NSD", "2", "3", "4+"], "HY_ord": ["1", "2", "3", "4+"]}
panels = [("NSD", "NSD (PPMI)", None), ("HY_ord", "H&Y (all sites)", None), ("HY_ord", "H&Y (PPMI)", "ppmi")]

fig, axes = plt.subplots(len(panels), 2, figsize=(12, 4.5 * len(panels)))
tau_rows = []
for i, (stage, name, site) in enumerate(panels):
    for j, split in enumerate(("train", "val")):
        d = final_obs[stage][final_obs[stage].split == split].copy()
        if site is not None:
            d = d[d.SITE.astype(str).str.startswith(site)]   # ppmi, ppmi_pd, ppmi_prodromal
        d["cat"] = d[stage].map(label[stage])
        order_ = [c for c in axis_order[stage] if c in set(d.cat)]
        ax = axes[i, j]
        if len(d) > 1 and d[stage].nunique() > 1:
            sns.violinplot(data=d, x="cat", y="time", order=order_, ax=ax, cut=0, inner="box", color="0.85")
            for k in range(Z):
                dk = d[d.subtype == k]
                xs = np.array([order_.index(c) for c in dk.cat]) + rng.uniform(-0.15, 0.15, len(dk))
                ax.scatter(xs, dk.time, s=10, alpha=0.7, color=colors[k], label=f"subtype {k + 1}", zorder=3)
            tau, pv = kendalltau(d[stage], d.time)
        else:
            tau, pv = np.nan, np.nan
        ax.set(title=f"{split}: {name} vs disease time  tau={tau:.3f}, p={pv:.3g} (n={len(d)})",
               xlabel=f"{name} (final observed)", ylabel="disease time = beta + dt (years)")
        ax.grid(True, alpha=0.3)
        for k in [None] + list(range(Z)):
            dk = d if k is None else d[d.subtype == k]
            if len(dk) > 2 and dk[stage].nunique() > 1:
                tk, pk = kendalltau(dk[stage], dk.time)
                tau_rows.append({"stage": name, "split": split, "subtype": "all" if k is None else k + 1,
                                 "n": len(dk), "kendall tau": tk, "p": pk})
axes[0, 0].legend(fontsize=7)
plt.tight_layout()
plt.show()
display(pd.DataFrame(tau_rows).round(4))
''')
    md("### NSD-positive subjects only\n\n"
       "Final observed NSD stage against disease time (beta + dt) for NSD-positive subjects (`Not NSD` dropped). "
       "Two codings: stages 4, 5, 6 merged into 4+ (as above) and unfurled (4, 5, 6 kept apart). The unfurled "
       "coding is plotted only if it raises Kendall tau and is significant (p < 0.05); otherwise the merged one.")
    code('''
def nsd_full(v):
    """NSD stage without the 4+ merge (4, 5, 6 kept apart)."""
    n = nsd_value(v)
    if n == 4:
        try:
            return int(float(str(v).strip()))
        except ValueError:
            return n
    return n


for split in ("train", "val"):
    d = final_obs["NSD"][(final_obs["NSD"].split == split) & (final_obs["NSD"]["NSD"] > 0)].copy()
    if len(d) < 3 or d["NSD"].nunique() < 2:
        print(f"{split}: {len(d)} NSD-positive subjects, not enough for a test")
        continue
    d["NSD_unfurled"] = [nsd_full(v) for v in d["NSD_STAGE"]]
    fits = {}
    for col, name in (("NSD", "4+ merged"), ("NSD_unfurled", "4 / 5 / 6 unfurled")):
        tau, pv = kendalltau(d[col], d.time)
        fits[col] = (name, tau, pv)
        print(f"{split}: NSD-positive, {name:18s} n={len(d)}  Kendall tau={tau:.3f}, p={pv:.3g}")
    use = ("NSD_unfurled" if fits["NSD_unfurled"][1] > fits["NSD"][1] and fits["NSD_unfurled"][2] < 0.05
           else "NSD")
    name, tau, pv = fits[use]
    lab = (lambda n: str(int(n))) if use == "NSD_unfurled" else (lambda n: "4+" if n >= 4 else str(int(n)))
    d["cat"] = d[use].map(lab)
    order_ = [c for c in (["2", "3", "4", "5", "6"] if use == "NSD_unfurled" else ["2", "3", "4+"]) if c in set(d.cat)]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    sns.violinplot(data=d, x="cat", y="time", order=order_, ax=ax, cut=0, inner="box", color="0.85")
    for k in range(Z):
        dk = d[d.subtype == k]
        xs = np.array([order_.index(c) for c in dk.cat]) + rng.uniform(-0.15, 0.15, len(dk))
        ax.scatter(xs, dk.time, s=14, alpha=0.75, color=colors[k], label=f"subtype {k + 1}", zorder=3)
    counts = d.cat.value_counts()
    ax.set_xticks(range(len(order_)), [f"{c}\\n(n={counts[c]})" for c in order_])
    ax.set(title=f"{split}: NSD-positive, final observed NSD ({name}) vs disease time\\n"
                 f"Kendall tau={tau:.3f}, p={pv:.3g} (n={len(d)})",
           xlabel="NSD stage (final observed)", ylabel="disease time = beta + dt (years)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7)
    plt.tight_layout()
    plt.show()
''')
    md("## Subtype associations\n\nSite, TD / PIGD class (ENIGMA `Classification`, OFF else ON, first labelled "
       "visit) and sex against subtype, for train and holdout. External checks only: none of these were used to fit "
       "or select. A strong site association would suggest the subtypes partly encode scanner / cohort differences.")
    code('''
def first_label(g, col):
    v = g[col].dropna().astype(str).str.strip()
    v = v[(v != "") & (v.str.lower() != "nan")]
    return v.iloc[0] if len(v) else np.nan


per = (VM.sort_values("time").groupby(["split", "id"])
       .apply(lambda g: pd.Series({"subtype": int(g.subtype.iloc[0]), "site": first_label(g, "SITE"),
                                   "TD/PIGD": first_label(g, "Classification"), "sex": first_label(g, "Sex")}),
              include_groups=False)
       .reset_index())
sub_names = [f"subtype {k + 1}" for k in range(Z)]
per["subtype_name"] = per.subtype.map(lambda k: f"subtype {k + 1}")


def heat(ct, title, ax, pct=False):
    sns.heatmap(ct, ax=ax, annot=True, fmt=".1f" if pct else "d", cmap="YlOrRd" if pct else "Blues",
                vmin=0 if pct else None, vmax=100 if pct else None, linewidths=0.5, linecolor="white")
    ax.set_title(title, fontsize=10)
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0)


def chi2_text(ct):
    ct = ct.loc[ct.sum(axis=1) > 0, ct.sum(axis=0) > 0]
    if ct.shape[0] < 2 or ct.shape[1] < 2:
        return "n/a"
    chi2, pval, dof, _ = chi2_contingency(ct)
    n, k = ct.to_numpy().sum(), min(ct.shape) - 1
    return f"chi2={chi2:.1f}, dof={dof}, p={pval:.3g}, Cramer's V={np.sqrt(chi2 / (n * k)):.3f}"


for split in ("train", "val"):
    p = per[per.split == split]
    cols = ("site", "TD/PIGD", "sex") if p.site.nunique() > 1 else ("TD/PIGD", "sex")   # PPMI-only val: no site
    fig, axes = plt.subplots(1, 2 * len(cols), figsize=(6 * len(cols) + 4, 3.8))
    for ax_i, col in enumerate(cols):
        d = p.dropna(subset=[col])
        ct = pd.crosstab(d[col], d.subtype_name).reindex(columns=sub_names, fill_value=0)
        ami = adjusted_mutual_info_score(d[col], d.subtype) if Z > 1 and len(d) else np.nan
        print(f"{split:5s} {col:8s} n={len(d):3d}  AMI={ami:.4f}  {chi2_text(ct)}")
        heat(ct, f"{split}: {col} (counts)", axes[2 * ax_i])
        pct = (100 * ct.div(ct.sum(axis=1).replace(0, np.nan), axis=0)).fillna(0)
        heat(pct, f"{split}: {col} (row %)", axes[2 * ax_i + 1], pct=True)
    plt.tight_layout()
    plt.show()
''')
    md("## Genetic subgroup (PPMI only)\n\nPPMI's `subgroup` (Sporadic PD / GBA / LRRK2 / PRKN) against subtype: "
       "chi-squared test of independence (with Cramer's V) and the crosstab as a seaborn heatmap (counts and "
       "row %). The other sites have no genetic subgroup, so a split without any is skipped. Small cells (PRKN) "
       "make the chi-squared p approximate.")
    code('''
gen = (VM.sort_values("time").groupby(["split", "id"])
       .apply(lambda g: pd.Series({"subtype": int(g.subtype.iloc[0]), "genetic": first_label(g, "GENETIC")}),
              include_groups=False)
       .reset_index().dropna(subset=["genetic"]))
gen["subtype"] = gen.subtype.astype(int)   # NaN labels made it float ("subtype 1.0")
gen["subtype_name"] = gen.subtype.map(lambda k: f"subtype {k + 1}")
known = ["Sporadic PD", "GBA", "LRRK2", "PRKN"]
gen_order = [g for g in known if g in set(gen.genetic)] + sorted(set(gen.genetic) - set(known))
for split in ("train", "val"):
    d = gen[gen.split == split]
    if d.empty:
        print(f"{split}: no subjects with a genetic subgroup")
        continue
    ct = pd.crosstab(d.genetic, d.subtype_name).reindex(index=[g for g in gen_order if g in set(d.genetic)],
                                                          columns=sub_names, fill_value=0)
    print(f"{split}: n={len(d)}  {chi2_text(ct)}")
    fig, axes = plt.subplots(1, 2, figsize=(12, 0.6 * len(ct) + 2.5))
    heat(ct, f"{split}: genetic subgroup x subtype (counts)", axes[0])
    pct = (100 * ct.div(ct.sum(axis=1).replace(0, np.nan), axis=0)).fillna(0)
    heat(pct, f"{split}: genetic subgroup x subtype (row %)", axes[1], pct=True)
    plt.tight_layout()
    plt.show()
''')
    md("## Final observed clinical scores by subtype\n\nPer subject, the last recorded raw MoCA (0-30, higher = "
       "better), TD_mean and PIGD_mean (0-4, higher = worse; OFF, else ON), as violins by subtype: three panels "
       "for train and three for val. Kruskal-Wallis across subtypes in each title.")
    code('''
from scipy.stats import kruskal

clin_raw = [("MoCA__raw", "MoCA"), ("TD_mean__raw", "TD score (TD_mean)"), ("PIGD_mean__raw", "PIGD score (PIGD_mean)")]
fig, axes = plt.subplots(2, 3, figsize=(16, 9))
for i, split in enumerate(("train", "val")):
    for j, (col, name) in enumerate(clin_raw):
        d = VM[VM.split == split].copy()
        d[col] = pd.to_numeric(d[col], errors="coerce")
        d = d.dropna(subset=[col]).sort_values("time").groupby("id").tail(1)
        d["subtype_name"] = d.subtype.map(lambda k: f"subtype {k + 1}")
        order_ = [n for n in sub_names if n in set(d.subtype_name)]
        ax = axes[i, j]
        if len(d):
            sns.violinplot(data=d, x="subtype_name", y=col, order=order_, ax=ax, cut=0, inner="box",
                           hue="subtype_name", hue_order=order_, legend=False,
                           palette=[colors[sub_names.index(n)] for n in order_])
            sns.stripplot(data=d, x="subtype_name", y=col, order=order_, ax=ax, color="k", size=2, alpha=0.3,
                          jitter=0.25)
        groups = [g for g in (d.loc[d.subtype_name == n, col].to_numpy() for n in order_) if len(g)]
        kw = kruskal(*groups) if len(groups) > 1 else None
        ax.set(title=f"{split}: final {name}" + (f"\\nKruskal-Wallis H={kw.statistic:.1f}, p={kw.pvalue:.3g}" if kw else "")
                     + f" (n={len(d)})", xlabel="", ylabel=name)
        ax.grid(True, axis="y", alpha=0.3)
plt.tight_layout()
plt.show()
''')

if DS == "ENIGMAPD" and PRODRO_CSV:
    md("## PPMI prodromal: the fitted model applied to new subjects\n\n"
       f"`{os.path.basename(PRODRO_CSV)}` (Emile's DPMoSt folder, read-only) goes through the same cleaning as the "
       "training sites (|z| > 5 masked, QC `fail` dropped, clinical-only visits, sign flip, time from first visit). "
       "Clinical z uses the **training** reference (mean / SD of the training subjects' first visits), so the scale "
       "matches the fit. `est.transform` then gives each subject a disease time beta and a subtype, exactly as for "
       "the PPMI PD holdout. Nothing is refitted.")
    code('''
from scipy.stats import mannwhitneyu
from COMIND_transformer.experiment import enigma_pd as EPD

PRODRO_CSV = "''' + PRODRO_CSV + '''"
prodro, prodro_info = EPD.load_extra(PRODRO_CSV, "ppmi_prodromal", t.data.info["clinical_z"],
                                     state=t.data.info["prepare"]["state"])
print({k: v for k, v in prodro_info.items() if k != "file"})
prodro_res = est.transform(prodro)
# One row per visit, same columns as VM: split = "prodromal".
skip = {"X_obs", "dt", "cog", "id", "initial_beta"}
rows = []
for p, b, z in zip(prodro, prodro_res["beta"], prodro_res["subtype"]):
    dt = np.asarray(p["dt"], float)
    meta = {k: np.asarray(v) for k, v in p.items() if k not in skip and np.ndim(v) == 1 and len(v) == len(dt)}
    for j in range(len(dt)):
        rows.append({"id": str(p["id"]), "split": "prodromal", "subtype": int(z), "beta": float(b),
                     "time": float(b) + dt[j], **{k: v[j] for k, v in meta.items()}})
PV = pd.DataFrame(rows)
cohort_of = {"train": "Training sites (PD)", "val": "PPMI PD (holdout)", "prodromal": "PPMI prodromal"}
SUBJ = pd.concat([t.subjects[["id", "split", "beta", "subtype"]],
                  PV.groupby("id").first().reset_index()[["id", "split", "beta", "subtype"]]], ignore_index=True)
SUBJ["cohort"] = SUBJ.split.map(cohort_of)
ct = pd.crosstab(SUBJ.cohort, SUBJ.subtype.map(lambda k: f"subtype {k + 1}")).reindex(
    index=list(cohort_of.values()), columns=sub_names, fill_value=0)
display(ct)
print("subtype mix, PPMI prodromal vs PPMI PD holdout:", chi2_text(ct.iloc[1:]))
''')
    md("### Disease time (beta): all PD sites, PPMI PD and PPMI prodromal\n\n"
       "Shared bins, densities. Mann-Whitney U compares prodromal with the PPMI PD holdout (same site and "
       "protocol, so the difference is disease stage rather than scanner).")
    code('''
groups = [("All PD sites (train + PPMI holdout)", SUBJ[SUBJ.split.isin(["train", "val"])]),
          ("Training sites (Oxford, Singapore, Stanford)", SUBJ[SUBJ.split == "train"]),
          ("PPMI PD (holdout)", SUBJ[SUBJ.split == "val"]),
          ("PPMI prodromal", SUBJ[SUBJ.split == "prodromal"])]
bins = np.linspace(0, float(est.t_max), 41)
fig, axes = plt.subplots(1, len(groups) + 1, figsize=(5 * (len(groups) + 1), 3.8), sharex=True)
for ax, (name, d), c in zip(axes, groups, ["0.4", "C0", "C1", "C2"]):
    ax.hist(d.beta, bins=bins, color=c, alpha=0.8, edgecolor="white")
    ax.set(title=f"{name}\\nn={len(d)}, median={d.beta.median():.1f} y", xlabel="beta (years)", ylabel="subjects")
    ax.grid(True, alpha=0.3)
for name, d, c in [(groups[1][0], groups[1][1], "C0"), (groups[2][0], groups[2][1], "C1"),
                   (groups[3][0], groups[3][1], "C2")]:
    axes[-1].hist(d.beta, bins=bins, density=True, histtype="step", lw=2, color=c, label=name.split(" (")[0])
axes[-1].set(title="overlay (density)", xlabel="beta (years)")
axes[-1].legend(fontsize=7)
axes[-1].grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
mw = mannwhitneyu(groups[3][1].beta, groups[2][1].beta)
print(f"beta, prodromal vs PPMI PD holdout: Mann-Whitney U={mw.statistic:.0f}, p={mw.pvalue:.3g}")

fig, axes = plt.subplots(1, Z, figsize=(4.2 * Z, 3.3), sharex=True)
for k, ax in enumerate(np.atleast_1d(axes)):
    for name, d, c in [(groups[2][0], groups[2][1], "C1"), (groups[3][0], groups[3][1], "C2")]:
        dk = d[d.subtype == k]
        ax.hist(dk.beta, bins=bins, density=True, alpha=0.5, color=c, label=f"{name.split(' (')[0]} n={len(dk)}")
    ax.set(title=f"subtype {k + 1}", xlabel="beta (years)")
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
''')
    md("### Genetic / prodromal subgroup x subtype\n\n"
       "Prodromal `subgroup` (RBD, GBA, LRRK2, ...; Hyposmia left out) alone, then pooled with the PPMI PD holdout "
       "(Sporadic PD, GBA, LRRK2, PRKN), so GBA and LRRK2 carriers from both cohorts share a row. Chi-squared on all "
       "rows, and again with rows of fewer than 5 subjects dropped (tiny rows make the first p unreliable).")
    code('''
def subgroup_table(V):
    return (V.sort_values("time").groupby("id")
            .apply(lambda g: pd.Series({"subtype": int(g.subtype.iloc[0]), "genetic": first_label(g, "GENETIC")}),
                   include_groups=False)
            .reset_index().dropna(subset=["genetic"]))


gp = subgroup_table(PV)
gp = gp[gp.genetic != "Hyposmia"]   # Hyposmia left out
gh = subgroup_table(VM[VM.split == "val"])
for name, d in (("PPMI prodromal", gp), ("PPMI prodromal + PPMI PD holdout", pd.concat([gp, gh]))):
    ct = pd.crosstab(d.genetic, d.subtype.map(lambda k: f"subtype {k + 1}")).reindex(columns=sub_names, fill_value=0)
    ct = ct.loc[ct.sum(axis=1).sort_values(ascending=False).index]
    big = ct[ct.sum(axis=1) >= 5]
    print(f"{name}: n={len(d)}\\n  all rows:        {chi2_text(ct)}\\n  rows with n>=5:  {chi2_text(big)}")
    fig, axes = plt.subplots(1, 2, figsize=(13, 0.5 * len(ct) + 2.5))
    heat(ct, f"{name}: subgroup x subtype (counts)", axes[0])
    pct = (100 * ct.div(ct.sum(axis=1).replace(0, np.nan), axis=0)).fillna(0)
    heat(pct, f"{name}: subgroup x subtype (row %)", axes[1], pct=True)
    plt.tight_layout()
    plt.show()
''')
    md("### NSD stage vs disease time: prodromal, with and without the PPMI PD holdout\n\n"
       "Per subject, the final observed NSD stage against disease time at that visit (beta + dt). "
       "NSD-positive subjects only (`Not NSD` dropped); 1a / 1b = 1, 2a and 2b kept apart, 4 / 5 / 6 merged into 4+. Kendall tau "
       "on the ordinal stage (1 < 2a < 2b < 3 < 4+). Colour = subtype; in the pooled panel, circles = prodromal, "
       "triangles = PD holdout.")
    code('''
NSD_ORDER = ["1", "2a", "2b", "3", "4+"]   # Not NSD dropped; 2a / 2b kept apart


def nsd_cat(v):
    s = str(v).strip().lower()
    if s in ("2a", "2b"):
        return s
    n = EPD.parse_nsd_stage(v)   # 1a / 1b -> 1
    return None if n is None else ("Not NSD" if n == 0 else ("4+" if n >= 4 else str(n)))


def final_nsd(V, cohort):
    d = V.copy()
    d["cat"] = [nsd_cat(v) for v in d["NSD_STAGE"]]
    d = d.dropna(subset=["cat"]).sort_values("time").groupby("id").tail(1)
    d = d[d.cat != "Not NSD"].copy()   # final observed stage is NSD-positive
    d["stage"] = d.cat.map(NSD_ORDER.index)
    d["cohort"] = cohort
    return d


fp = final_nsd(PV, "prodromal")
fh = final_nsd(VM[VM.split == "val"], "PD holdout")
fig, axes = plt.subplots(1, 2, figsize=(15, 5))
for ax, (name, d) in zip(axes, (("PPMI prodromal", fp), ("PPMI prodromal + PPMI PD holdout", pd.concat([fp, fh])))):
    order_ = [c for c in NSD_ORDER if c in set(d.cat)]
    tau, pv = kendalltau(d.stage, d.time)
    print(f"{name}: NSD-positive n={len(d)}  Kendall tau={tau:.3f}, p={pv:.3g}")
    sns.violinplot(data=d, x="cat", y="time", order=order_, ax=ax, cut=0, inner="box", color="0.88")
    for (k, coh), dk in d.groupby(["subtype", "cohort"]):
        xs = np.array([order_.index(c) for c in dk.cat]) + rng.uniform(-0.15, 0.15, len(dk))
        ax.scatter(xs, dk.time, s=12, alpha=0.7, color=colors[k], marker="o" if coh == "prodromal" else "^",
                   zorder=3)
    counts = d.cat.value_counts()
    ax.set_xticks(range(len(order_)), [f"{c}\\n(n={counts[c]})" for c in order_])
    ax.set(title=f"{name}: NSD-positive, final NSD vs disease time\\nKendall tau={tau:.3f}, p={pv:.3g} (n={len(d)})",
           xlabel="NSD stage (final observed)", ylabel="disease time = beta + dt (years)")
    ax.grid(True, alpha=0.3)
handles = [Line2D([], [], color=colors[k], marker="o", ls="", label=f"subtype {k + 1}") for k in range(Z)]
handles += [Line2D([], [], color="0.3", marker=m, ls="", label=l) for m, l in (("o", "prodromal"), ("^", "PD holdout"))]
axes[1].legend(handles=handles, fontsize=7)
plt.tight_layout()
plt.show()
''')


P0 = len(cells)
if DS == "ENIGMAPD" and "ppmi_prodromal" in CFG.get("data", {}).get("sites", []):
    md("## PPMI prodromal inside the model\n\n"
       "Here PPMI prodromal is a fitted site: PPMI PD and prodromal are split 50/50 (stratified on NSD x subgroup; "
       "Hyposmia, unlabelled subjects and singleton strata in training). So prodromal subjects appear in both train "
       "and val. Cohorts below: other sites (non-PPMI), PPMI PD and PPMI prodromal, "
       "each by split. Chi-squared compares the subtype mix of prodromal vs PPMI PD.")
    code('''
from scipy.stats import mannwhitneyu
from COMIND_transformer.experiment import enigma_pd as EPD

VM = R.visit_metadata(t)
colors = [plt.cm.tab10(k % 10) for k in range(Z)]
sub_names = [f"subtype {k + 1}" for k in range(Z)]


def first_label(g, col):
    v = g[col].dropna().astype(str).str.strip()
    v = v[(v != "") & (v.str.lower() != "nan")]
    return v.iloc[0] if len(v) else np.nan


def heat(ct, title, ax, pct=False):
    sns.heatmap(ct, ax=ax, annot=True, fmt=".1f" if pct else "d", cmap="YlOrRd" if pct else "Blues",
                vmin=0 if pct else None, vmax=100 if pct else None, linewidths=0.5, linecolor="white")
    ax.set_title(title, fontsize=10)
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0)


def chi2_text(ct):
    ct = ct.loc[ct.sum(axis=1) > 0, ct.sum(axis=0) > 0]
    if ct.shape[0] < 2 or ct.shape[1] < 2:
        return "n/a"
    chi2, pval, dof, _ = chi2_contingency(ct)
    n, k = ct.to_numpy().sum(), min(ct.shape) - 1
    return f"chi2={chi2:.1f}, dof={dof}, p={pval:.3g}, Cramer's V={np.sqrt(chi2 / (n * k)):.3f}"


site_of = VM.sort_values("time").groupby(["split", "id"]).SITE.first()
VM["cohort"] = VM.SITE.map({"ppmi_pd": "PPMI PD", "ppmi_prodromal": "PPMI prodromal"}).fillna("Other sites")
SUBJ = t.subjects[["id", "split", "beta", "subtype"]].copy()
SUBJ["site"] = [site_of.get((sp, i)) for sp, i in zip(SUBJ.split, SUBJ.id)]
SUBJ["cohort"] = SUBJ.site.map({"ppmi_pd": "PPMI PD", "ppmi_prodromal": "PPMI prodromal"}).fillna("Other sites")
SUBJ["cohort_split"] = SUBJ.cohort + " (" + SUBJ.split + ")"
COH_ORDER = ["Other sites (train)", "Other sites (val)", "PPMI PD (train)", "PPMI PD (val)", "PPMI prodromal (train)",
             "PPMI prodromal (val)"]
COH_ORDER = [c for c in COH_ORDER if c in set(SUBJ.cohort_split)]
ct = pd.crosstab(SUBJ.cohort_split, SUBJ.subtype.map(lambda k: f"subtype {k + 1}")).reindex(
    index=COH_ORDER, columns=sub_names, fill_value=0)
fig, axes = plt.subplots(1, 2, figsize=(13, 3.6))
heat(ct, "cohort x subtype (counts)", axes[0])
heat((100 * ct.div(ct.sum(axis=1).replace(0, np.nan), axis=0)).fillna(0), "cohort x subtype (row %)", axes[1], pct=True)
plt.tight_layout()
plt.show()
ppmi = SUBJ[SUBJ.cohort != "Other sites"]
for name, d in (("train + val", ppmi), ("val only", ppmi[ppmi.split == "val"]), ("train only", ppmi[ppmi.split == "train"])):
    c = pd.crosstab(d.cohort, d.subtype).reindex(columns=range(Z), fill_value=0)
    print(f"subtype mix, PPMI prodromal vs PPMI PD, {name:11s}: {chi2_text(c)}")
''')
    md("### Disease time (beta): other sites, PPMI PD and PPMI prodromal\n\n"
       "Shared bins. Mann-Whitney U compares prodromal with PPMI PD (same site and protocol, so a difference is "
       "disease stage rather than scanner), for train + val and for val alone.")
    code('''
groups = [("All PD (other sites + PPMI PD)", SUBJ[SUBJ.cohort != "PPMI prodromal"], "0.4"),
          ("Other sites (non-PPMI)", SUBJ[SUBJ.cohort == "Other sites"], "C0"),
          ("PPMI PD", SUBJ[SUBJ.cohort == "PPMI PD"], "C1"),
          ("PPMI prodromal", SUBJ[SUBJ.cohort == "PPMI prodromal"], "C2")]
bins = np.linspace(0, float(est.t_max), 41)
fig, axes = plt.subplots(1, len(groups) + 1, figsize=(5 * (len(groups) + 1), 3.8), sharex=True)
for ax, (name, d, c) in zip(axes, groups):
    for sp, a in (("train", 0.85), ("val", 0.45)):
        ds = d[d.split == sp]
        if len(ds):
            ax.hist(ds.beta, bins=bins, color=c, alpha=a, edgecolor="white", label=f"{sp} n={len(ds)}")
    ax.set(title=f"{name}\\nn={len(d)}, median={d.beta.median():.1f} y", xlabel="beta (years)", ylabel="subjects")
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)
for name, d, c in groups[1:]:
    axes[-1].hist(d.beta, bins=bins, density=True, histtype="step", lw=2, color=c, label=name.split(" (")[0])
axes[-1].set(title="overlay (density)", xlabel="beta (years)")
axes[-1].legend(fontsize=7)
axes[-1].grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
for name, sel in (("train + val", SUBJ.split.notna()), ("val only", SUBJ.split == "val")):
    a = SUBJ[sel & (SUBJ.cohort == "PPMI prodromal")].beta
    b = SUBJ[sel & (SUBJ.cohort == "PPMI PD")].beta
    mw = mannwhitneyu(a, b)
    print(f"beta, prodromal (median {a.median():.1f}) vs PPMI PD (median {b.median():.1f}), {name}: "
          f"Mann-Whitney U={mw.statistic:.0f}, p={mw.pvalue:.3g}")

fig, axes = plt.subplots(1, Z, figsize=(4.2 * Z, 3.3), sharex=True)
for k, ax in enumerate(np.atleast_1d(axes)):
    for name, d, c in groups[2:]:
        dk = d[d.subtype == k]
        ax.hist(dk.beta, bins=bins, density=True, alpha=0.5, color=c, label=f"{name} n={len(dk)}")
    ax.set(title=f"subtype {k + 1}", xlabel="beta (years)")
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
''')
    md("### Genetic / prodromal subgroup x subtype\n\n"
       "`subgroup` (Hyposmia left out; it is all in training anyway) against subtype, for prodromal alone and for "
       "PPMI PD + prodromal pooled, each on val only (the holdout) and on train + val. Chi-squared on all rows, "
       "and again with rows of fewer than 5 subjects dropped.")
    code('''
GEN = (VM.sort_values("time").groupby(["split", "id"])
       .apply(lambda g: pd.Series({"subtype": int(g.subtype.iloc[0]), "genetic": first_label(g, "GENETIC"),
                                   "cohort": g.cohort.iloc[0]}), include_groups=False)
       .reset_index().dropna(subset=["genetic"]))
GEN = GEN[(GEN.cohort != "Other sites") & (GEN.genetic != "Hyposmia")]
tables = [("PPMI prodromal, val", GEN[(GEN.cohort == "PPMI prodromal") & (GEN.split == "val")]),
          ("PPMI prodromal, train + val", GEN[GEN.cohort == "PPMI prodromal"]),
          ("PPMI PD + prodromal, val", GEN[GEN.split == "val"]),
          ("PPMI PD + prodromal, train + val", GEN)]
for name, d in tables:
    ct = pd.crosstab(d.genetic, d.subtype.map(lambda k: f"subtype {k + 1}")).reindex(columns=sub_names, fill_value=0)
    ct = ct.loc[ct.sum(axis=1).sort_values(ascending=False).index]
    big = ct[ct.sum(axis=1) >= 5]
    print(f"{name}: n={len(d)}\\n  all rows:        {chi2_text(ct)}\\n  rows with n>=5:  {chi2_text(big)}")
    fig, axes = plt.subplots(1, 2, figsize=(13, 0.5 * len(ct) + 2.5))
    heat(ct, f"{name}: subgroup x subtype (counts)", axes[0])
    pct = (100 * ct.div(ct.sum(axis=1).replace(0, np.nan), axis=0)).fillna(0)
    heat(pct, f"{name}: subgroup x subtype (row %)", axes[1], pct=True)
    plt.tight_layout()
    plt.show()
''')
    md("### NSD stage vs disease time\n\n"
       "Per subject, the final observed NSD stage against disease time at that visit (beta + dt). NSD-positive "
       "only (`Not NSD` dropped); 1a / 1b = 1, 2a and 2b kept apart, 4 / 5 / 6 merged into 4+. Kendall tau on the "
       "ordinal stage (1 < 2a < 2b < 3 < 4+). Panels: prodromal (train + val), PPMI PD + prodromal val (holdout), "
       "PPMI PD + prodromal train, and all PPMI. Colour = subtype; circles = prodromal, triangles = PPMI PD.")
    code('''
NSD_ORDER = ["1", "2a", "2b", "3", "4+"]   # Not NSD dropped


def nsd_cat(v):
    s = str(v).strip().lower()
    if s in ("2a", "2b"):
        return s
    n = EPD.parse_nsd_stage(v)   # 1a / 1b -> 1
    return None if n is None else ("Not NSD" if n == 0 else ("4+" if n >= 4 else str(n)))


NSD = VM[VM.cohort != "Other sites"].copy()
NSD["cat"] = [nsd_cat(v) for v in NSD["NSD_STAGE"]]
NSD = NSD.dropna(subset=["cat"]).sort_values("time").groupby(["split", "id"]).tail(1)   # final observed stage
NSD = NSD[NSD.cat != "Not NSD"].copy()
NSD["stage"] = NSD.cat.map(NSD_ORDER.index)
panels = [("PPMI prodromal, train + val", NSD[NSD.cohort == "PPMI prodromal"]),
          ("PPMI PD + prodromal, val (holdout)", NSD[NSD.split == "val"]),
          ("PPMI PD + prodromal, train", NSD[NSD.split == "train"]),
          ("All PPMI (PD + prodromal, train + val)", NSD)]
fig, axes = plt.subplots(2, 2, figsize=(15, 10))
for ax, (name, d) in zip(axes.ravel(), panels):
    order_ = [c for c in NSD_ORDER if c in set(d.cat)]
    tau, pv = kendalltau(d.stage, d.time) if d.stage.nunique() > 1 else (np.nan, np.nan)
    print(f"{name}: NSD-positive n={len(d)}  Kendall tau={tau:.3f}, p={pv:.3g}")
    sns.violinplot(data=d, x="cat", y="time", order=order_, ax=ax, cut=0, inner="box", color="0.88")
    for (k, coh), dk in d.groupby(["subtype", "cohort"]):
        xs = np.array([order_.index(c) for c in dk.cat]) + rng.uniform(-0.15, 0.15, len(dk))
        ax.scatter(xs, dk.time, s=12, alpha=0.7, color=colors[k], marker="o" if coh == "PPMI prodromal" else "^",
                   zorder=3)
    counts = d.cat.value_counts()
    ax.set_xticks(range(len(order_)), [f"{c}\\n(n={counts[c]})" for c in order_])
    ax.set(title=f"{name}\\nKendall tau={tau:.3f}, p={pv:.3g} (n={len(d)})",
           xlabel="NSD stage (final observed)", ylabel="disease time = beta + dt (years)")
    ax.grid(True, alpha=0.3)
handles = [Line2D([], [], color=colors[k], marker="o", ls="", label=f"subtype {k + 1}") for k in range(Z)]
handles += [Line2D([], [], color="0.3", marker=m, ls="", label=l) for m, l in (("o", "prodromal"), ("^", "PPMI PD"))]
axes[0, 1].legend(handles=handles, fontsize=7)
plt.tight_layout()
plt.show()
''')
P1 = len(cells)

BRAIN0 = len(cells)
md("## Brain maps: forcing terms and biomarker progression\n\n"
   "`scripts/export_brain_data.py` writes this trial's model curves (model output only, no subject data) to "
   "`<experiment>/brain_maps/<arm>_Z<Z>_trial<T>/`; `scripts/plot_forcing_brains.py` draws each subtype's cortical "
   "forcing f on the fsaverage inflated surface (Desikan-Killiany, one card per subtype, 2 x 2 for Z = 4, one shared "
   "colour scale, subcortical strip on the right). The still is also saved to `<experiment>/figures/`. The x(t) "
   "progression movie is not made here (a few minutes); the last cell prints the command for it.")
code('''
import subprocess
import sys
from IPython.display import Image

BRAIN_DIR = os.path.join(EXP_DIR, "brain_maps", f"{ARM}_Z{Z}_trial{TRIAL}")
SCRIPTS = os.path.join(COMIND_ROOT, "scripts")


def run(*cmd):
    r = subprocess.run([sys.executable, *cmd], capture_output=True, text=True)
    print((r.stdout + r.stderr).strip().splitlines()[-1] if (r.stdout + r.stderr).strip() else "")
    if r.returncode:
        raise RuntimeError(r.stderr[-2000:])


if not os.path.exists(os.path.join(BRAIN_DIR, "model_info.json")):
    run(os.path.join(SCRIPTS, "export_brain_data.py"), EXP_DIR, "--arm", ARM, "--n-subtypes", str(Z),
        "--trial", str(TRIAL), "--out", BRAIN_DIR)
FIG_DIR = os.path.join(EXP_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)
tag = f"{os.path.basename(EXP_DIR).split('_')[3]}_{ARM}_Z{Z}_trial{TRIAL}"
still = os.path.join(FIG_DIR, f"{tag}_forcing_brains.png")
run(os.path.join(SCRIPTS, "plot_forcing_brains.py"), "still", BRAIN_DIR, "--out", still, "--dpi", "150")
display(Image(filename=still))
movie = os.path.join(FIG_DIR, f"{tag}_progression.mp4")
print("progression movie (t = 0 -> t_max; run on a compute node, a few minutes):")
print(f"python {os.path.join(SCRIPTS, 'plot_forcing_brains.py')} movie {BRAIN_DIR} --out {movie} --t-start 0")
''')


if COMPOSITE:   # brain maps need the 82 Desikan-Killiany regions
    cells = cells[:BRAIN0]

S0 = len(cells)
md("## Every biomarker on the raw z scale (train, then val)\n\n"
   "All subjects, no sampling. Thin lines are subjects coloured by assigned subtype; thick curves are the model "
   "prediction `s (2 x(t) - 1)`; dotted lines are its plateaus at +-s. Sign as fitted: worse is positive "
   "(atrophy and ventricle enlargement positive, MoCA as -MoCA). x = disease time (beta + follow-up).")
code('''
from COMIND_transformer.experiment import enigma_pd as EPD

s_par = np.ravel(est.final_s_clip if getattr(est, "final_s_clip", None) is not None else est.final_s).astype(float)
colors = [plt.cm.tab10(k % 10) for k in range(Z)]
sub_names = [f"subtype {k + 1}" for k in range(Z)]


def clean(name):
    if name in CLINICAL:
        return name
    name = name.removesuffix("_Z_predict").removesuffix("_comp")
    return name.replace("Left-", "L ").replace("Right-", "R ").replace("-Proper", "").replace("-area", "").replace("-", " ")


labels = [clean(n) for n in names]
t_span, z_traj = R.trajectories(est, z_scale=True)    # (Z, T, B)
V = R.visits(t, clip=False)                           # "value" = z as fitted


def spaghetti(split, cols):
    sv = V[V.split == split]
    n_rows = int(np.ceil(len(cols) / 3))
    fig, axes = plt.subplots(n_rows, 3, figsize=(16, 3.0 * n_rows), sharex=True, squeeze=False)
    for ax, b in zip(axes.ravel(), cols):
        obs = sv[sv.biomarker == names[b]]
        for pid, g in obs.groupby("id"):
            g = g.sort_values("time")
            ax.plot(g.time, g.value, color=colors[int(g.subtype.iloc[0])], lw=0.7, alpha=0.45,
                    marker="." if len(g) == 1 else None, ms=3)
        for k in range(Z):
            ax.plot(t_span, z_traj[k, :, b], color=colors[k], lw=2.8)
        for level in (-s_par[b], s_par[b]):
            ax.axhline(level, color="k", ls=":", lw=1)
        ax.axhline(0, color="0.6", lw=0.8)
        ax.set_title(f"{labels[b]}  (s={s_par[b]:.2f}, {obs.id.nunique()} subjects)", fontsize=10)
        ax.grid(True, alpha=0.25)
    for ax in axes.ravel()[len(cols):]:
        ax.set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel("z (worse positive)")
    for ax in axes[-1, :]:
        ax.set_xlabel("disease time = beta + dt (years)")
    handles = [Line2D([0], [0], color=colors[k], lw=2, label=f"subtype {k + 1}") for k in range(Z)]
    handles.append(Line2D([0], [0], color="k", ls=":", lw=1, label="model plateau (+/- s)"))
    axes[0, 0].legend(handles=handles, fontsize=7)
    n_sub = sv.id.nunique()
    fig.suptitle(f"{split}: every biomarker, raw z scale (n = {n_sub} subjects)", y=1.003)
    plt.tight_layout()
    plt.show()


ALL = list(img_idx) + list(clin_idx)
''')
md("### Train")
code('spaghetti("train", ALL)')
md("### Val (holdout)")
code('spaghetti("val", ALL)')

md("## Final NSD stage vs disease time\n\n"
   "PPMI PD + prodromal. Per subject, the last observed NSD stage against disease time at that visit "
   "(beta + dt). NSD-positive only (`Not NSD` dropped); 1a / 1b = 1, 2a and 2b apart, 4 / 5 / 6 = 4+. "
   "Kendall tau on the ordinal stage (1 < 2a < 2b < 3 < 4+). Colour = subtype; circles = prodromal, "
   "triangles = PPMI PD.")
code('''
NSD_ORDER = ["1", "2a", "2b", "3", "4+"]
VM = R.visit_metadata(t)
VM["cohort"] = VM.SITE.map({"ppmi_pd": "PPMI PD", "ppmi_prodromal": "PPMI prodromal"}).fillna("Other sites")


def nsd_cat(v):
    s = str(v).strip().lower()
    if s in ("2a", "2b"):
        return s
    n = EPD.parse_nsd_stage(v)
    return None if n is None else ("Not NSD" if n == 0 else ("4+" if n >= 4 else str(n)))


NSD = VM[VM.cohort != "Other sites"].copy()
NSD["cat"] = [nsd_cat(v) for v in NSD["NSD_STAGE"]]
NSD = NSD.dropna(subset=["cat"]).sort_values("time").groupby(["split", "id"]).tail(1)   # final observed stage
NSD = NSD[NSD.cat != "Not NSD"].copy()
NSD["stage"] = NSD.cat.map(NSD_ORDER.index)
panels = [("train", NSD[NSD.split == "train"]), ("val (holdout)", NSD[NSD.split == "val"]), ("train + val", NSD)]
fig, axes = plt.subplots(1, 3, figsize=(18, 5.5), sharey=True)
for ax, (name, d) in zip(axes, panels):
    order_ = [c for c in NSD_ORDER if c in set(d.cat)]
    tau, pv = kendalltau(d.stage, d.time) if d.stage.nunique() > 1 else (np.nan, np.nan)
    print(f"{name}: NSD-positive n={len(d)}  Kendall tau={tau:.3f}, p={pv:.3g}")
    sns.violinplot(data=d, x="cat", y="time", order=order_, ax=ax, cut=0, inner="box", color="0.88")
    for (k, coh), dk in d.groupby(["subtype", "cohort"]):
        xs = np.array([order_.index(c) for c in dk.cat]) + rng.uniform(-0.15, 0.15, len(dk))
        ax.scatter(xs, dk.time, s=12, alpha=0.7, color=colors[k], marker="o" if coh == "PPMI prodromal" else "^",
                   zorder=3)
    counts = d.cat.value_counts()
    ax.set_xticks(range(len(order_)), [f"{c}\\n(n={counts[c]})" for c in order_])
    ax.set(title=f"{name}\\nKendall tau={tau:.3f}, p={pv:.3g} (n={len(d)})",
           xlabel="NSD stage (final observed)", ylabel="disease time = beta + dt (years)")
    ax.grid(True, alpha=0.3)
handles = [Line2D([], [], color=colors[k], marker="o", ls="", label=f"subtype {k + 1}") for k in range(Z)]
handles += [Line2D([], [], color="0.3", marker=m, ls="", label=l) for m, l in (("o", "prodromal"), ("^", "PPMI PD"))]
axes[0].legend(handles=handles, fontsize=7)
plt.tight_layout()
plt.show()
''')

md("## Genetic subgroup x subtype (subgroups with n >= 5)\n\n"
   "PPMI only (the other sites have no genetic data). `subgroup` as recorded: Sporadic PD / GBA / LRRK2 / PRKN in "
   "PPMI PD; GBA / LRRK2 / RBD / ... in prodromal (Hyposmia is excluded from the cohort). Rows with fewer than 5 "
   "subjects in that table are dropped. Chi-squared and Cramer's V on the rows shown.")
code('''
MIN_N = 5


def first_label(g, col):
    v = g[col].dropna().astype(str).str.strip()
    v = v[(v != "") & (v.str.lower() != "nan")]
    return v.iloc[0] if len(v) else np.nan


def heat(ct, title, ax, pct=False):
    sns.heatmap(ct, ax=ax, annot=True, fmt=".1f" if pct else "d", cmap="YlOrRd" if pct else "Blues",
                vmin=0 if pct else None, vmax=100 if pct else None, linewidths=0.5, linecolor="white")
    ax.set_title(title, fontsize=10)
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0)


def chi2_text(ct):
    ct = ct.loc[ct.sum(axis=1) > 0, ct.sum(axis=0) > 0]
    if ct.shape[0] < 2 or ct.shape[1] < 2:
        return "n/a"
    chi2, pval, dof, _ = chi2_contingency(ct)
    n, k = ct.to_numpy().sum(), min(ct.shape) - 1
    return f"chi2={chi2:.1f}, dof={dof}, p={pval:.3g}, Cramer's V={np.sqrt(chi2 / (n * k)):.3f}"


GEN = (VM.sort_values("time").groupby(["split", "id"])
       .apply(lambda g: pd.Series({"subtype": int(g.subtype.iloc[0]), "genetic": first_label(g, "GENETIC"),
                                   "cohort": g.cohort.iloc[0]}), include_groups=False)
       .reset_index().dropna(subset=["genetic"]))
GEN = GEN[GEN.cohort != "Other sites"]
for name, d in (("train", GEN[GEN.split == "train"]), ("val (holdout)", GEN[GEN.split == "val"]), ("train + val", GEN)):
    ct = pd.crosstab(d.genetic, d.subtype.map(lambda k: f"subtype {k + 1}")).reindex(columns=sub_names, fill_value=0)
    dropped = ct[ct.sum(axis=1) < MIN_N]
    ct = ct[ct.sum(axis=1) >= MIN_N]
    ct = ct.loc[ct.sum(axis=1).sort_values(ascending=False).index]
    print(f"{name}: n={int(ct.to_numpy().sum())} in {len(ct)} subgroups  {chi2_text(ct)}"
          + (f"  (dropped, n<{MIN_N}: {', '.join(f'{i} ({int(v)})' for i, v in dropped.sum(axis=1).items())})"
             if len(dropped) else ""))
    fig, axes = plt.subplots(1, 2, figsize=(13, 0.5 * len(ct) + 2.5))
    heat(ct, f"{name}: subgroup x subtype (counts)", axes[0])
    pct = (100 * ct.div(ct.sum(axis=1).replace(0, np.nan), axis=0)).fillna(0)
    heat(pct, f"{name}: subgroup x subtype (row %)", axes[1], pct=True)
    plt.tight_layout()
    plt.show()
''')
S1 = len(cells)
if SLIM:
    title = (f"# {DS}: slim results ({ARM}, s in [{S_LO:g}, {S_HI:g}])\n\n"
             f"Experiment `{EXP_NAME}`. Setup, Z selection and model load; every biomarker on the raw z scale "
             "(train, then val); final NSD stage vs disease time; genetic subgroup x subtype (n >= 5). "
             "The full analysis is `analyze_results_W0.ipynb`.\n\n"
             f"- **Cohort:** {COHORT}")
    cells = [("markdown", title)] + cells[1:N_CORE] + cells[S0:S1]
else:
    cells = cells[:S0]


def to_lines(s):
    lines = s.split("\n")
    return [l + "\n" for l in lines[:-1]] + [lines[-1]]


if PRODRO_ONLY:
    title = (f"# {DS}: PPMI prodromal and PPMI PD in the chosen model ({ARM}, s in [{S_LO:g}, {S_HI:g}])\n\n"
             f"Experiment `{EXP_NAME}`. Standalone: setup, Z selection and model load, then the prodromal cells only "
             "(no search, trajectory or spaghetti plots). The full analysis is `analyze_results_W0.ipynb`.\n\n"
             f"- **Cohort:** {COHORT}")
    cells = [("markdown", title)] + cells[1:N_CORE] + cells[P0:P1]
nb = {
    "cells": [
        ({"cell_type": "markdown", "metadata": {}, "source": to_lines(s)} if kind == "markdown" else
         {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": to_lines(s)})
        for kind, s in cells
    ],
    "metadata": {
        "kernelspec": {"display_name": "comind", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}
for i, c in enumerate(nb["cells"]):
    c["id"] = f"cell-{i:02d}"
with open(OUT, "w") as f:
    json.dump(nb, f, indent=1)
print("wrote", OUT)

if TEST:
    d = TEST.rsplit("/", 1)[0]
    with open(TEST, "w") as f:
        f.write("import matplotlib\nmatplotlib.use('Agg')\nimport matplotlib.pyplot as plt\n_n = [0]\n"
                "def _show(*a, **k):\n    _n[0] += 1\n"
                f"    plt.savefig('{d}/{DS}_{ARM}_fig_%02d.png' % _n[0], dpi=60, bbox_inches='tight')\n"
                "    plt.close('all')\nplt.show = _show\n\n")
        for kind, s in cells:
            if kind == "code":
                f.write(s + "\n\n")
    print("wrote", TEST)
