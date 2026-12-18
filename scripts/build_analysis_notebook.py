"""Build analyze_results[_W50].ipynb for a zsym + CVIC experiment folder (+ an optional test script).

    python scripts/build_analysis_notebook.py ADNI|PPMI|PPMI_POOLED|ENIGMAPD W0|W50 <experiment folder name> [--out nb.ipynb]
    python scripts/build_analysis_notebook.py PPMI W0 2026_11_04_PPMI_zsym_cvic --out /tmp/t.ipynb --test /tmp/t.py

The notebook reads the experiment's z_selection.json (fresh-fold CVIC, from rescore_cvic.py +
select_z.py) and loads the chosen trial through COMIND_transformer.experiment.results. ``--test``
also writes the code cells as a plain script that saves every figure next to it (headless check).
The dataset-specific validation sections exist for ADNI, PPMI (PD only), PPMI_POOLED (PD + prodromal,
hyposmia held out) and ENIGMAPD; add a branch for a new dataset.
"""
import argparse
import json
import os

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

ap = argparse.ArgumentParser()
ap.add_argument("ds", choices=("ADNI", "PPMI", "PPMI_POOLED", "ENIGMAPD"))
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
ap.add_argument("--compare", nargs="*", default=[],
                help="other experiment folders (same data, seed and folds) whose arms join the "
                "'Against the other arms' table, e.g. 2026_12_01_ADNI_gate_params")
ap.add_argument("--prodromal-csv", help="ENIGMAPD: a DPMoSt-format CSV to transform with the loaded model "
                "(e.g. analysis_ppmi/data_ppmi_prodro.csv)")
args = ap.parse_args()
DS, ARM, EXP_NAME, TEST = args.ds, args.arm, args.exp_name, args.test
SELECTION = args.selection
N_SUB = args.n_subtypes
PRODRO_CSV = args.prodromal_csv
BUMP_K2 = args.bump_k2
PRODRO_ONLY = args.prodromal_only
COMPARE = [os.path.join(ROOT, "experiments", c) for c in args.compare]
EXP = os.path.join(ROOT, "experiments", EXP_NAME)
COMIND_DATA = os.environ.get("COMIND_DATA", "/home/dsemchin/data")
OUT = args.out or (f"{EXP}/analyze_results.ipynb" if ARM == "W0" else f"{EXP}/analyze_results_{ARM}.ipynb")
CFG = yaml.safe_load(open(f"{EXP}/config.yaml"))
COMPOSITE = CFG.get("data", {}).get("biomarkers", "regional") == "composite"   # 14 bilateral composites
NO_CLIN = not CFG.get("data", {}).get("include_clinical", True)
S_LO, S_HI = float(CFG["estimator"]["s_lower_value"]), float(CFG["estimator"]["s_upper"])
S_MID = 0.5 * (S_LO + S_HI)
OBS = CFG["estimator"].get("obs_model", "scale")
if OBS == "zsym":
    OBS_TEXT = (f"zsym. The ODE state x(t) is in [0, 1]; the prediction on the z scale is `s (2x - 1)`,\n"
                f"  with `s` the clipping level in [{S_LO:g}, {S_HI:g}], starting at {S_MID:g} (the only scale parameter; `c = -s`).")
    XOBS = "x_obs = (z + s) / (2 s)"
else:
    OBS_TEXT = (f"scale. The ODE state x(t) is in [0, 1]; the prediction on the z scale is `s x` (x = 0 is the\n"
                f"  normative mean z = 0), with `s` in [{S_LO:g}, {S_HI:g}] and no intercept.")
    XOBS = "x_obs = z / s"
N_TRIALS_TEXT = ("80 trials per Z, extended overnight to 200" if "s2to4" in EXP_NAME and DS != "ENIGMAPD"
                 else f"{int(CFG['n_trials'])} trials per Z")
N_CLIN = 0 if NO_CLIN else {"ADNI": 2, "PPMI": 3, "PPMI_POOLED": 3, "ENIGMAPD": 3}[DS]
N_IMG = 14 if COMPOSITE else {"ADNI": 82, "PPMI": 82, "PPMI_POOLED": 82, "ENIGMAPD": 84}[DS]
WEIGHTS = {
    **{a: f"**Weights ({a}):** every biomarker counts equally in the loss." for a in ("A", "B", "G0", "G1", "P")},
    "W0": "**Weights (W0):** every biomarker counts equally in the loss.",
    "W50": f"**Weights (W50):** the {N_CLIN} clinical scores together carry half of the loss, so each one weighs "
           f"{N_IMG / max(N_CLIN, 1):.1f}x an imaging region. CV LSE and val LSE below are weighted (the fitted loss); "
           "the unweighted val LSE is shown next to them. CVIC does not use the weights.",
}.get(ARM, f"**Weights ({ARM}):** every biomarker counts equally in the loss.")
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
    "PPMI_POOLED": "PD + prodromal (hyposmia held out completely, never fitted or tuned on). The rest, single-visit "
                   "subjects included, split 80/20 into train / test (\"val\" below) stratified on cohort x subgroup "
                   "x baseline NSD; CV folds stratified the same way.",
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
    "PPMI_POOLED": "imaging = flipped normative z (`*_Z_predict`, |z| > 5 masked, no shift); MoCA / TD_mean / "
                   "PIGD_mean centred on the healthy-control mean, scaled by the training first-visit SD.",
}[DS]
CLINICAL = {"ADNI": '["MOCA", "ADAS13"]', "PPMI": '["MCATOT", "TD_score", "PIGD_score"]',
            "PPMI_POOLED": '["MoCA", "TD_mean", "PIGD_mean"]', "ENIGMAPD": '["MoCA", "TD_mean", "PIGD_mean"]'}[DS]
RAW_LABEL = {"ADNI": "imaging W-scores", "PPMI": "imaging normative z", "PPMI_POOLED": "imaging normative z",
             "ENIGMAPD": "imaging normative z"}[DS]
CLIN_LABEL = "HC-centred z" if DS == "PPMI_POOLED" else "placeholder z"

cells = []


def md(s):
    cells.append(("markdown", s.strip("\n")))


def code(s):
    cells.append(("code", s.strip("\n")))


md(f"""
# {DS} {OBS} + CVIC: results ({ARM}, s in [{S_LO:g}, {S_HI:g}])

Experiment `{EXP_NAME}` (see `config.yaml` / `NOTES.md` in this folder).

- **Model:** {OBS_TEXT}
- **Inputs:** {INPUTS}
- {WEIGHTS}
- **Cohort:** {COHORT}
- **Search:** Optuna on CV LSE, {N_TRIALS_TEXT}, Z = 1..5. Each trial also records held-out CVIC.
- **Selection:** within each Z the trial with the lowest search-fold CVIC; that trial is re-scored on fresh
  folds, and Z is chosen by the ordered Tukey test on the fresh-fold CVIC (`z_selection.json`).

**Plots are in ODE space, x in [0, 1],** unless a section says "raw z scale". Model curves are x(t).
Observations are mapped with the inverse of the observation model, `{XOBS}`, and clipped to
[0, 1] (values beyond +-s sit on the plateaus). The fit itself uses the raw z; the clipping is only for display.

**Train / val:** wherever both are shown, train comes first (left or top) and val second, on the same axes.
**Tests:** every statistic has a p-value, not corrected for the number of tests in this notebook.
""")

code(f'''
# HOW MANY SUBTYPES? Set a number (1, 2, 3, 4 or 5) and run all cells: the whole notebook then shows the best trial
# for that number (lowest search-fold CVIC). None = the number picked by the Tukey test.
N_SUBTYPES = {N_SUB}
''')

code(f'''
import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from scipy.stats import chi2_contingency, kendalltau, norm, pearsonr, spearmanr
from sklearn.metrics import adjusted_mutual_info_score

try:
    from IPython.display import display
except ImportError:
    display = print

os.environ.setdefault("COMIND_DATA", "{COMIND_DATA}")
COMIND_ROOT = "{ROOT}"
sys.path.insert(0, COMIND_ROOT)   # import this checkout's code, not wherever the env's editable install points
from COMIND_transformer.experiment import results as R

EXP_DIR = "{EXP}"
ARM = "{ARM}"
BUMP_K2 = {BUMP_K2}   # Tukey picks Z=2 -> use Z=3, or Z=4 if Z=3 has a higher CVIC than Z=2
TRIAL = None         # None = the best trial (lowest search-fold CVIC) for that number of subtypes
TOP_N = 10           # regions per list in "Regions by s and by subtype separation"
CLINICAL = {CLINICAL}
S_MID = {S_MID:g}            # middle of the s bounds (the starting s)
SELECTION = "{SELECTION}"   # Z selection file in <arm>/ (z_selection_minz3.json = Tukey over Z >= 3)
rng = np.random.default_rng(75)


def perm_p(stat, a, b, n=2000):
    """Permutation p-value: how often shuffling b gives a stat(a, b) at least as large as the observed one."""
    a, b, r = np.asarray(a), np.asarray(b), np.random.default_rng(75)
    obs = stat(a, b)
    return (1 + sum(stat(a, r.permutation(b)) >= obs - 1e-12 for _ in range(n))) / (n + 1)


def ami_test(a, b):
    """Adjusted mutual information and its permutation p-value."""
    if len(a) == 0 or len(set(a)) < 2 or len(set(b)) < 2:
        return np.nan, np.nan
    return adjusted_mutual_info_score(a, b), perm_p(adjusted_mutual_info_score, a, b)


def formatted(df, formats):
    """Copy of df with each listed column written as text (formats: column -> format string); missing values are blank."""
    out = df.copy()
    for col, f in formats.items():
        out[col] = [f.format(v) if pd.notna(v) else "" for v in df[col]]
    return out
''')

md("## Choosing Z: ordered Tukey test on fresh-fold CVIC\n\n"
   "For each Z, the search picks its trial (lowest CVIC on the 3 search folds). That trial is then refit on a "
   "fresh 3-fold split never used for picking, and those fresh-fold scores are what is shown and tested here.\n\n"
   "The test starts at the smallest Z and moves on while **any** larger Z is clearly better, so a flat step does not stop "
   "it if a later Z wins. Error bars are 95% intervals from differences paired by subject: left, against the chosen Z; "
   "right, each step from Z to Z + 1. They cover which subjects are in the sample, not the luck of the search. The step "
   "p-values are plain paired z tests, not corrected; the printed test lines are what chose Z.")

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
                 **({"val_lse unweighted": r["val_lse_unweighted"]} if ARM == "W50" else {})})
z_table = pd.DataFrame(rows).set_index("Z")
display(z_table.round(4))
for t_ in selection["tests"]:
    verdict = "go larger" if t_["rejected"] else "stop"
    print(f"Z={t_['z']} vs larger: CVIC gap {t_['gap']:.1f} (SE {t_['se']:.1f}), "
          f"p={t_['p']:.4g} vs alpha {selection['alpha_per_test']:.4g} -> {verdict}")
print(("Provisional (lowest in-study CVIC so far)" if LIVE else "Tukey choice") + f": Z = {selection['selected_n_subtypes']}")

chosen = int(selection["selected_n_subtypes"])
fig, axes = plt.subplots(1, 1 if LIVE else 2, figsize=(6 if LIVE else 12, 4), squeeze=False)
ax = axes[0, 0]
if not LIVE:
    from COMIND_transformer.experiment.rescore import collect
    subject_cvic = {z: -2 * collect(os.path.join(EXP_DIR, ARM, f"k{z}"))[0] for z in zs}

    def improvement(small, large):
        """CVIC improvement of the larger Z (+ = better), its SE and p, paired by subject."""
        d = subject_cvic[small] - subject_cvic[large]
        total, se = d.sum(), np.sqrt(len(d)) * d.std(ddof=1)
        return {"improvement": total, "SE": se, "95% low": total - 1.96 * se, "95% high": total + 1.96 * se,
                "p": 2 * norm.sf(abs(total) / se), "subjects better": np.mean(d > 0)}

    pairs = list(zip(zs[:-1], zs[1:]))
    skips = [(z, chosen) for z in zs if z < chosen and (z, chosen) not in pairs]
    steps = pd.DataFrame({f"Z = {a} -> {b}": improvement(a, b) for a, b in pairs + skips}).T
    display(formatted(steps, {**{c: "{:,.0f}" for c in ("improvement", "SE", "95% low", "95% high")}, "p": "{:.2g}",
                              "subjects better": "{:.0%}"}))
    ax.errorbar(zs, [cvic[z] for z in zs], yerr=[0 if z == chosen else 1.96 * improvement(z, chosen)["SE"] for z in zs],
                fmt="o-", color="C0", ecolor="k", elinewidth=1.3, capsize=4)
    ax2, n_steps = axes[0, 1], len(pairs)
    shown = steps.iloc[:n_steps]
    ax2.bar(range(n_steps), shown["improvement"], yerr=1.96 * shown["SE"], color="C0", alpha=0.6, capsize=5)
    for i, (v, se, p) in enumerate(zip(shown["improvement"], shown["SE"], shown["p"])):
        ax2.annotate(f"{v:,.0f}\\np={p:.1g}", (i, max(v + 1.96 * se, 0)), xytext=(0, 4), textcoords="offset points",
                     ha="center", fontsize=9)
    ax2.axhline(0, color="k", lw=0.8)
    ax2.set_xticks(range(n_steps), [f"{a} \u2192 {b}" for a, b in pairs])
    ax2.set(xlabel="step in Z", ylabel="CVIC improvement (higher is better)", title="Gain from each extra subtype")
    ax2.margins(y=0.2)
    ax2.grid(True, axis="y", alpha=0.3)
else:
    ax.plot(z_table.index, z_table["CVIC"], "o-")
ax.axvline(chosen, color="C3", linestyle="--", alpha=0.6, label="provisional (lowest so far)" if LIVE else f"chosen by the test: Z = {chosen}")
ax.set(xlabel="Z (number of subtypes)", ylabel=("CVIC, search folds, live" if LIVE else "CVIC, fresh folds") + " (lower is better)",
       title="CVIC by number of subtypes")
ax.set_xticks(zs)
ax.grid(True, alpha=0.3)
ax.legend(fontsize=9)
plt.tight_layout()
plt.show()
''')

code('''
if N_SUBTYPES is not None and N_SUBTYPES not in best:
    raise ValueError(f"N_SUBTYPES = {N_SUBTYPES!r}, but this arm has results for {sorted(best)}")
Z = int(selection["selected_n_subtypes"] if N_SUBTYPES is None else N_SUBTYPES)
print(f"Showing {Z} subtype(s): " + ("the Tukey choice" if N_SUBTYPES is None else f"set by N_SUBTYPES (the Tukey choice is {selection['selected_n_subtypes']})"))
if BUMP_K2 and N_SUBTYPES is None and Z == 2:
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
print("penalties:", {k: f"{row[k]:.3g}" for k in ("lambda_f", "lambda_kappa", "lambda_scalar", "lambda_jsd",
                                                        "scalar_K_center") if k in row})
print(f"train n={int((subjects.split == 'train').sum())}, val n={int((subjects.split == 'val').sum())}, "
      f"{len(names)} biomarkers")
''')

N_CORE = len(cells)   # setup + selection + load: the head of a --prodromal-only notebook
md("## Search progress\n\nThe search minimises CV LSE (the Optuna objective" + (", weighted" if ARM == "W50" else "") + ").")

code('''
fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
order = trials.sort_index()
axes[0].scatter(order.index, order["cv_lse"], s=12, alpha=0.4, label="trials")
axes[0].plot(order.index, order["cv_lse"].cummin(), color="C3", lw=2, label="best so far")
axes[0].scatter([TRIAL], [row.cv_lse], color="C3", s=80, zorder=5, label=f"chosen #{TRIAL}")
axes[0].set(xlabel="Optuna trial", ylabel="CV LSE", title=f"CV LSE by trial (Z={Z})")
axes[0].legend(fontsize=8)

colour_by = "lambda_kappa" if "lambda_kappa" in order else ("gate_tau" if "gate_tau" in order else None)
sc = axes[1].scatter(order["lambda_f"], order["cv_lse"], s=14,
                     **({"c": np.log10(order[colour_by]), "cmap": "viridis"} if colour_by else {}))
axes[1].set_xscale("log")
axes[1].set(xlabel="lambda_f", ylabel="CV LSE", title="CV LSE vs lambda_f")
if colour_by:
    plt.colorbar(sc, ax=axes[1], label=f"log10 {colour_by}")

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
fig, axes = plt.subplots(1, Z, figsize=(4.6 * Z, 3.8), sharex=True, sharey=True, squeeze=False)
shade = plt.cm.turbo(np.linspace(0.03, 0.97, len(img_idx)))   # a region keeps its colour in every panel
for k, ax in enumerate(axes[0]):
    for c, b in zip(shade, img_idx):
        ax.plot(t_span, traj[k, :, b], color=c, lw=0.8, alpha=0.6)
    for b in clin_idx:
        ax.plot(t_span, traj[k, :, b], lw=2, color="k", ls="--")
    n_k = [int(((subjects.split == sp) & (subjects.subtype == k)).sum()) for sp in ("train", "val")]
    ax.set(title=f"Subtype {k + 1} (train n={n_k[0]}, val n={n_k[1]})", xlabel="disease time (years)", ylim=(-0.02, 1.02))
    ax.grid(True, alpha=0.25)
axes[0, 0].set_ylabel("x(t); dashed = clinical")
plt.tight_layout()
plt.show()
''')

md("## Regions by s and by subtype separation\n\nImaging regions only; a region can be in more than one list. "
   "The first three lists rank regions by the fitted s (middle = around the median s). Separation = the largest "
   "pairwise L2 distance between subtype curves x(t) (range of the curve for Z = 1). Every region is drawn in the "
   "spaghetti figures below.")

code('''
w = np.gradient(t_span)
if Z > 1:
    score = np.array([max(np.sqrt(np.sum((traj[i, :, b] - traj[j, :, b]) ** 2 * w))
                          for i in range(Z) for j in range(i + 1, Z)) for b in range(B)])
else:
    score = np.ptp(traj[0], axis=0)
img = np.asarray(img_idx)
by_s = img[np.argsort(s_par[img], kind="stable")]
mid = max(0, (len(by_s) - TOP_N) // 2)
top = img[np.argsort(-score[img], kind="stable")][:TOP_N]
lists = {"lowest s": by_s[:TOP_N], "middle s": by_s[mid:mid + TOP_N], "highest s": by_s[::-1][:TOP_N],
         "most separated subtypes": top}
region_lists = pd.DataFrame({
    name: pd.Series([f"{labels[b]}  s={s_par[b]:.2f}" + (f"  d={score[b]:.2f}" if name.startswith("most") else "")
                     for b in idx_]) for name, idx_ in lists.items()})
region_lists.index = pd.RangeIndex(1, len(region_lists) + 1, name="rank")
print(region_lists.to_string(justify="left"))
''')

ARM_EST = {**(CFG.get("estimator") or {}), **((((CFG.get("arms") or {}).get(ARM) or {}).get("estimator")) or {})}
GATE_KIND = ARM_EST.get("gate_kind")
GATED = bool(GATE_KIND)
PULSE = GATE_KIND == "pulse"
GATE_ALL = ARM_EST.get("gate_scope", "connected") == "all"
if PULSE:
    GATE_TEXT = ("the pulse `g_b(t) = phi((t - o_b) / w) / m(w)`, triweight `phi(r) = (1 - r^2)^3` on |r| < 1: "
                 "half-width `w = T sigma / (1 - sigma)` (T = t_max; "
                 + ("sigma searched" if ARM_EST.get("pulse_shape", "fixed") == "fixed"
                    else f"log w fitted per {ARM_EST.get('pulse_shape')}, starting from the searched sigma")
                 + "), a fitted centre `o_b` per subtype and region"
                 + (" pulled toward its own w (every pulse starts at t = 0)" if ARM_EST.get("pulse_start") == "width" else "")
                 + ", and `m(w)` making `f_b` the mean push over a T-window")
else:
    GATE_TEXT = "`g(t) = exp(-t / tau)`"
GATE_TEXT += (" on every node, clinical scores included" if GATE_ALL
              else " on connected (imaging) regions; clinical scores keep a constant push")
if GATED:
    md(f"## Gated forcing: {'pulse width and centres' if PULSE else 'tau'}, sparsity, curve shape and what drives growth\n\n"
       f"Model: `dx/dt = (1 - x) (s K x + kappa x + f g(t))` with {GATE_TEXT}. Everything in this section "
       "uses connected regions only.\n\n"
       "- **Sparsity:** share of regions with f = 0, and how many regions carry 50% / 90% of f.\n"
       "- **Accelerating share:** of each region's rise inside the subtype's data window (5th-95th percentile "
       "of beta), the fraction gained while x'' > 0. A concave curve scores 0, a symmetric S-curve 0.5.\n"
       "- **x at the steepest point:** 0.5 for a logistic; near 0 means the curve is steepest at the start.\n"
       "- **Growth drivers:** each region's growth split into network `(1-x) s K x`, local `(1-x) kappa x` and "
       "push `(1-x) f g(t)`, integrated over the data window (and from t = 0).")
    code('''
from COMIND_transformer.utils import gate_active, gate_for_subtype, gate_values
from COMIND_transformer.experiment.diagnostics import _trajectories


def gate_matrix(e, t, k):
    """(B, T) gate of subtype k (pulse centres differ by subtype; exp / step gates are shared)."""
    g = e._gate()
    return (gate_values(t, gate_for_subtype(g, k)) if gate_active(g)
            else np.ones((np.asarray(e.K).shape[0], len(t))))


def pulse_w_label(e):
    """Pulse half-width(s): the one w, or the fitted widths' median and range (pulse_shape)."""
    W = getattr(e, "pulse_widths_", None)
    if W is None:
        return f"w = {e.gate_tau_effective_:.2f} y (sigma = {float(e.gate_sigma):.3f})"
    W = np.asarray(W, float)
    T_ = float(e.t_max)
    if np.ptp(W) == 0.0:
        return (f"w = {W.flat[0]:.2f} y (sigma = {W.flat[0] / (T_ + W.flat[0]):.3f}), fitted {e.pulse_shape}; "
                f"start {e.gate_tau_effective_:.2f} y")
    return (f"w fitted per {e.pulse_shape}: median {np.median(W):.2f} y, range {W.min():.2f}-{W.max():.2f} y; "
            f"start {e.gate_tau_effective_:.2f} y")


def gate_label(e):
    if getattr(e, "gate_kind", None) == "pulse":
        return "pulse " + pulse_w_label(e)
    if getattr(e, "gate_kind", None):
        return f"{e.gate_kind}, tau = {e.gate_tau_effective_:.2f} y"
    return "none"


def gate_readouts(e):
    """Per subtype: sparsity, curve shape and growth drivers over connected regions."""
    conn = e._connected_mask(); idx = np.flatnonzero(conn)
    Kc = np.asarray(e.K, float); s_ = float(e.final_scalar_K)
    kap = np.ravel(np.asarray(e.final_kappa, float))
    Fz = np.stack([np.ravel(f) for f in e.cluster_f]).astype(float)
    tt = np.asarray(e.t_span, float); dtt = np.gradient(tt)
    X = np.asarray(_trajectories(e), float)
    b_, a_ = np.asarray(e.final_beta_, float), np.asarray(e.final_assignments, int)
    out = []
    for k in range(Fz.shape[0]):
        G = gate_matrix(e, tt, k)
        f = Fz[k, conn]; c = np.cumsum(np.sort(f)[::-1]) / max(f.sum(), 1e-300)
        x = X[k].T; one = 1 - x
        terms = [one * (s_ * Kc @ x), one * (kap[:, None] * x), one * (Fz[k][:, None] * G)]
        bz = b_[a_ == k]
        lo, hi = (np.percentile(bz, 5), np.percentile(bz, 95)) if bz.size > 1 else (tt[0], tt[-1])
        win = (tt >= lo) & (tt <= hi)
        xc = X[k][:, conn]; dx = np.diff(xc, axis=0); d2 = np.diff(xc, n=2, axis=0)
        acc = np.vstack([d2[:1], d2]) > 0; w1 = win[1:]
        rise = np.maximum(xc[-1] - xc[0], 1e-12); im = np.argmax(dx, axis=0)
        sh = lambda m: np.array([(T_[idx][:, m] * dtt[m]).sum() for T_ in terms])
        dw, df_ = sh(win), sh(tt <= hi)
        out.append({"subtype": k + 1, "n": int((a_ == k).sum()), "window": f"{lo:.1f}-{hi:.1f}",
                    "f = 0": (f <= 1e-8).mean(), "regions 50% f": int(np.searchsorted(c, 0.5) + 1),
                    "regions 90% f": int(np.searchsorted(c, 0.9) + 1),
                    "accelerating share": (dx[w1] * acc[w1]).sum() / max(dx[w1].sum(), 1e-300),
                    "x at steepest": float(np.average(xc[im, np.arange(xc.shape[1])], weights=rise)),
                    "network": dw[0] / dw.sum(), "local kappa": dw[1] / dw.sum(), "push f g": dw[2] / dw.sum(),
                    "network (from t=0)": df_[0] / df_.sum()})
    return pd.DataFrame(out).set_index("subtype")


tau_eff = getattr(est, "gate_tau_effective_", None)
conn = est._connected_mask()
print(f"gate: {gate_label(est)}   network strength s = {float(est.final_scalar_K):.3f}   "
      f"mean connected kappa = {np.ravel(est.final_kappa)[conn].mean():.3f}")
GR = gate_readouts(est)
display(GR.round(3))
w_ = np.asarray(est.subtype_prior_, float)
print("prior-weighted:", {c: round(float(np.average(GR[c], weights=w_)), 3)
                         for c in ("f = 0", "accelerating share", "x at steepest", "network", "local kappa", "push f g")})
''')
    md("### Forcing f g(t) and what drives growth\n\n"
       + ("Top: the forcing the EM started from (the kept restart's f, every centre at its start, one width from "
          "`gate_sigma`). Middle" if PULSE else "Top")
       + ": the fitted forcing, one line per imaging region, same colour for a region in every panel (colour = region "
       "order in the data); the five largest f are labelled. "
       + "Next: mean growth rate over connected regions split by source; dotted lines = the 5th and 95th percentile of "
       "the subtype's training beta, so growth outside them is extrapolated."
       + (" If centres or widths differ by over 0.5 y between regions, a last row shows centre against half-width (area ~ f)."
          if PULSE else " Dashed line: tau."))
    code('''
tt = np.asarray(est.t_span, float)
Fz = np.stack([np.ravel(f) for f in est.cluster_f]).astype(float)
conn = est._connected_mask()
conn_idx = np.flatnonzero(conn)
T_, is_pulse = float(est.t_max), est.gate_kind == "pulse"
region_colour = dict(zip(conn_idx, plt.cm.turbo(np.linspace(0.03, 0.97, len(conn_idx)))))
P_fit = np.stack([Fz[k][:, None] * gate_matrix(est, tt, k) for k in range(Z)])   # (Z, B, T): f g(t), per year
forcing_rows = [("fitted", Fz, P_fit)]
spread = False
if is_pulse:
    from COMIND_transformer.utils import pulse_norm_array, triweight
    w0 = float(est.gate_tau_effective_)
    O1 = np.asarray(est.pulse_offsets_, float)
    W1 = (np.full((Z, B), w0) if getattr(est, "pulse_widths_", None) is None
          else np.asarray(est.pulse_widths_, float).reshape(Z, B))
    F0 = np.asarray(est.chosen_initial_f_, float).reshape(Z, B)
    g0 = triweight((tt - float(est._pulse_offset_center())) / w0) / pulse_norm_array(np.array([[w0]]), T_).item()
    forcing_rows.insert(0, ("start", F0, F0[:, :, None] * g0[None, None, :]))
    on = Fz > 1e-8
    spread = any(np.ptp(q[k][on[k]]) > 0.5 for q in (O1, W1) for k in range(Z) if on[k].any())
    print("pulse widths: " + pulse_w_label(est))
    q = lambda a, p: np.percentile(a, p) if a.size else np.nan
    display(pd.DataFrame([{"subtype": k + 1, "pushed nodes": int(on[k].sum()),
                           **{f"{name} {lab} (y)": q(a[k][on[k]], p) for name, a in (("w", W1), ("centre", O1))
                              for lab, p in (("10%", 10), ("median", 50), ("90%", 90))}}
                          for k in range(Z)]).set_index("subtype").round(2))

n_rows = len(forcing_rows) + 1 + int(spread)
fig, axes = plt.subplots(n_rows, Z, figsize=(4.6 * Z, 3.3 * n_rows), squeeze=False, sharex="row", sharey="row")
for r, (title, F_, P_) in enumerate(forcing_rows):
    for k in range(Z):
        ax = axes[r, k]
        for b in conn_idx[np.argsort(F_[k][conn])]:          # small f first, so large f draw on top
            ax.plot(tt, P_[k, b], color=region_colour[b], lw=0.9, alpha=0.8)
        if title == "fitted":
            big = [b for b in np.argsort(Fz[k])[::-1] if conn[b] and Fz[k][b] > 0][:5]
            ax.text(0.97, 0.95, "largest f:\\n" + "\\n".join(labels[b] for b in big), transform=ax.transAxes, ha="right",
                    va="top", fontsize=8)
            if not is_pulse and getattr(est, "gate_tau_effective_", None):
                ax.axvline(est.gate_tau_effective_, color="C3", ls="--", lw=1.2)
        ax.set(xlim=(0, T_), title=f"subtype {k + 1}: {title} forcing")
    axes[r, 0].set_ylabel("f g(t) (per year)")
    axes[r, 0].set_ylim(0, 1.05 * max(P[:, conn].max() for _, _, P in forcing_rows))

X = np.asarray(_trajectories(est), float)
Kc, kap = np.asarray(est.K, float), np.ravel(np.asarray(est.final_kappa, float))
r = len(forcing_rows)
for k in range(Z):
    x = X[k].T
    parts = {"network": (1 - x) * (float(est.final_scalar_K) * Kc @ x), "local kappa": (1 - x) * (kap[:, None] * x),
             "push f g": (1 - x) * P_fit[k]}
    ax = axes[r, k]
    ax.stackplot(tt, *[p[conn_idx].mean(axis=0) for p in parts.values()], labels=list(parts),
                 colors=["#4C72B0", "#55A868", "#C44E52"], alpha=0.8)
    bz = subjects.loc[(subjects.split == "train") & (subjects.subtype == k), "beta"]
    if len(bz) > 1:
        for q_ in (5, 95):
            ax.axvline(np.percentile(bz, q_), color="k", ls=":", lw=1)
    ax.set(xlim=(0, T_), title=f"subtype {k + 1}: growth by source")
axes[r, 0].set_ylabel("mean dx/dt (per year)")
axes[r, 0].legend(fontsize=8, loc="upper right")
if spread:
    for k in range(Z):
        ax = axes[r + 1, k]
        ax.scatter(O1[k, on[k]], W1[k, on[k]], s=8 + 200 * Fz[k, on[k]] / max(Fz.max(), 1e-300), color=colors[k], alpha=0.6)
        ax.set(yscale="log", title=f"subtype {k + 1}: centre vs width", xlabel="pulse centre (years)")
    axes[r + 1, 0].set_ylabel("half-width w (years)")
for ax in axes[r]:
    ax.set_xlabel("disease time (years)")
for ax in axes.ravel():
    ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

clin_f = pd.DataFrame(Fz[:, ~conn].T, index=[names[b] for b in np.flatnonzero(~conn)],
                      columns=[f"f subtype {k + 1}" for k in range(Z)])
if len(clin_f):
    print("clinical scores: forcing f per subtype" + ("" if is_pulse and np.all(est._gate().mask[~conn] > 0)
                                                      else " (constant push, not gated)"))
    display(clin_f.round(4))
''')
    md("### Against the other arms\n\n"
       "Fresh-fold CVIC of each arm, at its own Tukey choice of Z, or at the same Z as this notebook when `N_SUBTYPES` "
       "is set; paired by subject against this arm "
       "(same fresh folds): difference = other arm - this arm, so positive means this arm is better. SE from the "
       "subject-level differences; p from the paired z test (diff / SE). It covers the choice of subjects, not the luck "
       "of the search. Shape and drivers are prior-weighted over subtypes."
       + (f" Also arms of {', '.join(os.path.basename(c) for c in COMPARE)} (same data, seed and folds)." if COMPARE else ""))
    code('''
from COMIND_transformer.experiment.rescore import collect
from COMIND_transformer.subtyping_em_transformer import SubtypingEM

COMPARE_DIRS = __COMPARE__   # other experiments with the same data, seed and folds
arm_rows = []
ll_here = ids_here = None
sel_here = os.path.join(EXP_DIR, ARM, SELECTION)
if os.path.exists(sel_here):
    ll_here, _, ids_here, _ = collect(STUDY)
for exp_dir in [EXP_DIR] + COMPARE_DIRS:
    for other in sorted(d for d in os.listdir(exp_dir) if os.path.exists(os.path.join(exp_dir, d, "z_selection.json"))):
        with open(os.path.join(exp_dir, other, "z_selection.json")) as f_:
            sel_o = json.load(f_)
        z_o = int(sel_o["selected_n_subtypes"]) if N_SUBTYPES is None else Z
        if str(z_o) not in sel_o["best_trials"]:
            continue   # that arm was not run at this Z
        st_o = os.path.join(exp_dir, other, f"k{z_o}")
        ll_o, _, ids_o, _ = collect(st_o)
        e_o = SubtypingEM.load(os.path.join(st_o, "trials", "%04d.npz" % int(sel_o["best_trials"][str(z_o)]["trial"])))
        gr = gate_readouts(e_o); w_o = np.asarray(e_o.subtype_prior_, float)
        name = other if exp_dir == EXP_DIR else f"{other} ({os.path.basename(exp_dir)})"
        r_ = {"arm": name, "Z": z_o, "CVIC (fresh)": -2 * ll_o.sum()}
        if ll_here is not None:
            assert list(ids_o) == list(ids_here), f"{name}: rescore folds hold other subjects"
            d_ = -2 * (ll_o - ll_here)
            r_["diff vs this arm"] = d_.sum(); r_["SE"] = np.sqrt(len(d_)) * d_.std(ddof=1)
            r_["p"] = 2 * norm.sf(abs(r_["diff vs this arm"]) / r_["SE"]) if r_["SE"] > 0 else np.nan
        r_.update({c: float(np.average(gr[c], weights=w_o)) for c in
                   ("f = 0", "regions 50% f", "accelerating share", "x at steepest", "network", "local kappa", "push f g")})
        r_["gate"] = gate_label(e_o)
        arm_rows.append(r_)
if arm_rows:
    display(pd.DataFrame(arm_rows).set_index("arm").round(3))
else:
    print("no z_selection.json in any arm yet")
'''.replace("__COMPARE__", repr(COMPARE)))

md("## Observed data on disease time (spaghetti)\n\n"
   "First the top regions (the \"most separated subtypes\" list above, most separated first), then every biomarker in "
   "data order; one figure per split, fitted s in each title. Each thin line is one patient (a dot when "
   "it has one visit) at its fitted / inferred beta, coloured by subtype; thick lines are the model. "
   f"`SCALE = \"z\"`: the values the model is fitted on ({RAW_LABEL}, clinical {CLIN_LABEL}; worse is positive), dotted "
   f"lines = the model's plateaus. `SCALE = \"x\"`: ODE space, `{XOBS}`, clipped to [0, 1].")

code('''
SCALE = "z"          # "z" = as fitted, unclipped; "x" = ODE space, clipped to [0, 1]
Z_LIM = (-4.2, 5.2)  # y range when SCALE = "z"
GRID_COLS = 12 if B > 40 else 6

V = R.visits(t, clip=False)   # id, split, subtype, time = beta + dt, biomarker, value (z), x (ODE space)
for split in ("train", "val"):
    r = V[V.split == split]
    print(f"{split}: {len(r)} observations, {np.mean(r.x < 0):.1%} below the lower plateau, {np.mean(r.x > 1):.1%} above the upper one; "
          f"{int(((r.value < Z_LIM[0]) | (r.value > Z_LIM[1])).sum())} lie outside the drawn z range {Z_LIM}")


def spaghetti_grid(split, cols=None, n_cols=GRID_COLS, size=(2.15, 1.75), font=8.5, what="", scale=SCALE):
    """One panel per biomarker index in ``cols`` (None = all)."""
    cols = list(range(B)) if cols is None else list(cols)
    sv = V[V.split == split].sort_values("time")
    y = sv["value"] if scale == "z" else sv["x"].clip(0, 1)
    sv = sv.assign(y=y)
    curves = R.trajectories(est, z_scale=scale == "z")[1]
    n_rows = int(np.ceil(len(cols) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(size[0] * n_cols, size[1] * n_rows + 0.8), sharex=True, sharey=True,
                             squeeze=False)
    by_marker = dict(list(sv.groupby("biomarker")))
    for ax in axes.ravel()[len(cols):]:
        ax.set_visible(False)
    for b, ax in zip(cols, axes.ravel()):
        segs, cols, dots = [], [], []
        for _, g in by_marker.get(names[b], sv.iloc[:0]).groupby("id"):
            c = colors[int(g.subtype.iloc[0])]
            if len(g) > 1:
                segs.append(g[["time", "y"]].to_numpy()); cols.append(c)
            else:
                dots.append((g.time.iloc[0], g.y.iloc[0], c))
        ax.add_collection(LineCollection(segs, colors=cols, linewidths=0.5, alpha=0.35))
        if dots:
            ax.scatter([d[0] for d in dots], [d[1] for d in dots], c=[d[2] for d in dots], s=3, alpha=0.5, linewidths=0)
        for k in range(Z):
            ax.plot(t_span, curves[k, :, b], color="white", lw=2.6)
            ax.plot(t_span, curves[k, :, b], color=colors[k], lw=1.5)
        if scale == "z":
            for level in {"zsym": (-s_par[b], s_par[b])}.get(getattr(est, "obs_model", ""), (s_par[b],)):
                ax.axhline(level, color="k", ls=":", lw=0.7)
        ax.set_title(f"{labels[b]}\\ns={s_par[b]:.2f}", fontsize=font, pad=2)
        ax.tick_params(labelsize=font - 1.5)
        ax.grid(True, alpha=0.2)
    axes[0, 0].set(xlim=(0, float(sv.time.max()) + 0.5), ylim=(-0.03, 1.03) if scale == "x" else Z_LIM)
    fig.supxlabel("disease time = beta + follow-up (years)", fontsize=11)
    fig.supylabel("z (worse is positive)" if scale == "z" else "x (ODE space)", fontsize=11)
    name = {"train": "Train", "val": "Validation"}[split]
    fig.legend(handles=[Line2D([0], [0], color=colors[k], lw=3, label=f"subtype {k + 1}") for k in range(Z)],
               loc="upper right", ncol=Z, fontsize=11, frameon=False)
    fig.suptitle(f"{name}{what} (n = {sv.id.nunique()} patients)", fontsize=15, x=0.02, ha="left")
    plt.tight_layout(rect=(0.012, 0, 1, 0.99))
    plt.show()


for split in ("train", "val"):
    spaghetti_grid(split, top, n_cols=5, size=(3.7, 3.1), font=11, what=f": top {len(top)} regions")
''')

code('''
spaghetti_grid("train")
''')

code('''
spaghetti_grid("val")
''')

if DS == "ADNI":
    md("## Amyloid-negative people: a comparison group\n\n"
       "From here on, figures have a third group next to train and validation: amyloid-negative people (A-) with at least "
       "two MRIs. The fitted model places them; they were never used to fit it or to choose Z. "
       "The figures use those with MCI or AD at baseline. Cognitively normal people and people with memory complaints only "
       "(CN, SMC) are shown just in the violin plots, with their own correlations printed after the clinical validation; "
       "CN who defined the imaging W-scores are left out everywhere, because they look normal by construction. "
       "Read this group as a specificity check (is a finding about Alzheimer's, or about decline in general?), not as "
       "validation. The model gives everyone a subtype, also people whose disease may be something else.")
    md("## CSF pTau vs beta (Pearson)\n\nFigure: each subject's baseline pTau (`PTAU_bl`) against beta, with one line per subtype (dashed = extrapolated beyond its data). Table: the same "
       "correlation per subtype, and over every visit with a pTau value against disease time (beta + follow-up). Visits "
       "of one person are not independent, so the per-visit p-value comes from a regression with standard errors "
       "clustered by subject. Values like `<8` are read as 8. The last line tests whether r differs between groups (Fisher z).")
    code('''
import statsmodels.api as sm
from COMIND_transformer.experiment import adni

neg_patients = adni.load_amyloid_negative(t.cfg.data_csv, [str(p["id"]) for p in t.data.x_train])
neg_group = lambda p: "neg_cu" if np.asarray(p["DX_bl"])[0] in ("CN", "SMC") else "neg"   # cu = no impairment at baseline
neg_rows = []
for p, q in zip(neg_patients, est.transform(neg_patients)):
    n_vis = len(p["dt"])
    neg_rows.append(pd.DataFrame({k: np.asarray(v) for k, v in p.items() if k not in ("X_obs", "dt", "cog", "initial_beta", "id")
                                  and np.ndim(v) == 1 and len(v) == n_vis}).assign(
        id=str(p["id"]), split=neg_group(p), subtype=int(q["subtype"]), beta=float(q["beta"]),
        time=float(q["beta"]) + np.asarray(p["dt"], float)))
VM = pd.concat([R.visit_metadata(t), *neg_rows], ignore_index=True)
SPLITS = ("train", "val", "neg")


def csf(x):
    return pd.to_numeric(pd.Series(x).astype(str).str.strip().str.lstrip("<>"), errors="coerce").to_numpy()


VM["PTAU_num"] = csf(VM["PTAU"])
base = VM.sort_values("time").groupby(["split", "id"]).first().reset_index()
base["PTAU_bl_num"] = csf(base["PTAU_bl"])
SPLIT_NAME = {"train": "Train", "val": "Validation", "neg": "Amyloid-negative MCI/AD", "neg_cu": "Amyloid-negative CN/SMC"}
for split in ("neg", "neg_cu"):
    print(SPLIT_NAME[split], "by baseline diagnosis:", base[base.split == split].DX_bl.value_counts().to_dict())
p_text = lambda p: f"p={p:.2g}" if p >= 1e-4 else f"p={p:.0e}"


def clustered_p(x, y, groups):
    """p of the slope of y on x (the test of Pearson r) with standard errors clustered by subject."""
    return float(sm.OLS(y, sm.add_constant(x)).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(groups)[0]}).pvalues[1])


fig, axes = plt.subplots(1, 3, figsize=(20, 6), sharex=True, sharey=True)
ptau_rows = []


def fit_line(ax, d, color, label, lw=2.0):
    """Least-squares line over the whole axis: solid where d has data, dashed where it is extrapolated."""
    if len(d) < 3:
        return
    r, p = pearsonr(d.beta, d.PTAU_bl_num)
    line = np.poly1d(np.polyfit(d.beta, d.PTAU_bl_num, 1))
    inside, whole = np.array([d.beta.min(), d.beta.max()]), np.array([0.0, float(est.t_max)])
    ax.plot(whole, line(whole), color=color, lw=lw * 0.7, ls="--", alpha=0.8)
    ax.plot(inside, line(inside), color=color, lw=lw, label=f"{label}: r={r:.2f}, {p_text(p)} (n={len(d)})")


for ax, split in zip(axes, SPLITS):
    b_all = base[(base.split == split) & np.isfinite(base.PTAU_bl_num)]
    v_all = VM[(VM.split == split) & np.isfinite(VM.PTAU_num)]
    for k in [None] + list(range(Z)):
        b_ = b_all if k is None else b_all[b_all.subtype == k]
        v_ = v_all if k is None else v_all[v_all.subtype == k]
        row_ = {"split": split, "subtype": "all" if k is None else k + 1, "n subjects": len(b_)}
        if len(b_) > 2:
            row_["r (baseline)"], row_["p (baseline)"] = pearsonr(b_.beta, b_.PTAU_bl_num)
        row_["n visits"] = len(v_)
        if len(v_) > 2 and v_.id.nunique() > 2:
            row_["r (visits)"] = pearsonr(v_.time, v_.PTAU_num)[0]
            row_["p (visits, clustered)"] = clustered_p(v_.time.to_numpy(float), v_.PTAU_num.to_numpy(float), v_.id)
        ptau_rows.append(row_)
        if k is not None:
            ax.scatter(b_.beta, b_.PTAU_bl_num, s=16, alpha=0.65, color=colors[k], linewidths=0)
            fit_line(ax, b_, colors[k], f"subtype {k + 1}")
    fit_line(ax, b_all, "k", "all", lw=1.5)
    ax.set(title=f"{SPLIT_NAME[split]} (Pearson)", xlabel="beta (years)", xlim=(0, float(est.t_max) + 0.5),
           ylim=(0, 1.05 * base.PTAU_bl_num.max()))
    ax.legend(fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, frameon=False)
    ax.grid(True, alpha=0.3)
axes[0].set_ylabel("CSF pTau at baseline (pg/mL)")
plt.tight_layout()
plt.show()
ptau_table = pd.DataFrame(ptau_rows).set_index(["split", "subtype"])
display(formatted(ptau_table, {c: "{:.2f}" if c.startswith("r") else "{:.2g}" for c in ptau_table if c[:2] in ("r ", "p ")}))
for split in ("train", "val"):
    (n1, r1), (n2, r2) = (ptau_table.loc[(q, "all"), ["n subjects", "r (baseline)"]] for q in (split, "neg"))
    z_ = (np.arctanh(r1) - np.arctanh(r2)) / np.sqrt(1 / (n1 - 3) + 1 / (n2 - 3))
    print(f"r differs between {SPLIT_NAME[split]} and {SPLIT_NAME['neg']}: {r1:.2f} vs {r2:.2f}, {p_text(2 * norm.sf(abs(z_)))}")
''')
    md("## Subtype associations\n\nBaseline diagnosis, latest-visit diagnosis and APOE4 alleles by subtype. Each column "
       "adds to 100%; counts in brackets. External checks only: none of these were used to fit or select. "
       "`p (perm)` shuffles the subtype labels and is the one to read when a table is sparse (expected count < 5). "
       "Train and validation hold only A+ and unknown (A?) people; the third row is amyloid-negative people with MCI or AD.")
    code('''
first_valid = lambda s: s.dropna().iloc[0] if s.notna().any() else np.nan
per = VM.sort_values("time").groupby(["split", "id"]).agg(
    subtype=("subtype", "first"), latest_dx=("DX", lambda s: s.dropna().iloc[-1] if s.notna().any() else np.nan),
    dx_bl=("DX_bl", first_valid), APOE4=("APOE4", first_valid)).reset_index()
per["APOE4"] = pd.to_numeric(per["APOE4"], errors="coerce").map(lambda a: f"{a:.0f}" if np.isfinite(a) else np.nan)
per["APOE4 carrier"] = per["APOE4"].map({"0": "no", "1": "yes", "2": "yes"})


def association(d, col):
    """Chi-square, permutation p, Cramer's V and AMI of one variable against subtype."""
    d = d.dropna(subset=[col])
    ct = pd.crosstab(d[col], d.subtype)
    if min(ct.shape) < 2:
        return {"n": len(d)}
    chi2, p, dof, expected = chi2_contingency(ct, correction=False)
    a, b = pd.factorize(d[col])[0], d.subtype.to_numpy(int)
    e = np.outer(np.bincount(a), np.bincount(b, minlength=Z)) / len(a)
    e = np.where(e > 0, e, np.inf)
    fast = lambda a_, b_: ((np.bincount(a_ * Z + b_, minlength=e.size).reshape(e.shape) - e) ** 2 / e)[np.isfinite(e)].sum()
    ami, ami_p = ami_test(a, b)
    return {"n": len(d), "chi2": chi2, "dof": dof, "p": p, "p (perm)": perm_p(fast, a, b, 5000),
            "min expected": expected.min(), "Cramer's V": np.sqrt(chi2 / (len(d) * (min(ct.shape) - 1))),
            "AMI": ami, "AMI p": ami_p}


PANELS = [("dx_bl", "Baseline DX", ["CN", "SMC", "EMCI", "LMCI", "MCI", "AD"]),
          ("latest_dx", "Latest DX", ["CN", "MCI", "Dementia"]), ("APOE4", "APOE4 alleles", ["0", "1", "2"])]
assoc = {}
fig, axes = plt.subplots(len(SPLITS), len(PANELS), figsize=(5.2 * len(PANELS), 3.6 * len(SPLITS)), squeeze=False)
for i, split in enumerate(SPLITS):
    g = per[per.split == split]
    for j, (col, title, order_) in enumerate(PANELS):
        d = g.dropna(subset=[col])
        ct = pd.crosstab(d[col], d.subtype).reindex(index=[o for o in order_ if o in set(d[col])], columns=range(Z), fill_value=0)
        pct = 100 * ct / ct.sum().replace(0, np.nan)
        res = assoc[split, title] = association(g, col)
        note = np.array([[f"{pct.iat[r, c]:.0f}%\\n({ct.iat[r, c]})" for c in range(Z)] for r in range(len(ct))])
        ax = axes[i, j]
        sns.heatmap(pct, ax=ax, annot=note, fmt="", cmap="Blues", vmin=0, vmax=100, linewidths=0.5, linecolor="white",
                    cbar=False, annot_kws={"fontsize": 10})
        test = (f"chi2={res['chi2']:.1f}, {p_text(res['p'])}, perm {p_text(res['p (perm)'])}" if "chi2" in res else "no test")
        ax.set_title(f"{SPLIT_NAME[split]}: {title} (n={res['n']})\\n{test}", fontsize=11)
        ax.set_xticklabels([f"subtype {k + 1}" for k in range(Z)], rotation=0)
        ax.set_yticklabels(ax.get_yticklabels(), rotation=0)
        ax.set(xlabel="", ylabel="")
    assoc[split, "APOE4 carrier (0 vs 1+)"] = association(g, "APOE4 carrier")
plt.tight_layout()
plt.show()
assoc_table = pd.DataFrame(assoc).T
assoc_table.index.names = ["split", "variable"]
display(formatted(assoc_table, {**{c: "{:.2g}" for c in ("p", "p (perm)", "AMI p")}, "n": "{:.0f}", "dof": "{:.0f}", "chi2": "{:.1f}",
                                "min expected": "{:.1f}", "Cramer's V": "{:.2f}", "AMI": "{:.3f}"}))
''')
    md("### Disease time by baseline diagnosis\n\nKendall tau-b and Spearman rho on the diagnosis order "
       "CN < SMC < EMCI < LMCI < AD (an unspecified MCI counts as LMCI). The amyloid-negative panel includes CN and SMC.")
    code('''
dx_rank = {"CN": 0, "SMC": 1, "EMCI": 2, "LMCI": 3, "MCI": 3, "AD": 4, "Dementia": 4}
d = base.dropna(subset=["DX_bl", "beta"]).copy()
d["DX_bl"] = d["DX_bl"].astype(str)
d["rank"] = d["DX_bl"].map(dx_rank)
d = d[d["rank"].notna()]
fig, axes = plt.subplots(1, 3, figsize=(19, 4.6), sharey=True)
for ax, split in zip(axes, SPLITS):
    g = d[d.split.isin(["neg", "neg_cu"])] if split == "neg" else d[d.split == split]
    present = sorted(set(g.DX_bl), key=lambda c: (dx_rank[c], c))   # only the diagnoses this group has
    sns.violinplot(data=g, x="DX_bl", y="beta", order=present, ax=ax, inner="box", cut=0, color="0.85")
    for k in range(Z):
        gk = g[g.subtype == k]
        ax.scatter(gk.DX_bl.map(present.index) + rng.uniform(-0.22, 0.22, len(gk)), gk.beta, s=9, alpha=0.6, color=colors[k],
                   label=f"subtype {k + 1}", linewidths=0, zorder=3)
    kt, sp = kendalltau(g["rank"], g.beta), spearmanr(g["rank"], g.beta)
    counts = g.DX_bl.value_counts()
    ax.set_xticks(range(len(present)), [f"{c}\\n(n={int(counts.get(c, 0))})" for c in present])
    ax.set_title(f"{'Amyloid-negative' if split == 'neg' else SPLIT_NAME[split]} (n={len(g)}): tau-b={kt.statistic:.2f}, {p_text(kt.pvalue)};  "
                 f"rho={sp.statistic:.2f}, {p_text(sp.pvalue)}", fontsize=11)
    ax.set(xlabel="baseline diagnosis", ylabel="beta (years)" if split == "train" else "")
    ax.grid(True, axis="y", alpha=0.3)
axes[0].legend(fontsize=8)
plt.tight_layout()
plt.show()
''')
    md("## Clinical validation on measures the model never saw\n\n"
       "**Stage here is re-estimated from each person's first visit only** (the beta used elsewhere is fitted to all of "
       "their visits, so it would leak the future into these tests).\n\n"
       "- **Unseen measures:** Pearson r of first-visit stage with FDG-PET, CDR-SB, FAQ, amyloid PET and CSF within the "
       "first year. CDR-SB and FAQ are not in the model but overlap with MoCA / ADAS13, which are; FDG does not.\n"
       "- **Conversion:** people with MCI at the first visit, time to a dementia diagnosis, Cox model, hazard ratio per SD "
       "of stage. MCI subjects with unknown amyloid are in this cohort only if they later became demented, so the A+ only "
       "row is the fair one.\n"
       "- **Decline:** mixed model of CDR-SB over time, random intercept and slope per person; does the yearly slope depend "
       "on stage?\n"
       "- **Subtype rows:** likelihood-ratio tests of what first-visit subtype adds once stage is in the model. "
       "Age by subtype (Kruskal-Wallis, all-visit subtype) is a confound check.\n\n"
       "The conversion curves show A+ people for train and validation, and all MCI people for the amyloid-negative group. "
       "The training subjects also shaped the fitted curves; validation is the cleaner test. p-values are not corrected "
       "for the number of rows.")
    code('''
import statsmodels.formula.api as smf
from scipy.stats import chi2 as chi2_dist, kruskal
from statsmodels.duration.hazard_regression import PHReg


def first_visit(p):
    i = [int(np.argmin(np.asarray(p["dt"], float)))]
    return {k: np.asarray(v)[i] if np.ndim(v) >= 1 and len(v) == len(p["dt"]) else v for k, v in p.items()}


# Stage and subtype from the first visit, joined to the clinical columns of the model's own data file.
parts_ = []
for split, patients in (("train", t.data.x_train), ("val", t.data.x_val), ("neg", neg_patients)):
    placed = est.transform([first_visit(p) for p in patients])
    parts_.append(pd.DataFrame({"id": [str(p["id"]) for p in patients],
                                "split": [neg_group(p) for p in patients] if split == "neg" else split,
                                "stage": np.asarray(placed["beta"], float), "subtype1": np.asarray(placed["subtype"], int)}))
first = pd.concat(parts_).merge(base[["id", "beta", "subtype"]], on="id")
cohort_stage = first.loc[first["split"].isin(["train", "val"]), "stage"]   # one stage scale for the decline model in every group
MEASURES = {"FDG": "FDG-PET", "CDRSB": "CDR-SB", "FAQ": "FAQ", "AV45": "amyloid PET (AV45)", "ABETA": "CSF Abeta42", "TAU": "CSF tau"}
COVARIATES = ["MMSE", "ADAS13", "CDRSB", "AGE", "male", "APOE4"]
clin = pd.read_csv(t.cfg.data_csv, low_memory=False,
                   usecols=lambda c: c in {"PTID", "dt", "DX", "PTGENDER", "amyloid", "AGE", "APOE4", "MMSE", "ADAS13", *MEASURES})
clin["id"] = clin["PTID"].astype(str)
clin["male"] = (clin["PTGENDER"] == "Male") * 1.0
for c in {*MEASURES, *COVARIATES, "dt"}:
    clin[c] = csf(clin[c])
clin = clin.merge(first, on="id").sort_values(["id", "dt"])
clin["years"] = clin["dt"] - clin.groupby("id")["dt"].transform("min")
clin["stage_sd"] = (clin["stage"] - cohort_stage.mean()) / cohort_stage.std()
person = first.set_index("id")
for c in {*MEASURES, *COVARIATES}:
    person[c] = clin[clin[c].notna() & (clin["years"] <= 1)].groupby("id")[c].first()
person["amyloid"] = clin.groupby("id")["amyloid"].first()
dx_ = clin[clin["DX"].notna()].groupby("id")
person["dx1"], person["last"] = dx_["DX"].first(), dx_["years"].last()
person["converted"] = clin[clin["DX"] == "Dementia"].groupby("id")["years"].min()
person["event"] = person["converted"].notna().astype(int)
person["time"] = person["converted"].fillna(person["last"])
zscore = lambda x: (x - x.mean()) / x.std()


def lr_test(big, small, dof):
    x = 2 * (big.llf - small.llf)
    return x, float(chi2_dist.sf(x, dof))


def cox(d, X):
    return PHReg(d["time"], X, status=d["event"]).fit()


def subtype_dummies(d):
    return pd.get_dummies(d["subtype1"], prefix="subtype", drop_first=True, dtype=float)


def clinical_tests(split):
    """{test name: (n, effect, p)} for one split."""
    out, d = {}, person[person["split"] == split]
    for c, label_ in MEASURES.items():
        g = d[d[c].notna()]
        if len(g) > 2:
            r, p = pearsonr(g["stage"], g[c])
            out[f"stage vs {label_}"] = (len(g), f"r = {r:+.2f}", p)

    mci = d[(d["dx1"] == "MCI") & (d["time"] > 0)]
    for name, g in (("stage -> dementia, MCI", mci), ("stage -> dementia, MCI, A+ only", mci[mci["amyloid"] == "A+"])):
        if not len(g):
            continue   # no A+ people in the amyloid-negative group
        m = cox(g, zscore(g[["stage"]]))
        lo, hi = np.exp(np.asarray(m.conf_int())[0])
        out[name] = (len(g), f"HR {np.exp(m.params[0]):.2f} per SD [{lo:.2f}, {hi:.2f}], {int(g['event'].sum())} events", m.pvalues[0])
    g = mci.dropna(subset=COVARIATES)
    X = zscore(g[COVARIATES])
    m1 = cox(g, X.assign(stage=zscore(g["stage"])))
    out["stage -> dementia, beyond MMSE, ADAS13, CDR-SB, age, sex, APOE4"] = (
        len(g), f"HR {np.exp(m1.params[-1]):.2f} per SD", lr_test(m1, cox(g, X), 1)[1])

    long_ = clin[(clin["split"] == split) & clin["CDRSB"].notna()]
    long_ = long_[long_.groupby("id")["years"].transform("nunique") > 1]
    fit = lambda f: smf.mixedlm(f, long_, groups=long_["id"], re_formula="~years").fit(reml=False, method=["lbfgs", "powell"])
    sub_ = " + C(subtype1)" if Z > 1 else ""
    m0, m1 = fit("CDRSB ~ years + stage_sd" + sub_), fit("CDRSB ~ years * stage_sd" + sub_)
    ok = m0.converged and m1.converged
    out["stage -> faster CDR-SB decline"] = (long_["id"].nunique(), f"{m1.params['years:stage_sd']:+.2f} points/y per SD",
                                             lr_test(m1, m0, 1)[1] if ok else np.nan)
    if Z > 1:
        D = subtype_dummies(mci)
        x, p = lr_test(cox(mci, D.assign(stage=zscore(mci["stage"]))), cox(mci, zscore(mci[["stage"]])), D.shape[1])
        out["SUBTYPE -> dementia, beyond stage"] = (len(mci), f"chi2 = {x:.1f}, dof {D.shape[1]}", p)
        m2 = fit("CDRSB ~ years * stage_sd + years * C(subtype1)")
        dof = long_["subtype1"].nunique() - 1
        x, p = lr_test(m2, m1, dof)
        out["SUBTYPE -> CDR-SB decline, beyond stage"] = (long_["id"].nunique(), f"chi2 = {x:.1f}, dof {dof}",
                                                          p if ok and m2.converged else np.nan)
        same = lambda a, b: np.mean(a == b)
        out["SUBTYPE: first visit agrees with all visits"] = (
            len(d), f"{same(d['subtype1'], d['subtype']):.0%}", perm_p(same, d["subtype1"], d["subtype"]))
        groups_ = [g_["AGE"].dropna() for _, g_ in d.groupby("subtype")]
        h, p = kruskal(*groups_)
        out["age differs by SUBTYPE"] = (len(d), "medians " + ", ".join(f"{g_.median():.0f}" for g_ in groups_), p)
    return out


tests = {split: clinical_tests(split) for split in SPLITS}
clin_table = pd.DataFrame({(SPLIT_NAME[split], col): {k: v[i] for k, v in res.items()}
                           for split, res in tests.items() for i, col in enumerate(("n", "effect", "p"))}).reindex(list(tests["train"]))
with pd.option_context("display.max_colwidth", None):
    display(formatted(clin_table, {(SPLIT_NAME[split], c): f for split in tests
                                   for c, f in (("n", "{:.0f}"), ("effect", "{}"), ("p", "{:.2g}"))}))


def kaplan_meier(time, event):
    """Times and the share still free of dementia."""
    ts = np.unique(time[event == 1])
    surv = np.cumprod([1 - ((time == u) & (event == 1)).sum() / (time >= u).sum() for u in ts])
    return np.r_[0, ts, time.max()], np.r_[1, surv, surv[-1] if len(surv) else 1]


fig, axes = plt.subplots(len(SPLITS), 4, figsize=(19, 4.2 * len(SPLITS)))
for i, split in enumerate(SPLITS):
    d, res = person[person["split"] == split], tests[split]
    for ax, c in zip(axes[i], ("FDG", "CDRSB")):
        g = d[d[c].notna()]
        for k in range(Z):
            gk = g[g["subtype"] == k]
            ax.scatter(gk["stage"], gk[c], s=14, alpha=0.6, color=colors[k], label=f"subtype {k + 1}", linewidths=0)
        xs = np.array([g["stage"].min(), g["stage"].max()])
        ax.plot(xs, np.polyval(np.polyfit(g["stage"], g[c], 1), xs), color="k", lw=1.5)
        n_, eff, p = res[f"stage vs {MEASURES[c]}"]
        ax.set(title=f"{SPLIT_NAME[split]}: {MEASURES[c]}\\n{eff}, {p_text(p)} (n={n_})", xlabel="first-visit stage (years)",
               ylabel=MEASURES[c])
    g = d[(d["dx1"] == "MCI") & (d["time"] > 0) & (d["amyloid"] == ("A-" if split == "neg" else "A+"))]
    third = pd.qcut(g["stage"], 3, labels=False)
    for q_, (name, c_) in enumerate((("earliest third", "#9ecae1"), ("middle third", "#4292c6"), ("latest third", "#08306b"))):
        gq = g[third == q_]
        tm, sv_ = kaplan_meier(gq["time"].to_numpy(float), gq["event"].to_numpy(int))
        axes[i, 2].step(tm, 100 * sv_, where="post", color=c_, lw=2, label=f"{name} of stage (n={len(gq)})")
    n_, eff, p = res["stage -> dementia, MCI" + ("" if split == "neg" else ", A+ only")]
    axes[i, 2].set(title=f"{SPLIT_NAME[split]}: MCI to dementia" + (", A+ only" if split != "neg" else "") + f"\\n{eff.split(',')[0].split(' [')[0]}, {p_text(p)} (n={n_})",
                   xlabel="years since first visit", ylabel="% without dementia", ylim=(0, 102))
    axes[i, 2].legend(fontsize=8)
    ax = axes[i, 3]
    sns.boxplot(data=d, x="subtype", y="AGE", order=range(Z), hue="subtype", hue_order=range(Z), palette=colors, ax=ax,
                legend=False, fliersize=2, boxprops={"alpha": 0.6})
    ax.set_xticks(range(Z), [f"subtype {k + 1}" for k in range(Z)])
    ax.set(title=f"{SPLIT_NAME[split]}: age by subtype" + (f"\\nKruskal-Wallis {p_text(res['age differs by SUBTYPE'][2])}" if Z > 1 else ""),
           xlabel="", ylabel="age at baseline (years)")
for col in range(4):
    if col != 2:
        lo = min(ax.get_ylim()[0] for ax in axes[:, col]); hi = max(ax.get_ylim()[1] for ax in axes[:, col])
        for ax in axes[:, col]:
            ax.set_ylim(lo, hi)
axes[0, 0].legend(fontsize=8)
for ax in axes.ravel():
    ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
''')
    md("### Amyloid-negative people without impairment (CN and SMC)\n\n"
       "Kept apart from every group above. Same Pearson correlations: pTau against beta as in the pTau figure, the rest "
       "against first-visit stage. These people vary little in stage and severity, so a weak r says little here.")
    code('''
cu = person[person["split"] == "neg_cu"].join(base[base.split == "neg_cu"].set_index("id")["PTAU_bl_num"])
cu_rows = {}
for name, x, y in [("beta vs CSF pTau", "beta", "PTAU_bl_num")] + [(f"stage vs {v}", "stage", k) for k, v in MEASURES.items()]:
    g = cu[np.isfinite(cu[y])]
    r, p = pearsonr(g[x], g[y]) if len(g) > 2 and g[y].nunique() > 1 else (np.nan, np.nan)
    cu_rows[name] = {"n": len(g), "r": r, "p": p}
print(f"{SPLIT_NAME['neg_cu']}: {len(cu)} people")
display(formatted(pd.DataFrame(cu_rows).T, {"n": "{:.0f}", "r": "{:+.2f}", "p": "{:.2g}"}))
''')
    md("## Predicted age of onset (PAOS) and APOE4\n\n"
       "PAOS = age at the first visit - beta (beta = fitted disease time at the first visit, years), the age at which the "
       "model puts the start of the person's trajectory. Its zero point is the model's t = 0, so compare PAOS between "
       "people, not with a clinical onset age. APOE4 carriers are expected to have an earlier onset.\n\n"
       "One row per person, so there is nothing for a random effect to act on: the models are ordinary regressions. "
       "Ordinal logistic regression (proportional odds) of the number of APOE4 alleles (0 < 1 < 2) on PAOS; the odds "
       "ratio is per 10 years later onset (below 1 = later onset, fewer alleles). The interaction test compares "
       "`alleles ~ PAOS + subtype + PAOS x subtype` with the model without the interaction (likelihood ratio, Z - 1 "
       "degrees of freedom): does the PAOS-APOE4 link differ between subtypes? The linear model (alleles as a number, "
       "OLS) is the same test as a check. The first rows use age at the first visit in place of PAOS, to show what beta adds.")
    code('''
from scipy.stats import spearmanr
from statsmodels.miscmodels.ordinal_model import OrderedModel

pa = person.copy()
pa["PAOS"] = pa["AGE"] - pa["beta"]
pa = pa.dropna(subset=["PAOS", "APOE4", "subtype"])
pa["alleles"] = pa["APOE4"].round().astype(int)
pa["subtype"] = pa["subtype"].astype(int)
PA_GROUPS = {"train": ["train"], "val": ["val"], "train + val": ["train", "val"], "neg": ["neg"]}
PA_NAME = {**SPLIT_NAME, "train + val": "Train + validation"}


def ordinal(y, X):
    """Proportional-odds logit fit, or None if it fails (a subtype with one allele count, say)."""
    try:
        m = OrderedModel(np.asarray(y), np.asarray(X, float), distr="logit").fit(method="bfgs", maxiter=2000, disp=False)
        return m if np.isfinite(m.llf) else None
    except Exception:
        return None


def design(d, x, interaction):
    """Predictor (per 10 y, centred), subtype dummies and, if asked, their products. No intercept (OrderedModel has cuts)."""
    X = pd.DataFrame({"x": (d[x] - d[x].mean()) / 10.0}, index=d.index)
    dummies = pd.get_dummies(d["subtype"], prefix="s", drop_first=True, dtype=float)
    X = X.join(dummies)
    if interaction:
        for c in dummies:
            X["x:" + c] = X["x"] * X[c]
    return X


def link_tests(d, x):
    """{column: value} for predictor x: Spearman, ordinal OR and p, subtype x predictor interaction (ordinal and OLS)."""
    out = {"n": len(d), "n 0/1/2 alleles": "/".join(str(int((d["alleles"] == a).sum())) for a in (0, 1, 2))}
    out["Spearman rho"], out["p (Spearman)"] = spearmanr(d[x], d["alleles"])
    m = ordinal(d["alleles"], (d[[x]] - d[x].mean()) / 10.0)
    out["OR per 10 y"], out["p (ordinal)"] = (np.exp(m.params[0]), m.pvalues[0]) if m is not None else (np.nan, np.nan)
    k = d["subtype"].nunique()
    if k > 1:
        small, big = ordinal(d["alleles"], design(d, x, False)), ordinal(d["alleles"], design(d, x, True))
        out["interaction p (ordinal)"] = lr_test(big, small, k - 1)[1] if small is not None and big is not None else np.nan
        f_ = f"alleles ~ {x} * C(subtype)"
        ols_big, ols_small = smf.ols(f_, d).fit(), smf.ols(f_.replace("*", "+"), d).fit()
        out["interaction p (linear)"] = float(ols_big.compare_f_test(ols_small)[1])
    return out


rows, slope_rows = {}, {}
for name, splits in PA_GROUPS.items():
    d = pa[pa["split"].isin(splits)]
    for x in ("AGE", "PAOS"):
        rows[PA_NAME[name], "age at first visit" if x == "AGE" else "PAOS"] = link_tests(d, x)
    for k in sorted(d["subtype"].unique()):
        g = d[d["subtype"] == k]
        m = ordinal(g["alleles"], (g[["PAOS"]] - g["PAOS"].mean()) / 10.0) if g["alleles"].nunique() > 1 else None
        rho, p_rho = spearmanr(g["PAOS"], g["alleles"]) if len(g) > 2 else (np.nan, np.nan)
        slope_rows[PA_NAME[name], f"subtype {k + 1}"] = {
            "n": len(g), "n 0/1/2 alleles": "/".join(str(int((g["alleles"] == a).sum())) for a in (0, 1, 2)),
            "PAOS mean (y)": g["PAOS"].mean(), "Spearman rho": rho, "p (Spearman)": p_rho,
            "OR per 10 y": np.exp(m.params[0]) if m is not None else np.nan, "p (ordinal)": m.pvalues[0] if m is not None else np.nan}

pa_fmt = {"Spearman rho": "{:+.2f}", "OR per 10 y": "{:.2f}", "PAOS mean (y)": "{:.1f}",
          **{c: "{:.2g}" for c in ("p (Spearman)", "p (ordinal)", "interaction p (ordinal)", "interaction p (linear)")}}
paos_table = pd.DataFrame(rows).T
display(formatted(paos_table, {c: f for c, f in pa_fmt.items() if c in paos_table}))
print("Per subtype, PAOS only:")
paos_slopes = pd.DataFrame(slope_rows).T
display(formatted(paos_slopes, {c: f for c, f in pa_fmt.items() if c in paos_slopes}))

fig, axes = plt.subplots(1, 3, figsize=(18, 4.8), sharey=True)
jit = np.random.default_rng(0)
for ax, name in zip(axes, ("train", "val", "neg")):
    d = pa[pa["split"].isin(PA_GROUPS[name])]
    for k in sorted(d["subtype"].unique()):
        g = d[d["subtype"] == k]
        off = (k - (Z - 1) / 2) * 0.12
        ax.scatter(g["alleles"] + off + jit.uniform(-0.04, 0.04, len(g)), g["PAOS"], s=10, alpha=0.5, color=colors[k], linewidths=0)
        means = g.groupby("alleles")["PAOS"].mean()
        ax.plot(means.index + off, means.values, "-o", color=colors[k], lw=1.6, ms=5, label=f"subtype {k + 1}")
    ax.set(xticks=[0, 1, 2], xlabel="APOE4 alleles", title=f"{PA_NAME[name]} (n={len(d)})")
    ax.grid(True, axis="y", alpha=0.3)
axes[0].set_ylabel("PAOS = age at first visit - beta (y)")
axes[0].legend(fontsize=8)
plt.tight_layout()
plt.show()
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
        ami, ami_p = ami_test(d[col], d.subtype)
        print(f"{split:5s} {col:16s} n={len(d):3d}  AMI={ami:.4f} (perm p={ami_p:.3g})  {chi2_text(ct)}")
        heat(ct, f"{split}: {col} (counts)", axes[ax_i])
        if col == "genetic subgroup":
            pct = (100 * ct.div(ct.sum(axis=1).replace(0, np.nan), axis=0)).fillna(0)
            heat(pct, f"{split}: genetic subgroup (row %)", axes[3], pct=True)
    plt.tight_layout()
    plt.show()
''')
elif DS == "PPMI_POOLED":
    md("## NSD stage vs disease time (Kendall tau)\n\n"
       "Disease time = beta + follow-up. **Train:** the final visit and the NSD stage there. **Test** (\"val\") and "
       "**hyposmia** (held out, placed with the final model): the first visit. NSD-positive subjects only: `Not NSD` "
       "(prodromal subjects without synuclein pathology and SAA-negative PD) and missing stages are dropped. Stage "
       "coding: 1a / 1b = 1, 2a / 2b = 2, 3, 4+ (4 and above). Kendall tau-b on the ordinal stage. Rows by cohort "
       "show whether the trend holds within PD and within prodromal, not only between them.")
    code('''
from COMIND_transformer.experiment.diagnostics import held_out_scores
from COMIND_transformer.experiment.ppmi_pooled import nsd_stage

NSD_ORDER = ["Not NSD", "1", "2", "3", "4+"]


def nsd_code(v):
    n = nsd_stage(v)
    return np.nan if n is None else float(min(n, 4))


def nsd_label(n):
    return "Not NSD" if n == 0 else ("4+" if n >= 4 else str(int(n)))


def place_rows(patients, beta, subtype, split):
    rows = []
    for p, b, z in zip(patients, np.asarray(beta, float), np.asarray(subtype, int)):
        dt = np.asarray(p["dt"], float)
        for j in range(len(dt)):
            rows.append({"id": str(p["id"]), "split": split, "subtype": int(z), "beta": float(b),
                         "time": float(b) + dt[j], "dt": dt[j], "cohort": p["cohort"][j],
                         "subgroup": p["subgroup"][j], "NSD_STAGE": p["NSD_STAGE"][j], "HY": p["HY"][j]})
    return rows


def staging_visits(trial):
    """Visit rows for train, test and hyposmia; hyposmia placed with this trial's model."""
    hy = trial.data.extra_val.get("hyposmia", [])
    h = held_out_scores(trial.est, hy, trial.data.groups) if hy else {"beta": [], "subtype": []}
    rows = (place_rows(trial.data.x_train, trial.est.final_beta_, trial.est.final_assignments, "train")
            + place_rows(trial.data.x_val, trial.npz["val_beta"], trial.npz["val_subtype"], "val")
            + place_rows(hy, h["beta"], h["subtype"], "hyposmia"))
    v = pd.DataFrame(rows)
    v["NSD"] = [nsd_code(x) for x in v["NSD_STAGE"]]
    v.loc[v["NSD"] == 0, "NSD"] = np.nan    # Not NSD excluded from every NSD-vs-disease-time check
    v["HY_ord"] = pd.to_numeric(v["HY"], errors="coerce").clip(upper=4)
    return v.sort_values("time")


def stage_rows(v):
    """Train: final visit; test / hyposmia: first visit."""
    return pd.concat([v[v.split == "train"].groupby("id").tail(1),
                      v[v.split != "train"].groupby("id").head(1)])


def tau(d, col="NSD"):
    d = d.dropna(subset=[col])
    if len(d) < 3 or d[col].nunique() < 2:
        return np.nan, np.nan, len(d)
    r = kendalltau(d[col], d["time"])
    return r.correlation, r.pvalue, len(d)


VS = staging_visits(t)
SR = stage_rows(VS)
rows = []
for split in ("train", "val", "hyposmia"):
    for version, keep in (("NSD-positive", lambda d: d),):
        for cohort in ("all", "PD", "Prodromal"):
            for k in [None] + list(range(Z)):
                d = SR[SR.split == split]
                d = d if cohort == "all" else d[d.cohort == cohort]
                d = d if k is None else d[d.subtype == k]
                tk, pk, n = tau(keep(d))
                if n:
                    rows.append({"split": split, "version": version, "cohort": cohort,
                                 "subtype": "all" if k is None else k + 1, "n": n, "kendall tau": tk, "p": pk})
nsd_tau = pd.DataFrame(rows)
display(nsd_tau[nsd_tau.subtype == "all"].drop(columns="subtype").round(4))
''')
    md("NSD-positive stages with 2a and 2b kept apart (2a < 2b < 3 < 4 < 5, 6 merged into 5). Train: the last "
       "and the first visit that has a stage; test and hyposmia: the first staged visit. Kendall tau-b against "
       "disease time, with a subject-bootstrap 95% CI.")
    code('''
NSD_SPLIT = {"2a": 2.0, "2b": 2.5, "3": 3.0, "4": 4.0, "5": 5.0, "6": 5.0}
VS["NSD_split"] = [NSD_SPLIT.get(str(x).strip().lower(), np.nan) for x in VS["NSD_STAGE"]]
staged = VS.dropna(subset=["NSD_split"]).sort_values("dt")
boot_rng = np.random.default_rng(0)


def tau_ci(d, n_boot=1000):
    r = kendalltau(d.NSD_split, d.time)
    vals = []
    for _ in range(n_boot):
        b = d.iloc[boot_rng.integers(0, len(d), len(d))]
        if b.NSD_split.nunique() > 1:
            vals.append(kendalltau(b.NSD_split, b.time).correlation)
    return r.correlation, r.pvalue, np.percentile(vals, 2.5), np.percentile(vals, 97.5)


rows = []
for split, which in (("train", "last"), ("train", "first"), ("val", "first"), ("hyposmia", "first")):
    d = staged[staged.split == split].groupby("id")
    d = d.tail(1) if which == "last" else d.head(1)
    if len(d) > 2 and d.NSD_split.nunique() > 1:
        tk, pk, lo, hi = tau_ci(d)
        rows.append({"split": split, "visit": f"{which} staged", "n": len(d), "kendall tau": tk, "p": pk,
                     "95% CI": f"[{lo:.3f}, {hi:.3f}]"})
display(pd.DataFrame(rows).round(4))
''')
    code('''
fig, axes = plt.subplots(1, 3, figsize=(18, 4.6), sharey=True)
cohort_color = {"PD": "#C44E52", "Prodromal": "#4C72B0"}
for ax, split in zip(axes, ("train", "val", "hyposmia")):
    d = SR[(SR.split == split)].dropna(subset=["NSD"]).copy()
    d["cat"] = d.NSD.map(nsd_label)
    order_ = [c for c in NSD_ORDER if c in set(d.cat)]
    if len(d) > 1:
        sns.violinplot(data=d, x="cat", y="time", order=order_, ax=ax, cut=0, inner="box", color="0.88")
        for cohort, color in cohort_color.items():
            dc = d[d.cohort == cohort]
            xs = np.array([order_.index(c) for c in dc.cat]) + rng.uniform(-0.18, 0.18, len(dc))
            ax.scatter(xs, dc.time, s=10, alpha=0.6, color=color, label=f"{cohort} (n={len(dc)})", zorder=3)
    ta, pa, na = tau(d)
    ax.set(title=f"{split}: NSD-positive tau={ta:.3f} (p={pa:.2g}, n={na})",
           xlabel=f"NSD stage ({'final' if split == 'train' else 'first'} visit)", ylabel="disease time (years)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7)
plt.tight_layout()
plt.show()

display(nsd_tau[(nsd_tau.subtype != "all") & (nsd_tau.cohort == "all")].round(4))
''')
    md("### Every training visit\n\nAll train visits (not only the last), so each subject's later visits count too. "
       "Visits of one subject are not independent; the p-value is optimistic, the tau is descriptive. Also shown: "
       "within-subject agreement, the share of longitudinal subjects whose NSD stage rose between visits (disease "
       "time always rises with follow-up, so this is the share where stage and disease time move together).")
    code('''
tv = VS[(VS.split == "train")].dropna(subset=["NSD"])
for version, d in (("NSD-positive", tv),):
    tk, pk, n = tau(d)
    print(f"train, every visit, {version:12s}: tau={tk:.3f} (p={pk:.3g}, n visits={n}, "
          f"n subjects={d.id.nunique()})")
moves = []
for pid, g in tv.groupby("id"):
    if len(g) >= 2:
        g = g.sort_values("dt")
        moves.append(np.sign(g.NSD.iloc[-1] - g.NSD.iloc[0]))
moves = np.asarray(moves)
if len(moves):
    print(f"longitudinal train subjects with staged first and last visits: {len(moves)}; NSD stage rose "
          f"{np.mean(moves > 0):.1%}, same {np.mean(moves == 0):.1%}, fell {np.mean(moves < 0):.1%}")
''')
    md("### NSD tau across Z\n\nThe same Kendall tau for each Z's chosen trial (lowest search-fold CVIC), to see "
       "whether more subtypes help or hurt staging. Loads one trial per Z (~20 s each).")
    code('''
across = []
for z in zs:
    tz = R.load_trial(os.path.join(EXP_DIR, ARM, f"k{z}"), int(best[z]["trial"]))
    sz = stage_rows(staging_visits(tz))
    for split in ("train", "val", "hyposmia"):
        d = sz[sz.split == split]
        tp, pp_, np_ = tau(d)
        tpd, _, _ = tau(d[d.cohort == "PD"])
        across.append({"Z": z, "split": split, "tau NSD+": tp, "p NSD+": pp_, "n NSD+": np_, "tau NSD+ PD only": tpd})
across = pd.DataFrame(across)
display(across.round(4))

fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), sharey=True)
for ax, col in zip(axes, ("tau NSD+", "tau NSD+ PD only")):
    for split, m in (("train", "o-"), ("val", "s-"), ("hyposmia", "^-")):
        a = across[across.split == split]
        ax.plot(a.Z, a[col], m, label=split)
    ax.axhline(0, color="0.5", lw=0.8)
    ax.axvline(selection["selected_n_subtypes"], color="C3", ls="--", alpha=0.6)
    ax.set(xlabel="Z", ylabel="Kendall tau (NSD vs disease time)", title=col, xticks=zs)
    ax.grid(True, alpha=0.3)
axes[0].legend(fontsize=8)
plt.tight_layout()
plt.show()
''')
    md("## Hoehn & Yahr and cohort vs disease time\n\nH&Y keeps 0 (no signs, most prodromal subjects); 4 and 5 are "
       "merged into 4. Cohort: AUC = P(a PD subject's disease time > a prodromal subject's) at the same visits.")
    code('''
rows = []
for split in ("train", "val"):
    d = SR[SR.split == split]
    tk, pk, n = tau(d, "HY_ord")
    tpd, ppd, npd = tau(d[d.cohort == "PD"], "HY_ord")
    a, b = d.time[d.cohort == "PD"].to_numpy(), d.time[d.cohort == "Prodromal"].to_numpy()
    auc = (np.mean(a[:, None] > b[None, :]) + 0.5 * np.mean(a[:, None] == b[None, :])) if len(a) and len(b) else np.nan
    rows.append({"split": split, "H&Y tau": tk, "H&Y p": pk, "n": n, "H&Y tau PD only": tpd, "n PD": npd,
                 "PD vs prodromal AUC": auc})
display(pd.DataFrame(rows).round(4))

fig, axes = plt.subplots(1, 2, figsize=(12, 3.6), sharey=True)
for ax, split in zip(axes, ("train", "val")):
    d = SR[SR.split == split]
    for cohort, color in cohort_color.items():
        ax.hist(d.time[d.cohort == cohort], bins=25, alpha=0.55, color=color, density=True,
                label=f"{cohort} (n={int((d.cohort == cohort).sum())})")
    ax.set(title=f"{split}: disease time by cohort", xlabel="disease time (years)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
axes[0].set_ylabel("density")
plt.tight_layout()
plt.show()
''')
    md("## Subtype associations\n\nSubgroup (genetic / RBD / sporadic; only subgroups with n > 5 in the split), cohort, baseline NSD and TD / PIGD class "
       "(Stebbins ratio of TD_mean to PIGD_mean at the first visit) against subtype, for train and test. External "
       "checks only: none of these were used to fit or select.")
    code('''
def td_pigd(td, pigd):
    ratio = np.inf if pigd == 0 else td / pigd
    if td == 0 and pigd == 0:
        return "none"
    if ratio >= 1.5 or (td > 0 and pigd == 0):
        return "TD"
    if ratio <= 1.0 or (td == 0 and pigd > 0):
        return "PIGD"
    return "Indeterminate"


place = subjects.set_index(["split", "id"])
rows = []
for split, patients in (("train", t.data.x_train), ("val", t.data.x_val)):
    for p in patients:
        cog = np.asarray(p["cog"], float)          # raw MoCA, TD_mean, PIGD_mean per visit
        first = int(np.argmin(np.asarray(p["dt"], float)))
        n = nsd_code(p["NSD_STAGE"][first])
        rows.append({"split": split, "subtype": int(place.loc[(split, str(p["id"])), "subtype"]),
                     "subgroup": p["subgroup"][first], "cohort": p["cohort"][first],
                     "baseline NSD": np.nan if np.isnan(n) else nsd_label(n),
                     "TD/PIGD": td_pigd(cog[first, 1], cog[first, 2]) if np.isfinite(cog[first, 1:3]).all() else np.nan})
per = pd.DataFrame(rows)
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
    cols_ = ("subgroup", "cohort", "baseline NSD", "TD/PIGD")
    fig, axes = plt.subplots(1, len(cols_), figsize=(5.5 * len(cols_), 4.2))
    for ax, col in zip(axes, cols_):
        d = p.dropna(subset=[col])
        if col == "subgroup":    # only subgroups with more than 5 subjects in this split
            d = d[d[col].map(d[col].value_counts()) > 5]
        ct = pd.crosstab(d[col], d.subtype_name).reindex(columns=sub_names, fill_value=0)
        if col == "baseline NSD":
            ct = ct.reindex([c for c in NSD_ORDER if c in ct.index])
        ami, ami_p = ami_test(d[col], d.subtype)
        print(f"{split:5s} {col:13s} n={len(d):3d}  AMI={ami:.4f} (perm p={ami_p:.3g})  {chi2_text(ct)}")
        heat(ct, f"{split}: {col} (counts)", ax)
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
        ami, ami_p = ami_test(d[col], d.subtype)
        print(f"{split:5s} {col:8s} n={len(d):3d}  AMI={ami:.4f} (perm p={ami_p:.3g})  {chi2_text(ct)}")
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
   "colour scale, subcortical strip on the right). The still is also saved to `<experiment>/figures/`.")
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
''')


if COMPOSITE:   # brain maps need the 82 Desikan-Killiany regions
    cells = cells[:BRAIN0]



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
        "kernelspec": {"display_name": "Python (comind)", "language": "python", "name": "comind"},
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
