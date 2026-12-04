"""
Pooled PPMI loader (z-score input): PD and prodromal subjects together.

Inputs are the ``data_ppmi_{pd,prodro,hc}.csv`` files of one folder
(``data_csv`` in the config). Imaging is the 82 connectome ``*_Z_predict``
columns, flipped and masked at |z| > 5 (no shift). The HC file has no z-scores,
so healthy controls are used only as the clinical reference: MoCA, TD_mean and
PIGD_mean are centred on the HC first-visit mean (z = 0 is healthy, as for
imaging) and scaled by the training subjects' first-visit SD. The HC SD itself
is not usable: 84% / 95% of HC tremor / PIGD scores are 0, so HC-scaled PD
scores reach z ~ 36.

Split: the hyposmia prodromal subgroup is never fitted or tuned on; it is
scored as ``extra_val["hyposmia"]``. Everyone else (single-visit subjects too)
is split 80/20 into train / test, stratified on cohort x subgroup x baseline
NSD stage, and the CV folds inside train are stratified the same way. Rare
strata fall back to cohort x subgroup, then to the cohort alone.
"""
from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr
from sklearn.model_selection import train_test_split

from ..preprocessing import build_connectome, parse_data
from ..utils import fit_mixedlm_beta_from_clinical
from .adni import _cramers_v
from .data import Dataset, biomarker_groups, clinical_to_z, mask_and_flip, shift_beta

ID_COL, TIME_COL = "participant_id", "time"
FILES = {"PD": "data_ppmi_pd.csv", "Prodromal": "data_ppmi_prodro.csv"}
HC_FILE = "data_ppmi_hc.csv"
FEATURE_SUFFIX = "_Z_predict"
N_IMAGING = 82
CLINICAL_COLS = ["MoCA", "TD_mean", "PIGD_mean"]
COG_COLS = [f"{c}__raw" for c in CLINICAL_COLS]
CLINICAL_Z = {"MoCA": ("MoCA__raw", -1.0), "TD_mean": ("TD_mean__raw", 1.0),
              "PIGD_mean": ("PIGD_mean__raw", 1.0)}
# build_severity_index (MixedLM beta start) expects the old PPMI column names.
MIXEDLM_NAMES = {"MoCA": "MCATOT", "TD_mean": "TD_score", "PIGD_mean": "PIGD_score"}
METADATA = ("cohort", "subgroup", "NSD_STAGE", "HY")
HELD_OUT_SUBGROUP = "Hyposmia"
TEST_SIZE = 0.2
MIN_STRATUM = 5


def nsd_bin(v) -> str:
    """Baseline NSD stage for stratification: none (Not NSD / missing), 1-2, 3, 4+."""
    n = nsd_stage(v)
    if n is None or n == 0:
        return "none"
    return "1-2" if n <= 2 else ("3" if n == 3 else "4+")


def nsd_stage(v) -> Optional[int]:
    """Integer NSD stage ("1a"/"2b" -> 1/2); 0 for Not NSD; None when missing."""
    s = str(v).strip().lower()
    if s == "not nsd":
        return 0
    if s[:1].isdigit():
        return int(s[0])
    return None


def strata(cohort: Sequence[str], subgroup: Sequence[str], nsd: Sequence[str],
           min_count: int = MIN_STRATUM) -> np.ndarray:
    """cohort|subgroup|nsd, falling back to cohort|subgroup, then cohort, for strata under ``min_count``."""
    levels = [
        [f"{c}|{g}|{n}" for c, g, n in zip(cohort, subgroup, nsd)],
        [f"{c}|{g}" for c, g in zip(cohort, subgroup)],
        list(cohort),
    ]
    label = np.array(levels[0], dtype=object)
    for coarser in levels[1:]:
        names, counts = np.unique(label, return_counts=True)
        rare = np.isin(label, names[counts < min_count])
        label[rare] = np.asarray(coarser, dtype=object)[rare]
    return label.astype(str)


def _read(folder: str, name: str) -> pd.DataFrame:
    return pd.read_csv(os.path.join(folder, name), low_memory=False).replace([np.inf, -np.inf], np.nan)


def load(data_csv: str, connectome: str, *, t_max: float = 40.0, seed: int = 75) -> Dataset:
    img = list(pd.read_csv(connectome, index_col=0).index)
    if len(img) != N_IMAGING or any(not c.endswith(FEATURE_SUFFIX) for c in img):
        raise ValueError(f"connectome labels must be the {N_IMAGING} *{FEATURE_SUFFIX} columns")
    x_cols = img + CLINICAL_COLS
    frames = []
    for cohort, name in FILES.items():
        part = _read(data_csv, name)
        missing = [c for c in x_cols + ["subgroup", "NSD_STAGE", "HY"] if c not in part.columns]
        if missing:
            raise ValueError(f"{name} lacks columns {missing[:5]}")
        frames.append(part.assign(cohort=cohort))
    df = pd.concat(frames, ignore_index=True)
    df[ID_COL] = df[ID_COL].astype(str)
    if df.groupby(ID_COL)["cohort"].nunique().max() > 1:
        raise ValueError("a subject appears in both the PD and prodromal files")
    if df.duplicated([ID_COL, "session_id"]).any():
        raise ValueError("duplicate (subject, session) rows")

    for raw, col in zip(COG_COLS, CLINICAL_COLS):
        df[raw] = df[col].to_numpy(dtype=float)
    # time is months since baseline; it is missing for subjects with no baseline row. For a
    # subject with no time on any row, use months since their first visit_date (only dt
    # within a subject matters); rows missing time beside timed rows are dropped.
    no_time = df[TIME_COL].isna()
    untimed = df.groupby(ID_COL)[TIME_COL].transform(lambda s: s.isna().all())
    date = pd.to_datetime(df["visit_date"], errors="coerce")
    first = date.where(untimed).groupby(df[ID_COL]).transform("min")
    df.loc[untimed, TIME_COL] = ((date - first).dt.days / (365.25 / 12.0))[untimed]
    n_time_from_dates = int((untimed & df[TIME_COL].notna()).sum())
    n_time_dropped = int(df[TIME_COL].isna().sum())
    df = df.loc[df[TIME_COL].notna()].copy()
    df[TIME_COL] = df[TIME_COL].to_numpy(dtype=float) / 12.0  # months -> years
    df[img], n_masked = mask_and_flip(df[img].to_numpy(dtype=float))
    df = df.loc[df[img].notna().any(axis=1) & df[COG_COLS].notna().all(axis=1)].copy()

    base = df.sort_values([ID_COL, TIME_COL]).groupby(ID_COL, sort=True).first()
    held = base.index[base["subgroup"] == HELD_OUT_SUBGROUP].tolist()
    pool = base.loc[base["subgroup"] != HELD_OUT_SUBGROUP]
    nsd = [nsd_bin(v) for v in pool["NSD_STAGE"]]
    split_strata = strata(pool["cohort"], pool["subgroup"].astype(str), nsd)
    train_ids, test_ids = train_test_split(pool.index.to_numpy(), test_size=TEST_SIZE,
                                           stratify=split_strata, random_state=seed)
    train_ids, test_ids = sorted(map(str, train_ids)), sorted(map(str, test_ids))

    hc = _read(data_csv, HC_FILE).sort_values([ID_COL, TIME_COL]).groupby(ID_COL).first()
    centers = {c: float(pd.to_numeric(hc[c], errors="coerce").mean()) for c in CLINICAL_COLS}
    df, z_info = clinical_to_z(df, ID_COL, TIME_COL, CLINICAL_Z, train_ids, centers=centers)

    patients = parse_data(df, subj_id_col=ID_COL, time_col=TIME_COL, X_cols=x_cols,
                          clinical_cols=COG_COLS, metadata_cols=list(METADATA))
    by_id = {str(p["id"]): p for p in patients}
    x_train = [by_id[i] for i in train_ids]

    # MixedLM on the raw clinical scores of the training subjects.
    raw = df.loc[df[ID_COL].isin(set(train_ids)), [ID_COL, TIME_COL] + COG_COLS]
    raw.columns = ["subj_id", TIME_COL] + [MIXEDLM_NAMES[c] for c in CLINICAL_COLS]
    _, pid_to_beta, _ = fit_mixedlm_beta_from_clinical(
        df=raw, ids=raw["subj_id"].to_numpy(), dt=raw[TIME_COL].to_numpy(dtype=float), t_max=t_max,
        rng=np.random.default_rng(seed),
    )
    shift_beta({str(k): v for k, v in pid_to_beta.items()}, x_train, t_max)

    tr = pool.loc[train_ids]
    cv_strata = strata(tr["cohort"], tr["subgroup"].astype(str), [nsd_bin(v) for v in tr["NSD_STAGE"]])

    K, disconnected = build_connectome(connectome, x_cols, pad_missing=True)
    if set(disconnected) & set(img):
        raise ValueError("imaging columns missing from the connectome")

    def counts(ids: Sequence[str]) -> Dict[str, Any]:
        b = base.loc[list(ids)]
        n_vis = df.loc[df[ID_COL].isin(set(ids))].groupby(ID_COL).size()
        return {"n": len(ids), "n_longitudinal": int((n_vis >= 2).sum()),
                "by_cohort_subgroup": {f"{c}|{g}": int(n) for (c, g), n in
                                       b.groupby(["cohort", "subgroup"]).size().items()}}

    return Dataset(
        x_train=x_train, x_val=[by_id[i] for i in test_ids], K=K, x_cols=x_cols,
        groups=biomarker_groups(x_cols, CLINICAL_COLS),
        extra_val={"hyposmia": [by_id[str(i)] for i in sorted(map(str, held))]},
        cv_strata=cv_strata,
        info={"train": counts(train_ids), "test": counts(test_ids), "hyposmia": counts([str(i) for i in held]),
              "n_strata_split": int(len(set(split_strata))), "n_strata_cv": int(len(set(cv_strata))),
              "n_imaging_cells_masked": n_masked, "n_time_rows_from_visit_date": n_time_from_dates,
              "n_time_rows_dropped": n_time_dropped, "clinical_z": z_info},
    )


def _visit(p: Dict[str, Any], key: str, idx: int):
    arr = np.atleast_1d(np.asarray(p.get(key, []), dtype=object))
    return arr[idx] if len(arr) > idx else None


def _hy(v) -> Optional[float]:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if np.isfinite(x) else None


def staging(patients, betas, split: str) -> Dict[str, float]:
    """Disease time against NSD stage, H&Y and cohort.

    train: beta + last dt and the stage at the last visit; held-out: the first visit.
    ``nsd`` uses NSD-positive subjects only; ``nsd0`` also counts Not NSD as stage 0.
    ``cohort_auc``: P(a PD subject's disease time > a prodromal subject's).
    """
    pairs = {"nsd": ([], []), "nsd0": ([], []), "nhy": ([], [])}
    t_pd, t_pro = [], []
    for p, b in zip(patients, np.asarray(betas, float)):
        if not np.isfinite(b):
            continue
        dts = np.asarray(p["dt"], dtype=float)
        idx = int(np.argmax(dts)) if split == "train" else int(np.argmin(dts))
        t = dts[idx] + b
        stage = nsd_stage(_visit(p, "NSD_STAGE", idx))
        for name, y in (("nsd", stage if stage else None), ("nsd0", stage), ("nhy", _hy(_visit(p, "HY", idx)))):
            if y is not None:
                pairs[name][0].append(t)
                pairs[name][1].append(y)
        (t_pd if _visit(p, "cohort", 0) == "PD" else t_pro).append(t)
    out = {}
    for name, (x, y) in pairs.items():
        ok = len(x) >= 3 and len(set(y)) >= 2
        out[f"spearman_{name}_{split}"] = float(spearmanr(x, y)[0]) if ok else float("nan")
    out[f"cohort_auc_{split}"] = (float(mannwhitneyu(t_pd, t_pro).statistic / (len(t_pd) * len(t_pro)))
                                  if t_pd and t_pro else float("nan"))
    return out


def subtype_table(subtypes, patients, n_subtypes: int, key: str) -> Dict[str, Any]:
    """Subtype x ``key`` (first visit) counts and Cramer's V."""
    labels = [str(_visit(p, key, 0)) for p in patients]
    levels = sorted(set(labels))
    table = np.zeros((n_subtypes, len(levels)), dtype=int)
    for z, lab in zip(np.asarray(subtypes, int), labels):
        table[z, levels.index(lab)] += 1
    return {"levels": levels, "table": table.tolist(), "cramers_v": _cramers_v(table)}


def external_checks(est, data: Dataset, val_beta, val_subtypes) -> Dict[str, Any]:
    """Staging, cohort and subgroup agreement on train and test. Never used for selection."""
    z = int(est.n_subtypes)
    out: Dict[str, Any] = {**staging(data.x_train, est.final_beta_, "train"),
                           **staging(data.x_val, val_beta, "val")}
    for key, name in (("subgroup", "subgroup"), ("cohort", "cohort")):
        tr = subtype_table(est.final_assignments, data.x_train, z, key)
        va = subtype_table(val_subtypes, data.x_val, z, key)
        out.update({f"{name}_train": tr, f"{name}_val": va,
                    f"{name}_cramers_v_train": tr["cramers_v"], f"{name}_cramers_v_val": va["cramers_v"]})
    return out
