"""
ENIGMA-PD loader (z-score input), multi-site: PPMI, Singapore, Stanford, Oxford.

The data logic is ported from ``prepare_data_comind.py`` (our copy of Emile
Dangremont's ``prepare_data.py`` for DPMoSt, ``analysis_all/prepare_data.py``),
mask mode only:

- Each site is ``<data_dir>/analysis_<site>/data_<site>_pd.csv``.
- ``|z| > 5`` imaging cells and out-of-range clinical cells become NaN; the
  visit stays. Rows drop only when every biomarker is missing.
- QC: ``fail == True`` rows dropped, duplicate (subject, time) rows dropped.
- Clinical stays on the MRI row when ``|timedif_clinical| <= 3`` months;
  otherwise it becomes its own clinical-only visit at MRI time + timedif / 12.
- Signs: every biomarker is multiplied by -1 except names containing
  ``Ventricle``, ``TD`` or ``PIGD``, so cortical / subcortical z are atrophy
  positive, ventricles enlargement positive, MoCA arrives as -MoCA and TD / PIGD
  means are unchanged. Everything is "worse = positive"; do not call
  ``data.mask_and_flip`` on top of this.

Differences from ``prepare_data`` (this run breaks away from the DPMoSt split):

- **Split.** ``split="nsd"`` (default): the validation pool is every PPMI
  subject with an NSD label at their last labelled visit, ``Not NSD`` included
  (stratum 0; 2a / 2b -> 2). The pool is split 50 / 50 stratified on that stage
  (``split_seed``); strata with fewer than 2 subjects go to train. PPMI subjects
  with no NSD label and every other site are train. ``split="site"``: every
  subject of ``val_sites`` (default PPMI) is val, every other site is train.
  ``split="ppmi_strat"``: PPMI PD + prodromal (sites ``ppmi_pd`` / ``ppmi_prodromal``,
  ``analysis_ppmi/data_ppmi_{pd,prodro}.csv``) split 50 / 50 stratified on the final NSD
  stage (2a / 2b apart, 4+ merged) x subgroup; ``train_subgroups`` (Hyposmia), PPMI
  without an NSD label, strata of 1 and the other sites are train (``ppmi_strat_split``).
- PPMI's genetic ``subgroup`` (Sporadic PD / GBA / LRRK2 / PRKN) is carried as
  metadata ``GENETIC`` (missing at the other sites); never a model input.
- ``time`` is years since each subject's first visit (clinical-only visits can
  precede the first MRI, and Oxford times can be negative).
- No lobe averaging, no crossval split, no drop mode.

What the loader adds (as in ``ppmi.py``): string IDs (site-prefixed only if
they collide across sites), clinical z-scores against the training subjects'
first visits, ventricles kept as disconnected nodes in K, and a seeded random
beta start, uniform(0, t_max / 2), on the training subjects.
"""
from __future__ import annotations

import os
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.model_selection import train_test_split

from ..preprocessing import build_connectome, parse_data
from .adni import _cramers_v
from .data import Z_OUTLIER_SD, Dataset, biomarker_groups, clinical_to_z

ID_COL, TIME_COL = "subj_id", "time"
SUFFIX = "_Z_predict"
SITES = ("ppmi", "singapore", "stanford", "oxford")
NSD_SITE = "ppmi"
# Sites whose file is not analysis_<site>/data_<site>_pd.csv. "ppmi" (PD only) stays for older experiments.
SITE_FILES = {"ppmi_pd": os.path.join("analysis_ppmi", "data_ppmi_pd.csv"),
              "ppmi_prodromal": os.path.join("analysis_ppmi", "data_ppmi_prodro.csv"),
              "stellenbosch": os.path.join("analysis_stellenbosch", "data_Stellenbosch_pd.csv")}
# Columns a site's CSV does not have. No timedif_clinical: the scores are kept on their MRI visit, as for rows
# with a missing timedif at the other sites. No session_id: cross-sectional, one session per subject.
SITE_LACKS = {"christchurch": ("timedif_clinical",), "graz": ("timedif_clinical",), "stellenbosch": ("session_id",)}
PPMI_SITES = ("ppmi", "ppmi_pd", "ppmi_prodromal")
CLINICAL_TIMEDIF_MONTHS = 3.0
CLINICAL_RANGES = {"MoCA": (0.0, 30.0), "TD_mean": (0.0, 4.0), "PIGD_mean": (0.0, 4.0)}
CLINICAL_COLS = ["MoCA", "TD_mean", "PIGD_mean"]
RAW_COLS = [f"{c}__raw" for c in CLINICAL_COLS]
CLINICAL_Z = {"MoCA": ("MoCA__raw", -1.0), "TD_mean": ("TD_mean__raw", 1.0),
              "PIGD_mean": ("PIGD_mean__raw", 1.0)}
METADATA_COLS = ["SITE", "Sex", "Age", "NSD_STAGE", "HY", "Classification", "UPDRSIII", "GENETIC"] + RAW_COLS
BASE_COLS = ["participant_id", "session_id", "time", "timedif_clinical", "fail",
             "Sex", "Age", "NSD_STAGE", "HY", "Classification", "UPDRSIII", "GENETIC"]
OPTIONAL_COLS = ("NSD_STAGE", "GENETIC")   # PPMI only
GENETIC_SRC = "subgroup"
# Signed months, MRI date minus assessment date (DPMoSt curation). Singapore and Stanford have one per score and
# only an absolute value in timedif_clinical; the other sites have timedif_clinical alone, signed.
SCORE_GAPS = {"_gap_moca": ("timedif_moca", ["MoCA"]), "_gap_motor": ("timedif_updrs", ["TD_mean", "PIGD_mean"])}

CORTICAL = ["superiorfrontal", "rostralmiddlefrontal", "caudalmiddlefrontal", "parsopercularis",
            "parstriangularis", "parsorbitalis", "lateralorbitofrontal", "medialorbitofrontal",
            "precentral", "paracentral", "frontalpole", "superiorparietal", "inferiorparietal",
            "supramarginal", "postcentral", "precuneus", "superiortemporal", "middletemporal",
            "inferiortemporal", "bankssts", "fusiform", "transversetemporal", "entorhinal",
            "temporalpole", "parahippocampal", "lateraloccipital", "lingual", "cuneus",
            "pericalcarine", "rostralanteriorcingulate", "caudalanteriorcingulate",
            "posteriorcingulate", "isthmuscingulate", "insula"]
SUBCORTICAL = ["Putamen", "Amygdala", "Caudate", "Pallidum", "Hippocampus", "Accumbens-area",
               "Thalamus-Proper"]
CONNECTED_IMAGING = ([f"{s}_{r}{SUFFIX}" for s in ("L", "R") for r in CORTICAL]
                     + [f"{s}-{r}{SUFFIX}" for r in SUBCORTICAL for s in ("Left", "Right")])
VENTRICLES = [f"{s}-Lateral-Ventricle{SUFFIX}" for s in ("Left", "Right")]
IMAGING = CONNECTED_IMAGING + VENTRICLES
X_COLS = IMAGING + CLINICAL_COLS

# 14 bilateral composites (SuStaIn-style, Shawa et al. 2025), from scripts/build_enigma_composites.py:
# area-weighted lobe means of the regional z, then L / R averaged. Not re-standardised against controls.
COMPOSITE_CONNECTED = [f"{k}_comp" for k in ("frontal", "parietal", "temporal", "occipital", "cingulate",
                                              "insula", "putamen", "caudate", "thalamus", "pallidum",
                                              "hippocampus", "amygdala", "accumbens")]
COMPOSITE_VENTRICLES = ["lateral-ventricle_comp"]


class Schema:
    """Which columns are the model's biomarkers: imaging (connected + ventricles) and clinical."""

    def __init__(self, connected: Sequence[str], ventricles: Sequence[str], clinical: Sequence[str]):
        self.connected, self.ventricles, self.clinical = list(connected), list(ventricles), list(clinical)
        self.imaging = self.connected + self.ventricles
        self.x_cols = self.imaging + self.clinical


REGIONAL = Schema(CONNECTED_IMAGING, VENTRICLES, CLINICAL_COLS)


def schema_for(biomarkers: str = "regional", include_clinical: bool = True) -> Schema:
    if biomarkers == "regional":
        conn, vent = CONNECTED_IMAGING, VENTRICLES
    elif biomarkers == "composite":
        conn, vent = COMPOSITE_CONNECTED, COMPOSITE_VENTRICLES
    else:
        raise ValueError(f"biomarkers must be 'regional' or 'composite', got {biomarkers!r}")
    return Schema(conn, vent, CLINICAL_COLS if include_clinical else [])


# ---------------------------------------------------------------- prepare_data port
def parse_nsd_stage(val) -> Optional[int]:
    """NSD stratum: 0 = Not NSD, 1a / 1b -> 1, 2a / 2b -> 2, integers as they are; None = missing."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return None
    s = str(val).strip().lower()
    if s in ("nan", "", "none"):
        return None
    if s == "not nsd":
        return 0
    if s in ("1a", "1b"):
        return 1
    if s in ("2a", "2b"):
        return 2
    try:
        n = int(float(s))
    except ValueError:
        return None
    return n if n >= 0 else None


def select_state(d: pd.DataFrame, state: str) -> pd.DataFrame:
    """MDS-UPDRS-III derived columns for "ON", "OFF" or "either" (OFF, else ON)."""
    d = d.copy()
    for col in ("PIGD_mean", "TD_mean", "Classification", "UPDRSIII"):
        on, off = d.get(f"{col}_ON"), d.get(f"{col}_OFF")
        if state == "ON":
            d[col] = on if on is not None else np.nan
        elif state == "OFF":
            d[col] = off if off is not None else np.nan
        elif state == "either":
            if col not in d.columns:
                d[col] = off.fillna(on) if off is not None and on is not None else (off if off is not None else on)
        else:
            raise ValueError(f"state must be ON, OFF or either, got {state!r}")
    return d


def mask_outliers(d: pd.DataFrame, schema: Schema = REGIONAL) -> tuple:
    """|z| > 5 imaging and out-of-range clinical cells -> NaN. Returns (df, n_img, n_clin)."""
    d = d.copy()
    img = d[schema.imaging].apply(pd.to_numeric, errors="coerce")
    bad = img.abs() > Z_OUTLIER_SD
    d[schema.imaging] = img.mask(bad)
    n_clin = 0
    for col, (lo, hi) in CLINICAL_RANGES.items():
        v = pd.to_numeric(d[col], errors="coerce")
        b = (v < lo) | (v > hi)
        n_clin += int(b.sum())
        d[col] = v.mask(b)
    return d, int(bad.to_numpy().sum()), n_clin


def coalesce_same_time(df: pd.DataFrame) -> pd.DataFrame:
    """Merge rows that share (subject, time), keeping the first non-null value per column."""
    keys = [ID_COL, TIME_COL]
    if not df.duplicated(subset=keys).any():
        return df
    df = df.sort_values(keys, kind="mergesort")
    return df.groupby(keys, as_index=False, sort=False).first()


def emit_unpaired_clinical(df: pd.DataFrame, thresh_months: float = CLINICAL_TIMEDIF_MONTHS,
                           schema: Schema = REGIONAL) -> tuple:
    """Clinical farther than ``thresh_months`` from its MRI becomes a clinical-only visit."""
    df = df.copy()
    timedif = df["timedif_clinical"].to_numpy(dtype=float)
    far = np.isfinite(timedif) & (np.abs(timedif) > thresh_months)
    split = far & df[CLINICAL_COLS].notna().any(axis=1).to_numpy()
    clin = df.loc[split].copy()
    clin[TIME_COL] = clin[TIME_COL].to_numpy(dtype=float) + clin["timedif_clinical"].to_numpy(dtype=float) / 12.0
    clin["timedif_clinical"] = 0.0
    clin[schema.imaging] = np.nan
    clin["session_id"] = clin["session_id"].astype(str) + "_clin"
    df.loc[far, CLINICAL_COLS] = np.nan
    out = coalesce_same_time(pd.concat([df, clin], ignore_index=True)) if len(clin) else df
    return out.reset_index(drop=True), int(far.sum()), int(len(clin))


def place_clinical_by_date(df: pd.DataFrame, thresh_months: float = CLINICAL_TIMEDIF_MONTHS,
                           schema: Schema = REGIONAL) -> tuple:
    """As ``emit_unpaired_clinical``, but each score goes to its own assessment date, MRI time - gap.

    MoCA and TD / PIGD are handled separately. An assessment matched to several MRIs is used once. A score
    with an unknown gap stays on its MRI visit.
    """
    df = df.copy().reset_index(drop=True)
    far_any, new = np.zeros(len(df), dtype=bool), []
    for gap_col, (_, scores) in SCORE_GAPS.items():
        gap = pd.to_numeric(df[gap_col], errors="coerce").to_numpy(dtype=float)
        has = df[scores].notna().any(axis=1).to_numpy()
        far = has & (np.abs(gap) > thresh_months)
        when = (df[TIME_COL].to_numpy(dtype=float) - gap / 12.0).round(4)
        paired = set(zip(df[ID_COL][has & (np.abs(gap) <= thresh_months)], when[has & (np.abs(gap) <= thresh_months)]))
        clin = df.loc[far].copy()
        clin[TIME_COL] = when[far]
        clin = clin[[k not in paired for k in zip(clin[ID_COL], clin[TIME_COL])]]
        clin = clin.drop_duplicates(subset=[ID_COL, TIME_COL])
        clin[schema.imaging + [c for c in CLINICAL_COLS if c not in scores]] = np.nan
        clin["session_id"] = clin["session_id"].astype(str) + "_clin"
        clin["timedif_clinical"] = 0.0
        df.loc[far, scores] = np.nan
        far_any |= far
        new.append(clin)
    clin = coalesce_same_time(pd.concat(new, ignore_index=True))
    out = coalesce_same_time(pd.concat([df, clin], ignore_index=True)) if len(clin) else df
    return out.reset_index(drop=True), int(far_any.sum()), int(len(clin))


def _merge_composites(d: pd.DataFrame, composite_dir: str, site: str, schema: Schema) -> pd.DataFrame:
    """Add the composite columns from ``<composite_dir>/data_<site>_z.csv`` on (participant_id, session_id)."""
    path = os.path.join(composite_dir, f"data_{site}_z.csv")
    c = pd.read_csv(path, low_memory=False, usecols=["participant_id", "session_id", "time"] + schema.imaging)
    c["participant_id"] = c["participant_id"].astype(str).str.strip()
    c["session_id"] = c["session_id"].astype(str)
    c = c.drop_duplicates(subset=["participant_id", "session_id"])
    out = d.drop(columns=[x for x in schema.imaging if x in d.columns]).merge(
        c.rename(columns={"time": "_time_comp"}), on=["participant_id", "session_id"], how="left",
        validate="many_to_one")
    t0, t1 = pd.to_numeric(out["time"], errors="coerce"), pd.to_numeric(out["_time_comp"], errors="coerce")
    both = t0.notna() & t1.notna()
    if not np.allclose(t0[both], t1[both]):
        raise ValueError(f"{path}: visit times disagree with the site CSV; rebuild the composites")
    return out.drop(columns="_time_comp")


def _read_csv(path: str, site: str, state: str, schema: Schema = REGIONAL,
              composite_dir: Optional[str] = None) -> tuple:
    """One DPMoSt site CSV: state columns, GENETIC, outlier masking. Returns (df, n_img, n_clin)."""
    d = select_state(pd.read_csv(path, low_memory=False), state).assign(SITE=site)
    if GENETIC_SRC in d.columns:
        d["GENETIC"] = d[GENETIC_SRC]
    for col in SITE_LACKS.get(site, ()):
        if col not in d.columns:
            d[col] = "1" if col == "session_id" else np.nan
    for gap_col, (src, _) in SCORE_GAPS.items():
        d[gap_col] = d[src] if src in d.columns else d["timedif_clinical"]
    d["participant_id"] = d["participant_id"].astype(str).str.strip()
    d["session_id"] = d["session_id"].astype(str)
    if composite_dir is not None:
        d = _merge_composites(d, composite_dir, site, schema)
    cols = BASE_COLS + schema.imaging + CLINICAL_COLS
    missing = [c for c in cols if c not in d.columns and c not in OPTIONAL_COLS]
    if missing:
        raise ValueError(f"{path}: missing columns {missing[:10]}")
    d, n_img, n_clin = mask_outliers(d, schema)
    hy = pd.to_numeric(d["HY"], errors="coerce")
    d["HY"] = hy.where(hy.between(0, 5))   # e.g. -9 = missing (metadata only, not a biomarker)
    return d.reindex(columns=["SITE"] + cols + list(SCORE_GAPS)), n_img, n_clin


def _clean_visits(df: pd.DataFrame, meta: Dict[str, Any], schema: Schema = REGIONAL,
                  clinical_timing: str = "added") -> pd.DataFrame:
    """QC, years, dedup, clinical-only visits and sign flip (worse = positive)."""
    n0 = len(df)
    df = df[df["fail"] == False].copy()  # noqa: E712  (same test as prepare_data)
    df[TIME_COL] = pd.to_numeric(df[TIME_COL], errors="coerce").astype(float) / 12.0
    df["timedif_clinical"] = pd.to_numeric(df["timedif_clinical"], errors="coerce").astype(float)
    df = df.drop_duplicates(subset=[ID_COL, TIME_COL]).dropna(subset=[ID_COL, TIME_COL])
    df = df.dropna(subset=schema.x_cols, how="all").reset_index(drop=True)
    meta["n_rows_dropped_qc_dup_empty"] = int(n0 - len(df))

    if clinical_timing not in ("added", "by_date"):
        raise ValueError(f"clinical_timing must be 'added' or 'by_date', got {clinical_timing!r}")
    place = place_clinical_by_date if clinical_timing == "by_date" else emit_unpaired_clinical
    df, n_far, n_clin_only = place(df, schema=schema)
    df = df.dropna(subset=schema.x_cols, how="all").reset_index(drop=True)
    meta["n_mri_visits_unpaired_from_clinical"] = n_far
    meta["n_clinical_only_visits_added"] = n_clin_only

    # MoCA is flipped even when it is not a biomarker: MoCA__raw is recovered as -MoCA.
    flip = [b for b in schema.imaging + CLINICAL_COLS
            if "ventricle" not in b.lower() and not any(x in b for x in ("TD", "PIGD"))]
    df[flip] = -df[flip].astype(float)
    return df


def read_sites(data_dir: str, sites: Sequence[str], state: str, schema: Schema = REGIONAL,
               composite_dir: Optional[str] = None, clinical_timing: str = "added") -> tuple:
    """Concatenated, masked, paired, sign-flipped visits of all sites, plus aggregate meta."""
    meta: Dict[str, Any] = {"sites": list(sites), "state": state, "n_imaging_cells_masked": 0,
                            "n_clinical_cells_masked": 0, "raw_rows": {}}
    frames = []
    for site in sites:
        path = os.path.join(data_dir, SITE_FILES.get(site, os.path.join(f"analysis_{site}", f"data_{site}_pd.csv")))
        d, n_img, n_clin = _read_csv(path, site, state, schema, composite_dir)
        meta["n_imaging_cells_masked"] += n_img
        meta["n_clinical_cells_masked"] += n_clin
        meta["raw_rows"][site] = int(len(d))
        frames.append(d)
    df = pd.concat(frames, ignore_index=True).rename(columns={"participant_id": ID_COL})

    # Site-prefix the IDs only if the same ID appears at two sites.
    owners = df.groupby(ID_COL)["SITE"].nunique()
    meta["ids_site_prefixed"] = bool((owners > 1).any())
    if meta["ids_site_prefixed"]:
        df[ID_COL] = df["SITE"] + ":" + df[ID_COL]
    return _clean_visits(df, meta, schema, clinical_timing), meta


def nsd_split(df: pd.DataFrame, seed: int) -> tuple:
    """Val = a stage-stratified half of the PPMI subjects with any NSD label; the rest train."""
    ids = df[ID_COL].unique()
    ppmi = df[df["SITE"] == NSD_SITE].sort_values(TIME_COL)
    stage = {pid: parse_nsd_stage(v) for pid, v in
             ppmi.dropna(subset=["NSD_STAGE"]).groupby(ID_COL)["NSD_STAGE"].last().items()}
    stage = {pid: s for pid, s in stage.items() if s is not None}
    counts = Counter(stage.values())
    pool = sorted(pid for pid, s in stage.items() if counts[s] >= 2)
    if len(pool) < 2:
        raise ValueError("fewer than 2 PPMI subjects with an NSD label: no validation set")
    _, val = train_test_split(pool, test_size=0.5, stratify=[stage[p] for p in pool], random_state=seed)
    val_set = set(val)
    train_ids = sorted(str(i) for i in ids if i not in val_set)
    val_ids = sorted(str(i) for i in val_set)
    by_stage = {str(s): {"total": n, "val": sum(1 for p in val_set if stage[p] == s)}
                for s, n in sorted(counts.items())}
    info = {"nsd_strata (0 = Not NSD)": by_stage,
            "n_ppmi_no_nsd_label": int(ppmi[ID_COL].nunique() - len(stage)),
            "nsd_strata_folded_into_train": sorted(int(s) for s, n in counts.items() if n < 2)}
    return train_ids, val_ids, info


def nsd_stratum(val) -> Optional[str]:
    """NSD stage for stratifying: "Not NSD", "1" (1a / 1b), "2a", "2b", "3", "4+" (4 / 5 / 6); None = missing."""
    s = str(val).strip().lower()
    if s in ("2a", "2b"):
        return s
    n = parse_nsd_stage(val)
    return None if n is None else ("Not NSD" if n == 0 else ("4+" if n >= 4 else str(n)))


def ppmi_strat_split(df: pd.DataFrame, seed: int, train_subgroups: Sequence[str] = ("Hyposmia",),
                     extra_val_sites: Sequence[str] = ()) -> tuple:
    """PPMI (PD + prodromal) split 50 / 50, stratified on final NSD stage x subgroup; the rest train.

    Stratum = (last labelled NSD stage, 2a / 2b apart, 4+ merged) x ``GENETIC`` subgroup. Train only:
    PPMI subjects without an NSD label, subgroups in ``train_subgroups`` (Hyposmia is a symptom, not a
    genetic group), strata with fewer than 2 subjects, and every non-PPMI site not in ``extra_val_sites``.
    Every subject of ``extra_val_sites`` goes to val; the PPMI halves do not depend on it.
    """
    extra = [str(v) for v in extra_val_sites]
    unknown = sorted(set(extra) - set(df["SITE"]))
    if unknown or set(extra) & set(PPMI_SITES):
        raise ValueError(f"extra_val_sites must be loaded non-PPMI sites, got {extra}")
    ids = df[ID_COL].unique()
    ppmi = df[df["SITE"].isin(PPMI_SITES)].sort_values(TIME_COL)
    stage = {pid: nsd_stratum(v) for pid, v in
             ppmi.dropna(subset=["NSD_STAGE"]).groupby(ID_COL)["NSD_STAGE"].last().items()}
    stage = {pid: s for pid, s in stage.items() if s is not None}

    def first_sub(g):
        v = g.dropna().astype(str).str.strip()
        v = v[(v != "") & (v.str.lower() != "nan")]
        return v.iloc[0] if len(v) else "unknown"

    sub = ppmi.groupby(ID_COL)["GENETIC"].agg(first_sub).to_dict()
    held = set(map(str, train_subgroups))
    strata = {pid: f"{st} | {sub.get(pid, 'unknown')}" for pid, st in stage.items()
              if sub.get(pid, "unknown") not in held}
    counts = Counter(strata.values())
    pool = sorted(pid for pid, s in strata.items() if counts[s] >= 2)
    if len(pool) < 2:
        raise ValueError("fewer than 2 PPMI subjects in splittable strata: no validation set")
    _, val = train_test_split(pool, test_size=0.5, stratify=[strata[p] for p in pool], random_state=seed)
    val_set = set(val) | set(df.loc[df["SITE"].isin(extra), ID_COL])
    train_ids = sorted(str(i) for i in ids if i not in val_set)
    val_ids = sorted(str(i) for i in val_set)
    by_stratum = {s: {"total": n, "val": sum(1 for p in val if strata[p] == s)} for s, n in sorted(counts.items())}
    n_ppmi = ppmi[ID_COL].nunique()
    info = {"split": "ppmi_strat", "strata (NSD | subgroup)": by_stratum,
            "train_only_subgroups": sorted(held),
            "n_ppmi_train_only_subgroup": int(sum(1 for pid in stage if sub.get(pid, "unknown") in held)),
            "n_ppmi_no_nsd_label": int(n_ppmi - len(stage)),
            "strata_folded_into_train": sorted(s for s, n in counts.items() if n < 2),
            "val_by_site": {str(k): int(v) for k, v in
                            df[df[ID_COL].isin(val_set)].groupby("SITE")[ID_COL].nunique().items()}}
    return train_ids, val_ids, info


def site_split(df: pd.DataFrame, val_sites: Sequence[str]) -> tuple:
    """Val = every subject of ``val_sites``; train = every other site."""
    val_sites = [str(v) for v in val_sites]
    unknown = sorted(set(val_sites) - set(df["SITE"]))
    if unknown:
        raise ValueError(f"val_sites {unknown} not among the loaded sites")
    is_val = df.groupby(ID_COL)["SITE"].first().isin(val_sites)
    train_ids = sorted(str(i) for i in is_val.index[~is_val])
    val_ids = sorted(str(i) for i in is_val.index[is_val])
    if not train_ids or not val_ids:
        raise ValueError("site split leaves train or val empty")
    return train_ids, val_ids, {"split": "site", "val_sites": val_sites}


# ---------------------------------------------------------------- loader
def load(data_csv: str, connectome: str, *, t_max: float = 40.0, seed: int = 75,
         sites: Sequence[str] = SITES, state: str = "either", split_seed: int = 75,
         missing: str = "mask", split: str = "nsd", val_sites: Sequence[str] = (NSD_SITE,),
         train_subgroups: Sequence[str] = ("Hyposmia",), extra_val_sites: Sequence[str] = (),
         exclude_subgroups: Sequence[str] = (), biomarkers: str = "regional",
         include_clinical: bool = True, composite_dir: Optional[str] = None,
         clinical_timing: str = "added") -> Dataset:
    """``data_csv`` is the DPMoSt base directory holding the ``analysis_<site>/`` folders.

    ``exclude_subgroups``: subjects with any visit in one of these ``subgroup`` labels (e.g. Hyposmia) are
    dropped before anything else (split, clinical z reference, fit): they are in neither train nor val.

    ``extra_val_sites``: with ``split="ppmi_strat"``, sites that go to val in full, next to the PPMI half.

    ``clinical_timing``: where scores > 3 months from their MRI go. "by_date" = the assessment date (MRI time
    - gap). "added" = MRI time + gap, the wrong side of the MRI; kept as the default only so that runs up to
    2026-11-24 can be rebuilt as they were fitted.

    ``biomarkers="composite"``: the 14 bilateral composites (``COMPOSITE_*``) instead of the 84 regions,
    read from ``composite_dir`` (default ``<parent of data_csv>/enigma_pd_composite``, built by
    ``scripts/build_enigma_composites.py``). ``include_clinical=False`` leaves MoCA / TD / PIGD out of the
    biomarkers (clinical-only visits are then dropped; the raw scores stay as metadata).
    """
    if missing != "mask":
        raise ValueError("enigma_pd supports missing='mask' only")
    if not os.path.isdir(data_csv):
        raise ValueError(f"enigma_pd: data_csv must be the DPMoSt base directory, got {data_csv!r}")
    schema = schema_for(biomarkers, include_clinical)
    if biomarkers == "composite" and composite_dir is None:
        composite_dir = os.path.join(os.path.dirname(os.path.normpath(data_csv)), "enigma_pd_composite")
    k_labels = list(pd.read_csv(connectome, index_col=0).index)
    if sorted(k_labels) != sorted(schema.connected):
        raise ValueError(f"connectome labels must be the {len(schema.connected)} {biomarkers} imaging nodes")

    df, meta = read_sites(data_csv, sites, state, schema, composite_dir if biomarkers == "composite" else None,
                          clinical_timing)
    if clinical_timing != "added":
        meta["clinical_timing"] = clinical_timing
    meta["biomarkers"] = biomarkers
    meta["include_clinical"] = bool(include_clinical)
    if exclude_subgroups:
        drop = set(map(str, exclude_subgroups))
        bad = set(df.loc[df["GENETIC"].astype(str).str.strip().isin(drop), ID_COL])
        meta["excluded_subgroups"] = sorted(drop)
        meta["n_subjects_excluded_by_subgroup"] = int(len(bad))
        df = df[~df[ID_COL].isin(bad)].reset_index(drop=True)
    df[TIME_COL] = df[TIME_COL] - df.groupby(ID_COL)[TIME_COL].transform("min")
    df = df.sort_values([ID_COL, TIME_COL]).reset_index(drop=True)
    df["MoCA__raw"] = -df["MoCA"]
    df["TD_mean__raw"] = df["TD_mean"]
    df["PIGD_mean__raw"] = df["PIGD_mean"]

    if extra_val_sites and split != "ppmi_strat":
        raise ValueError("extra_val_sites needs split='ppmi_strat'")
    if split == "nsd":
        train_ids, val_ids, split_info = nsd_split(df, split_seed)
        split_info["split"] = "nsd"
    elif split == "site":
        train_ids, val_ids, split_info = site_split(df, val_sites)
    elif split == "ppmi_strat":
        train_ids, val_ids, split_info = ppmi_strat_split(df, split_seed, train_subgroups, extra_val_sites)
    else:
        raise ValueError(f"split must be 'nsd', 'site' or 'ppmi_strat', got {split!r}")
    df, z_info = clinical_to_z(df, ID_COL, TIME_COL, CLINICAL_Z, train_ids)

    patients = parse_data(df, subj_id_col=ID_COL, time_col=TIME_COL, X_cols=schema.x_cols,
                          clinical_cols=[], metadata_cols=METADATA_COLS)
    by_id = {str(p["id"]): p for p in patients}
    x_train = [by_id[i] for i in train_ids]

    # Random beta start, as the October ENIGMA-PD driver: on this cohort the MixedLM start
    # (severity slope ~0.02 SD / year) spread betas over +-60 years and put 85% at t_max.
    rng = np.random.default_rng(seed)
    for p in x_train:
        p["initial_beta"] = float(rng.uniform(0.0, t_max / 2.0))

    K, disconnected = build_connectome(connectome, schema.x_cols, pad_missing=True)
    if sorted(disconnected) != sorted(schema.ventricles + schema.clinical):
        raise ValueError(f"unexpected disconnected nodes: {disconnected}")

    info = _summary(df, train_ids, val_ids, schema)
    info.update(split_info, prepare=meta, clinical_z=z_info,
                beta_init=f"random uniform(0, {t_max / 2:g}), seed {seed}")
    return Dataset(x_train=x_train, x_val=[by_id[i] for i in val_ids], K=K, x_cols=list(schema.x_cols),
                   groups=biomarker_groups(schema.x_cols, schema.clinical), info=info)


def load_extra(csv_path: str, label: str, clinical_z: Dict[str, Any], *, state: str = "either") -> tuple:
    """Patients from another DPMoSt-format CSV (e.g. PPMI prodromal) for ``est.transform``.

    Same cleaning as ``load`` (masking, QC, clinical-only visits, sign flip, time from the
    first visit). Clinical z uses the fitted dataset's reference ``clinical_z`` (its
    ``data.info["clinical_z"]``: per score sign, mean, sd), so the scale matches training.
    ``SITE`` is ``label``. Returns (patients, aggregate info).
    """
    meta: Dict[str, Any] = {"file": os.path.basename(csv_path), "state": state}
    d, meta["n_imaging_cells_masked"], meta["n_clinical_cells_masked"] = _read_csv(csv_path, label, state)
    meta["raw_rows"] = int(len(d))
    df = _clean_visits(d.rename(columns={"participant_id": ID_COL}), meta)
    df[TIME_COL] = df[TIME_COL] - df.groupby(ID_COL)[TIME_COL].transform("min")
    df = df.sort_values([ID_COL, TIME_COL]).reset_index(drop=True)
    df["MoCA__raw"] = -df["MoCA"]
    df["TD_mean__raw"] = df["TD_mean"]
    df["PIGD_mean__raw"] = df["PIGD_mean"]
    for col, (raw_col, _) in CLINICAL_Z.items():
        ref = clinical_z[col]
        df[col] = (ref["sign"] * pd.to_numeric(df[raw_col], errors="coerce") - ref["mean"]) / ref["sd"]
    patients = parse_data(df, subj_id_col=ID_COL, time_col=TIME_COL, X_cols=X_COLS,
                          clinical_cols=[], metadata_cols=METADATA_COLS)
    meta.update(n_subjects=len(patients), n_visits=int(len(df)))
    return patients, meta


def _summary(df: pd.DataFrame, train_ids: List[str], val_ids: List[str], schema: Schema = REGIONAL) -> Dict[str, Any]:
    """Aggregate counts only (no subject IDs): safe for manifests."""
    split = np.where(df[ID_COL].isin(set(val_ids)), "val", "train")
    has_img = df[schema.imaging].notna().any(axis=1).to_numpy()
    has_clin = df[CLINICAL_COLS].notna().any(axis=1).to_numpy()
    kind = np.select([has_img & has_clin, has_img], ["paired", "imaging_only"], "clinical_only")
    subj = df.assign(_split=split).groupby(ID_COL).first()
    out: Dict[str, Any] = {"n_train": len(train_ids), "n_val": len(val_ids)}
    out["subjects_by_site"] = {f"{site}/{sp}": int(n) for (site, sp), n in
                               subj.groupby(["SITE", "_split"]).size().items()}
    out["visits"] = {f"{sp}/{k}": int(n) for (sp, k), n in
                     pd.Series(kind).groupby([split, kind]).size().items()}
    out["frac_missing"] = {"imaging": float(df[schema.imaging].isna().to_numpy().mean()),
                           "clinical": float(df[CLINICAL_COLS].isna().to_numpy().mean())}
    nvis = df.groupby(ID_COL).size()
    out["visits_per_subject"] = {"train_mean": float(nvis[nvis.index.isin(set(train_ids))].mean()),
                                 "val_mean": float(nvis[nvis.index.isin(set(val_ids))].mean())}
    out["followup_years_max"] = float(df[TIME_COL].max())
    out["input_range"] = {"imaging": [float(np.nanmin(df[schema.imaging])), float(np.nanmax(df[schema.imaging]))],
                          **{c: [float(np.nanmin(df[c])), float(np.nanmax(df[c]))] for c in CLINICAL_COLS}}
    return out


# ---------------------------------------------------------------- external checks
def _visit(p: Dict[str, Any], key: str, idx: int):
    arr = np.atleast_1d(np.asarray(p.get(key, []), dtype=object))
    return arr[idx] if len(arr) > idx else None


def hy_stage(v) -> Optional[float]:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if np.isfinite(x) and int(round(x)) != 0 else None


def staging_spearman(patients, betas, split: str) -> Dict[str, float]:
    """Spearman of disease time with NSD stage (PPMI only, Not NSD = 0) and H&Y.

    train: beta + last dt vs the stage at the last visit; val: the first visit.
    """
    pairs = {"nsd": ([], []), "hy": ([], [])}
    for p, b in zip(patients, np.asarray(betas, float)):
        dts = np.asarray(p["dt"], dtype=float)
        idx = int(np.argmax(dts)) if split == "train" else int(np.argmin(dts))
        for name, parse, key in (("nsd", parse_nsd_stage, "NSD_STAGE"), ("hy", hy_stage, "HY")):
            y = parse(_visit(p, key, idx))
            if y is not None and np.isfinite(b):
                pairs[name][0].append(dts[idx] + b)
                pairs[name][1].append(y)
    out = {}
    for name, (x, y) in pairs.items():
        ok = len(x) >= 3 and len(set(y)) >= 2
        out[f"spearman_{name}_{split}"] = float(spearmanr(x, y)[0]) if ok else float("nan")
    return out


def _first_label(p: Dict[str, Any], key: str) -> str:
    vals = [x for x in np.atleast_1d(np.asarray(p.get(key), dtype=object))
            if isinstance(x, str) and x.strip() and x.strip().lower() != "nan"]
    return vals[0] if vals else "UNK"


def subtype_by(key: str, subtypes, patients, n_subtypes: int) -> Dict[str, Any]:
    labels = [_first_label(p, key) for p in patients]
    levels = sorted({x for x in labels if x != "UNK"})
    table = np.zeros((n_subtypes, len(levels)), dtype=int)
    for z, lab in zip(np.asarray(subtypes, int), labels):
        if lab in levels:
            table[z, levels.index(lab)] += 1
    return {"levels": levels, "table": table.tolist(), "cramers_v": _cramers_v(table)}


def external_checks(est, data: Dataset, val_beta, val_subtypes) -> Dict[str, Any]:
    """Staging correlations, subtype x site / TD-PIGD class / genetic subgroup. Never used for selection."""
    z = int(est.n_subtypes)
    out = {**staging_spearman(data.x_train, est.final_beta_, "train"),
           **staging_spearman(data.x_val, val_beta, "val")}
    for key, name in (("SITE", "site"), ("Classification", "classification"), ("GENETIC", "genetic")):
        for split, subs, pts in (("train", est.final_assignments, data.x_train),
                                 ("val", val_subtypes, data.x_val)):
            tab = subtype_by(key, subs, pts, z)
            out[f"{name}_{split}"] = tab
            out[f"{name}_cramers_v_{split}"] = tab["cramers_v"]
    return out
