"""Slim ENIGMA-PD z files with 14 bilateral composites (SuStaIn-style, Shawa et al. 2025).

For each site CSV in the DPMoSt folder (read-only), writes
``<out>/data_<site>_z.csv`` with only: participant_id, session_id, time, the regional
``*_Z_predict`` columns and the 14 composites. Clinical scores, QC and metadata stay in
the original file; the loader merges on (participant_id, session_id).

Composites (re-standardisation NOT applied: no healthy-control z exists yet, so a mean of
z-scores keeps mean 0 but has SD < 1 in controls; see ``--report``):
- cortical lobes: per hemisphere, the surface-area-weighted mean of the region z
  (as Emile's ``analysis_ppmi/3_merge_lobes_ppmi.ipynb``), then the mean of L and R;
- insula, 7 subcortical structures, lateral ventricles: mean of L and R.
Cells with |z| > 5 are masked before averaging and the weights re-normalised over the
regions present, so one outlier region cannot drive a lobe; a composite is NaN only if
every constituent is missing.

Usage: python scripts/build_enigma_composites.py <dpmost_dir> <out_dir> [--report]
Prints aggregate counts only.
"""
import argparse
import os

import numpy as np
import pandas as pd

LOBES = {
    "frontal": ["superiorfrontal", "rostralmiddlefrontal", "caudalmiddlefrontal", "parsopercularis",
                "parstriangularis", "parsorbitalis", "lateralorbitofrontal", "medialorbitofrontal",
                "precentral", "paracentral", "frontalpole"],
    "parietal": ["superiorparietal", "inferiorparietal", "supramarginal", "postcentral", "precuneus"],
    "temporal": ["superiortemporal", "middletemporal", "inferiortemporal", "bankssts", "fusiform",
                 "transversetemporal", "entorhinal", "temporalpole", "parahippocampal"],
    "occipital": ["lateraloccipital", "lingual", "cuneus", "pericalcarine"],
    "cingulate": ["rostralanteriorcingulate", "caudalanteriorcingulate", "posteriorcingulate",
                  "isthmuscingulate"],
    "insula": ["insula"],
}
SUBCORTICAL = {"putamen": "Putamen", "caudate": "Caudate", "thalamus": "Thalamus-Proper",
               "pallidum": "Pallidum", "hippocampus": "Hippocampus", "amygdala": "Amygdala",
               "accumbens": "Accumbens-area", "lateral-ventricle": "Lateral-Ventricle"}
COMPOSITES = [f"{k}_comp" for k in list(LOBES) + list(SUBCORTICAL)]
SITE_FILES = {"ppmi_pd": "analysis_ppmi/data_ppmi_pd.csv",
              "ppmi_prodromal": "analysis_ppmi/data_ppmi_prodro.csv",
              "oxford": "analysis_oxford/data_oxford_pd.csv",
              "singapore": "analysis_singapore/data_singapore_pd.csv",
              "stanford": "analysis_stanford/data_stanford_pd.csv"}
Z_MAX = 5.0
SUFFIX = "_Z_predict"


def area_col(d, hemi, region):
    lh = {"L": "lh", "R": "rh"}[hemi]
    for c in (f"{hemi}_{region}_area", f"{lh}_{region}_area", f"{hemi}_{region}_surfavg"):
        if c in d.columns:
            return c
    return None


def weighted_mean(z, w):
    """Row-wise sum(w z) / sum(w) over the cells where z is present."""
    z = z.to_numpy(float)
    w = np.broadcast_to(np.asarray(w, float), z.shape)
    ok = np.isfinite(z) & np.isfinite(w) & (w > 0)
    num = np.where(ok, z * w, 0.0).sum(axis=1)
    den = np.where(ok, w, 0.0).sum(axis=1)
    return np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)


def composites(d):
    z_cols = [c for c in d.columns if c.endswith(SUFFIX)]
    z = d[z_cols].apply(pd.to_numeric, errors="coerce")
    z = z.mask(z.abs() > Z_MAX)
    out, n_equal = {}, 0
    for lobe, regions in LOBES.items():
        hemis = []
        for h in ("L", "R"):
            cols = [f"{h}_{r}{SUFFIX}" for r in regions]
            acols = [area_col(d, h, r) for r in regions]
            if all(a is not None for a in acols):
                w = d[acols].apply(pd.to_numeric, errors="coerce").to_numpy(float)
            else:
                w, n_equal = np.ones(len(cols)), n_equal + 1
            hemis.append(weighted_mean(z[cols], w))
        out[f"{lobe}_comp"] = np.nanmean(np.vstack(hemis), axis=0)
    for key, name in SUBCORTICAL.items():
        out[f"{key}_comp"] = np.nanmean(np.vstack([z[f"{s}-{name}{SUFFIX}"].to_numpy(float)
                                                   for s in ("Left", "Right")]), axis=0)
    return pd.DataFrame(out, index=d.index), z, n_equal


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dpmost_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--report", action="store_true", help="SD of composites vs their regions (aggregate)")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    rows = []
    for site, rel in SITE_FILES.items():
        d = pd.read_csv(os.path.join(args.dpmost_dir, rel), low_memory=False)
        with np.errstate(all="ignore"):
            comp, z, n_equal = composites(d)
        keep = d[["participant_id", "session_id", "time"]].copy()
        slim = pd.concat([keep, z, comp], axis=1)
        path = os.path.join(args.out_dir, f"data_{site}_z.csv")
        slim.to_csv(path, index=False)
        print(f"{site}: {len(slim)} rows, {slim.participant_id.nunique()} subjects, "
              f"{z.shape[1]} regional z + {comp.shape[1]} composites; equal-weight hemispheres: {n_equal} -> {path}")
        if args.report:
            for lobe, regions in LOBES.items():
                reg_sd = np.nanmean([z[f"{h}_{r}{SUFFIX}"].std() for h in "LR" for r in regions])
                rows.append({"site": site, "composite": lobe, "n_regions": 2 * len(regions),
                             "sd_regions": reg_sd, "sd_composite": comp[f"{lobe}_comp"].std()})
            for key, name in SUBCORTICAL.items():
                reg_sd = np.nanmean([z[f"{s}-{name}{SUFFIX}"].std() for s in ("Left", "Right")])
                rows.append({"site": site, "composite": key, "n_regions": 2,
                             "sd_regions": reg_sd, "sd_composite": comp[f"{key}_comp"].std()})
    if rows:
        r = pd.DataFrame(rows)
        r["ratio"] = r.sd_composite / r.sd_regions
        print("\nSD of composite / mean SD of its regions (patients, all sites pooled by mean):")
        print(r.groupby("composite", sort=False)[["n_regions", "sd_regions", "sd_composite", "ratio"]]
              .mean().round(3).to_string())


if __name__ == "__main__":
    main()
