"""Append COMIND (Z=4, W0 trial 150) outputs to the PPMI PD and prodromal CSVs, for NSD-stage models.

Writes, into ppmi_comind_features/ next to this script:
  data_ppmi_pd_comind.csv      = analysis_ppmi/data_ppmi_pd.csv, same rows / order, new columns appended
  data_ppmi_prodro_comind.csv  = analysis_ppmi/data_ppmi_prodro.csv, same
  data_ppmi_pd_prodro_comind.csv  both stacked (PD first), with `source_file`
  COLUMNS.md                   what every new column means

Every PPMI PD / prodromal subject is placed with `est.transform_soft(..., posterior=True)` on the same
cleaned visits the model saw (enigma_pd cleaning, clinical z against the training reference), so the
features come from one procedure for train, val and Hyposmia alike. Hyposmia was dropped from this
experiment (neither train nor val), so for them it is out-of-sample, like val. `comind_split` says which.
The values the 11-19 notebooks used (train: EM fit; val: `transform` at fit time) are kept as
`comind_fit_beta` / `comind_fit_subtype` for reproducing those results.

Run (about 10-20 min, NumPy/LSODA transform as in the run):
  export COMIND_DATA=/ifs/loni/faculty/thompson/four_d/dsemchin/data
  python export_ppmi_comind_features.py
"""
import os
import sys

import numpy as np
import pandas as pd

os.environ.setdefault("COMIND_DATA", "/ifs/loni/faculty/thompson/four_d/dsemchin/data")
from COMIND_transformer.experiment import enigma_pd as EPD  # noqa: E402
from COMIND_transformer.experiment import results as R  # noqa: E402

EXP_DIR = os.path.dirname(os.path.abspath(__file__))
STUDY = os.path.join(EXP_DIR, "W0", "k4")
TRIAL = 150
OUT_DIR = os.path.join(EXP_DIR, "ppmi_comind_features")
PPMI_DIR = os.path.join(os.environ["COMIND_DATA"], "enigma_pd", "analysis_ppmi")
FILES = {"ppmi_pd": "data_ppmi_pd.csv", "ppmi_prodromal": "data_ppmi_prodro.csv"}
P = "comind_"


def cleaned_t0(path: str, site: str) -> pd.Series:
    """Per subject, the first cleaned visit time (years): the origin of the model's dt."""
    df, _ = EPD.read_sites(os.path.dirname(os.path.dirname(path)), [site], "either")
    return df.groupby(EPD.ID_COL)[EPD.TIME_COL].min()


def main():
    t = R.load_trial(STUDY, TRIAL)
    est, data = t.est, t.data
    Z = est.n_subtypes
    assert Z == 4 and data.x_cols == EPD.X_COLS
    split_of = {str(p["id"]): sp for sp, ps in (("train", data.x_train), ("val", data.x_val)) for p in ps}
    model_p = {str(p["id"]): p for p in data.x_train + data.x_val}
    fit = t.subjects.set_index("id")[["beta", "subtype"]]

    # Patients from each PPMI file, cleaned exactly as in the fit (Hyposmia included here).
    patients, t0 = [], {}
    for site, fname in FILES.items():
        path = os.path.join(PPMI_DIR, fname)
        ps, _ = EPD.load_extra(path, site, data.info["clinical_z"])
        patients += ps
        t0.update(cleaned_t0(path, site).to_dict())
    ids = [str(p["id"]) for p in patients]
    assert len(set(ids)) == len(ids), "PD and prodromal share a subject ID"

    # The rebuilt subjects must be the model's subjects, visit for visit.
    n_check = 0
    for p in patients:
        q = model_p.get(str(p["id"]))
        if q is None:
            continue
        np.testing.assert_allclose(p["dt"], q["dt"], atol=1e-9)
        np.testing.assert_allclose(p["X_obs"], q["X_obs"], atol=1e-9, equal_nan=True)
        n_check += 1
    n_ppmi_model = sum(1 for p in data.x_train + data.x_val if str(p["SITE"][0]) in FILES)
    assert n_check == n_ppmi_model, (n_check, n_ppmi_model)
    print(f"{len(patients)} PPMI subjects; {n_check} identical to the model's, "
          f"{len(patients) - n_check} not in the model (Hyposmia)")

    res = est.transform_soft(patients, use_cognitive_prior=False, posterior=True)
    S = pd.DataFrame({k: res[k] for k in res.dtype.names}, index=pd.Index(ids, name="subjid"))

    # Val subjects: the hard placement must reproduce the one saved at fit time.
    val = [i for i in ids if split_of.get(i) == "val"]
    db = np.abs(S.loc[val, "beta"].to_numpy() - fit.loc[val, "beta"].to_numpy())
    agree = np.mean(S.loc[val, "subtype"].to_numpy() == fit.loc[val, "subtype"].to_numpy())
    print(f"val check vs fit-time transform: subtype agreement {agree:.3f}, max |dbeta| {db.max():.2e}")

    beta_cols = [f"beta_{z}" for z in range(1, Z + 1)]
    proba_cols = [f"proba_{z}" for z in range(1, Z + 1)]
    post_cols = [f"post_{z}" for z in range(1, Z + 1)]
    bmap_cols = [f"beta_map_{z}" for z in range(1, Z + 1)]
    post = S[post_cols].to_numpy()
    proba = S[proba_cols].to_numpy()
    has_post = np.isfinite(post).all(axis=1)

    def entropy(a):   # normalized to [0, 1]; NaN without a posterior
        with np.errstate(divide="ignore", invalid="ignore"):
            e = -np.sum(np.where(a > 0, a * np.log(a), 0.0), axis=1) / np.log(Z)
        return np.where(np.isfinite(a).all(axis=1), e, np.nan)

    subj = pd.DataFrame(index=S.index)
    subj[P + "split"] = [split_of.get(i, "excluded_hyposmia") for i in S.index]
    subj[P + "beta"] = S["beta"]
    subj[P + "subtype"] = S["subtype"] + 1
    for z in range(1, Z + 1):
        subj[P + f"beta_{z}"] = S[f"beta_{z}"]
    for z in range(1, Z + 1):
        subj[P + f"proba_{z}"] = S[f"proba_{z}"]
    subj[P + "subtype_argmax_proba"] = S["subtype_best"] + 1
    subj[P + "proba_max"] = proba.max(axis=1)
    for z in range(1, Z + 1):
        subj[P + f"lse_{z}"] = S[f"lse_{z}"]
    subj[P + "n_obs"] = S["n_obs"]
    subj[P + "lse_per_obs"] = S[[f"lse_{z}" for z in range(1, Z + 1)]].min(axis=1) / S["n_obs"]
    for z in range(1, Z + 1):
        subj[P + f"post_{z}"] = S[f"post_{z}"]
    subj[P + "subtype_post"] = pd.array(np.where(has_post, np.argmax(np.nan_to_num(post, nan=-1), axis=1) + 1,
                                                  pd.NA), dtype="Int64")
    subj[P + "post_max"] = post.max(axis=1)
    subj[P + "post_entropy"] = entropy(post)
    for z in range(1, Z + 1):
        subj[P + f"beta_map_{z}"] = S[f"beta_map_{z}"]
    for z in range(1, Z + 1):
        subj[P + f"beta_sd_{z}"] = S[f"beta_sd_{z}"]
    subj[P + "beta_post_mean"] = (post * S[bmap_cols].to_numpy()).sum(axis=1)
    subj[P + "loglik"] = S["loglik"]
    subj[P + "loglik_per_obs"] = S["loglik"] / S["n_obs"]
    subj[P + "fit_beta"] = fit["beta"].reindex(S.index)
    subj[P + "fit_subtype"] = fit["subtype"].reindex(S.index) + 1
    subj[P + "n_model_visits"] = [len(p["dt"]) for p in patients]
    subj[P + "followup_years"] = [float(np.max(p["dt"])) for p in patients]
    model_dts = {str(p["id"]): np.asarray(p["dt"], float) for p in patients}

    os.makedirs(OUT_DIR, exist_ok=True)
    outs = []
    for site, fname in FILES.items():
        raw = pd.read_csv(os.path.join(PPMI_DIR, fname), low_memory=False)
        sid = raw["participant_id"].astype(str).str.strip()
        new = pd.DataFrame(index=raw.index)
        new["subjid"] = sid
        new["dt"] = pd.to_numeric(raw["time"], errors="coerce") / 12.0 - sid.map(t0)
        new[P + "row_in_model"] = [
            i in model_dts and np.isfinite(d) and bool(np.any(np.abs(model_dts[i] - d) < 1e-6))
            for i, d in zip(sid, new["dt"])]
        sj = subj.reindex(sid.to_numpy())
        sj.index = raw.index
        sj[P + "split"] = sj[P + "split"].fillna("no_usable_visits")
        for c in (P + "subtype", P + "subtype_argmax_proba", P + "subtype_post", P + "fit_subtype",
                  P + "n_obs", P + "n_model_visits"):
            sj[c] = sj[c].astype("Int64")
        new = pd.concat([new, sj], axis=1)
        dt = new["dt"].to_numpy()
        new[P + "disease_time"] = new[P + "beta"] + dt
        for z in range(1, Z + 1):
            new[P + f"disease_time_{z}"] = new[P + f"beta_{z}"] + dt
        new[P + "disease_time_post_mean"] = new[P + "beta_post_mean"] + dt
        clash = [c for c in new.columns if c in raw.columns]
        if clash:
            sys.exit(f"{fname}: new columns already in the CSV: {clash}")
        out = pd.concat([raw, new], axis=1)
        assert len(out) == len(raw)
        path = os.path.join(OUT_DIR, fname.replace(".csv", "_comind.csv"))
        out.to_csv(path, index=False)
        n_sub = new.loc[new[P + "beta"].notna(), "subjid"].nunique()
        print(f"{path}: {len(out)} rows, {raw.shape[1]} + {new.shape[1]} columns; {n_sub} subjects placed; "
              f"split {new.drop_duplicates('subjid')[P + 'split'].value_counts(dropna=False).to_dict()}; "
              f"rows without features: {int(new[P + 'beta'].isna().sum())}")
        outs.append(out.assign(source_file=fname))
    both = pd.concat(outs, ignore_index=True)
    both.to_csv(os.path.join(OUT_DIR, "data_ppmi_pd_prodro_comind.csv"), index=False)
    print(f"combined: {len(both)} rows")


if __name__ == "__main__":
    main()
