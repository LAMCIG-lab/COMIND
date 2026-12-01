"""Pooled PPMI loader: split, hyposmia hold-out, HC-centred clinical z, stratified CV folds."""
import os

import numpy as np
import pandas as pd
import pytest

from COMIND_transformer.experiment import ppmi_pooled as pp
from COMIND_transformer.experiment.data import Dataset, cv_splits

IMG = [f"R{i:02d}_Z_predict" for i in range(pp.N_IMAGING)]


def _cohort_frame(rng, cohort, subgroups, n_per, prefix):
    rows = []
    for g in subgroups:
        for i in range(n_per):
            sid = f"{prefix}{g[:3]}{i}"
            n_vis = 1 + (i % 3)
            for v in range(n_vis):
                row = {"participant_id": sid, "session_id": f"V{v}", "time": 12.0 * v,
                       "visit_date": f"202{v}-01-01", "subgroup": g,
                       "NSD_STAGE": ["Not NSD", "2a", "3", "4"][i % 4], "HY": float(i % 3),
                       "MoCA": 27.0 - (i % 2) - v, "TD_mean": 0.4 + 0.1 * v, "PIGD_mean": 0.3 + 0.1 * v}
                row.update(dict(zip(IMG, rng.normal(0.0, 1.0, len(IMG)))))
                rows.append(row)
    df = pd.DataFrame(rows)
    # One subject with no baseline row: time missing on both of its rows.
    if cohort == "PD":
        extra = df.iloc[:2].copy()
        extra["participant_id"] = "PDnobase"
        extra["time"] = np.nan
        extra["visit_date"] = ["2021-01-01", "2022-01-01"]
        extra["session_id"] = ["V04", "V06"]
        df = pd.concat([df, extra], ignore_index=True)
    return df


@pytest.fixture
def folder(tmp_path):
    rng = np.random.default_rng(0)
    _cohort_frame(rng, "PD", ["Sporadic PD", "GBA"], 12, "PD").to_csv(tmp_path / pp.FILES["PD"], index=False)
    _cohort_frame(rng, "Prodromal", ["GBA", "RBD", "Hyposmia"], 12, "PR").to_csv(
        tmp_path / pp.FILES["Prodromal"], index=False)
    pd.DataFrame({"participant_id": [f"HC{i}" for i in range(20)], "session_id": "BL", "time": 0.0,
                  "MoCA": 28.0, "TD_mean": 0.0, "PIGD_mean": 0.0}).to_csv(tmp_path / pp.HC_FILE, index=False)
    k = pd.DataFrame(np.eye(len(IMG)) + 0.01, index=IMG, columns=IMG)
    k.to_csv(tmp_path / "K.csv")
    return tmp_path


def test_nsd_parsing_and_bins():
    assert [pp.nsd_stage(v) for v in ("Not NSD", "1a", "2b", "3", "4", None, "nan")] == [0, 1, 2, 3, 4, None, None]
    assert [pp.nsd_bin(v) for v in ("Not NSD", None, "1b", "2a", "3", "5")] == ["none", "none", "1-2", "1-2", "3", "4+"]


def test_strata_fall_back_to_coarser_levels():
    cohort = ["PD"] * 12 + ["Prodromal"] * 3
    group = ["GBA"] * 6 + ["PRKN"] * 6 + ["RBD"] * 3
    nsd = ["3"] * 5 + ["4+"] + ["3"] * 6 + ["none"] * 3
    lab = pp.strata(cohort, group, nsd, min_count=5)
    assert set(lab[:5]) == {"PD|GBA|3"}
    assert lab[5] == "PD"                       # PD|GBA|4+ (1) -> PD|GBA (1) -> PD
    assert set(lab[6:12]) == {"PD|PRKN|3"}
    assert set(lab[12:]) == {"Prodromal"}


def test_load_split_holdout_and_clinical_reference(folder):
    d = pp.load(str(folder), str(folder / "K.csv"), seed=3)
    tr, te = {str(p["id"]) for p in d.x_train}, {str(p["id"]) for p in d.x_val}
    hy = {str(p["id"]) for p in d.extra_val["hyposmia"]}
    assert not (tr & te) and not (tr & hy) and not (te & hy)
    assert len(hy) == 12 and all(i.startswith("PRHyp") for i in hy)
    assert len(te) == pytest.approx(0.2 * (len(tr) + len(te)), abs=2)
    assert "PDnobase" in tr | te and d.info["n_time_rows_from_visit_date"] == 2
    # Clinical z is centred on the HC mean (MoCA 28 flipped, TD / PIGD 0) with the training SD.
    zi = d.info["clinical_z"]
    assert zi["MoCA"]["mean"] == pytest.approx(-28.0) and zi["TD_mean"]["mean"] == pytest.approx(0.0)
    assert all(v["center"] == "reference" for v in zi.values())
    p = next(q for q in d.x_train if len(q["dt"]) == 1)
    assert p["X_obs"][0, -3] == pytest.approx((28.0 - p["cog"][0, 0]) / zi["MoCA"]["sd"])
    assert len(d.cv_strata) == len(d.x_train) and d.x_cols[-3:] == pp.CLINICAL_COLS


def test_cv_splits_stratified_and_default_unchanged():
    x = [{"id": i} for i in range(30)]
    strata = np.array(["a"] * 21 + ["b"] * 9)
    base = Dataset(x_train=x, x_val=[], K=np.eye(1), x_cols=["c"], groups={})
    plain = cv_splits(base, 3, 75)
    from sklearn.model_selection import KFold
    for (a, b), (c, e) in zip(plain, KFold(3, shuffle=True, random_state=75).split(x)):
        assert np.array_equal(a, c) and np.array_equal(b, e)
    base.cv_strata = strata
    for _, test in cv_splits(base, 3, 75):
        assert (strata[test] == "b").sum() == 3


def test_cog_regression_single_visit_subtype():
    # A subtype holding one single-visit subject: cog is one (1, n_features) row.
    from COMIND_transformer.optimizer_cognitive_regression import fit_linear_cog_regression_multi
    a, b = fit_linear_cog_regression_multi(np.array([[0.5, 1.0, 2.0]]), np.array([0.0]),
                                           np.array([3.0]), np.array(["s"]))
    assert a.shape == (3,) and np.isfinite(b)
    # A (1, n_obs) row of one score is still read as one column.
    a, _ = fit_linear_cog_regression_multi(np.array([[1.0, 2.0, 3.0]]), np.array([0.0, 1.0, 2.0]),
                                           np.array([0.0]), np.array(["s", "s", "s"]))
    assert a.shape == (1,)
