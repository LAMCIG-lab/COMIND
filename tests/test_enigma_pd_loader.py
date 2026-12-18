"""ENIGMA-PD loader on tiny fake site CSVs (no real data)."""
import os

import numpy as np
import pandas as pd
import pytest

from COMIND_transformer.experiment import enigma_pd as E

SITES = ("ppmi", "singapore", "stanford", "oxford")
NSD_LABELS = ["Not NSD", "2a", "2b", "3", "3", "4", "Not NSD", "3", "4", "2b", "3", "Not NSD"]


def _site_frame(site, rng, n_subj=12):
    rows = []
    for i in range(n_subj):
        pid = 3000 + i if site == "ppmi" else f"{site[:3].upper()}{i:03d}"
        for v, months in enumerate((0.0, 12.0, 24.0)[: 2 + i % 2]):
            r = {"participant_id": pid, "session_id": f"ses-{v}", "time": months + (-6.0 if site == "oxford" else 0.0),
                 "timedif_clinical": 0.0, "fail": False, "Sex": "M", "Age": 60 + i, "HY": 1 + i % 3,
                 "MoCA": float(27 - i % 5 - v), "TD_mean_ON": 0.3 + 0.05 * v, "PIGD_mean_ON": 0.2 + 0.1 * v,
                 "Classification_ON": "TD", "UPDRSIII_ON": 20.0 + v}
            if site != "stanford":
                r.update(TD_mean_OFF=0.4 + 0.05 * v, PIGD_mean_OFF=0.25 + 0.1 * v,
                         Classification_OFF="PIGD", UPDRSIII_OFF=25.0 + v)
            if site == "ppmi":
                r["NSD_STAGE"] = NSD_LABELS[i] if i < len(NSD_LABELS) else np.nan
                r["subgroup"] = ("Sporadic PD", "GBA", "LRRK2")[i % 3]
            for c in E.IMAGING:
                r[c] = rng.normal(-0.5, 1.0)
            rows.append(r)
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def fake(tmp_path_factory):
    base = tmp_path_factory.mktemp("dpmost")
    rng = np.random.default_rng(0)
    frames = {}
    for site in SITES:
        d = _site_frame(site, rng, n_subj=14 if site == "ppmi" else 12)
        frames[site] = d
        os.makedirs(base / f"analysis_{site}")
        d.to_csv(base / f"analysis_{site}" / f"data_{site}_pd.csv", index=False)
    # Plant cases on PPMI subject 3001 (2 visits) and 3002 (3 visits).
    d = frames["ppmi"]
    d.loc[(d.participant_id == 3001) & (d.session_id == "ses-0"), "L_precuneus_Z_predict"] = -7.0
    d.loc[(d.participant_id == 3001) & (d.session_id == "ses-0"), "L_insula_Z_predict"] = -1.5
    d.loc[(d.participant_id == 3001) & (d.session_id == "ses-0"), "Left-Lateral-Ventricle_Z_predict"] = 2.0
    d.loc[(d.participant_id == 3002) & (d.session_id == "ses-1"), "timedif_clinical"] = -9.0  # 9 months before MRI
    d.to_csv(base / "analysis_ppmi" / "data_ppmi_pd.csv", index=False)
    labels = E.CONNECTED_IMAGING[::-1]  # file order differs from x_cols order
    k = pd.DataFrame(rng.uniform(0, 1, (82, 82)), index=labels, columns=labels)
    k.to_csv(base / "K.csv")
    data = E.load(str(base), str(base / "K.csv"), t_max=40.0, seed=75)
    site = E.load(str(base), str(base / "K.csv"), t_max=40.0, seed=75, split="site")
    return data, frames, site


def _patient(data, pid):
    for p in data.x_train + data.x_val:
        if str(p["id"]) == str(pid):
            return p
    raise KeyError(pid)


def test_columns_and_groups(fake):
    data, *_ = fake
    assert len(data.x_cols) == 87 and data.x_cols[-3:] == E.CLINICAL_COLS
    assert data.x_cols[82:84] == E.VENTRICLES
    assert list(data.groups["clinical"]) == [84, 85, 86]


def test_signs_masking_and_raw_clinical(fake):
    data, *_ = fake
    p = _patient(data, 3001)
    X, dt = np.asarray(p["X_obs"], float), np.asarray(p["dt"], float)
    j = int(np.argmin(dt))
    col = data.x_cols.index
    assert np.isnan(X[j, col("L_precuneus_Z_predict")])               # |z| > 5 masked
    assert X[j, col("L_insula_Z_predict")] == pytest.approx(1.5)        # imaging flipped
    assert X[j, col("Left-Lateral-Ventricle_Z_predict")] == pytest.approx(2.0)  # ventricle not flipped
    assert np.asarray(p["MoCA__raw"], float)[j] == pytest.approx(26.0)  # raw MoCA back on 0-30
    assert np.asarray(p["TD_mean__raw"], float)[j] == pytest.approx(0.4)  # state "either": OFF first


def test_clinical_z_signs(fake):
    data, *_ = fake
    z = data.info["clinical_z"]
    assert z["MoCA"]["sign"] == -1.0 and z["TD_mean"]["sign"] == 1.0
    p = _patient(data, 3004)   # MoCA 27 - 4 = 23: below the training mean, so worse = positive z
    assert np.asarray(p["X_obs"], float)[0, 84] > 0


def test_unpaired_clinical_and_dt(fake):
    data, *_ = fake
    p = _patient(data, 3002)
    X, dt = np.asarray(p["X_obs"], float), np.asarray(p["dt"], float)
    assert dt.min() == 0.0
    assert len(dt) == 3   # 2 MRI visits + 1 clinical-only visit
    clin_only = np.isnan(X[:, :84]).all(axis=1) & np.isfinite(X[:, 84:]).any(axis=1)
    img_only = np.isfinite(X[:, :84]).any(axis=1) & np.isnan(X[:, 84:]).all(axis=1)
    assert clin_only.sum() == 1 and img_only.sum() == 1
    assert dt[clin_only][0] == pytest.approx(1.0 - 0.75)
    for q in data.x_train + data.x_val:
        assert np.asarray(q["dt"], float).min() == 0.0   # Oxford times are negative in the raw file


def test_string_ids_and_connectome(fake):
    data, *_ = fake
    assert all(isinstance(p["id"], str) for p in data.x_train + data.x_val)
    assert not data.info["prepare"]["ids_site_prefixed"]
    deg = data.K.sum(axis=0) + data.K.sum(axis=1)
    assert np.all(deg[:82] > 0) and np.all(deg[82:] == 0)


def test_val_is_stratified_half_of_nsd_labelled_ppmi(fake):
    data, frames, _ = fake
    d = frames["ppmi"]
    labelled = {str(i) for i in d.dropna(subset=["NSD_STAGE"]).participant_id.unique()}
    val = {str(p["id"]) for p in data.x_val}
    assert val <= labelled
    assert all(p["SITE"][0] == "ppmi" for p in data.x_val)
    strata = data.info["nsd_strata (0 = Not NSD)"]
    assert strata["0"]["val"] >= 1   # Not NSD subjects can be in val
    assert sum(s["val"] for s in strata.values()) == len(val)
    assert data.info["n_ppmi_no_nsd_label"] == 2
    beta = np.array([p["initial_beta"] for p in data.x_train])
    assert np.all((beta >= 0) & (beta <= 20.0)) and beta.std() > 1.0   # random uniform(0, t_max / 2)
    assert all("initial_beta" not in p for p in data.x_val)


def test_site_split_ppmi_val_and_genetics(fake):
    _, frames, site = fake
    assert {p["SITE"][0] for p in site.x_val} == {"ppmi"}
    assert {p["SITE"][0] for p in site.x_train} == {"singapore", "stanford", "oxford"}
    assert len(site.x_val) == frames["ppmi"].participant_id.nunique()
    assert site.info["split"] == "site" and site.info["val_sites"] == ["ppmi"]
    assert {E._first_label(p, "GENETIC") for p in site.x_val} == {"Sporadic PD", "GBA", "LRRK2"}
    assert {E._first_label(p, "GENETIC") for p in site.x_train} == {"UNK"}
    assert all("initial_beta" in p for p in site.x_train) and all("initial_beta" not in p for p in site.x_val)
    tab = E.subtype_by("GENETIC", np.zeros(len(site.x_val), int), site.x_val, 2)
    assert tab["levels"] == ["GBA", "LRRK2", "Sporadic PD"] and sum(map(sum, tab["table"])) == len(site.x_val)


def test_load_extra_matches_the_fitted_dataset(fake, tmp_path_factory):
    """A held-out site re-read through load_extra gives the same patients as load() (same clinical z)."""
    _, frames, site = fake
    path = tmp_path_factory.mktemp("extra") / "data_ppmi_prodro.csv"
    frames["ppmi"].to_csv(path, index=False)
    extra, info = E.load_extra(str(path), "ppmi", site.info["clinical_z"])
    by_id = {str(p["id"]): p for p in extra}
    assert info["n_subjects"] == len(site.x_val) and set(by_id) == {str(p["id"]) for p in site.x_val}
    for p in site.x_val:
        q = by_id[str(p["id"])]
        np.testing.assert_allclose(q["dt"], p["dt"])
        np.testing.assert_allclose(q["X_obs"], p["X_obs"], equal_nan=True)
        assert list(q["GENETIC"]) == list(p["GENETIC"])


def _ppmi_strat_fixture(tmp_path):
    rng = np.random.default_rng(1)
    os.makedirs(tmp_path / "analysis_ppmi")
    pd_ = _site_frame("ppmi", rng, n_subj=24)
    pd_["NSD_STAGE"] = np.tile(["2a", "2b", "3", "4", "Not NSD", np.nan], 4).repeat(1)[pd_.participant_id - 3000]
    pd_["subgroup"] = np.where((pd_.participant_id - 3000) % 2 == 0, "Sporadic PD", "GBA")
    pd_.to_csv(tmp_path / "analysis_ppmi" / "data_ppmi_pd.csv", index=False)
    pro = _site_frame("ppmi", rng, n_subj=20)
    pro["participant_id"] = pro.participant_id + 1000
    k = pro.participant_id - 4000
    pro["NSD_STAGE"] = np.where(k < 4, "1a", np.where(k < 10, "Not NSD", "2b"))
    pro["subgroup"] = np.where(k % 2 == 0, "Hyposmia", "RBD")
    pro.loc[k == 19, "subgroup"] = "SNCA"                      # singleton stratum -> train
    pro.to_csv(tmp_path / "analysis_ppmi" / "data_ppmi_prodro.csv", index=False)
    for site in ("singapore", "stanford", "oxford"):
        os.makedirs(tmp_path / f"analysis_{site}")
        _site_frame(site, rng).to_csv(tmp_path / f"analysis_{site}" / f"data_{site}_pd.csv", index=False)
    labels = E.CONNECTED_IMAGING
    pd.DataFrame(rng.uniform(0, 1, (82, 82)), index=labels, columns=labels).to_csv(tmp_path / "K.csv")


STRAT_SITES = ("ppmi_pd", "ppmi_prodromal", "singapore", "stanford", "oxford")


def test_ppmi_strat_split_pd_plus_prodromal(tmp_path):
    """ppmi_pd + ppmi_prodromal sites; 50 / 50 on NSD x subgroup; Hyposmia, unlabelled and singletons train."""
    _ppmi_strat_fixture(tmp_path)
    d = E.load(str(tmp_path), str(tmp_path / "K.csv"), split="ppmi_strat", sites=STRAT_SITES)
    val = {str(p["id"]): p for p in d.x_val}
    sites = {p["SITE"][0] for p in d.x_val}
    assert sites == {"ppmi_pd", "ppmi_prodromal"}
    for p in d.x_val:
        assert E._first_label(p, "GENETIC") not in ("Hyposmia", "SNCA")
        assert E._first_label(p, "NSD_STAGE") != "UNK"            # unlabelled PPMI stay in train
    assert "4019" not in val and not any(str(i) in val for i in range(4000, 4020, 2))   # Hyposmia all train
    strata = d.info["strata (NSD | subgroup)"]
    for s, c in strata.items():
        assert c["val"] == c["total"] // 2 or c["val"] == (c["total"] + 1) // 2, s
    assert "2b | SNCA" in d.info["strata_folded_into_train"]
    assert {"1 | RBD", "2a | Sporadic PD", "2b | GBA", "Not NSD | Sporadic PD"} <= set(strata)


def test_exclude_subgroups_drops_hyposmia_everywhere(tmp_path):
    """exclude_subgroups=[Hyposmia]: those subjects are in neither train nor val, nor the clinical z reference."""
    _ppmi_strat_fixture(tmp_path)
    kw = dict(split="ppmi_strat", sites=STRAT_SITES)
    full = E.load(str(tmp_path), str(tmp_path / "K.csv"), **kw)
    d = E.load(str(tmp_path), str(tmp_path / "K.csv"), train_subgroups=(), exclude_subgroups=("Hyposmia",), **kw)
    labels = [E._first_label(p, "GENETIC") for p in d.x_train + d.x_val]
    assert "Hyposmia" not in labels
    assert d.info["prepare"]["n_subjects_excluded_by_subgroup"] == 10
    assert len(d.x_train) + len(d.x_val) == len(full.x_train) + len(full.x_val) - 10
    assert not any(k.endswith("| Hyposmia") for k in d.info["strata (NSD | subgroup)"])
    assert d.info["clinical_z"] != full.info["clinical_z"]   # reference recomputed without them


def _composite_fixture(tmp_path):
    """Strat fixture + composite files built by scripts/build_enigma_composites.py + a 13-node K."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "bec", os.path.join(os.path.dirname(__file__), "..", "scripts", "build_enigma_composites.py"))
    bec = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bec)
    _ppmi_strat_fixture(tmp_path)
    comp_dir = tmp_path / "composite"
    os.makedirs(comp_dir)
    for site, rel in bec.SITE_FILES.items():
        d = pd.read_csv(tmp_path / rel)
        with np.errstate(all="ignore"):
            comp, z, _ = bec.composites(d)
        pd.concat([d[["participant_id", "session_id", "time"]], z, comp], axis=1).to_csv(
            comp_dir / f"data_{site}_z.csv", index=False)
    nodes = E.COMPOSITE_CONNECTED
    pd.DataFrame(np.full((13, 13), 1.0 / 12) - np.eye(13) / 12, index=nodes, columns=nodes).to_csv(tmp_path / "K13.csv")
    return comp_dir, bec


@pytest.mark.parametrize("clin", [True, False])
def test_composite_biomarkers(tmp_path, clin):
    """biomarkers='composite': 14 composites (+ clinical if asked), values = flipped composite, same split."""
    comp_dir, bec = _composite_fixture(tmp_path)
    kw = dict(split="ppmi_strat", sites=STRAT_SITES, train_subgroups=(), exclude_subgroups=("Hyposmia",))
    d = E.load(str(tmp_path), str(tmp_path / "K13.csv"), biomarkers="composite", include_clinical=clin,
               composite_dir=str(comp_dir), **kw)
    want = E.COMPOSITE_CONNECTED + E.COMPOSITE_VENTRICLES + (E.CLINICAL_COLS if clin else [])
    assert d.x_cols == want and d.K.shape == (len(want), len(want))
    assert len(d.groups["clinical"]) == (3 if clin else 0)
    # same subjects and split as the regional load
    reg = E.load(str(tmp_path), str(tmp_path / "K.csv"), **kw)
    assert sorted(str(p["id"]) for p in d.x_val) == sorted(str(p["id"]) for p in reg.x_val)
    # values: model input = -composite (ventricles unflipped), on the subject's first visit
    raw = pd.read_csv(comp_dir / "data_ppmi_pd_z.csv")
    p = d.x_val[0] if str(d.x_val[0]["id"]).startswith("3") else next(q for q in d.x_val if str(q["id"]).startswith("3"))
    row = raw[(raw.participant_id.astype(str) == str(p["id"]))].sort_values("time").iloc[0]
    x0 = np.asarray(p["X_obs"], float)[np.argmin(p["dt"])]
    for j, c in enumerate(E.COMPOSITE_CONNECTED + E.COMPOSITE_VENTRICLES):
        sign = 1.0 if "ventricle" in c else -1.0
        assert np.isclose(x0[j], sign * row[c]), c
    if not clin:   # no clinical-only visits survive
        assert all(np.isfinite(np.asarray(q["X_obs"], float)).any(axis=1).all() for q in d.x_train + d.x_val)


def test_extra_val_sites_and_sites_lacking_columns(tmp_path):
    """Christchurch / Graz (no timedif) train, Stellenbosch (no session_id) val; the PPMI halves do not move."""
    _ppmi_strat_fixture(tmp_path)
    rng = np.random.default_rng(2)
    for site, fname, drop in (("christchurch", "christchurch", "timedif_clinical"), ("graz", "graz", "timedif_clinical"),
                              ("stellenbosch", "Stellenbosch", "session_id")):
        os.makedirs(tmp_path / f"analysis_{site}")
        d = _site_frame(site, rng).drop(columns=drop)
        if site == "graz":
            d.loc[0, "HY"] = -9
        d.to_csv(tmp_path / f"analysis_{site}" / f"data_{fname}_pd.csv", index=False)
    old = E.load(str(tmp_path), str(tmp_path / "K.csv"), split="ppmi_strat", sites=STRAT_SITES)
    kw = dict(split="ppmi_strat", sites=STRAT_SITES + ("christchurch", "graz", "stellenbosch"))
    d = E.load(str(tmp_path), str(tmp_path / "K.csv"), extra_val_sites=("stellenbosch",), **kw)
    by = d.info["subjects_by_site"]
    assert by["christchurch/train"] == by["graz/train"] == by["stellenbosch/val"] == 12
    assert "stellenbosch/train" not in by and "graz/val" not in by
    ppmi_val = {p["id"] for p in d.x_val if p["SITE"][0] != "stellenbosch"}
    assert ppmi_val == {p["id"] for p in old.x_val}
    graz = [p for p in d.x_train if p["SITE"][0] == "graz"]
    assert all(np.nanmin(np.asarray(p["HY"], float)) >= 0 for p in graz if np.isfinite(np.asarray(p["HY"], float)).any())
    with pytest.raises(ValueError):
        E.load(str(tmp_path), str(tmp_path / "K.csv"), extra_val_sites=("ppmi_pd",), **kw)


def test_clinical_timing_by_date():
    """gap = MRI - assessment: before the MRI if positive; MoCA and motor apart; a shared assessment counts once."""
    base = {"session_id": "1", "timedif_clinical": 0.0, **{c: 1.0 for c in E.IMAGING}}
    rows = [dict(base, subj_id="a", time=2.0, MoCA=20.0, TD_mean=1.0, PIGD_mean=1.0, _gap_moca=12.0, _gap_motor=-6.0),
            dict(base, subj_id="b", time=0.0, MoCA=25.0, TD_mean=.5, PIGD_mean=.5, _gap_moca=-12.0, _gap_motor=-12.0),
            dict(base, subj_id="b", time=1.0, MoCA=25.0, TD_mean=.5, PIGD_mean=.5, _gap_moca=0.0, _gap_motor=0.0),
            dict(base, subj_id="c", time=0.0, MoCA=22.0, TD_mean=.1, PIGD_mean=.1, _gap_moca=np.nan, _gap_motor=np.nan)]
    out, n_far, n_new = E.place_clinical_by_date(pd.DataFrame(rows))
    a = out[out.subj_id == "a"].set_index("time").sort_index()
    assert list(a.index) == [1.0, 2.0, 2.5]
    assert a.MoCA[1.0] == 20.0 and np.isnan(a.TD_mean[1.0]) and a.TD_mean[2.5] == 1.0 and np.isnan(a.MoCA[2.5])
    assert np.isnan(a.MoCA[2.0]) and a[E.IMAGING[0]].notna().tolist() == [False, True, False]
    b = out[out.subj_id == "b"]
    assert len(b) == 2 and b.MoCA.notna().sum() == 1
    assert out[out.subj_id == "c"].MoCA.tolist() == [22.0]
    assert (n_far, n_new) == (2, 2)
