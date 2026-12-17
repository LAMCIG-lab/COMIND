"""The search options ``sampler`` (tpe / gp) and ``loss_cap`` of the experiment runner. No COMIND fits."""
import numpy as np
import optuna
import pytest

from COMIND_transformer.experiment.config import ExperimentConfig
from COMIND_transformer.experiment.runner import loss_for_sampler, make_sampler, open_study


def test_config_defaults_and_validation():
    cfg = ExperimentConfig(dataset="adni", data_csv="x", connectome="y")
    assert cfg.sampler == "tpe" and cfg.loss_cap is None  # old configs behave as before
    with pytest.raises(ValueError, match="sampler"):
        ExperimentConfig(dataset="adni", data_csv="x", connectome="y", sampler="grid")


def test_loss_cap():
    assert loss_for_sampler(0.98, 1.2) == 0.98
    assert loss_for_sampler(2.0, 1.2) == 1.2
    assert loss_for_sampler(float("nan"), 1.2) == 1.2 and loss_for_sampler(float("inf"), 1.2) == 1.2
    assert loss_for_sampler(2.0, None) == 2.0 and np.isnan(loss_for_sampler(float("nan"), None))


def test_tpe_is_the_default_sampler():
    assert isinstance(make_sampler("tpe", 5), optuna.samplers.TPESampler)


def test_two_gp_workers_share_one_journal(tmp_path):
    """Worker B sees worker A's trials, proposes from the GP after the random start, and the search improves."""
    pytest.importorskip("torch")
    journal = str(tmp_path / "journal.log")
    workers = [open_study(journal, "s", 6, "gp") for _ in range(2)]
    assert all(isinstance(w.sampler, optuna.samplers.GPSampler) for w in workers)
    loss = lambda t: (np.log10(t.suggest_float("a", 1e-2, 1e2, log=True)) - 1) ** 2
    pending = workers[1].ask()                       # another worker's trial, still running throughout
    pending.suggest_float("a", 1e-2, 1e2, log=True)
    for i in range(20):
        workers[i % 2].optimize(loss, n_trials=1)
    trials = workers[0].get_trials(deepcopy=False)
    assert len(trials) == 21 and len(workers[1].trials) == 21
    assert any(k.startswith("gp:") for t in trials for k in t.system_attrs)  # proposed by the GP
    assert workers[0].best_value < 0.1       # loose: the workers are unseeded, and 1e-3 failed about one run in ten


def test_gp_without_torch_fails_at_once(monkeypatch):
    monkeypatch.setitem(__import__("sys").modules, "torch", None)
    with pytest.raises(ImportError):
        make_sampler("gp", 5)
