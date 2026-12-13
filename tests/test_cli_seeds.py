"""Seed validation must finish before any experiment starts."""
import importlib
import json
import subprocess
import sys
from unittest.mock import Mock

import pytest


@pytest.mark.parametrize("command,arguments", [
    ("run", ["--seed", "-1"]),
    ("repeat", ["--seeds", "-1", "0"]),
    ("repeat", ["--seeds", "0", "-1"]),
])
def test_negative_seed_stops_before_experiment(monkeypatch, capsys, command, arguments):
    module = importlib.import_module("experiments." + command)
    experiment = Mock(side_effect=AssertionError("experiment must not start"))
    monkeypatch.setattr(module, "run", experiment)
    monkeypatch.setattr(sys, "argv", [command] + arguments)
    with pytest.raises(SystemExit) as error:
        module.main()
    assert error.value.code == 2
    assert "nonnegative" in capsys.readouterr().err
    experiment.assert_not_called()


@pytest.mark.parametrize("command,arguments", [
    ("run", ["--seed", "-1"]),
    ("repeat", ["--seeds", "0", "-1"]),
])
def test_negative_seed_cli_has_no_traceback(command, arguments):
    result = subprocess.run(
        [sys.executable, "-m", "experiments." + command] + arguments,
        capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 2
    assert "nonnegative" in result.stderr
    assert "Traceback" not in result.stderr
    assert result.stdout == ""


def test_single_run_accepts_zero(monkeypatch, capsys):
    module = importlib.import_module("experiments.run")
    experiment = Mock(return_value={"example": "result"})
    monkeypatch.setattr(module, "run", experiment)
    module.main(["--seed", "0", "--json"])
    experiment.assert_called_once_with(seed=0)
    assert json.loads(capsys.readouterr().out) == {"example": "result"}


def test_repeat_accepts_zero_and_preserves_seed_order(monkeypatch, capsys):
    module = importlib.import_module("experiments.repeat")
    scores = {metric: 0.5 for metric in module.METRICS}
    result = {model: {condition: scores for condition in ("in_distribution", "under_drift")}
              for model in ("centralized", "federated")}
    experiment = Mock(return_value=result)
    monkeypatch.setattr(module, "run", experiment)
    monkeypatch.setattr(sys, "argv", ["repeat", "--seeds", "0", "2"])
    module.main()
    assert [call.args for call in experiment.call_args_list] == [(0,), (2,)]
    assert [run["seed"] for run in json.loads(capsys.readouterr().out)["runs"]] == [0, 2]


@pytest.mark.parametrize("seeds", [["0"], ["0", "0"]])
def test_repeat_requires_two_distinct_seeds(monkeypatch, capsys, seeds):
    module = importlib.import_module("experiments.repeat")
    experiment = Mock(side_effect=AssertionError("experiment must not start"))
    monkeypatch.setattr(module, "run", experiment)
    monkeypatch.setattr(sys, "argv", ["repeat", "--seeds"] + seeds)
    with pytest.raises(SystemExit) as error:
        module.main()
    assert error.value.code == 2
    assert "at least two different seeds" in capsys.readouterr().err
    experiment.assert_not_called()
