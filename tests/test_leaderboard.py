# SPDX-License-Identifier: SUL-1.0
"""Checks forecast rankings against the original observations and dates."""

import csv
import dataclasses
import json
import pathlib
import statistics
import sys

import numpy as np
import pytest
from sklearn import dummy
from sklearn import linear_model

from falak_ml import __main__
from falak_ml import dataset
from falak_ml import forecasting
from falak_ml import leaderboard

_EXAMPLES = pathlib.Path(__file__).resolve().parents[1] / "examples"
_DAILY = _EXAMPLES / "daily.csv"


def _daily():
    with _DAILY.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def test_same_panel_and_seasonal_reference():
    """Recomputes the score from both shops, independent of feature layout."""
    rows = _daily()
    data = forecasting.daily_series(reversed(rows), lags=(7, 1)).data
    original = data.x.copy()
    entries = leaderboard.evaluate(data, baseline="lag_7")
    assert [entry.name for entry in entries] == ["linear", "forest"]
    np.testing.assert_array_equal(data.x, original)
    losses = [
        abs(int(row["y"]) - int(prior["y"]))
        for row, prior in zip(rows[70:], rows[56:-14], strict=True)
    ]
    targets = [int(row["y"]) for row in rows[70:]]
    for entry in entries:
        assert entry.gap.timestamps == 56
        assert entry.gap.observations == 112
        assert entry.evaluation.folds == 8
        predictions = entry.evaluation.predictions
        assert [row.actual for row in predictions] == targets
        mae = statistics.mean(
            abs(row.prediction - value)
            for row, value in zip(predictions, targets, strict=True)
        )
        assert entry.evaluation.score == pytest.approx(mae)
        assert entry.gap.benchmark_score == pytest.approx(
            statistics.mean(losses)
        )
        assert entry.gap.difference == pytest.approx(
            mae - statistics.mean(losses)
        )


def test_ties_and_training_median():
    data = forecasting.daily_series(_daily()).data
    estimator = dummy.DummyRegressor(strategy="median")
    ranked = leaderboard.evaluate(data, models={"z": estimator, "a": estimator})
    assert [entry.name for entry in ranked] == ["a", "z"]
    assert not hasattr(estimator, "constant_")
    for entry in ranked:
        assert entry.gap.lower == entry.gap.upper == entry.gap.difference == 0


def test_binary_reference_and_invalid_probability():
    data = dataset.read_csv(
        _EXAMPLES / "observations.csv", features=("signal", "activity")
    )
    models = {"rate": dummy.DummyClassifier(strategy="prior")}
    (entry,) = leaderboard.evaluate(data, task="binary", models=models)
    assert entry.gap.metric == "Brier score"
    assert entry.gap.difference == pytest.approx(0)
    with pytest.raises(ValueError, match="probabilities"):
        leaderboard.evaluate(
            data, task="binary", models=models, baseline="activity"
        )


@pytest.mark.parametrize("models", [{}, {"": object()}, {"x": None}, {4: 1}])
def test_bad_candidates(models):
    data = forecasting.daily_series(_daily()).data
    with pytest.raises(ValueError, match="named estimator"):
        leaderboard.evaluate(data, models=models)


def test_bad_baseline_or_unavailable_inputs():
    data = forecasting.daily_series(_daily()).data
    with pytest.raises(ValueError, match="Unknown baseline"):
        leaderboard.evaluate(data, baseline="lag_42")
    late = dataclasses.replace(data, available_at=data.decision_times)
    with pytest.raises(ValueError):
        leaderboard.evaluate(late, models={"ridge": linear_model.Ridge()})


def _run(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["falak-ml", "forecast", *args])
    __main__.main()


def test_command(monkeypatch, capsys):
    _run(monkeypatch, str(_DAILY), "--baseline", "lag_7", "--models", "linear")
    result = json.loads(capsys.readouterr().out)
    assert result["predictions"] == 112
    assert result["folds"] == 8
    assert result["metric"] == "Mean absolute error"
    assert result["baseline_score"] == pytest.approx(4.544642857)
    (row,) = result["models"]
    assert row["model"] == "linear"
    assert row["score"] == pytest.approx(4.289704491)
    assert row["lower"] < row["difference"] < row["upper"]
    assert row["difference"] == pytest.approx(-0.2549383665)


def test_seven_days_ahead(monkeypatch, capsys):
    _run(
        monkeypatch,
        str(_DAILY),
        "--horizon",
        "7",
        "--models",
        "linear",
        "--lags",
        "1",
        "8",
        "--block-size",
        "3",
    )
    result = json.loads(capsys.readouterr().out)
    assert result["baseline"] == "training_median"
    assert result["horizon"] == 7
    assert result["block_size"] == 3


@pytest.mark.parametrize(
    ("header", "args", "message"),
    [
        ("", [], "nonempty CSV"),
        ("ds,y,y", [], "unique columns"),
        ("ds,y", ["--models", "forest", "forest"], "names must be unique"),
        ("ds,y", ["--horizon", "0"], "horizon"),
        ("ds,y", ["--lags", "1", "1"], "distinct lags"),
        ("ds,y", ["--models", "x"], "invalid choice"),
    ],
)
def test_invalid_command(header, args, message, tmp_path, monkeypatch, capsys):
    path = tmp_path / "series.csv"
    path.write_text(header, encoding="utf-8")
    with pytest.raises(SystemExit) as error:
        _run(monkeypatch, str(path), *args)
    assert error.value.code == 2
    output = capsys.readouterr()
    assert message in output.err
    assert not output.out
