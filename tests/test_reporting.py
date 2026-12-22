# SPDX-License-Identifier: SUL-1.0
"""Test report isolation, accuracy and output transactions."""

import dataclasses
import pathlib
import sys

import pytest

from falak_ml import __main__ as cli
from falak_ml import dataset
from falak_ml import reporting
from falak_ml import training

_DATA = pathlib.Path(__file__).parents[1] / "examples" / "observations.csv"


@pytest.mark.parametrize("task", ["binary", "regression"])
def test_ablation(task):
    """Match each omission with an independently loaded single input."""
    names = ("signal", "activity")
    data = dataset.read_csv(_DATA, features=names)
    result = reporting.analyze(data, task=task, block_size=3)
    for name, change in result.importance:
        keep = tuple(other for other in names if other != name)
        sample = dataset.read_csv(_DATA, features=keep)
        reduced = training.evaluate(sample, task=task)
        assert change == reduced.score - result.evaluation.score
    page = result.html()
    assert "95%" in page
    assert "56 predictions" in page
    assert "https:" not in page
    assert result.evaluation.dataset_fingerprint in page


def test_single_feature():
    """Omitting the only feature uses the baseline and escapes column names."""
    data = dataset.read_csv(_DATA, features=("signal",))
    report = reporting.analyze(
        dataclasses.replace(data, features=("<script>alert(1)</script>",))
    )
    scores = report.evaluation
    assert report.importance[0][1] == scores.reference_score - scores.score
    assert "<script>" not in report.html()
    assert "&lt;script&gt;" in report.html()
    assert "bootstrap" not in report.html()


def test_train_outputs(tmp_path, monkeypatch):
    """Stage all output types together and refuse an existing destination."""
    paths = [tmp_path / name for name in ("page", "model", "rows", "record")]
    args = ["falak-ml", "train", str(_DATA), "--block-size", "3"]
    flags = ["--report", "--save-model", "--predictions", "--record"]
    for flag, path in zip(flags, paths, strict=True):
        args.extend((flag, str(path)))
    monkeypatch.setattr(sys, "argv", args)
    cli.main()
    assert paths[0].read_text().startswith("<!doctype html>")
    assert len(paths[2].read_text().splitlines()) == 57
    assert all(path.stat().st_size for path in paths)
    with pytest.raises(SystemExit, match="2"):
        cli.main()


def test_invalid_interval(tmp_path, monkeypatch):
    """Never leave predictions behind when a report cannot be produced."""
    args = [
        "falak-ml",
        "train",
        str(_DATA),
        "--block-size",
        "0",
        "--predictions",
        str(tmp_path / "rows"),
    ]
    for options in ([], ["--report", str(tmp_path / "page")]):
        monkeypatch.setattr(sys, "argv", args + options)
        with pytest.raises(SystemExit, match="2"):
            cli.main()
        assert not list(tmp_path.iterdir())
