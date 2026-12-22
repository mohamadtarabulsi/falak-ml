# SPDX-License-Identifier: SUL-1.0
"""Checks that resource measurements use equivalent, finite forecasts."""

import json
import pathlib

import numpy as np
import pytest

from benchmarks import m4_resources as resources


def test_excludes_warmup(monkeypatch):
    """The warm-up must have no effect on the median reported time."""
    calls = []

    def predict():
        calls.append(1)
        return np.ones((2, 1))

    wall = iter([1, 11, 13, 15, 17, 20])
    cpu = iter([0, 1, 2, 7, 8, 10])
    monkeypatch.setattr(resources.time, "perf_counter", lambda: next(wall))
    monkeypatch.setattr(resources.time, "process_time", lambda: next(cpu))
    values, elapsed, work = resources.measure(predict, (2, 1), 3)
    assert len(calls) == 4
    np.testing.assert_array_equal(values, [[1], [1]])
    assert elapsed == 3
    assert work == 2


@pytest.mark.parametrize("bad", [np.nan, np.inf, 1.1])
def test_changed_predictions(bad):
    """A successful warm-up alone is insufficient to report a time."""
    results = iter([np.ones((1, 1)), np.full((1, 1), bad)])
    with pytest.raises((AssertionError, ValueError)):
        resources.measure(lambda: next(results), (1, 1), 1)


def test_measurement_rejects_invalid_input():
    """A blank measurement and transposed series would misstate results."""
    with pytest.raises(ValueError, match="timed run"):
        resources.measure(lambda: np.ones((2, 1)), (2, 1), 0)
    with pytest.raises(ValueError, match="shape"):
        resources.measure(lambda: np.ones((1, 2)), (2, 1), 1)
    with pytest.raises(ValueError, match="Nonfinite"):
        resources.check(np.array([np.nan]), np.array([np.nan]))


@pytest.mark.parametrize("offset", [0.0, 0.01])
def test_worker_isolation(monkeypatch, tmp_path, offset):
    """Any deviation between processes must fail the whole comparison."""
    seen = []

    def invoke(command, *, env, check):
        assert check and env["OPENBLAS_NUM_THREADS"] == "1"
        assert command[1:3] == ["-m", "benchmarks.m4_resources"]
        name = command[-1]
        seen.append(name)
        path = pathlib.Path(command[command.index("--output") + 1])
        path.write_text(
            json.dumps(
                {
                    "split": "Weekly",
                    "model": name,
                    "version": "1",
                    "repeats": 2,
                    "wall_seconds": 0.5,
                    "cpu_seconds": 0.4,
                    "peak_mib": 42,
                }
            ),
            encoding="utf-8",
        )
        values = np.ones((3, 2)) + (offset if name == "Darts" else 0.0)
        np.save(path.with_suffix(".npy"), values)

    monkeypatch.setattr(resources.subprocess, "run", invoke)
    if offset:
        with pytest.raises(AssertionError):
            resources.compare(tmp_path, "Weekly", 2)
    else:
        rows = resources.compare(tmp_path, "Weekly", 2)
        assert [row.model for row in rows] == seen
    assert seen == ["Falak", "MLForecast", "Darts"]
