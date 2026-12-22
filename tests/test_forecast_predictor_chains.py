# SPDX-License-Identifier: SUL-1.0
"""A predictor that moves on equals a fresh fit on the same rows.

Each case sets options that keep some series beside the shared history. Every
way to go on with new rows must still see all of them, and every file that
save writes must open again.
"""

import copy
import functools

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast

pytest.importorskip("sklearn")

_START = pd.Timestamp("2024-01-01")
_CUT = 70
_END = 90
_MODELS = {
    "ridge": forecast.regression(lags=(1, 7)),
    "naive": forecast.model("naive"),
}
_HOW = {"windows": 2, "calibration_windows": 2}


def _series(name, start, stop, level):
    """Builds a weekly cycle with its own noise from day start to day stop."""
    day = np.arange(start, stop)
    noise = np.random.default_rng(level).normal(size=stop)[start:]
    return pd.DataFrame(
        {
            "unique_id": name,
            "ds": _START + pd.to_timedelta(day, unit="D"),
            "y": level + day / 20 + 4 * np.sin(2 * np.pi * day / 7) + noise,
        }
    )


def _panel(*extra):
    """Adds series to two that run through the last day."""
    parts = [_series("a", 0, _END, 50), _series("b", 10, _END, 80)]
    return pd.concat([*parts, *extra], ignore_index=True)


_CASES = {
    "grows": ({"min_history": 25}, _panel(_series("new", 60, _END, 20))),
    # Its last rows fall on calibration dates, which leave it out.
    "ended": ({"keep_ended": True}, _panel(_series("gone", 0, 66, 60))),
    "all options": (
        {"min_history": 25, "keep_ended": True, "max_gap": 2},
        _panel(
            _series("gone", 0, 60, 60),
            # Its last days before the cut are filled, then it ends.
            _series("quiet", 0, 68, 65),
            _series("later", 0, 76, 70),
            _series("new", 60, _END, 20),
            _series("tiny", 66, _END, 40),
        ).drop(index=[30, 31, 85]),
    ),
    "mase": ({"metric": "mase", "metric_period": 7}, _panel()),
}
_OTHER = pd.concat(
    [_series("x", 0, _END, 44), _series("z", 20, _END, 90)], ignore_index=True
)


def _split(data):
    """Separates the rows before the cut from those that arrive later."""
    old = data["ds"] < _START + pd.Timedelta(_CUT, "D")
    return data[old], data[~old]


@functools.lru_cache(maxsize=None)
def _fitted(case, part):
    """Fits the options of a case to its old rows, all rows or new series."""
    options, data = _CASES[case]
    rows = {"old": _split(data)[0], "all": data, "other": _OTHER}[part]
    predictor = forecast.Predictor(3, **{"metric": "mae", **options})
    return predictor.fit(rows, _MODELS, **_HOW)


def _base(case):
    """Returns a predictor on the old rows that a test can move on."""
    return copy.copy(_fitted(case, "old"))


def _same_forecasts(result, expected, suffix=""):
    """Compares every single model on every series."""
    for name in _MODELS:
        found = result.predict(model=name + suffix).assign(model=name)
        pd.testing.assert_frame_equal(
            found, expected.predict(model=name), rtol=1e-10
        )


def _same_evidence(result, expected):
    """Compares what the models were chosen and calibrated on."""
    for report in ("validation_predictions", "calibration_predictions"):
        pd.testing.assert_frame_equal(
            getattr(result, report)(), getattr(expected, report)(), rtol=1e-10
        )
    assert result.weights == expected.weights


def _same_series(result, expected, suffix=""):
    """Compares the series kept beside the shared history."""
    for report in ("short_series", "ended_series", "filled"):
        found, table = getattr(result, report), getattr(expected, report)
        if "model" in table:
            table = table.assign(model=table["model"] + suffix)
        if "windows" in table:
            # Counts the validation windows, which only a new fit replaces.
            found, table = (
                part.drop(columns="windows") for part in (found, table)
            )
        pd.testing.assert_frame_equal(found, table)


def _reloaded(predictor, tmp_path):
    """Writes a file, then opens it both ways."""
    path = tmp_path / "chain.falak"
    predictor.save(path, data_only=True)
    restored = forecast.Predictor.load(path)
    with forecast.PredictorStore(path) as store:
        for opened in (restored, store):
            _same_series(opened, predictor)
            for report in ("predict_intervals", "fit_summary"):
                pd.testing.assert_frame_equal(
                    getattr(opened, report)(), getattr(predictor, report)()
                )
    return restored


@pytest.mark.parametrize("case", _CASES)
def test_refresh_equals_a_fit_on_all_rows(case, tmp_path):
    """Short and ended series must reach the new fit too."""
    _, new = _split(_CASES[case][1])
    result = forecast.refresh_predictor(_base(case), new, **_HOW)
    expected = _fitted(case, "all")
    _same_forecasts(result, expected)
    _same_evidence(result, expected)
    _same_series(result, expected)
    pd.testing.assert_frame_equal(result.ended_series, expected.ended_series)
    _reloaded(result, tmp_path)


_REFITS = {
    "update": lambda base, new: base.update(new, refit=True),
    "refit_full": lambda base, new: base.update(new).refit_full(),
    "refit_predictor": lambda base, new: forecast.refit_predictor(
        base.update(new), suffix="_NEW"
    ),
}


@pytest.mark.parametrize(
    "case, way",
    [
        *(("grows", way) for way in _REFITS),
        *(("all options", way) for way in _REFITS),
        ("ended", "refit_full"),
        ("mase", "refit_full"),
    ],
)
def test_refit_equals_a_fit_on_all_rows(case, way, tmp_path):
    """Every way to train again learns from every series, then reloads."""
    _, new = _split(_CASES[case][1])
    result = _REFITS[way](_base(case), new)
    suffix = "_NEW" if way == "refit_predictor" else ""
    expected = _fitted(case, "all")
    _same_forecasts(result, expected, suffix)
    _same_series(result, expected, suffix)
    restored = _reloaded(result, tmp_path)
    _same_forecasts(restored.refit_full(), expected, suffix)


def test_partial_refit_leaves_a_grown_series_apart():
    """Models that keep their fit can't start to follow another series."""
    _, new = _split(_CASES["grows"][1])
    source = _base("grows").update(new)
    result = forecast.refit_predictor(source, models="ridge")
    assert set(result.short_series["unique_id"]) == {"new"}
    grid = ["unique_id", "ds"]
    pd.testing.assert_frame_equal(
        result.predict()[grid], source.predict()[grid]
    )
    assert result.refit_full().short_series.empty


@pytest.mark.parametrize(
    "case, before",
    [
        ("grows", "refit"),
        ("ended", "fit"),
        ("all options", "update"),
        ("all options", "refit"),
        ("mase", "fit"),
    ],
)
def test_files_open_after_series_joined_or_left(case, before, tmp_path):
    """Calibration errors stay with the series that were measured."""
    source = _base(case)
    if before != "fit":
        _, new = _split(_CASES[case][1])
        source.update(new, refit=before == "refit")
        _reloaded(source, tmp_path)
    moved = source.transfer(_OTHER, use_source_calibration=True)
    restored = _reloaded(moved, tmp_path)
    pd.testing.assert_frame_equal(
        restored.calibration_predictions(), source.calibration_predictions()
    )
    _same_forecasts(restored.refit_full(), _fitted(case, "other"))


def test_refresh_waits_for_the_labels_of_a_series_that_grew():
    """A late value moves the windows of all series, never before the batch."""
    _, new = _split(_CASES["grows"][1])
    base = _base("grows")
    # Two windows and two calibration blocks of three days take twelve dates.
    batch = new[new["ds"] < base.origin + pd.Timedelta(16, "D")]
    batch = batch.assign(available_at=batch["ds"])
    result = forecast.refresh_predictor(base, batch, **_HOW)
    assert "new" in set(result.validation_predictions()["unique_id"])
    late = batch["unique_id"].eq("new") & batch["ds"].eq(
        base.origin + pd.Timedelta(5, "D")
    )
    batch.loc[late, "available_at"] = base.origin + pd.Timedelta(12, "D")
    with pytest.raises(ValueError, match="6 new validation dates.*found 5"):
        forecast.refresh_predictor(base, batch, **_HOW)
