# SPDX-License-Identifier: SUL-1.0
"""Tests the errors for new rows that do not continue a fitted model."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast

_START = "must start at 2025-03-02 00:00:00 with consecutive dates"


def _panel(names, first, days):
    """Creates daily sales with a weekly pattern."""
    step = np.arange(first, first + days)
    dates = pd.Timestamp("2025-01-01") + pd.to_timedelta(step, unit="D")
    return pd.concat(
        [
            pd.DataFrame({"unique_id": name, "ds": dates, "y": size + step % 7})
            for size, name in enumerate(names, 20)
        ],
        ignore_index=True,
    )


def _predictor(data, first="ridge", **options):
    """Fits the same two models, starting with the requested one."""
    models = {
        "ridge": forecast.regression(lags=(1, 7)),
        "season": forecast.model("seasonal", period=7),
    }
    order = sorted(models, key=lambda name: name != first)
    predictor = forecast.Predictor(2, metric="mae", **options)
    return predictor.fit(data, {key: models[key] for key in order}, windows=2)


def _single(data, **options):
    recipe = forecast.regression(lags=(1, 7))
    if options:
        recipe = forecast.transform(recipe, **options)
    return forecast.fit_regression(data, recipe, horizon=2)


_NEXT = _panel("abc", 60, 3)
_MISTAKES = {
    "sent twice": (
        _panel("abc", 59, 1),
        "rows of a start at 2025-03-01 00:00:00. Send only later rows",
    ),
    "overlap in one series": (
        pd.concat([_NEXT, _panel("b", 58, 2)]),
        "rows of b start at 2025-02-28 00:00:00. Send only later rows",
    ),
    "gap before": (
        _panel("abc", 61, 2),
        "rows of a start at 2025-03-03 00:00:00. Add the rows in between",
    ),
    "gap in one series": (
        _NEXT.drop(3),
        "rows of b start at 2025-03-03 00:00:00. Add the rows in between",
    ),
    "missing": (_NEXT[_NEXT["unique_id"] == "b"], "No rows for a and 1 more."),
    "new": (
        pd.concat([_NEXT, _panel(["new"], 10, 53)]),
        "Unknown series: new.",
    ),
}


@pytest.mark.parametrize("mistake", _MISTAKES)
def test_errors_name_the_series_and_date(mistake):
    rows, expected = _MISTAKES[mistake]
    data = _panel("abc", 0, 60)
    fitted = [
        _predictor(data),
        _predictor(data, "season"),
        _single(data),
        _single(data, differences=1),
    ]
    for model in fitted:
        before = model.predict()
        with pytest.raises(ValueError) as error:
            model.update(rows)
        assert _START in str(error.value)
        assert expected in str(error.value)
        pd.testing.assert_frame_equal(model.predict(), before)
        model.update(_NEXT)


def test_advice_leads_to_a_forecast():
    """Follows each hint of the two kinds of model."""
    data = _panel("ab", 0, 60)
    fixed = data.assign(y=data["y"].where(data.index != 59, 90.0))
    late = pd.concat([data, _panel("a", 60, 1)])
    new = _panel(["new"], 10, 51)
    predictor, single = _predictor(data), _single(data)
    hints = {
        "corrected": (fixed[fixed["ds"] == "2025-03-01"], "replace_history"),
        "missing": (late.tail(1), "incremental_regression"),
        "new": (pd.concat([_panel("ab", 60, 1), new]), "transfer"),
    }
    for rows, tool in hints.values():
        with pytest.raises(ValueError, match="predict_panel"):
            predictor.update(rows)
        with pytest.raises(ValueError, match=tool):
            single.update(rows)

    result = predictor.predict_panel(fixed, models="ridge")
    expected = single.replace_history(fixed).predict()
    np.testing.assert_allclose(result["prediction"], expected["prediction"])
    fresh = predictor.predict_panel(new, models="ridge")
    np.testing.assert_allclose(
        fresh["prediction"], single.transfer(new).predict()["prediction"]
    )
    part = predictor.predict_panel(late[late["unique_id"] == "a"])
    predictor.update(_panel("ab", 60, 1))
    both = predictor.predict_panel(pd.concat([data, _panel("ab", 60, 1)]))
    both = both[both["unique_id"] == "a"].reset_index(drop=True)
    pd.testing.assert_frame_equal(part, both)


def test_short_late_and_ended_series():
    """The options that keep series apart need the same errors."""
    data = pd.concat([_panel("ab", 0, 60), _panel("c", 50, 10)])
    predictor = _predictor(data, min_history=30)
    with pytest.raises(ValueError, match="No rows for c. "):
        predictor.update(_panel("ab", 60, 1))
    predictor.update(_NEXT)

    predictor = _predictor(_panel("ab", 0, 60), max_gap=2)
    with pytest.raises(
        ValueError, match="b start at 2025-02-28.*predict_panel"
    ):
        predictor.update(_panel("b", 58, 3))
    for new in (_panel(["new"], 10, 51), _panel(["new"], 60, 1)):
        with pytest.raises(ValueError, match="Unknown series: new"):
            predictor.update(pd.concat([_panel("ab", 60, 1), new]))
    predictor.update(_panel("b", 60, 1))
    assert predictor.filled["unique_id"].tolist() == ["a"]

    predictor = _predictor(_panel("ab", 0, 60), keep_ended=True)
    predictor.update(_panel("a", 60, 1))
    with pytest.raises(ValueError, match="bring back b, which ended"):
        predictor.update(_panel("ab", 61, 1))
    assert set(predictor.predict()["unique_id"]) == {"a"}
