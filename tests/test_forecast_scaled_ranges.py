# SPDX-License-Identifier: SUL-1.0
"""Ranges that share the errors of all series in units of each series."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast import _scaled_errors

_HORIZON = 3


def _panel(scales, length=60, seed=0):
    """Draws noise around a level for series of very different size."""
    noise = np.random.default_rng(seed).normal(size=(len(scales), length))
    dates = pd.date_range("2025-01-01", periods=length)
    return pd.concat(
        [
            pd.DataFrame(
                {"unique_id": f"{i:03}", "ds": dates, "y": s * (10 + row)}
            )
            for i, (s, row) in enumerate(zip(scales, noise, strict=True))
        ],
        ignore_index=True,
    )


def _fit(data, windows=6, **options):
    """Repeats the last value, so errors scale exactly with the data."""
    return forecast.Predictor(_HORIZON, **options).fit(
        data,
        {"last": forecast.model("naive")},
        windows=1,
        calibration_windows=windows,
    )


def _offsets(rows):
    """Returns distances from the forecast by series."""
    table = rows.set_index("unique_id")
    return table[["lower", "upper"]].sub(table["prediction"], axis=0)


def test_rescaling_one_series_moves_only_its_own_range():
    data = _panel([1, 1, 1, 1])
    larger = data.assign(y=data["y"].where(data["unique_id"] != "002", 1e3))
    mask = data["unique_id"] == "002"
    larger.loc[mask, "y"] = data.loc[mask, "y"] * 1_000
    before = _offsets(_fit(data).predict_intervals())
    after = _offsets(_fit(larger).predict_intervals())
    ratio = (after / before).groupby(level=0).agg(["min", "max"])
    np.testing.assert_allclose(ratio.loc["002"], 1_000)
    np.testing.assert_allclose(ratio.drop("002"), 1)


def test_ranges_hold_the_promised_share_of_new_outcomes():
    scales = 10.0 ** np.random.default_rng(1).uniform(-2, 4, size=300)
    data = _panel(scales, length=60)
    known = data[data["ds"] < data["ds"].max() - pd.Timedelta(2, "D")]
    held_out = data.drop(known.index)
    fitted = _fit(known)
    scores = fitted.evaluate_intervals(held_out, level=0.8)
    scores = scores[scores["model"] == "ensemble"]
    assert scores["coverage"].mean() == pytest.approx(0.8, abs=0.05)
    raw = fitted.predict_intervals(by=("horizon",))
    width = _offsets(raw).groupby(level=0).first()
    small, large = scales.argmin(), scales.argmax()
    # Raw errors give the smallest series the range of an average one.
    assert width["upper"].iloc[small] == pytest.approx(
        width["upper"].iloc[large]
    )


def test_quantiles_never_cross_and_agree_with_ranges():
    fitted = _fit(_panel([1, 50]))
    levels = (0.9, 0.1, 0.5, 0.3, 0.99)
    grid = fitted.predict_quantiles(quantiles=levels)
    wide = grid.pivot(
        index=["unique_id", "ds"], columns="quantile", values="prediction"
    )
    assert (wide.diff(axis=1).iloc[:, 1:] >= 0).all(axis=None)
    bands = fitted.predict_intervals(level=0.8)
    np.testing.assert_allclose(wide[[0.1, 0.9]], bands[["lower", "upper"]])


def test_a_few_errors_are_enough_for_any_level():
    fitted = _fit(_panel([1]), windows=1)
    bands = fitted.predict_intervals(level=0.95)
    assert (bands["lower"] < bands["prediction"]).all()
    assert (bands["upper"] > bands["prediction"]).all()
    with pytest.raises(ValueError, match="need at least"):
        fitted.predict_intervals(level=0.95, by=("horizon",))


def test_a_series_too_short_to_test_still_gets_a_range():
    data = _panel([1, 1, 100])
    late = data["ds"] >= data["ds"].max() - pd.Timedelta(9, "D")
    data = data[late | (data["unique_id"] != "002")]
    bands = _fit(data, min_history=20).predict_intervals()
    widths = (bands["upper"] - bands["lower"]).groupby(bands["unique_id"])
    assert set(widths.groups) == {"000", "001", "002"}
    assert widths.mean()["002"] > 20 * widths.mean()["000"]


def test_a_series_that_never_moves_has_an_exact_range():
    data = _panel([1, 0]).replace({"y": {0.0: 5.0}})
    bands = _fit(data).predict_intervals().set_index("unique_id")
    assert bands.loc["001", ["lower", "upper"]].sub(5).abs().max(axis=None) < 5
    only = _fit(_panel([0]).assign(y=5.0)).predict_intervals()
    np.testing.assert_allclose(only[["lower", "upper"]], 5)


def test_recent_errors_count_most():
    rows = pd.DataFrame(
        {
            "model": "one",
            "unique_id": "a",
            "origin": range(8),
            "ds": range(8),
            "horizon": 1,
            "actual": [1.0, -1.0] * 2 + [4.0, -4.0] * 2,
            "prediction": 0.0,
        }
    )
    target = pd.DataFrame({"model": ["one"], "unique_id": "a", "horizon": 1})
    history = pd.DataFrame({"unique_id": "a", "y": [0.0, 1.0, 0.0, 1.0]})
    requests = [(0.1, True), (0.9, False)]
    calm_first, count = _scaled_errors.offsets(rows, target, history, requests)
    rows["actual"] = rows["actual"].to_numpy()[::-1]
    calm_last, _ = _scaled_errors.offsets(rows, target, history, requests)
    assert count.tolist() == [8]
    assert np.diff(calm_first) > 1.1 * np.diff(calm_last)


def test_a_window_is_measured_by_windows_that_share_no_date():
    size = np.array([[1.0, 2.0, 4.0]])
    apart = np.array([[0, 0, 1], [0, 0, 0], [1, 0, 0]], dtype=bool)
    # pylint: disable-next=protected-access
    ahead, past = _scaled_errors._sizes(size, np.array([1.0]), apart)
    prior = 2 * 1.3 * 2.0
    weights = 0.5 ** (np.array([2, 1, 0]) / 10)
    expected = (weights @ size[0] + prior) / (weights.sum() + 2)
    np.testing.assert_allclose(ahead, expected)
    first = (weights[2] * 4 + prior) / (weights[2] + 2)
    last = (weights[0] * 1 + prior) / (weights[0] + 2)
    np.testing.assert_allclose(past, [[first, prior / 2, last]])


def test_new_series_borrow_ranges_in_their_own_units():
    source = _fit(_panel([1, 1, 1]))
    history = _panel([1_000], seed=5).assign(unique_id="new")
    moved = source.transfer(history, use_source_calibration=True)
    bands = moved.predict_intervals()
    width = (bands["upper"] - bands["lower"]).mean()
    own = _fit(history).predict_intervals()
    assert width == pytest.approx((own["upper"] - own["lower"]).mean(), rel=0.4)
