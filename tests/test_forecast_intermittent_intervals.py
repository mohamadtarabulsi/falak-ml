# SPDX-License-Identifier: SUL-1.0
"""Checks rolling sparse-demand intervals, inner release cuts and alignment."""

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast import catalog
from falak_ml.forecast import distribution_scores
from falak_ml.forecast import intermittent
from falak_ml.forecast import intermittent_quantiles
from falak_ml.forecast import probabilistic


def _sales(values, name="wheel"):
    return pd.DataFrame(
        {
            "unique_id": name,
            "ds": pd.date_range("2026-01-01", periods=len(values)),
            "y": values,
        }
    )


def _future(length, n, name="wheel"):
    return _sales(range(length + n), name).iloc[length:].drop(columns="y")


def test_manual_pooled_rank():
    """Two origins, each with two leads, share one per-item error pool."""
    model = intermittent_quantiles(
        alpha=1.0, quantiles=(0.05, 0.25, 0.5, 0.75, 0.95)
    )
    data = _sales([2, 0, 5, 3, 7])
    rows = probabilistic(data, {"rate": model}, horizon=2)
    # Fit 2 against [0,5], then 5/2 against [3,7]. Sorted absolute
    # errors are [0.5,2,3,4.5]. At .75 the rank is ceil(.5*5)=3.
    np.testing.assert_allclose(rows.prediction, [2.5, 4.0, 7.0, 10.0, 11.5] * 2)


def test_zero_ranges_come_from_past_demand():
    """Without a demand forecast, every past sale is an error."""
    model = intermittent_quantiles("zero", quantiles=(0.05, 0.25, 0.5, 0.75))
    data = _sales([2, 0, 5, 3, 7])
    rows = probabilistic(data, {"none": model}, horizon=2)
    # The errors are [3,7] and [0,5]. At .75 the rank is ceil(.5*5)=3.
    np.testing.assert_array_equal(rows.prediction, [0.0, 0.0, 0.0, 5.0] * 2)


def test_catalog_zero_still_takes_negative_targets():
    """Only the model with ranges needs demand that is never negative."""
    history, future = _sales([-1, 4, -2]), _future(3, 2)
    rows = catalog.model("zero")(history, future, freq="D")
    np.testing.assert_array_equal(rows.prediction, [0.0, 0.0])
    with pytest.raises(ValueError, match="nonnegative"):
        intermittent_quantiles("zero")(history, future, freq="D")


@pytest.mark.parametrize("max_windows", [1, 5])
def test_only_latest_complete_windows_are_used(max_windows):
    """Compare against an independent rolling implementation for unit alpha."""
    data = _sales([2, 7, 3, 0, 4, 0, 0, 5, 0, 6, 3, 0, 8, 1, 1, 12])
    levels = [0.1, 0.25, 0.5, 0.75, 0.9]
    model = intermittent_quantiles(
        quantiles=levels, max_windows=max_windows, alpha=1.0
    )
    rows = probabilistic(data, {"rate": model}, horizon=2)
    errors = []
    for w in range(1, max_windows + 1):
        start = len(data) - 2 * w
        events = np.flatnonzero(data.y[:start])
        last = events[-1]
        rate = data.y[last] / (last - events[-2])
        errors.extend(abs(data.y[start : start + 2] - rate))
    expected = []
    for q in levels:
        k = min(len(errors), int(np.ceil(abs(2 * q - 1) * (len(errors) + 1))))
        offset = 0 if not k else np.sign(q - 0.5) * sorted(errors)[k - 1]
        expected.append(max(0, 12 + offset))
    np.testing.assert_allclose(rows.prediction, expected * 2)


def test_inner_cutoffs_exclude_tied_releases():
    data = _sales([2, 0, 5, 3, 7])
    data["available_at"] = data.ds
    data.loc[2, "available_at"] = data.ds[3]
    model = intermittent_quantiles(alpha=1.0)
    rows = probabilistic(data, {"rate": model}, horizon=2)
    # At day four the rate remains 2. Errors against 3 and 7 are 1 and 5.
    np.testing.assert_allclose(rows.prediction, [2.0, 7.0, 12.0] * 2)


def test_first_unpublished_cell_blocks_subsequent_labels():
    data = _sales([2, 0, 5, 3, 7, 1])
    data["available_at"] = data.ds
    data.loc[1, "available_at"] = data.ds[4]
    model = intermittent_quantiles(alpha=1.0, max_windows=1)
    rows = probabilistic(data, {"rate": model}, horizon=2)
    # Neither 5 nor 3 can be used at index 4. The largest error is 7-2.
    np.testing.assert_allclose(rows.prediction, [0, 1, 6] * 2)


def test_delayed_outer_labels_do_not_change_width_or_lead_alignment():
    model = intermittent_quantiles(alpha=1.0)
    data = _sales([2, 0, 5, 3, 7, 100, 101, 102])
    data["available_at"] = data.ds
    data.loc[5, "available_at"] = data.ds[6]
    rows = probabilistic(data, {"rate": model}, windows=1, horizon=2)
    np.testing.assert_allclose(rows.prediction, [2.5, 7, 11.5] * 2)
    np.testing.assert_array_equal(rows.actual, [101] * 3 + [102] * 3)
    assert rows.origin.eq(data.ds[6]).all()
    assert rows.bridge.eq(1).all()
    assert rows.horizon.tolist() == [1, 1, 1, 2, 2, 2]


@pytest.mark.parametrize(
    "method,options",
    [
        ("croston", {"alpha": 0.5}),
        ("croston_sba", {}),
        ("croston_optimized", {}),
        ("tsb", {"beta": 0.3}),
        ("adida", {"period": 4}),
        ("imapa", {"period": 3}),
        ("zero", {}),
    ],
)
def test_point_parity_and_unsorted_panel(method, options):
    data = pd.concat(
        [_sales([0] * 9, "rim"), _sales([3, 0, 0, 1, 9, 4, 0, 0, 2])]
    ).sample(frac=1, random_state=11)
    future = pd.concat([_future(9, 3), _future(9, 3, "rim")]).sample(
        frac=1, random_state=7
    )
    model = intermittent_quantiles(method, quantiles=(0.9, 0.1, 0.5), **options)
    rows = model(data, future, freq="D")
    point = intermittent(method, **options)(data, future, freq="D")
    centers = rows[rows["quantile"] == 0.5].drop(columns="quantile")
    pd.testing.assert_frame_equal(
        centers.reset_index(drop=True), point.reset_index(drop=True)
    )
    assert rows[rows.unique_id == "rim"].prediction.eq(0.0).all()
    assert rows.prediction.ge(0.0).all()


def test_short_window_uses_real_errors():
    rows = probabilistic(
        _sales([3, 3]), {"rate": intermittent_quantiles()}, horizon=5
    )
    np.testing.assert_array_equal(rows.prediction, [3.0] * 15)
    rows = probabilistic(
        _sales([3, 3, 5]),
        {"rate": intermittent_quantiles("adida", period=2)},
        horizon=5,
    )
    np.testing.assert_allclose(rows.prediction, [2.0, 4.0, 6.0] * 5)


def test_rolling_evaluation_and_sparse_leads():
    data = _sales([0, 0, 4, 0, 8, 9] * 4)
    models = {"stock": intermittent_quantiles("croston_sba")}
    rows = probabilistic(data, models, windows=3, horizon=[1, 3])
    assert rows.origin.nunique() == 3
    assert set(rows.horizon) == {1, 3}
    assert len(rows) == 18
    assert len(distribution_scores(rows)) > 0


@pytest.mark.parametrize(
    "options,match",
    [
        ({"quantiles": None}, "quantiles"),
        ({"quantiles": [0.5, 0.5]}, "distinct"),
        ({"quantiles": [0, 1]}, "quantiles"),
        ({"max_windows": False}, "max_windows"),
        ({"max_windows": 1.5}, "max_windows"),
        ({"method": "unknown"}, "'unknown'. Choose one of croston, .*, zero"),
        ({"method": "adida", "period": -1}, "period"),
    ],
)
def test_invalid_model_arguments(options, match):
    with pytest.raises(ValueError, match=match):
        intermittent_quantiles(**options)


@pytest.mark.parametrize(
    "values,options,match",
    [
        ([3], {}, "calibration"),
        ([3, 3], {"method": "imapa", "period": 2}, "calibration"),
        ([-1, 2], {}, "nonnegative"),
        ([0, 1.5e308], {"alpha": 1.0}, "numeric range"),
    ],
)
def test_invalid_demand(values, options, match):
    model = intermittent_quantiles(**options)
    with pytest.raises(ValueError, match=match):
        model(_sales(values), _future(len(values), 2), freq="D")


@pytest.mark.parametrize(
    "release,match",
    [
        ("2025-12-31", "releases"),
        ("2026-01-04", "releases"),
        ("2026-01-03", "calibration"),
        ("NaT", "releases"),
    ],
)
def test_invalid_release_or_no_fit(release, match):
    history = _sales([1, 2, 1])
    history.attrs["forecast_releases"] = (
        pd.Timestamp(release),
        *history.ds[1:],
    )
    with pytest.raises(ValueError, match=match):
        intermittent_quantiles()(history, _future(3, 2), freq="D")


def test_invalid_forecast_origin():
    future = _future(3, 2)
    future.attrs["forecast_origin"] = pd.Timestamp("2026-01-01")
    with pytest.raises(ValueError, match="origin"):
        intermittent_quantiles()(_sales([0, 1, 2]), future, freq="D")
