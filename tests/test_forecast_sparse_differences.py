# SPDX-License-Identifier: SUL-1.0
"""Verifies sparse level forecasts against complete difference paths."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast


def _data():
    series = []
    for key, size in (("a", 53), ("b", 47)):
        times = np.arange(size)
        series.append(
            pd.DataFrame(
                {
                    "unique_id": key,
                    "ds": pd.date_range(end="2025-03-31", periods=size),
                    "y": 10 + times + np.sin(times),
                }
            )
        )
    return pd.concat(series, ignore_index=True)


def _recipe(strategy="direct", differences=(1, 7)):
    model = forecast.regression(lags=(1, 3), windows=(3,), strategy=strategy)
    return forecast.transform(model, differences=differences, scale=True)


def _compare(selected, dense):
    expected = dense[dense.horizon.isin([2, 5])].reset_index(drop=True)
    assert sorted(selected.horizon.unique()) == [2, 5]
    pd.testing.assert_frame_equal(selected, expected, check_exact=True)


@pytest.mark.parametrize("strategy", ["stacked", "direct"])
@pytest.mark.parametrize("differences", [(1, 7), "auto", "kpss"])
def test_sparse_matches_complete_path(strategy, differences, tmp_path):
    recipe = _recipe(strategy, differences)
    data = _data()
    prepared = forecast.preprocess_regression(data, recipe, horizon=[2, 5])
    selected = prepared.fit(fitted=True)
    dense = forecast.fit_regression(data, recipe, horizon=5, fitted=True)
    assert selected.training_rows == dense.training_rows
    _compare(selected.fitted_values(), dense.fitted_values())
    _compare(selected.predict(), dense.predict())
    pd.testing.assert_frame_equal(
        selected.predict(4), selected.predict(2), check_exact=True
    )
    assert len(selected.make_future_dataframe(4)) == 4
    assert (
        len(selected.get_missing_future(selected.make_future_dataframe(4))) == 6
    )
    with pytest.raises(ValueError, match="No fitted leads"):
        selected.predict(1)
    with pytest.raises(ValueError, match="exceeds fitted"):
        selected.make_future_dataframe(6)
    update = dense.make_future_dataframe(1).assign(y=[63.0, 57.0])
    for fitted in (selected, dense):
        fitted.update(update)
    _compare(selected.predict(), dense.predict())
    _compare(selected.subset(["a"]).predict(), dense.subset(["a"]).predict())
    history = pd.concat([data, update], ignore_index=True)
    replaced = selected.replace_history(history)
    _compare(replaced.predict(), dense.predict())
    other = history[history.unique_id == "a"].assign(unique_id="new")
    transferred = selected.transfer(other)
    reference = dense.transfer(other)
    _compare(transferred.predict(), reference.predict())
    path = tmp_path / "selected.falak"
    forecast.save_regression(transferred, path)
    restored = forecast.load_regression(path)
    _compare(restored.predict(), reference.predict())
    change = reference.make_future_dataframe(1).assign(y=64.0)
    restored.update(change)
    reference.update(change)
    _compare(restored.predict(), reference.predict())


@pytest.mark.parametrize("strategy", ["stacked", "direct"])
def test_shifted_differences_with_callbacks(strategy):
    recipe = _recipe(strategy)
    selected = forecast.fit_regression(
        _data(), recipe, horizon=2, output_chunk_shift=2
    )
    dense = forecast.fit_regression(_data(), recipe, horizon=4)
    seen = []

    def adjust(predictions):
        seen.append(len(predictions))
        return predictions + 0.5

    actual = selected.predict(after_predict=adjust)
    assert sum(seen) == 8
    expected = dense.predict(after_predict=adjust)
    expected = expected[expected.horizon >= 3].reset_index(drop=True)
    pd.testing.assert_frame_equal(actual, expected, check_exact=True)


def test_intermediate_known_release_and_mask():
    data = _data()
    data["known_at"] = data.ds - pd.Timedelta(days=6)
    data["price"] = np.arange(len(data))
    recipe = _recipe()
    model = forecast.fit_regression(
        data, recipe, horizon=[2, 5], known=["price"]
    )
    grid = model.make_future_dataframe()
    future = grid.assign(price=2.0, known_at=data.ds.max())
    earlier = future.ds == model.origin
    future.loc[earlier, "known_at"] = model.origin
    with pytest.raises(ValueError, match="known|released"):
        model.predict(future=future)
    masked = forecast.fit_regression(
        data, recipe, horizon=[2, 5], known=["price"], known_by_horizon={1: []}
    )
    actual = masked.predict(future=future)
    future.loc[earlier, "price"] = 1e10
    pd.testing.assert_frame_equal(
        actual, masked.predict(future=future), check_exact=True
    )


def test_too_many_intermediate_leads():
    with pytest.raises(ValueError, match="Insufficient history"):
        forecast.fit_regression(_data(), _recipe(), horizon=[1, 10**9])
