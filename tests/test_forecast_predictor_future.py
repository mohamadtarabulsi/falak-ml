# SPDX-License-Identifier: SUL-1.0
"""Replace released histories without updating a fitted Predictor."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast


def _series(name, start="2023-01-01", *, length=60):
    return pd.DataFrame(
        {
            "unique_id": name,
            "ds": pd.date_range(start, periods=length),
            "y": np.sin(np.arange(length) / 10),
        }
    )


def _panel():
    return pd.concat([_series("a"), _series("b")], ignore_index=True)


@pytest.fixture(scope="module", name="fitted")
def _fitted():
    """Returns a reusable two-series predictor."""
    return forecast.Predictor(3, metric="mae").fit(
        _panel(),
        models={
            "ridge": forecast.regression(),
            "recent": forecast.model("naive"),
        },
        windows=2,
    )


def test_current(fitted):
    """The active panel reproduces the forecasts and their key template."""
    history = _panel().sample(frac=1.0, random_state=3)
    expected = fitted.predict()
    keys = fitted.make_future_dataframe(history)
    pd.testing.assert_frame_equal(keys, fitted.make_future_dataframe())
    actual = fitted.predict_panel(history, models="ensemble")
    pd.testing.assert_frame_equal(actual, expected)
    explicit = fitted.predict_panel(history, keys, models="ensemble")
    pd.testing.assert_frame_equal(explicit, expected)


@pytest.mark.parametrize("ids", [("a",), ("c",), ("c", "a", "d")])
def test_equivalent_to_last_held_out_window(fitted, ids):
    """Future outcomes are unnecessary to reproduce independent forecasts."""
    source = fitted.predict()
    data = pd.concat(
        [_series(name, "2024-02-01") for name in ids], ignore_index=True
    )
    history = data.groupby("unique_id").head(-3)
    keys = fitted.make_future_dataframe(history)
    rows = fitted.predict_panel(history)
    assert list(rows["model"].unique()) == ["ridge", "recent", "ensemble"]
    assert len(keys) == len(ids) * 3
    assert rows["ds"].min() > history["ds"].max()
    expected = fitted.panel_predictions(data, windows=1)
    order = ["unique_id", "ds", "model"]
    pd.testing.assert_frame_equal(
        rows.sort_values(order, ignore_index=True),
        expected[rows.columns].sort_values(order, ignore_index=True),
    )
    chosen = fitted.predict_panel(
        history, keys.iloc[::-1], models=["ensemble", "ridge"]
    )
    assert list(chosen["model"].unique()) == ["ensemble", "ridge"]
    pd.testing.assert_frame_equal(fitted.predict(), source)


def test_history_release_and_alignment(fitted):
    """Changing which IDs are present must not relax release checks."""
    current = _series("a")
    late = current.assign(available_at=current.ds.max() + pd.Timedelta(1, "D"))
    with pytest.raises(ValueError, match="available_at"):
        fitted.predict_panel(late)
    with pytest.raises(ValueError, match="precede"):
        fitted.make_future_dataframe(current.iloc[:-1])
    with pytest.raises(ValueError, match="ending together"):
        fitted.predict_panel(pd.concat([current, _series("z").iloc[:-1]]))


def test_future_grid_validation(fitted):
    """Errors in one side of a mixed panel must remain visible."""
    mixed = pd.concat([_series("a"), _series("z")], ignore_index=True)
    future = fitted.make_future_dataframe(mixed)
    with pytest.raises(ValueError, match="No row for z on 2023-03-02 to"):
        fitted.predict_panel(mixed, future.assign(unique_id="a"))
    with pytest.raises(ValueError, match="cannot contain"):
        fitted.predict_panel(mixed, future.assign(y=0.0))
    with pytest.raises(ValueError):
        fitted.predict_panel(mixed, future.iloc[:-1])
    with pytest.raises(ValueError):
        fitted.predict_panel(mixed, pd.concat([future, future.iloc[:1]]))


def test_future_known_features():
    """Validate features on both current and transferred series."""
    history = _panel().assign(promo=0, known_at="2022-01-01")
    predictor = forecast.Predictor(3, known=["promo"]).fit(
        history, models={"ridge": forecast.regression()}, windows=2
    )
    other = history.replace({"unique_id": {"b": "c"}})
    keys = predictor.make_future_dataframe(other)
    future = keys.assign(promo=1, known_at="2023-02-01")
    actual = predictor.predict_panel(other, future, models="ridge")
    assert len(actual) == len(keys)
    with pytest.raises(ValueError, match="known_at"):
        predictor.predict_panel(other, future.assign(known_at=future.ds.min()))
