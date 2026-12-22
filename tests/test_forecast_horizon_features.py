# SPDX-License-Identifier: SUL-1.0
"""Tests lead-specific selection during training, prediction and reload."""

import json

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast import persistence_schema


def _history(delay=1):
    dates = pd.date_range("2024-01-01", periods=36)
    t = np.arange(len(dates), dtype=float)
    history = pd.DataFrame(
        {
            "ds": dates,
            "y": t**2,
            "price": t + 1,
            "promotion": 3 * t + 2,
            "known_at": dates.shift(-delay),
        }
    )
    return pd.concat(
        [
            history.assign(unique_id="shop-a"),
            history.iloc[6:].assign(unique_id="shop-b", y=t[6:] * 4),
        ],
        ignore_index=True,
    )


def _spec(strategy="direct"):
    return forecast.regression(
        lags=(1,),
        windows=(),
        ewm=(),
        strategy=strategy,
        scale=False,
        calendar=False,
    )


def _fit(selection, strategy="direct"):
    return forecast.fit_regression(
        _history(4),
        _spec(strategy),
        horizon=[1, 3],
        known=["price", "promotion"],
        known_by_horizon=selection,
    )


@pytest.mark.parametrize("strategy", ["direct", "stacked"])
def test_no_release_required_for_a_lead_without_target_date_features(strategy):
    data = _history()
    with pytest.raises(ValueError, match="No training examples for lead 3"):
        forecast.fit_regression(
            data, _spec(strategy), horizon=[1, 3], known=["price"]
        )
    prepared = forecast.preprocess_regression(
        data,
        _spec(strategy),
        horizon=[1, 3],
        known=["price", "promotion"],
        known_by_horizon={3: [], 1: ["price"]},
    )
    table = prepared.to_frame()
    assert len(table) == sum(36 + 30 - 2 * lead for lead in (1, 3))
    expected = table.merge(data, on=["unique_id", "ds"])
    assert (expected.known_promotion == 0).all()
    np.testing.assert_array_equal(
        expected.known_price, expected.price.where(expected.horizon == 1, 0)
    )
    fitted = prepared.fit(fitted=True)
    assert len(fitted.fitted_values()) == len(table)
    future = fitted.make_future_dataframe()
    first = future.ds == fitted.origin
    future["price"] = np.where(first, 10.0, np.nan)
    future["known_at"] = data.ds.max()
    future.loc[~first, "known_at"] = pd.NaT
    expected = fitted.predict(future=future)
    # Cells unused at lead 3 cannot change any prediction.
    future.loc[~first, "price"] = 1e10
    future.loc[~first, "known_at"] = fitted.origin
    pd.testing.assert_frame_equal(
        expected, fitted.predict(future=future.iloc[::-1])
    )


def test_only_required_columns_and_cells_are_checked():
    fitted = _fit({1: [], 3: ["promotion"]})
    assert len(fitted.predict(1)) == 2
    grid = fitted.make_future_dataframe()
    with pytest.raises(ValueError, match="promotion"):
        fitted.predict(future=grid)
    grid["promotion"] = 40.0
    with pytest.raises(ValueError, match="known_at"):
        fitted.predict(future=grid)
    grid["known_at"] = fitted.origin
    with pytest.raises(ValueError, match="strictly before"):
        fitted.predict(future=grid)
    grid["known_at"] = _history().ds.max()
    assert len(fitted.predict(future=grid)) == len(grid)
    with pytest.raises(ValueError, match="one row"):
        fitted.predict(future=grid.iloc[:-1])
    late = grid.ds > fitted.origin
    grid.loc[late & grid.unique_id.eq("shop-b"), "promotion"] = np.nan
    message = "promotion is empty for shop-b on 2024-02-08"
    with pytest.raises(ValueError, match=message):
        fitted.predict(future=grid)


@pytest.mark.parametrize("strategy", ["direct", "stacked"])
def test_default_leads_use_all_features_and_round_trip(tmp_path, strategy):
    selection = {3: ["price"]}
    fitted = _fit(selection, strategy)
    selection[3].append("promotion")
    future = fitted.make_future_dataframe()
    future["price"] = 15.0
    future["known_at"] = _history().ds.max()
    with pytest.raises(ValueError, match="promotion"):
        fitted.predict(future=future)
    future["promotion"] = 5.0
    first = fitted.predict(future=future)
    path = tmp_path / "shop.falak"
    forecast.save_regression(fitted, path)
    restored = forecast.load_regression(path)
    future.loc[future.ds > fitted.origin, "promotion"] = np.nan
    pd.testing.assert_frame_equal(first, restored.predict(future=future))
    observed = future[future.ds == fitted.origin].assign(y=20.0)
    fitted.update(observed)
    restored.update(observed)
    updated = fitted.make_future_dataframe().assign(
        price=2.0, promotion=4.0, known_at=_history().ds.max()
    )
    pd.testing.assert_frame_equal(
        fitted.predict(future=updated), restored.predict(future=updated)
    )


def test_archive_checks_leads_against_fitted_model():
    description = json.loads(json.dumps(persistence_schema.describe(_fit({}))))
    assert "known_by_horizon" not in description["schema"]
    for plan in [[[1, []], [1, []]], [[1.0, []]], [[2, []]], [[3, ["y"]]]]:
        description["schema"]["known_by_horizon"] = plan
        with pytest.raises(ValueError):
            persistence_schema.parse(description)


@pytest.mark.parametrize(
    "selection,error,message",
    [
        ({9: []}, ValueError, "horizon: 9. The model forecasts leads 1, 3$"),
        ({1: ["color"]}, ValueError, r"\[1\] names 'color', .* not in known"),
        ({1: "price"}, TypeError, r"\[1\] must be a list of column names"),
        ({1: ["price", "price"]}, ValueError, r"\[1\] repeats a column"),
        (["price"], TypeError, "must map leads"),
    ],
)
def test_messages_quote_the_wrong_choice(selection, error, message):
    """Each refusal says which lead and which column to change."""
    with pytest.raises(error, match=message):
        _fit(selection)


def test_recursive_models_are_named():
    """One recursive candidate among several is easy to find."""
    with pytest.raises(ValueError, match="direct or stacked"):
        forecast.fit_regression(
            _history(), horizon=3, known=["price"], known_by_horizon={3: []}
        )
    data = _history(4)
    data["y"] = np.random.default_rng(0).normal(size=len(data))
    options = dict(known=["price", "promotion"], known_by_horizon={3: []})
    models = {"fast": _spec(), "slow": _spec("recursive")}
    with pytest.raises(ValueError, match="'slow' is recursive"):
        forecast.Predictor(3, **options).fit(data, models, windows=1)
    with pytest.raises(ValueError, match="Name the inputs in known"):
        forecast.Predictor(3, known_by_horizon={3: []})


def test_leads_without_examples_name_the_cause():
    """Late inputs and short histories need different remedies."""
    with pytest.raises(ValueError, match="known_at .* 2 periods before"):
        forecast.fit_regression(
            _history(1), _spec(), horizon=[1, 3], known=["price"]
        )
    short = _history(4).groupby("unique_id").tail(3)
    with pytest.raises(ValueError, match="lead 3. Supply a longer history"):
        forecast.fit_regression(short, _spec(), horizon=[1, 3], known=["price"])
    late = _history(4)
    late["available_at"] = late["ds"] + pd.Timedelta(1, "D")
    late["available_at"] = late["available_at"].clip(upper=late["ds"].max())
    with pytest.raises(ValueError, match="lead 1.*available_at"):
        forecast.fit_regression(late, _spec(), horizon=[1, 3], known=["price"])
