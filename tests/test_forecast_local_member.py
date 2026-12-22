# SPDX-License-Identifier: SUL-1.0
"""Test release checks and safe storage of local models."""

import dataclasses
import json

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast import _local_recipes as recipes
from falak_ml.forecast import _ragged
from falak_ml.forecast import catalog
from falak_ml.forecast import state_space
from falak_ml.forecast._predictor_local import LocalMember
from falak_ml.forecast.mfles import mfles


def _history():
    dates = pd.date_range("2024-01-01", periods=15)
    history = pd.DataFrame(
        {
            "unique_id": ["a"] * 12 + ["b"] * 15,
            "ds": dates[3:].append(dates),
            "y": np.r_[4:16, 101:116].astype(float),
        }
    )
    history["available_at"] = history["ds"]
    return _ragged.Schema("D", (), (), (), ()).history(history)


def _member():
    return LocalMember(catalog.model("seasonal", period=3), _history(), 4, "D")


def _restore(recipe):
    assert recipes.is_local(recipe)
    descriptor = json.loads(json.dumps(recipes.encode(recipe), allow_nan=False))
    restored = recipes.decode(descriptor)
    assert recipes.encode(restored) == descriptor
    return restored


@pytest.mark.parametrize("name", sorted(recipes.ALLOWED))
def test_catalog_defaults(name):
    _restore(catalog.model(name))


@pytest.mark.parametrize(
    "recipe",
    [
        catalog.model(
            "decomposable",
            seasonalities={7: 2},
            changepoints=["2024-01-06"],
            mode="logistic",
            bounds=(0.0, 200.0),
        ),
        catalog.model("auto_arima", period=3),
        catalog.model("ets", period=7, code="AAA", damped=True),
        catalog.model("tbats", periods=(4,), use_arma_errors=False),
        catalog.model("prophet", country="GB", yearly_seasonality=True),
        catalog.model(
            "auto_mfles", periods=(7,), windows=3, test_size=3, metric="mae"
        ),
        state_space.sarimax(covariates=True),
        state_space.state_space_arima(trend=(1, 1)),
        mfles((7,)),
    ],
)
def test_explicit_settings(recipe):
    _restore(recipe)


@pytest.mark.parametrize(
    "descriptor",
    [
        None,
        {},
        {"name": "falak_ml.forecast.catalog", "parameters": {}},
        {"name": "seasonal", "parameters": {"period": 0}},
        {"name": "seasonal", "parameters": {"period": 1}, "other": 1},
        {"name": "arima", "parameters": {"order": 1}},
        {"name": "prophet", "parameters": {"stan_backend": "custom"}},
        {"name": "tbats", "parameters": {"context": "custom"}},
        {"name": "naive", "parameters": {"window": 7}},
        {"name": "decomposable", "parameters": {"bounds": None}},
        {"name": "ets", "parameters": {}},
    ],
)
def test_invalid_descriptor(descriptor):
    with pytest.raises(ValueError, match="descriptor"):
        recipes.decode(descriptor)


def test_custom_code_has_no_data_recipe():
    for recipe in (
        lambda x: x,
        catalog.model("prophet", changepoints=[object()]),
        catalog.model("prophet", changepoint_range=np.nan),
        catalog.model("auto_mfles", config={"rounds": [3]}),
    ):
        assert not recipes.is_local(recipe)
        dataclasses.replace(_member(), recipe=recipe).validate()
        with pytest.raises(ValueError, match="Unsupported"):
            recipes.encode(recipe)
    with pytest.raises(ValueError, match="forecast function"):
        dataclasses.replace(_member(), recipe=object()).validate()


def test_seasonal_ragged_and_shorter_horizon():
    member = _member()
    assert member.origin == pd.Timestamp("2024-01-16")
    actual = member.predict()
    assert actual["horizon"].tolist() == [1, 2, 3, 4] * 2
    assert actual["reference"].tolist() == [15] * 4 + [115] * 4
    assert actual["prediction"].tolist() == [13, 14, 15, 13, 113, 114, 115, 113]
    assert (actual["origin"] == member.origin).all()
    restored = dataclasses.replace(member, recipe=_restore(member.recipe))
    expected = actual.loc[actual["horizon"] <= 2].reset_index(drop=True)
    future = member.make_future_dataframe(2).iloc[::-1]
    pd.testing.assert_frame_equal(restored.predict(2, future=future), expected)
    with pytest.raises(ValueError, match="exceeds"):
        member.predict(5)
    with pytest.raises(ValueError, match="horizon"):
        member.make_future_dataframe(0)


def test_known_features_affect_predictions_and_require_releases():
    history = _history()
    history["event"] = history["ds"].dt.day % 2
    history["y"] += history["event"] * 100.0
    history["known_at"] = pd.Timestamp("2023-12-01")
    history["observed_only"] = "never a future input"
    recipe = catalog.model("decomposable", changepoints=0, seasonalities={})
    member = LocalMember(_restore(recipe), history, 2, "D", known=("event",))
    future = member.make_future_dataframe().assign(
        event=1, known_at=pd.Timestamp("2023-12-01")
    )
    high = member.predict(future=future.iloc[::-1])
    low = member.predict(future=future.assign(event=0))
    assert (high["prediction"] - low["prediction"] > 50).all()
    with pytest.raises(ValueError, match="future rows"):
        member.predict()
    with pytest.raises(ValueError, match="known_at"):
        member.predict(future=future.assign(known_at=member.origin))
    with pytest.raises(ValueError, match="known_at"):
        dataclasses.replace(
            member, history=history.assign(known_at=member.origin)
        ).predict(future=future)
    for bad in (
        future.assign(y=200),
        future.iloc[1:],
        future.assign(ds=member.origin),
        future.assign(unique_id="z"),
        future.drop(columns="event"),
    ):
        with pytest.raises(ValueError):
            member.predict(future=bad)


def test_invalid_history():
    member = _member()
    for bad in (
        member.history.iloc[:0],
        member.history.iloc[::-1],
        member.history.drop(columns="available_at"),
        member.history.assign(available_at=member.origin),
        member.history.assign(y=np.nan),
    ):
        with pytest.raises(ValueError):
            dataclasses.replace(member, history=bad).validate()
    with pytest.raises(ValueError, match="reserved"):
        dataclasses.replace(member, _reserved=frozenset([""])).validate()


def test_update_retains_prior_state_and_checks_all_series():
    member = _member()
    observations = member.make_future_dataframe(1).assign(
        y=[99.0, 100.0], available_at=member.origin
    )
    advanced = member.update(observations)
    assert advanced.origin == member.origin + pd.Timedelta(1, "D")
    assert advanced.predict(3).prediction.tolist() == [
        14,
        15,
        99,
        114,
        115,
        100,
    ]
    assert member.predict(1).prediction.tolist() == [13, 113]
    with pytest.raises(ValueError, match="same columns"):
        member.update(observations.drop(columns="y"))
    with pytest.raises(ValueError, match="start at origin"):
        member.update(observations.iloc[:1])
    with pytest.raises(ValueError, match="start at origin"):
        advanced.update(observations)


def test_history_of_pandas_2_joins_new_observations():
    """A model opened from a file keeps the text type that pandas 2 saved."""
    recipe = catalog.model("seasonal", period=3)
    history = _history().astype({"unique_id": object})
    member = LocalMember(recipe, history, 4, "D")
    new = member.make_future_dataframe(1).assign(
        y=[99.0, 100.0], available_at=member.origin
    )
    predicted = member.update(new).predict(1)
    assert predicted["prediction"].tolist() == [14, 114]


def test_transfer_blocks_earlier_origins_and_reuse():
    member = _member()
    new = member.history.assign(unique_id=member.history["unique_id"] + "2")
    moved = member.transfer(new)
    assert moved.predict(1)["unique_id"].tolist() == ["a2", "b2"]
    with pytest.raises(ValueError, match="disjoint"):
        moved.transfer(member.history)
    with pytest.raises(ValueError, match="same columns"):
        member.transfer(new.assign(future=0))
    with pytest.raises(ValueError, match="move"):
        member.transfer(new.loc[new["ds"] < new["ds"].max()])
