# SPDX-License-Identifier: SUL-1.0
"""Exercises native splits on scheduled and observed categorical signals."""

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast.boosting import fit_boosted_regression
from falak_ml.forecast.boosting_cv import fit_boosted_cv
from falak_ml.forecast.regression import regression

_DATES = pd.date_range("2024-01-01", periods=204)


def _history():
    rng = np.random.default_rng(37)
    sale = rng.integers(0, 2, size=200)
    mode = rng.integers(0, 2, size=200)
    return pd.DataFrame(
        {
            "unique_id": "a",
            "ds": _DATES[:200],
            "available_at": _DATES[:200],
            "y": 10 * sale + 5 * np.r_[0, mode[:-1]],
            "mode": np.where(mode, -7, 0),
            "sale": np.where(sale, "event", "ordinary"),
            "known_at": _DATES[0],
        }
    )


def _future(steps=1):
    return pd.DataFrame(
        {
            "unique_id": "a",
            "ds": _DATES[200 : 200 + steps],
            "sale": "ordinary",
            "known_at": _DATES[199],
        }
    )


def _options(strategy="direct"):
    return dict(
        model=regression(
            lags=(1,),
            windows=(),
            ewm=(),
            calendar=False,
            scale=False,
            strategy=strategy,
        ),
        categorical_known=["sale"],
        categorical_past=["mode"],
        rounds=18,
        patience=3,
        learning_rate=0.3,
    )


def _fit(data, engine="lightgbm", *, strategy="direct", **kwargs):
    options = {**_options(strategy), **kwargs}
    return fit_boosted_regression(data, engine, validation_size=20, **options)


@pytest.mark.parametrize("engine", ["lightgbm", "xgboost", "catboost"])
def test_categorical_effects(engine):
    pytest.importorskip(engine)
    frame = _history()
    result = _fit(frame.sample(frac=1, random_state=9), engine)
    validation = result.validation_predictions
    np.testing.assert_allclose(
        validation["prediction"], frame["y"].tail(20), atol=1.5
    )
    # Hold the target history fixed while changing either categorical input.
    model = result.fitted.replace_history(frame.assign(mode=0))
    future = _future()
    quiet = model.predict(future=future)["prediction"].item()
    event = model.predict(future=future.assign(sale="event"))
    assert event["prediction"].item() - quiet == pytest.approx(10, abs=1.25)
    moved = model.transfer(frame.assign(unique_id="new", mode=-7))
    active = moved.predict(future=future.assign(unique_id="new"))
    assert active["prediction"].item() - quiet == pytest.approx(5, abs=1.25)


@pytest.mark.parametrize("strategy", ["direct", "stacked"])
def test_mixed_design_masks_and_clocks(strategy):
    pytest.importorskip("lightgbm")
    frame = _history().assign(region="west", store=1, temp=5, price=7)
    frame.loc[190, "known_at"] = _DATES[190]
    frame.loc[192, "available_at"] = _DATES[193]
    other = frame.assign(unique_id="b", region="east")
    result = _fit(
        pd.concat([frame, other]),
        strategy=strategy,
        horizon=2,
        categorical=["region"],
        static=["store"],
        past=["temp"],
        known=["price"],
        known_by_horizon={2: []},
    )
    scored = result.validation_predictions
    assert not (scored.query("horizon == 1")["ds"] == _DATES[190]).any()
    assert (scored.query("horizon == 2")["ds"] == _DATES[190]).sum() == 2
    assert not (scored["origin"] == _DATES[193]).any()
    future = _future(2).assign(price=7)
    future.loc[1, "sale"] = "unknown"
    future.loc[1, "known_at"] = _DATES[201]
    inputs = pd.concat([future, future.assign(unique_id="b")])
    output = result.predict(future=inputs)
    assert len(output) == 4
    assert output["prediction"].notna().all()
    with pytest.raises(ValueError, match="known_at"):
        result.predict(future=inputs.assign(known_at=_DATES[200]))
    with pytest.raises(ValueError, match="future|date|duplicate"):
        result.predict(future=pd.concat([inputs, inputs.iloc[[0]]]))


def test_unseen_labels_and_zero_weight():
    pytest.importorskip("lightgbm")
    frame = _history().assign(weight=1)
    frame.loc[2, ["weight", "sale"]] = [0, "preview"]
    frame.loc[185, "sale"] = "preview"
    with pytest.raises(ValueError, match="positive-weight training"):
        _fit(frame, sample_weight="weight")
    frame.loc[185, "weight"] = 0
    result = _fit(frame, sample_weight="weight")
    for unseen in ("preview", "new", None):
        with pytest.raises(ValueError, match="Unknown dynamic category"):
            result.predict(future=_future().assign(sale=unseen))
    with pytest.raises(ValueError, match="Unknown category"):
        result.fitted.transfer(frame.assign(mode=False))
    with pytest.raises(ValueError, match="Missing categorical"):
        result.fitted.transfer(frame.drop(columns="mode"))


def test_delayed_issue_and_update():
    pytest.importorskip("lightgbm")
    frame = _history()
    frame.loc[199, "available_at"] = _DATES[200]
    delayed = _fit(frame, issue_at=_DATES[200])
    future = _future()
    output = delayed.predict(future=future)
    assert output["ds"].item() == _DATES[200]
    with pytest.raises(ValueError, match="known_at"):
        delayed.predict(future=future.assign(known_at=_DATES[200]))
    with pytest.raises(ValueError, match="dynamic category"):
        delayed.predict(future=future.assign(sale="missing"))
    frame = _history()
    regular = _fit(frame.iloc[:-1])
    updated = regular.fitted.update(frame.iloc[[-1]])
    assert updated.predict(future=future)["ds"].item() == _DATES[200]


def test_cross_validation_and_final_refit():
    pytest.importorskip("lightgbm")
    frame = _history()
    result = fit_boosted_cv(frame, windows=4, horizon=2, **_options("stacked"))
    assert len(result.validation_predictions) == 8
    ordinary = result.predict(future=_future(2))
    event = result.predict(future=_future(2).assign(sale="event"))
    assert (event["prediction"] - ordinary["prediction"] > 5).all()
    frame.loc[192, "sale"] = "new"
    with pytest.raises(ValueError, match="dynamic category"):
        fit_boosted_cv(frame, windows=4, horizon=2, **_options())


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"categorical_known": ["sale", "mode"]}, "distinct"),
        ({"categorical_past": ["available_at"]}, "distinct"),
        ({"categorical_known": ["y"]}, "distinct"),
        ({"categorical_known": ["missing"]}, "column"),
        ({"known": ["sale"]}, "distinct"),
        ({"past": ["mode"]}, "distinct"),
        ({"sample_weight": "mode"}, "distinct"),
    ],
)
def test_invalid_roles(kwargs, error):
    with pytest.raises(ValueError, match=error):
        _fit(_history(), **kwargs)
