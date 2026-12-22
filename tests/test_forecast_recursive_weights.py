# SPDX-License-Identifier: SUL-1.0
"""Verifies weighted one-step distributions and simulated future paths."""

import numpy as np
import pandas as pd
import pytest
from sklearn import ensemble

from falak_ml import forecast

_LEVELS = (0.2, 0.5, 0.8)
_OPTIONS = dict(quantiles=_LEVELS, windows=2, ensemble=False)


def _boost(level):
    return ensemble.GradientBoostingRegressor(
        loss="quantile", alpha=level, n_estimators=11, random_state=4
    )


def _recipe(scale=False, recursive=True):
    return forecast.quantile_regression(
        _LEVELS,
        strategy="recursive" if recursive else "direct",
        estimator_factory=_boost,
        seed=17 if recursive else None,
        paths=60 if recursive else None,
        lags=(1,),
        windows=(),
        ewm=(),
        calendar=False,
        scale=scale,
    )


def _data():
    step = np.arange(55)
    return pd.DataFrame(
        {
            "unique_id": "first",
            "ds": pd.date_range("2025-01-01", periods=len(step)),
            "y": np.random.default_rng(6).normal(size=len(step)),
            "weight": np.where(step % 5 == 1, 20.0, 1.0),
        }
    )


@pytest.mark.parametrize("uniform", [False, True])
def test_weighted_first_lead(uniform):
    """Check that target weights align with labels and not their lags."""
    data = _data()
    if uniform:
        data["weight"] = 1.0
    result = forecast.Predictor(3, sample_weight="weight").fit_quantiles(
        data, {"boost": _recipe()}, **_OPTIONS
    )
    values = data.y.to_numpy()
    expected = [
        _boost(level)
        .fit(values[:-1, None], values[1:], sample_weight=data.weight.iloc[1:])
        .predict(values[-1:, None])[0]
        for level in _LEVELS
    ]
    first = result.future.loc[result.future.ds == result.future.ds.min()]
    np.testing.assert_allclose(first.prediction, sorted(expected))
    if not uniform:
        flat = result.predict_quantiles(data.assign(weight=1.0))
        assert not np.allclose(flat.prediction, result.future.prediction)


def test_weighted_replay(tmp_path):
    """Persist the weighting rule, known inputs and random state together."""
    data = _data()
    data = pd.concat(
        (data, data.iloc[10:].assign(unique_id="second", y=lambda d: d.y * 4)),
        ignore_index=True,
    )
    data["promo"] = data.ds.dt.day_of_week
    data["known_at"] = pd.Timestamp("2024-12-01")
    data.loc[
        data.ds > data.ds.max() - pd.Timedelta(3, "D"), ["weight", "y"]
    ] = np.nan
    options = dict(sample_weight="weight", known=("promo",))
    recipes = {"boost": _recipe(scale=True)}
    result = forecast.Predictor(3, **options).fit_quantiles(
        data, recipes, **_OPTIONS
    )
    path = tmp_path / "weighted"
    result.save(path)
    loaded = forecast.AutoQuantiles.load(path)
    pd.testing.assert_frame_equal(
        loaded.predict_quantiles(data), result.predict_quantiles()
    )
    direct = forecast.Predictor(3, **options).fit_quantiles(
        data, {"boost": _recipe(scale=True, recursive=False)}, **_OPTIONS
    )
    for field in ("validation", "future"):
        recursive_rows = getattr(loaded, field)
        direct_rows = getattr(direct, field)
        pd.testing.assert_frame_equal(
            recursive_rows.loc[recursive_rows.horizon == 1],
            direct_rows.loc[direct_rows.horizon == 1],
        )
    with pytest.raises(ValueError, match="direct or stacked"):
        forecast.Predictor(
            3, known_by_horizon={1: ("promo",)}, **options
        ).fit_quantiles(data, recipes, **_OPTIONS)
