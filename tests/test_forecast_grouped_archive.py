# SPDX-License-Identifier: SUL-1.0
"""Full grouped forecasts, including recursive co-movement after reloading."""

import json

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge

from falak_ml import forecast
from falak_ml.forecast import lag_transforms as lt
from falak_ml.forecast import polars_archive


def _panel():
    dates = pd.date_range("2020", periods=36)
    frame = pd.MultiIndex.from_product(
        [list("abcd"), dates], names=["unique_id", "ds"]
    ).to_frame(index=False)
    rng = np.random.default_rng(42)
    frame["y"] = rng.normal(40, 3, len(frame))
    frame["promo"] = rng.integers(2, size=len(frame))
    frame["region"] = frame.unique_id.isin(["a", "b"]).astype(int)
    frame["known_at"] = dates[0] - pd.Timedelta(1, "D")
    return frame[frame.ds < dates[-4]], frame[frame.ds >= dates[-4]]


def _groups():
    return [
        forecast.LagGroup({1: [lt.RollingMean(7, min_samples=1)]}, **options)
        for options in [
            {},
            {"groupby": ()},
            {"groupby": ["region"]},
            {"groupby": ["region"], "time_agg": "sum"},
            {"partition_by": ["promo"]},
            {"groupby": (), "partition_by": ["promo"]},
            {
                "groupby": ["region"],
                "partition_by": ["promo"],
                "time_agg": "mean",
            },
        ]
    ]


def test_recursive_groups_against_reference(tmp_path):
    """Freeze MLForecast 1.1.0 predictions using only the seven lag columns."""
    history, future = _panel()
    fitted = forecast.fit_grouped_regression(
        history,
        groups=_groups(),
        horizon=4,
        strategy="recursive",
        estimator=Ridge(),
    )
    path = tmp_path / "grouped.falak"
    fitted.save(path)
    restored = forecast.FittedGroupedRegression.load(path)
    plan = future.drop(columns="y")
    expected = [
        39.36926482884696,
        39.989587888795725,
        39.778986578903435,
        39.68935542207673,
        39.71904391946508,
        39.34966708922552,
        40.1083571327952,
        39.84189519825089,
        39.800160160502635,
        39.973895631708345,
        40.42410798162306,
        40.104140677728644,
        40.2247923971442,
        39.96801714793497,
        39.84244776013505,
        39.36504225068325,
    ]
    for model in (fitted, restored):
        predictions = model.predict(future=plan)
        np.testing.assert_allclose(predictions.prediction, expected, rtol=1e-11)


def test_transferred_direct_model_preserves_releases_and_cutoff(tmp_path):
    """A replacement panel does not reset the original training cutoff."""
    history, future = _panel()
    history = history.assign(available_at=history.ds + pd.Timedelta(1, "D"))
    groups = [_groups()[-1]]
    fitted = forecast.fit_grouped_regression(
        history, groups=groups, horizon=2, missing="indicator"
    )
    original = fitted.origin
    joined = pd.concat([history, future.assign(available_at=future.ds)])
    replacement = joined.assign(unique_id="store-" + joined.unique_id)
    plan = replacement[replacement.ds >= original + pd.Timedelta(2, "D")]
    transferred = fitted.transfer(replacement[replacement.ds < plan.ds.min()])
    path = tmp_path / "transferred"
    transferred.save(path)
    restored = forecast.FittedGroupedRegression.load(path)
    assert transferred.feature_names == restored.feature_names
    assert transferred.training_rows == restored.training_rows
    assert transferred.origin == restored.origin
    features = plan.drop(columns=["y", "available_at"])
    pd.testing.assert_frame_equal(
        transferred.predict(future=features), restored.predict(future=features)
    )
    with pytest.raises(ValueError):
        restored.predict(future=features.assign(known_at=restored.origin))
    with pytest.raises(ValueError):
        restored.transfer(history[history.ds < history.ds.max()])
    restored.transfer(history)
    for model in (transferred, restored):
        model.update(plan)
    assert transferred.origin == restored.origin


def test_local_forest_round_trip_and_update(tmp_path):
    """A static grouped model needs no future labels."""
    history, future = _panel()
    fitted = forecast.fit_grouped_regression(
        history,
        groups=[_groups()[1]],
        horizon=3,
        estimator=RandomForestRegressor(n_estimators=3, random_state=62),
    )
    path = tmp_path / "forest"
    fitted.save(path)
    restored = forecast.FittedGroupedRegression.load(path)
    for model in (fitted, restored):
        model.update(future)
    pd.testing.assert_frame_equal(fitted.predict(), restored.predict())
    restored.save(path)
    latest = forecast.FittedGroupedRegression.load(path)
    pd.testing.assert_frame_equal(fitted.predict(), latest.predict())


@pytest.mark.parametrize(
    "field, value",
    [
        ("origin", False),
        ("trained_at", 2**62),
        ("groups", [None]),
        ("version", 2),
        ("format", "unknown"),
        ("missing", "other"),
        ("strategy", "one"),
        ("horizon", 3),
        ("history", {}),
        ("sizes", [0, 0]),
        ("names", ["changed"]),
        ("models", {}),
    ],
)
def test_reject_inconsistent_fitted_state(tmp_path, field, value):
    history, _ = _panel()
    fitted = forecast.fit_grouped_regression(
        history, groups=[_groups()[1]], horizon=2
    )
    path = tmp_path / "invalid"
    fitted.save(path)
    metadata, payload = polars_archive.read(path)
    state = json.loads(metadata)
    state[field] = value
    polars_archive.write(path, json.dumps(state).encode(), payload)
    with pytest.raises(ValueError, match="Invalid grouped regression archive"):
        forecast.FittedGroupedRegression.load(path)
