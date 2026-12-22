# SPDX-License-Identifier: SUL-1.0
"""Checks pooled adjustment, release clocks and distribution inversion."""

import numpy as np
import pandas as pd
import pytest
from sklearn import linear_model
from sklearn import pipeline
from sklearn import preprocessing

from falak_ml import forecast
from falak_ml.forecast.covariate_adjustment import adjust_covariates

_KEYS = ["unique_id", "ds"]


def _data() -> pd.DataFrame:
    dates = pd.date_range("2025-02-01", periods=18)
    promo = np.arange(len(dates)) % 4
    pieces = []
    for index, name in enumerate(("a", "b", "c", "d")):
        size = index % 2 + 1
        pieces.append(
            pd.DataFrame(
                {
                    "unique_id": name,
                    "ds": dates,
                    "available_at": dates + pd.Timedelta(days=2),
                    "known_at": dates - pd.Timedelta(days=7),
                    "promo": promo,
                    "size": size,
                    "region": "east" if index < 2 else "west",
                    "y": 5 + 3 * promo + 8 * size + 100 * (index >= 2),
                }
            )
        )
    return pd.concat(pieces).sample(frac=1, random_state=1)


def _window():
    data = _data()
    history = data[data.ds < pd.Timestamp("2025-02-15")][[*_KEYS, "y", "promo"]]
    future = data[data.ds >= pd.Timestamp("2025-02-15")][[*_KEYS, "promo"]]
    return history, future


def test_mixed_covariates_backtest():
    """A residual mean of zero reproduces an exactly linear treatment effect."""
    data = _data()
    regressor = linear_model.LinearRegression()
    model = adjust_covariates(
        forecast.seasonal(1), estimator=regressor, scale=False
    )
    result = forecast.backtest(
        data,
        {"adjusted": model},
        windows=3,
        horizon=3,
        known=("promo",),
        static=("size",),
        categorical=("region",),
    )
    np.testing.assert_allclose(result.prediction, result.actual)
    assert (result.bridge == 2).all()
    assert not hasattr(regressor, "coef_")
    assert len(result) == 36


def test_default_matches_manual_fit():
    """Compare a panel with duplicate indices to a direct calculation."""
    history, future = _window()
    history["y"] = history["y"].astype(float)
    history.loc[history.unique_id == "a", "y"] = 13.0
    result = adjust_covariates(forecast.seasonal(1))(history, future, freq="D")
    train = history.sort_values(_KEYS)
    values = train.y.to_numpy().reshape(4, -1)
    center = values.mean(axis=1, keepdims=True)
    scale = values.std(axis=1, keepdims=True)
    scale[scale == 0] = 1
    targets = (values - center) / scale
    ridge = pipeline.make_pipeline(
        preprocessing.StandardScaler(), linear_model.Ridge()
    )
    ridge.fit(train[["promo"]], targets.ravel())
    residual = targets - ridge.predict(train[["promo"]]).reshape(4, -1)
    effect = ridge.predict(future.sort_values(_KEYS)[["promo"]]).reshape(4, -1)
    expected = center + scale * (effect + residual[:, -1:])
    np.testing.assert_allclose(result.prediction, expected.ravel())


@pytest.mark.parametrize(
    "label, levels", [("sample", (0, 1)), ("quantile", (0.1, 0.9))]
)
def test_probabilistic_restore(label, levels):
    """Recover each shifted level from deliberately reordered inner outputs."""
    seen = []

    def distribution(history, future, *, freq):
        assert freq == "D"
        assert list(history) == [*_KEYS, "y"]
        assert list(future) == _KEYS
        assert "forecast_inputs" not in history.attrs
        assert "forecast_known_at" not in history.attrs
        assert len(future) == 4 * 5
        seen.append(future.attrs["forecast_origin"])
        np.testing.assert_allclose(history.y, 0, atol=1e-12)
        return pd.concat(
            [
                future.assign(prediction=sign, **{label: level})
                for level, sign in zip(levels, (-1, 1))
            ]
        ).iloc[::-1]

    data = _data()
    model = adjust_covariates(
        distribution, estimator=linear_model.LinearRegression()
    )
    result = forecast.probabilistic(
        data,
        {"adjusted": model},
        horizon=3,
        windows=1,
        known=("promo",),
        categorical=("region",),
        static=("size",),
    )
    assert seen == [pd.Timestamp("2025-02-16")]
    expected = result.merge(data, on=_KEYS)
    first = data[(data.unique_id == "a") & (data.ds < "2025-02-14")]
    spread = np.std(first.y.to_numpy())
    shift = np.where(expected[label] == levels[0], -spread, spread)
    np.testing.assert_allclose(expected.prediction, expected.y + shift)
    assert (result.bridge == 2).all()
    assert len(result) == 24


def test_labels_after_cutoff_cannot_change_predictions():
    """Perturb the withheld target values in both the bridge and holdout."""
    model = adjust_covariates(forecast.seasonal(3))

    def predict(data):
        return forecast.backtest(
            data, {"model": model}, windows=1, horizon=3, known=("promo",)
        ).prediction

    source = _data()
    changed = source.copy()
    changed.loc[changed.ds >= "2025-02-14", "y"] *= 121
    pd.testing.assert_series_equal(predict(source), predict(changed))
    changed.loc[changed.ds == "2025-02-18", "known_at"] = pd.Timestamp(
        "2025-02-16"
    )
    with pytest.raises(ValueError, match="strictly before"):
        predict(changed)


def test_ordered_release_stamps():
    """Later feature publications constrain residual timestamps."""

    def inspect(history, future, *, freq):
        releases = pd.DatetimeIndex(history.attrs["forecast_releases"])
        assert releases.equals(
            pd.DatetimeIndex(history.ds + pd.Timedelta(hours=2))
        )
        return forecast.seasonal(1)(history, future, freq=freq)

    history, future = _window()
    history.attrs["forecast_releases"] = tuple(
        history.ds + pd.Timedelta(hours=1)
    )
    history.attrs["forecast_known_at"] = tuple(
        history.ds + pd.Timedelta(hours=2)
    )
    model = adjust_covariates(inspect)
    model(history, future, freq="D")
    history.attrs["forecast_known_at"] = tuple([future.ds.min()] * len(history))
    with pytest.raises(ValueError, match="strictly before"):
        model(history, future, freq="D")


def test_static_only():
    """Static labels alone may explain level differences across stores."""
    data = _data()
    data["y"] -= 3 * data["promo"]

    def inspect(history, future, *, freq):
        np.testing.assert_allclose(history.y, 0, atol=1e-12)
        return forecast.seasonal(1)(history, future, freq=freq)

    model = adjust_covariates(
        inspect,
        estimator=linear_model.LinearRegression(),
        scale=False,
    )
    result = forecast.backtest(
        data,
        {"model": model},
        windows=1,
        horizon=2,
        static=("size",),
        categorical=("region",),
    )
    np.testing.assert_allclose(result.prediction, result.actual)


def test_covariate_validation():
    """Reject late inputs, malformed options and broken outputs."""
    model = adjust_covariates(forecast.seasonal(1))
    with pytest.raises(ValueError, match="at least one known or static"):
        forecast.backtest(_data(), {"model": model}, windows=1, horizon=2)
    with pytest.raises(ValueError, match="lagged past"):
        forecast.backtest(
            _data(), {"model": model}, windows=1, horizon=2, past=("promo",)
        )
    with pytest.raises(ValueError, match="fit and predict"):
        adjust_covariates(forecast.seasonal(), estimator={})
    with pytest.raises(ValueError, match="callable"):
        adjust_covariates(123)
    with pytest.raises(ValueError, match="scale"):
        adjust_covariates(forecast.seasonal(), scale=1)

    history, future = _window()
    for broken in (None, future.iloc[:-1], future.assign(prediction=np.inf)):
        model = adjust_covariates(lambda *args, value=broken, **kw: value)
        with pytest.raises(ValueError, match="prediction"):
            model(history, future, freq="D")


def test_overflow_on_inverse_scale():
    """A finite residual forecast can overflow after restoring target units."""
    history, future = _window()

    def large(train, future, *, freq):
        assert np.isfinite(train.y).all()
        assert freq == "D"
        return future.assign(prediction=np.finfo(float).max)

    with pytest.raises(ValueError, match="finite adjusted forecasts"):
        adjust_covariates(large)(history, future, freq="D")
