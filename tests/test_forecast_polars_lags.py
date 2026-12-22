# SPDX-License-Identifier: SUL-1.0
"""Compare composed Polars models with independent per-series lag tables."""

import operator

import numpy as np
import pandas as pd
import pytest
from sklearn import base

from falak_ml.forecast import lag_transforms as lt
from falak_ml.forecast.lags import lag_features
from falak_ml.forecast.polars_run import fit_polars, polars_run

pl = pytest.importorskip("polars")


class _Inspect(base.BaseEstimator):
    """Keep the actual released feature matrix for parity checks."""

    def fit(self, x, y):
        self.inputs_ = x
        self.targets_ = y
        return self

    def predict(self, x):
        return x[:, 0]


def _series(first, size):
    """Distribute different series starts with one late observation."""
    return {
        "unique_id": [str(first)] * size,
        "ds": list(range(first, first + size)),
        "y": [float(i * i % 17 + first) for i in range(size)],
        "available_at": [first + (i + 4 if i == 7 else i) for i in range(size)],
    }


def _data(end):
    return pl.concat(
        [pl.DataFrame(_series(first, end - first)) for first in (0, 4)]
    )


def test_training_parity():
    """Staggered starts, seasonal phases, offsets and partial windows."""
    options = dict(
        lags=(1,),
        rolling=(2,),
        expanding=True,
        statistics=("sum", "mean", "std", "max", "min"),
        quantiles=(0.25, 0.75),
        ewm=0.3,
        offset=2,
        lag_transforms={
            1: [
                lt.SeasonalRollingMean(3, 4, min_samples=2),
                lt.SeasonalExpandingQuantile(0.8, 2),
                lt.RollingStd(4, min_samples=1),
                lt.Combine(lt.Lag(1), lt.Offset(lt.Lag(1), 2), operator.sub),
                lt.Offset(lt.ExponentiallyWeightedMean(0.5), 1),
                lt.SeasonalExpandingStd(2),
                lt.RollingQuantile(0.4, 3),
            ]
        },
    )
    fitted = fit_polars(
        _data(30), {"inspect": _Inspect()}, horizon=1, freq=1, **options
    )
    rows = []
    for first in (0, 4):
        frame = pd.DataFrame(_series(first, 30 - first))
        for col in ["ds", "available_at"]:
            frame[col] = pd.to_datetime(frame[col], unit="D")
        expected = lag_features(frame, **options)
        assert fitted.feature_names == tuple(expected.columns[2:])
        rows.append(expected.assign(y=frame["y"]).iloc[:, 2:].dropna())
    actual = fitted.estimators["inspect"][1]
    table = pd.concat(rows)
    np.testing.assert_allclose(actual.inputs_, table.iloc[:, :-1], atol=1e-11)
    np.testing.assert_allclose(actual.targets_, table["y"])


@pytest.mark.parametrize("strategy", ["direct", "recursive", "stacked"])
def test_recursive_recovery(strategy):
    """Updating once then restoring yields the same lag state and forecast."""
    options = dict(
        strategy=strategy,
        freq=1,
        horizon=3,
        lags=(),
        expanding=True,
        ewm=0.2,
        lag_transforms={2: [lt.SeasonalExpandingMean(2)]},
    )
    fitted = fit_polars(_data(20), **options)
    original = fitted.predict()
    tail = fitted.checkpoint()
    assert tail.height == _data(20).height
    fitted.update(_data(24).filter(pl.col("ds") >= 20))
    updated = fitted.predict()
    with pytest.raises(ValueError, match="full history"):
        fitted.resume(tail.filter(pl.col("ds") > 0))
    assert fitted.predict().equals(updated)
    assert fitted.resume(tail).predict().equals(original)


def test_partial_windows():
    """Keep shorter initial contexts until the full window becomes available."""
    fitted = fit_polars(
        _data(20),
        freq=1,
        horizon=2,
        lags=(),
        lag_transforms={1: [lt.SeasonalRollingMax(2, 10, min_samples=2)]},
    )
    initial = fitted.checkpoint()
    assert initial.height == 19 + 16
    updated = fitted.update(_data(24).filter(pl.col("ds") >= 20)).checkpoint()
    assert updated.height == 19 * 2
    assert fitted.resume(initial).checkpoint().equals(initial)
    assert fitted.resume(updated).checkpoint().equals(updated)


def test_recursive_expanding_prediction():
    """Forecast with the expanding mean itself to check feedback."""
    data = pl.DataFrame({"ds": range(4), "y": [2, 3, 7, 8]})
    run = polars_run(
        data,
        {"inspect": _Inspect()},
        horizon=2,
        freq=1,
        windows=1,
        strategy="recursive",
        lags=(),
        expanding=True,
    )
    assert run.future["prediction"].to_list() == [5.0, 5.0]
    assert run.backtest["prediction"].to_list() == [2.5, 2.5]


@pytest.mark.parametrize(
    "transform",
    [lt.RollingSum(3), lt.ExpandingMean(), lt.ExponentiallyWeightedMean(0.3)],
)
def test_missing_input_blocks_issuance(transform):
    """An observation released on the origin is unavailable at issuance."""
    frame = pl.DataFrame(_series(0, 11))
    options = dict(freq=1, horizon=1, lags=(), lag_transforms={1: [transform]})
    if isinstance(transform, lt.RollingSum):
        options["lag_transforms"] = {2: [transform]}
    with pytest.raises(ValueError, match="Unreleased"):
        fit_polars(frame, **options)


def test_unavailable_large_values():
    """A never-visible outlier cannot perturb subsequent rolling features."""
    frame = pl.DataFrame(_series(0, 17))
    extra = frame.with_columns(
        y=pl.when(pl.col("ds") == 7).then(1e24).otherwise(pl.col("y"))
    )
    options = dict(
        freq=1, horizon=1, lags=(), lag_transforms={1: [lt.RollingMean(3)]}
    )
    model = {"inspect": _Inspect()}
    a = fit_polars(frame, model, **options)
    b = fit_polars(extra, model, **options)
    assert a.predict().equals(b.predict())
