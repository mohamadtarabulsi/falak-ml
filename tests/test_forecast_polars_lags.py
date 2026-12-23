# SPDX-License-Identifier: SUL-1.0
"""Compare composed Polars models with independent per-series lag tables."""

import operator
import statistics

import numpy as np
import pandas as pd
import pytest
from sklearn import base

from falak_ml.forecast import lag_transforms as lt, polars_lags
from falak_ml.forecast.columnar import polars_features
from falak_ml.forecast.lags import lag_features
from falak_ml.forecast.polars_preprocess import preprocess_polars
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


@pytest.mark.parametrize(
    "ids, release, expected",
    [
        ("aaa", [1, 2, 3], True),
        ("aaa", [1, 2, None], True),
        ("aabb", [1, None, 1, None], True),
        ("aaa", [1, 3, None], False),
        ("aaa", [1, None, 3], False),
        ("aabb", [2, None, 1, None], False),
    ],
)
def test_late_labels_are_found(ids, release, expected):
    """Only the empty row that ends a series may have no release."""
    frame = pl.DataFrame(
        {
            "unique_id": list(ids),
            "step": [ids[:i].count(key) for i, key in enumerate(ids)],
            "release": release,
        }
    )
    # pylint: disable-next=protected-access
    assert polars_lags._on_time(frame) is expected


def test_shifts_stop_at_the_start_of_a_series():
    """The first rows of a series see nothing of the series above them."""
    data = _data(12).with_columns(available_at=pl.col("ds"))
    rows = preprocess_polars(
        data, horizon=1, freq=1, lags=(3,), rolling=(2,), statistics=("max",)
    ).to_frame()
    y = {(key, day): value for key, day, value, _ in data.rows()}
    expected = [
        (key, day, y[key, day - 3], max(y[key, day - 1], y[key, day - 2]))
        for key, day in y
        if (key, day - 3) in y
    ]
    actual = rows.select("unique_id", "ds", "lag3", "rolling_max_2").rows()
    assert actual == expected


@pytest.mark.parametrize("late", [False, True])
def test_complete_windows_need_no_grouping(monkeypatch, late):
    """Sums, means and deviations equal plain loops over unequal series."""
    # pylint: disable-next=protected-access
    monkeypatch.setattr(polars_lags._Windows, "_native", None)
    data = _data(40)
    if not late:
        data = data.with_columns(available_at=pl.col("ds"))
    rows = preprocess_polars(
        data,
        horizon=1,
        freq=1,
        lags=(1,),
        rolling=(6,),
        seasonal=((3, 4),),
        statistics=("sum", "mean", "std"),
        offset=2,
    ).to_frame()
    y = {(key, day): value for key, day, value, _ in data.rows()}
    ready = {(key, day): seen for key, day, _, seen in data.rows()}
    expected = {}
    for key, day in y:
        row = []
        for period, width in ((1, 6), (3, 4)):
            days = [day - period * (2 + i) for i in range(width)]
            if all(ready.get((key, d), day) < day for d in (*days, day - 1)):
                window = [y[key, d] for d in days]
                row += [sum(window), sum(window) / width]
                row.append(statistics.stdev(window))
        if len(row) == 6:
            expected[key, day] = row
    assert list(expected) == rows.select("unique_id", "ds").rows()
    names = [name for name in rows.columns if name.startswith(("ro", "se"))]
    np.testing.assert_allclose(
        rows.select(names), list(expected.values()), rtol=1e-13
    )


def test_overflow_is_an_error_and_not_a_missing_value():
    """Differences beyond the largest number raise in every window."""
    days = pd.date_range("2024-01-01", periods=10).to_numpy()
    data = pl.DataFrame({"ds": days, "y": [1.7e308, -1.7e308] * 5})
    with pytest.raises(ValueError, match="Nonfinite lag feature"):
        polars_features(data, lags=(), rolling=(4,), statistics=("std",))


def test_release_checks_run_only_for_late_labels(monkeypatch):
    """Without late labels, the checks change no bit and are left out."""
    checks = []
    shared = polars_lags._Windows  # pylint: disable=protected-access
    original = shared.table

    def table(windows, frame):
        checks.append(sum(name.startswith("_late") for name in windows.scores))
        return original(windows, frame)

    monkeypatch.setattr(shared, "table", table)
    options = dict(
        horizon=1,
        freq=1,
        lags=(1, 3),
        rolling=(2, 5),
        seasonal=((3, 2),),
        expanding=True,
        quantiles=(0.3,),
        lag_transforms={2: [lt.RollingStd(4, min_samples=2)]},
    )
    data = _data(30).with_columns(available_at=pl.col("ds"))
    quick = preprocess_polars(data, **options).to_frame()
    assert set(checks) == {0}
    monkeypatch.setattr(polars_lags, "_on_time", lambda _: False)
    slow = preprocess_polars(data, **options).to_frame()
    assert checks[-1] > 0
    assert quick.height and quick.equals(slow)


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
