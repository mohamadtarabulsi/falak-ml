# SPDX-License-Identifier: SUL-1.0
"""Estimators receive the same rows from arrays, tables and plain loops."""

import gc
import warnings
import weakref

import numpy as np
import pytest
from sklearn import base

from falak_ml import forecast
from falak_ml.forecast import (
    _polars_batches,
    _polars_complete,
    _pooled,
    _window_sums,
    lag_transforms as lt,
    polars_lags,
    polars_state,
)

pl = pytest.importorskip("polars")
testing = pytest.importorskip("polars.testing")

_OPTIONS = dict(freq=1, lags=(1, 3), rolling=(3, 4), statistics=("mean", "std"))


class _Recorder(base.RegressorMixin, base.BaseEstimator):
    """Keep a copy of the inputs, then overwrite them."""

    def fit(self, features, y, sample_weight=None):
        assert sample_weight is None
        self.features_, self.y_ = features.copy(), y.copy()
        self.columns_ = features.flags.f_contiguous
        features.fill(np.nan)
        y.fill(np.nan)
        return self

    def predict(self, features):
        return np.zeros(len(features))


def _panel(lengths=(30, 12, 5, 30, 17)):
    """Series of several lengths that all end at the same step."""
    rows = [
        (f"s{number}", day)
        for number, length in enumerate(lengths)
        for day in range(30 - length, 30)
    ]
    frame = pl.DataFrame(rows, schema=["unique_id", "ds"], orient="row")
    noise = np.random.default_rng(8).normal(20.0, 5.0, len(rows))
    return frame.with_columns(y=noise)


def _late(data, first, delay):
    """Publish the labels of a few days late."""
    late = pl.col("ds").is_between(first, first + 2)
    return data.with_columns(
        available_at=pl.col("ds") + delay * late.cast(pl.Int64)
    )


def _expected(data, lead, *, start=0):
    """Build the rows of one lead with a loop over series and steps."""
    features, targets = [], []
    for _, rows in data.sort("unique_id", "ds").group_by(
        "unique_id", maintain_order=True
    ):
        y = rows["y"].to_list()
        first = rows["ds"][0]
        for row in range(4, len(y) - lead + 1):
            if first + row < start:
                continue
            past = y[:row]
            features.append(
                [
                    past[-1],
                    past[-3],
                    np.mean(past[-3:]),
                    np.std(past[-3:], ddof=1),
                    np.mean(past[-4:]),
                    np.std(past[-4:], ddof=1),
                ]
            )
            targets.append(y[row + lead - 1])
    return np.array(features), np.array(targets)


@pytest.mark.parametrize("strategy", ["direct", "recursive"])
@pytest.mark.parametrize("fitted", [False, True])
def test_rows_match_plain_loops(strategy, fitted):
    """Overwritten inputs must not reach the rows of a later lead."""
    data = _panel()
    model = forecast.fit_polars(
        data,
        {"m": _Recorder()},
        horizon=3,
        strategy=strategy,
        fitted=fitted,
        **_OPTIONS,
    )
    estimators = model.estimators["m"]
    assert list(estimators) == ([1] if strategy == "recursive" else [1, 2, 3])
    for lead, estimator in estimators.items():
        features, targets = _expected(data, lead)
        np.testing.assert_allclose(estimator.features_, features, rtol=1e-12)
        np.testing.assert_array_equal(estimator.y_, targets)


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"late": True},
        {"max_history": 15},
        {"lag_transforms": {2: [lt.RollingMax(3)]}},
        {"lag_transforms": {1: [lt.RollingMean(4, min_samples=2)]}},
        {"lag_transforms": {1: [lt.RollingMean(3), lt.ExpandingMean()]}},
        {"differences": 1},
        {"scale": "standard"},
    ],
)
def test_arrays_equal_tables(options):
    """Rows agree however the features were computed and selected."""
    options = _OPTIONS | {"horizon": 3} | options
    data = _panel()
    if options.pop("late", False):
        data = _late(data, 20, 2)
    days = [name for name in data.columns if name in ("ds", "available_at")]
    data = data.with_columns(
        (pl.datetime(2024, 1, 1) + pl.duration(days=name)).alias(name)
        for name in days
    )
    options |= {"freq": "D", "date_features": ("weekday", "month")}
    fits = {}
    for fitted in (False, True):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fits[fitted] = forecast.fit_polars(
                data, {"m": _Recorder()}, fitted=fitted, **options
            )
        # Differences leave no complete row of the shortest series.
        found = [str(item.message) for item in caught]
        assert len(found) == ("differences" in options)
        assert all("gave no training rows: 's2'" in text for text in found)
    arrays, tables = fits[False], fits[True]
    prepared = forecast.preprocess_polars(data, **options).to_frame()
    for lead, actual in arrays.estimators["m"].items():
        expected = tables.estimators["m"][lead]
        assert actual.columns_ and expected.columns_
        assert len(actual.y_) > 20
        np.testing.assert_array_equal(actual.features_, expected.features_)
        np.testing.assert_array_equal(actual.y_, expected.y_)
        rows = prepared.filter(horizon=lead)
        np.testing.assert_array_equal(actual.y_, rows["y"])
        np.testing.assert_array_equal(
            actual.features_, rows.select(arrays.feature_names)
        )
    testing.assert_frame_equal(arrays.predict(), tables.predict())


def _refuse(*_, **__):
    raise AssertionError("Not expected here")


def test_leads_share_one_matrix(monkeypatch):
    """A regular panel needs no table and scans its windows only once."""
    scans = []
    original = _window_sums.complete

    def complete(*args):
        scans.append(args)
        return original(*args)

    monkeypatch.setattr(_window_sums, "complete", complete)
    monkeypatch.setattr(polars_state.Plan, "features", _refuse)
    monkeypatch.setattr(_polars_batches, "_table", _refuse)
    model = forecast.fit_polars(
        _panel(), {"m": _Recorder()}, horizon=5, **_OPTIONS
    )
    assert len(model.estimators["m"]) == 5 and len(scans) == 1


@pytest.mark.filterwarnings("ignore:1 of 5 series gave no training rows")
@pytest.mark.parametrize("change", ["late", "missing", "huge", "extreme"])
def test_irregular_panels_use_the_table(monkeypatch, change):
    """The short path needs punctual labels without gaps or huge values."""
    data, options = _panel(), dict(_OPTIONS)
    if change == "late":
        data = _late(data, 20, 2)
    if change == "missing":
        latest = pl.col("ds") < 29
        data = data.with_columns(pl.when(latest).then("y").alias("y"))
    if change == "huge":
        data = data.with_columns(pl.col("y") * 1e160)
        options |= {"statistics": ("mean",)}
    if change == "extreme":
        options |= {"statistics": ("max",)}
    built = []
    original = _polars_complete.build

    def build(*args):
        built.append(original(*args))
        return built[-1]

    monkeypatch.setattr(_polars_complete, "build", build)
    model = forecast.fit_polars(data, {"m": _Recorder()}, horizon=1, **options)
    assert len(model.estimators["m"][1].y_) > 50
    assert built in ([], [None])


def _tables():
    """Lists tables by type, since isinstance() makes PyTorch objects warn."""
    found = gc.get_objects()
    return [x for x in found if issubclass(type(x), pl.DataFrame)]


@pytest.mark.parametrize("weighted", [False, True])
def test_features_are_freed_before_the_estimator(monkeypatch, weighted):
    """Only later leads still need features beside the arrays."""
    data = _panel().with_columns(weight=1.0)
    others = {id(x): x for x in _tables()}
    matrices, alive = [], []
    fit, complete = _pooled.Batch.fit, _window_sums.complete

    def scan(*args):
        results = complete(*args)
        matrices.append(weakref.ref(results[0]))
        return results

    def check(batch, estimator, **options):
        # Prediction only needs one row per series.
        large = [x for x in _tables() if "lag1" in x and x.height > 5]
        table = any(id(x) not in others for x in large)
        alive.append((table, matrices[0]() is not None))
        return fit(batch, estimator, **options)

    def keep_nothing(estimator, features, y, sample_weight=None):
        del features, y, sample_weight
        return estimator

    monkeypatch.setattr(_window_sums, "complete", scan)
    monkeypatch.setattr(_pooled.Batch, "fit", check)
    monkeypatch.setattr(_Recorder, "fit", keep_nothing)
    forecast.fit_polars(
        data,
        {"m": _Recorder()},
        horizon=2,
        sample_weight="weight" if weighted else None,
        **_OPTIONS,
    )
    assert alive == [(weighted, True), (False, False)]


def test_a_short_history_is_reported():
    """No row can be complete if every series is too short."""
    data = _panel((4, 3))
    with pytest.raises(ValueError, match="insufficient history") as error:
        forecast.fit_polars(data, {"m": _Recorder()}, horizon=1, **_OPTIONS)
    assert "s1 has no" in str(error.value)


@pytest.mark.parametrize("name", ["y", "release"])
def test_missing_values_make_a_panel_irregular(name):
    """A missing target or release rules out the short path."""
    frame = pl.DataFrame({"step": [0, 1], "release": [1, 2], "y": [0.5, 1.5]})
    assert polars_lags.is_regular(frame)
    missing = pl.when(pl.col("step") < 1).then(name).alias(name)
    assert not polars_lags.is_regular(frame.with_columns(missing))
