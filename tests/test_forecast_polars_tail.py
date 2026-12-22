# SPDX-License-Identifier: SUL-1.0
"""Recursive forecasts from recent targets equal those of whole panels."""

import operator
import statistics

import numpy as np
import pytest
from sklearn import base, linear_model

from falak_ml.forecast import (
    _polars_tail,
    fit_polars,
    lag_transforms as lt,
    polars_state,
)

pl = pytest.importorskip("polars")

_LOCAL = [
    lt.RollingMean(7),
    lt.RollingStd(4),
    lt.RollingSum(3),
    lt.SeasonalRollingMean(3, 4),
    lt.Combine(lt.Lag(1), lt.Offset(lt.Lag(1), 5), operator.sub),
]
_SHARED = {
    "group_lag_transforms": {1: [lt.RollingMean(5), lt.RollingStd(5)]},
    "groupby": ("store", "kind"),
}
_PREFIXES = {
    "expanding": {
        "expanding": True,
        "statistics": ("mean", "std", "sum", "min", "max"),
        "offset": 3,
    },
    "exponential": {"ewm": 0.3, "past": ("size",)},
    "expanding and rolling": {
        "lag_transforms": {
            1: [lt.ExpandingStd(), lt.ExponentiallyWeightedMean(0.6), *_LOCAL],
            4: [lt.ExpandingMean(), lt.RollingQuantile(0.2, 6)],
        }
    },
    "expanding by season": {
        "lag_transforms": {
            2: [lt.SeasonalExpandingMean(7), lt.SeasonalExpandingStd(3)]
        },
        "differences": (1,),
        "scale": "standard",
    },
}
_OPTIONS = {
    "one lag": {"lags": (1,)},
    "windows": {
        "rolling": (3, 8),
        "statistics": ("mean", "std", "sum", "min", "max"),
        "seasonal": ((7, 3),),
        "offset": 2,
    },
    "transforms": {"lag_transforms": {1: _LOCAL, 3: [lt.RollingMax(4)]}},
    "quantiles": {"rolling": (4, 7), "quantiles": (0.1, 0.5, 0.93)},
    "relaxed windows": {
        "lag_transforms": {
            1: [
                lt.RollingMean(8, min_samples=1),
                lt.RollingStd(5, min_samples=2),
                lt.SeasonalRollingQuantile(0.7, 7, 3, min_samples=2),
            ]
        }
    },
    "fields": {"past": ("size",), "static": ("area",), "rolling": (4,)},
    "scaled": {"rolling": (4,), "differences": (1, 7), "scale": "robust"},
    "stores": _SHARED,
    "store maximum": _SHARED | {"time_agg": "max"},
    "store count": _SHARED | {"time_agg": "count"},
    "all series": _SHARED | {"groupby": (), "time_agg": "mean"},
}


def _panel(series=5, days=60, *, even=False):
    """Build unequal starts, uneven groups and IDs in reverse order."""
    rng = np.random.default_rng(5)
    rows = [
        (f"s{series - key}", day, f"{key % 2}", key // 3, 3.0 * key)
        for key in range(series)
        for day in range(0 if even else key, days)
    ]
    frame = pl.DataFrame(
        rows, schema=["unique_id", "ds", "store", "kind", "area"], orient="row"
    )
    return frame.with_columns(
        y=pl.Series(rng.normal(size=len(rows)).cumsum()),
        size=pl.Series(rng.normal(size=len(rows))),
    )


def _fit(data, models=None, **options):
    """Fit one recursive ridge regression on integer dates."""
    models = models or {"ridge": linear_model.Ridge()}
    options = {"strategy": "recursive"} | options
    return fit_polars(data, models, horizon=5, freq=1, **options)


def _assert_same(actual, expected, exact=True):
    """Compare every bit, or 9 digits if an older Polars adds differently."""
    exact &= tuple(map(int, pl.__version__.split(".")[:2])) >= (1, 44)
    assert actual.drop("prediction").equals(expected.drop("prediction"))
    np.testing.assert_allclose(
        actual["prediction"],
        expected["prediction"],
        rtol=0 if exact else 1e-9,
        atol=0 if exact else 1e-9,
    )


def _without_tail(monkeypatch, predict):
    """Predict by rebuilding every window of the retained panel."""
    with monkeypatch.context() as patch:
        patch.setattr(_polars_tail, "start", lambda *_: None)
        return predict()


@pytest.mark.parametrize("name", _OPTIONS)
def test_same_bits_as_the_whole_panel(monkeypatch, name):
    """Compare every bit over a longer horizon than the fitted one."""
    model = _fit(_panel(), **_OPTIONS[name])
    expected = _without_tail(monkeypatch, lambda: model.predict(horizon=12))
    # The recent targets must suffice without another pass over the panel.
    monkeypatch.setattr(polars_state.Plan, "features", None)
    # Polars adds up windows that accept fewer values in another order.
    exact = name != "relaxed windows"
    _assert_same(model.predict(horizon=12), expected, exact)


@pytest.mark.parametrize("options", _PREFIXES.values(), ids=_PREFIXES)
def test_whole_histories_keep_every_bit(monkeypatch, options):
    """Continue the statistics of all rows instead of reading them again."""
    model = _fit(_panel(12, even=True), **options)
    expected = _without_tail(monkeypatch, lambda: model.predict(horizon=12))
    monkeypatch.setattr(polars_state.Plan, "features", None)
    _assert_same(model.predict(horizon=12), expected)


class _Total(base.BaseEstimator, base.RegressorMixin):
    """Add up all features, so that forecasts show each of them."""

    def fit(self, x, _):
        """Remember the number of features."""
        self.n_features_in_ = x.shape[1]
        return self

    def predict(self, x):
        """Return the sum of every row."""
        return x.sum(axis=1)


def test_equal_to_plain_loops():
    """Rebuild lags, windows and store totals from Python lists."""
    data = _panel()
    model = _fit(
        data,
        {"total": _Total()},
        lags=(2,),
        rolling=(3,),
        group_lag_transforms={1: [lt.RollingMean(4)]},
        groupby=("store",),
    )
    paths = {}
    stores = {}
    for (key, store), rows in data.sort("ds").group_by(
        "unique_id", "store", maintain_order=True
    ):
        paths[key], stores[key] = rows["y"].to_list(), store
    for _ in range(5):
        step = {}
        for key, path in paths.items():
            members = [
                other
                for name, other in paths.items()
                if stores[name] == stores[key]
            ]
            totals = [sum(one[-age] for one in members) for age in range(1, 5)]
            window = path[-3:]
            step[key] = (
                path[-2]
                + statistics.fmean(window)
                + statistics.stdev(window)
                + statistics.fmean(totals)
            )
        for key, value in step.items():
            paths[key].append(value)
    actual = model.predict().sort("unique_id", "ds")["prediction"]
    expected = np.ravel([paths[key][-5:] for key in sorted(paths)])
    np.testing.assert_allclose(actual, expected, rtol=1e-11)


def test_changed_predictions_enter_later_lags(monkeypatch):
    """A hook that edits a forecast changes all later steps alike."""

    def shift(table):
        return table.with_columns(
            prediction=pl.when(pl.col("unique_id") == "s2")
            .then(pl.col("prediction") + pl.col("horizon"))
            .otherwise(pl.col("prediction"))
        )

    model = _fit(_panel(), **_OPTIONS["scaled"])

    def predict():
        return model.predict(after_predict=shift)

    expected = _without_tail(monkeypatch, predict)
    actual = predict()
    _assert_same(actual, expected)
    changed = (actual["prediction"] != model.predict()["prediction"]).to_list()
    assert changed == (actual["unique_id"] == "s2").to_list()


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize("statistic", ["mean", "std"])
def test_extreme_predictions_are_an_error(statistic):
    """Overflow in a window raises without a warning about arithmetic."""
    model = _fit(_panel(), rolling=(3,), statistics=(statistic,))
    with pytest.raises(ValueError, match="Expected finite lag features"):
        model.predict(
            after_predict=lambda table: table.with_columns(
                prediction=pl.lit(1e308)
            )
        )


def _tail(frame, **options):
    """Fit, forecast and return the matrix of targets, if there is one."""
    model = _fit(frame, **options)
    assert model.predict().height == 5 * frame["unique_id"].n_unique()
    # pylint: disable-next=protected-access
    plan, state = model._plan, model._state
    return _polars_tail.start(plan, state.history, state.origin)


def test_other_features_use_the_panel():
    """Late labels, raw pools and quantiles of all rows need the panel."""
    data = _panel(12, even=True)
    late = data.with_columns(available_at=pl.col("ds") + 1)
    assert _tail(data, lags=(6, 7)) is not None
    assert _tail(late, lags=(6, 7)) is None
    assert _tail(data, **_SHARED, time_agg=None) is None
    assert _tail(data, **_SHARED, expanding=True) is None
    assert _tail(data, expanding=True, quantiles=(0.5,)) is None
    assert _tail(data, strategy="direct", lags=(6, 7)) is None


def test_whole_histories_need_equal_series():
    """Unequal starts read the panel again."""
    data = _panel(12, even=True)
    assert _tail(data, expanding=True) is not None
    assert _tail(_panel(12), expanding=True) is None
    # The second lead reads the statistics of the first two targets.
    model = _fit(data, lags=(1,), expanding=True, offset=5)
    # pylint: disable-next=protected-access
    plan, history = model._plan, model._state.history
    for days, enough in ((4, False), (5, True)):
        short = history.filter(pl.col("ds") >= 60 - days)
        tail = _polars_tail.start(plan, short, 60)
        assert (tail is not None) is enough


@pytest.mark.parametrize(
    "series, days, options, quick",
    [
        (1, 1300, {"rolling": (1200,), "statistics": ("mean",)}, False),
        (1, 1300, {"rolling": (1200,), "statistics": ("std",)}, False),
        (1, 1300, {"rolling": (1200,), "statistics": ("max",)}, True),
        (1, 1300, {"seasonal": ((7, 180),)}, True),
        (20, 1300, {"rolling": (1200,)}, True),
        (1, 3000, {"ewm": 0.3}, True),
        (1, 12000, {"ewm": 0.3}, False),
    ],
)
def test_long_windows_on_a_few_series_use_the_panel(
    series, days, options, quick
):
    """Reading rows in turn is slower there than one pass over the panel."""
    tail = _tail(_panel(series, days, even=True), **options)
    assert (tail is not None) is quick


def test_table_order_with_several_models():
    """Rows follow model name, series and date, whatever the input order."""
    ridge = linear_model.Ridge()
    models = {name: ridge for name in ("second", "Third", "first")}
    table = _fit(_panel(12), models).predict()
    assert table.height == 180
    assert table.equals(table.sort("model", "unique_id", "ds"))
