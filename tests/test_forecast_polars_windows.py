# SPDX-License-Identifier: SUL-1.0
"""Compare user windows with reference lag transforms and release rules."""

import operator

import numpy as np
import pytest
from sklearn import base

from falak_ml.forecast import lag_transforms as lt
from falak_ml.forecast.polars_preprocess import preprocess_polars
from falak_ml.forecast.polars_run import fit_polars, polars_run
from falak_ml.forecast.polars_windows import PolarsWindow

pl = pytest.importorskip("polars")


class _Echo(base.BaseEstimator):
    """Return a model input to make exact recursive behavior observable."""

    def fit(self, x, y):
        del y
        self.rows_ = x
        return self

    def predict(self, x):
        return x[:, 0]


def _data(end=20, start=0):
    return pl.DataFrame(
        [
            dict(unique_id=key, ds=t, y=t + i, store=store)
            for t in range(start, end)
            for i, (key, store) in enumerate(
                [("c", "west"), ("a", "east"), ("b", "east")]
            )
        ]
    )


def _settings():
    return dict(models={"echo": _Echo()}, freq=1, lags=(), horizon=2)


@pytest.mark.parametrize("strategy", ["direct", "recursive", "stacked"])
@pytest.mark.parametrize("groups", [None, (), ("store",)])
def test_parity(strategy, groups):
    """Reproduce a seasonal mean across staggered histories and CV cutoffs."""
    panel = _data().filter((pl.col("unique_id") != "b") | (pl.col("ds") > 3))

    def run(transform):
        options = _settings()
        requests = {2: [transform]}
        if groups is None:
            options.update(lag_transforms=requests)
        else:
            options.update(group_lag_transforms=requests, groupby=groups)
        return polars_run(panel.lazy(), windows=2, strategy=strategy, **options)

    baseline = run(lt.SeasonalRollingMean(2, 3))
    custom = run(PolarsWindow("average", 3, np.mean, period=2))
    assert custom.backtest.equals(baseline.backtest)
    assert custom.future.equals(baseline.future)
    np.testing.assert_allclose(
        custom.fitted.estimators["echo"][1].rows_,
        baseline.fitted.estimators["echo"][1].rows_,
    )


def test_order_and_recursion():
    """Preserve request order, lag age and tuple orientation on each step."""
    model = fit_polars(
        _data(8),
        **_settings(),
        strategy="recursive",
        lag_transforms={
            1: [
                PolarsWindow("delta", 3, lambda w: w[-1] - w[0]),
                lt.Lag(1),
                PolarsWindow("prior", 2, min),
            ],
            2: [PolarsWindow("prior", 1, max)],
        },
    )
    assert model.feature_names == (
        "delta_lag1",
        "lag1",
        "prior_lag1",
        "prior_lag2",
    )
    np.testing.assert_allclose(
        model.estimators["echo"][1].rows_[0], [2, 3, 2, 2]
    )
    assert model.predict()["prediction"].to_list() == [2, -5, 2, -6, 2, -4]


@pytest.mark.parametrize("pooled", [False, True])
def test_release_guard(pooled):
    """Do not call user code with a window containing an unavailable value."""
    late = (pl.col("unique_id") == "a") & (pl.col("ds") == 4)
    panel = _data(10).with_columns(
        y=pl.when(late).then(100).otherwise(pl.col("y")),
        available_at=pl.when(late).then(6).otherwise(pl.col("ds")),
    )
    calls = []

    def record(history):
        assert isinstance(history, tuple)
        calls.append(history)
        return sum(history)

    features = {1: [PolarsWindow("total", 3, record)]}
    options = _settings()
    if pooled:
        options.update(group_lag_transforms=features, groupby=["store"])
    else:
        options.update(lag_transforms=features)
    model = fit_polars(panel, **options)
    # At origins 5 and 6 the label at step 4 is hidden, even at equality.
    # Only origin 7 can include it as the oldest value of the three.
    visible = [w for w in calls if max(w) >= 100]
    expected = (106, 13, 15) if pooled else (100, 6, 7)
    assert visible and set(visible) == {expected}
    assert len(model.estimators["echo"][1].rows_) == (17 if pooled else 19)


def test_transfer_and_retention():
    """Keep the oldest required lag, including seasonal gaps, after update."""
    options = dict(
        **_settings(),
        lag_transforms={2: [PolarsWindow("min", 3, min, period=2)]},
    )
    with pytest.raises(ValueError, match="keep_last_n"):
        fit_polars(_data(), keep_last_n=5, **options)
    model = fit_polars(_data(), keep_last_n=6, **options)
    model.update(_data(21, start=20))
    assert model.predict()["prediction"].to_list() == [16, 16, 17, 17, 15, 15]
    history = _data(22).filter(pl.col("unique_id") == "a")
    transferred = model.transfer(history.with_columns(unique_id=pl.lit("x")))
    assert transferred.predict()["prediction"].to_list() == [17, 17]


@pytest.mark.parametrize(
    "args",
    [
        ("bad name", 2, min),
        ("spread", False, min),
        ("spread", 1, None),
        ("spread", 1, min, 0),
    ],
)
def test_invalid_settings(args):
    """Catch malformed requests before fitting."""
    with pytest.raises(ValueError):
        PolarsWindow(*args)


@pytest.mark.parametrize("result", [True, np.inf, np.nan, [42], 10**400])
def test_invalid_output(result):
    """Never pass booleans, arrays or nonfinite values to estimators."""
    with pytest.raises(ValueError, match="spread must return"):
        fit_polars(
            _data(),
            **_settings(),
            lag_transforms={1: [PolarsWindow("spread", 3, lambda w: result)]},
        )


def test_duplicates_and_save(tmp_path):
    """Require unambiguous columns and keep callbacks out of archives."""
    custom = PolarsWindow("spread", 3, np.ptp)
    with pytest.raises(ValueError, match="Duplicate lag feature"):
        fit_polars(_data(), **_settings(), lag_transforms={1: [custom, custom]})
    model = fit_polars(
        _data(), freq=1, horizon=2, group_lag_transforms={1: [custom]}
    )
    path = tmp_path / "model.falak"
    with pytest.raises(ValueError, match="PolarsWindow"):
        model.save(path, data_only=True)
    assert not path.exists()


@pytest.mark.parametrize("groups", [None, (), ("store",)])
def test_nested_replay(groups):
    """Check recursive fit, prediction and replay against native expressions."""
    panel = _data(15).with_columns(
        available_at=pl.when(pl.col("ds") == 5).then(7).otherwise(pl.col("ds"))
    )

    def replay(term):
        requests = {
            1: [lt.Offset(lt.Combine(term, lt.Lag(1), operator.sub), 1)]
        }
        settings = (
            dict(lag_transforms=requests)
            if groups is None
            else dict(group_lag_transforms=requests, groupby=groups)
        )
        table = preprocess_polars(
            panel, horizon=3, freq=1, strategy="recursive", lags=(), **settings
        )
        model = table.fit({"echo": _Echo()})
        return (
            model.estimators["echo"][1].rows_,
            model.predict(),
            table.fitted_values(model, steps=3),
        )

    custom = replay(PolarsWindow("average", 3, np.mean, period=2))
    reference = replay(lt.SeasonalRollingMean(2, 3))
    np.testing.assert_allclose(custom[0], reference[0])
    assert custom[1].equals(reference[1])
    assert custom[2].equals(reference[2])
    assert custom[2]["horizon"].max() == 3


def test_shared_callback():
    """A shared operand is evaluated once, with no hidden estimator columns."""
    calls = []

    def collect(history):
        calls.append(history)
        return min(history)

    term = PolarsWindow("lowest", 2, collect)
    prior = lt.Offset(term, 1)
    gap = lt.Combine(term, prior, operator.sub)
    squared = lt.Combine(gap, gap, operator.mul)
    model = fit_polars(
        _data(8),
        **_settings(),
        strategy="recursive",
        lag_transforms={1: [squared, term]},
    )
    assert model.feature_names == (
        "(lowest_lag1_sub_lowest_lag2)_mul_(lowest_lag1_sub_lowest_lag2)",
        "lowest_lag1",
    )
    np.testing.assert_allclose(model.estimators["echo"][1].rows_[0], [1, 2])
    total = len(calls)
    calls.clear()
    fit_polars(
        _data(8),
        **_settings(),
        strategy="recursive",
        lag_transforms={1: [term, prior]},
    )
    assert len(calls) == total > 0
    assert model.predict()["prediction"].to_list() == [1, 36, 1, 49, 1, 25]


def test_invalid_compositions(tmp_path):
    """Reject bad lags, ambiguous inputs and attempts to archive user code."""
    term = PolarsWindow("low", 2, min)

    def fit(transform):
        return fit_polars(
            _data(), freq=1, horizon=1, lag_transforms={1: [transform]}
        )

    with pytest.raises(ValueError, match="effective lag"):
        fit(lt.Offset(term, -1))
    with pytest.raises(ValueError, match="Conflicting"):
        fit(lt.Combine(term, PolarsWindow("low", 3, min), operator.add))
    with pytest.raises(ValueError, match="Ambiguous"):
        fit(
            lt.Combine(
                PolarsWindow("expanding_mean", 2, min),
                lt.ExpandingMean(),
                operator.sub,
            )
        )
    combined = lt.Combine(term, lt.Lag(2), np.minimum)
    with pytest.raises(ValueError, match="Ambiguous"):
        fit(
            lt.Combine(
                combined,
                lt.Offset(PolarsWindow("low_lag1_minimum", 3, max), 1),
                operator.add,
            )
        )
    with pytest.raises(ValueError, match="PolarsWindow"):
        fit(lt.Offset(combined, 1)).save(
            tmp_path / "model.falak", data_only=True
        )


def test_conflicting_intermediate_names():
    """User-provided names must not silently alias an earlier combination."""

    def window(name):
        return PolarsWindow(name, 2, min)

    first = lt.Combine(window("lo"), window("hi_lag1_sub_mid"), operator.add)
    second = lt.Combine(window("lo_lag1_add_hi"), window("mid"), operator.sub)
    ambiguous = lt.Combine(first, second, operator.mul)
    with pytest.raises(ValueError, match="Ambiguous"):
        fit_polars(_data(), freq=1, horizon=1, lag_transforms={1: [ambiguous]})
