# SPDX-License-Identifier: SUL-1.0
"""Exercise pooled Polars strategies, lag feedback and resumable state."""

import datetime

import numpy as np
import pytest
from sklearn import linear_model

from falak_ml.forecast.polars_run import fit_polars, polars_run

pl = pytest.importorskip("polars")

_STARTS = {"a": 0, "b": 5}
_STRATEGIES = ("direct", "stacked", "recursive")
_FIELDS = {
    "past": ("traffic",),
    "static": ("capacity",),
    "known": ("promo",),
    "lags": (1, 2),
}


def _day(index):
    return datetime.datetime(2025, 1, 1) + datetime.timedelta(days=index)


def _panel(start=0, end=20):
    return pl.DataFrame(
        [
            {
                "unique_id": uid,
                "ds": _day(i),
                "y": float(i * i % 31 + first),
                "traffic": i % 3,
                "capacity": 10 + first,
                "promo": i % 5,
                "known_at": _day(i - 4),
            }
            for uid, first in _STARTS.items()
            for i in range(max(start, first), end)
        ]
    )


def _fit_reference(strategy, origin, horizon):
    """Independently assemble released examples on each series calendar."""
    fitted = {}
    samples = []
    labels = []
    for lead in range(1, horizon + 1):
        for first in _STARTS.values():
            for issue in range(first + 2, origin - lead + 1):
                target = issue + lead - 1
                row = [
                    (issue - 1) ** 2 % 31 + first,
                    (issue - 2) ** 2 % 31 + first,
                    (issue - 1) % 3,
                    10 + first,
                    target % 5,
                ]
                if strategy == "stacked":
                    row.append(lead)
                samples.append(row)
                labels.append(target**2 % 31 + first)
        if strategy == "stacked" and lead != horizon:
            continue
        index = lead if strategy == "direct" else 1
        fitted[index] = linear_model.Ridge().fit(samples, labels)
        if strategy != "direct":
            break
        samples.clear()
        labels.clear()
    return fitted


def _predictions(strategy, origin, horizon):
    """Keep prior traffic fixed during feedback and change the plan by lead."""
    models = _fit_reference(strategy, origin, horizon)
    for first in _STARTS.values():
        history = [i * i % 31 + first for i in range(first, origin)]
        for lead in range(1, horizon + 1):
            inputs = [
                history[-1],
                history[-2],
                (origin - 1) % 3,
                10 + first,
                (origin + lead - 1) % 5,
            ]
            if strategy == "stacked":
                inputs.append(lead)
            index = lead if strategy == "direct" else 1
            prediction = models[index].predict([inputs])[0]
            if strategy == "recursive":
                history.append(prediction)
            yield prediction


@pytest.mark.parametrize("strategy", _STRATEGIES)
def test_unequal_histories(strategy, monkeypatch):
    """Match pooled regressors at every held-out origin and future lead."""

    def forbidden(*_args, **_kwargs):
        raise AssertionError("Unexpected pandas conversion")

    monkeypatch.setattr(pl.DataFrame, "to_pandas", forbidden)
    monkeypatch.setattr(pl.Series, "to_pandas", forbidden)
    future = _panel(20, 23).drop("y", "traffic", "capacity")
    data = pl.concat([_panel(), future], how="diagonal").reverse()
    result = polars_run(
        data.lazy(), horizon=3, windows=2, strategy=strategy, **_FIELDS
    )
    for origin in (14, 17, 20):
        rows = result.future if origin == 20 else result.backtest
        rows = rows.filter(pl.col("origin") == _day(origin))
        np.testing.assert_allclose(
            rows["prediction"], list(_predictions(strategy, origin, 3))
        )
    assert result.fitted.predict().equals(result.future)
    assert result.leaderboard["n"].to_list() == [12]


@pytest.mark.parametrize("strategy", _STRATEGIES)
def test_update_and_resume(tmp_path, strategy):
    """Reproduce a continuous update after restoring a bounded checkpoint."""
    fitted = fit_polars(_panel(), strategy=strategy, horizon=2, **_FIELDS)
    estimator = fitted.estimators["ridge"][1]
    assert fitted.update(_panel(20, 21).drop("promo", "known_at")) is fitted
    first = fitted.predict(_panel(21, 23))
    checkpoint = fitted.checkpoint()
    assert checkpoint.height == 4
    path = tmp_path / "checkpoint.parquet"
    checkpoint.write_parquet(path)
    fitted.update(_panel(21, 24))
    second = fitted.predict(_panel(24, 26))
    assert fitted.resume(path) is fitted
    assert fitted.predict(_panel(21, 23)).equals(first)
    for index in range(21, 24):
        fitted.update(_panel(index, index + 1))
    assert fitted.predict(_panel(24, 26)).equals(second)
    assert fitted.estimators["ridge"][1] is estimator


def test_recursive_rolling():
    """Update both rolling windows and seasonal cycles with forecasts."""
    data = _panel().filter(pl.col("unique_id") == "a")
    data = data.with_columns(y=pl.int_range(pl.len()))
    fitted = fit_polars(
        data,
        {"line": linear_model.LinearRegression()},
        strategy="recursive",
        horizon=6,
        lags=(),
        rolling=(2,),
        seasonal=((3, 2),),
        statistics=("mean",),
    )
    np.testing.assert_allclose(fitted.predict()["prediction"], range(20, 26))
    assert fitted.checkpoint().height == 6


def test_delayed_release():
    """Recursive steps cannot unlock real data published after issuance."""
    data = _panel().with_columns(
        available_at=pl.when(pl.col("ds") == _day(19))
        .then(_day(20))
        .otherwise(pl.col("ds"))
    )
    fitted = fit_polars(data, strategy="recursive", lags=(2,), horizon=2)
    with pytest.raises(ValueError, match="Unreleased"):
        fitted.predict()
    with pytest.raises(ValueError, match="Unreleased"):
        fit_polars(data, horizon=2, lags=(2,), past=("traffic",))
    with pytest.raises(ValueError, match="available_at"):
        fitted.resume(fitted.checkpoint().drop("available_at"))
    fitted.update(_panel(20, 21))
    assert fitted.predict().height == 4


def test_transactional_updates():
    """Reject invalid updates before changing the original state or plan."""
    data = pl.concat([_panel(), _panel(20, 22).drop("y")], how="diagonal")
    fitted = fit_polars(data, horizon=2, **_FIELDS)
    expected = fitted.predict()
    updates = _panel(20, 22)
    for invalid in (
        updates.head(2),
        updates.slice(1),
        updates.with_columns(capacity=pl.lit(9)),
        updates.with_columns(available_at=pl.lit(_day(22))),
        _panel(21, 22),
        pl.concat([updates, updates]),
    ):
        with pytest.raises(ValueError):
            fitted.update(invalid)
        assert fitted.predict().equals(expected)
    state = fitted.checkpoint()
    with pytest.raises(ValueError, match="calendar"):
        fitted.resume(state.with_columns(ds=pl.col("ds") - pl.duration(days=1)))
    with pytest.raises(ValueError, match="full history"):
        fitted.resume(state.filter(pl.col("ds") == _day(19)))
    assert fitted.predict().equals(expected)
    fitted.update(updates)
    with pytest.raises(ValueError, match="future rows"):
        fitted.predict()


def test_validate_arguments():
    """Reject ambiguous columns, changing static fields and short series."""
    with pytest.raises(ValueError, match="strategy"):
        fit_polars(_panel(), horizon=1, strategy="feedback")
    with pytest.raises(ValueError, match="weight column"):
        fit_polars(_panel(), horizon=1, known=("promo",), past=("promo",))
    with pytest.raises(ValueError, match="constant"):
        fit_polars(_panel(), horizon=1, static=("traffic",))
    with pytest.raises(ValueError, match="insufficient"):
        fit_polars(_panel(end=9), horizon=1)
