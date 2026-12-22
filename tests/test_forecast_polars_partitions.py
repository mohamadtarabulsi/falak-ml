# SPDX-License-Identifier: SUL-1.0
"""Cross-check changing Polars partitions against explicit matrices."""

import numpy as np
import pytest
from sklearn.linear_model import Ridge

from falak_ml import forecast
from falak_ml.forecast import lag_transforms as lt

pl = pytest.importorskip("polars")


def _data(start=0, end=24):
    return pl.DataFrame(
        [
            {
                "unique_id": name,
                "ds": i,
                "y": float((i * ord(name) + 3) % 11),
                "region": int(name < "c"),
                "promo": (ord(name) + i) % 2,
                "known_at": i - 5,
            }
            for name in "abcd"
            for i in range(start, end)
        ]
    )


def _options(keys=()):
    labels = forecast.LagGroup(
        {1: [lt.Lag(1)]}, groupby=keys, partition_by=["promo"], time_agg="sum"
    )
    return dict(
        freq=1,
        horizon=3,
        known=["promo"],
        lags=(),
        group_lag_transforms=[labels],
    )


def _design(y, lead, regional):
    rows = []
    for item in range(4):
        for day in range(y.shape[1]):
            flag = (day + lead + item + 1) % 2
            total = sum(
                y[k, day]
                for k in range(4)
                if (day + k + 1) % 2 == flag
                and (not regional or k // 2 == item // 2)
            )
            rows.append((total, flag))
    return np.array(rows).reshape((4, -1, 2))


def _reference(strategy, end, regional):
    train = _data()["y"].to_numpy().reshape(4, -1)
    actual = _data(end=end)["y"].to_numpy().reshape(4, -1)
    forecasts = []
    for lead in range(1, 4):
        step = 1 if strategy == "recursive" else lead
        x = _design(train, step, regional)[:, :-step].reshape(-1, 2)
        model = Ridge().fit(x, train[:, step:].ravel())
        values = model.predict(_design(actual, step, regional)[:, -1])
        forecasts.append(values)
        if strategy == "recursive":
            actual = np.column_stack((actual, values))
    return np.array(forecasts).T.ravel()


@pytest.mark.parametrize("strategy", ["recursive", "direct"])
@pytest.mark.parametrize("keys", [(), ("region",)])
def test_partition(tmp_path, strategy, keys):
    """Use the target date's assignment for each lead."""
    model = forecast.fit_polars(
        _data(), {"ridge": Ridge()}, strategy=strategy, **_options(keys)
    )
    path = tmp_path / "partition.falak"
    model.save(path)
    model = forecast.PolarsFitted.load(path)
    for end in (24, 26):
        if end > 24:
            model.update(_data(24, end))
        future = _data(end, end + 3).drop("y", "region")
        np.testing.assert_allclose(
            model.predict(future)["prediction"],
            _reference(strategy, end, bool(keys)),
        )


def test_replay():
    """Use predicted group values when replaying historical horizons."""
    table = forecast.preprocess_polars(
        _data(), strategy="recursive", **_options()
    )
    fitted = table.fit({"ridge": Ridge()})
    replay = table.fitted_values(fitted, steps=3)
    rows = replay.filter(pl.col("origin") == 21).sort("unique_id", "horizon")
    np.testing.assert_allclose(
        rows["prediction"], _reference("recursive", 21, False)
    )


def test_label_release():
    """Wait for both target and source assignments at each training origin."""
    data = _data().with_columns(
        pl.when(pl.col("ds") == 10)
        .then(11)
        .otherwise(pl.col("known_at"))
        .alias("known_at")
    )
    table = forecast.preprocess_polars(data, strategy="recursive", **_options())
    fitted = table.fit({"ridge": Ridge()})
    replay = table.fitted_values(fitted)
    origins = set(replay["origin"])
    assert 10 not in origins and 11 not in origins
    assert 9 in origins and 12 in origins
    future = (
        _data(24, 27)
        .drop("y", "region")
        .with_columns(pl.lit(24).alias("known_at"))
    )
    with pytest.raises(ValueError, match="known_at"):
        fitted.predict(future)


def test_local_window():
    """Lag each series in the same promotion state over the prior four days."""
    options = _options()
    options["group_lag_transforms"] = [
        forecast.LagGroup(
            {1: [lt.RollingMean(4, min_samples=1)]}, partition_by=["promo"]
        )
    ]
    table = forecast.preprocess_polars(_data(), strategy="recursive", **options)
    model = table.fit({"ridge": Ridge()})
    future = _data(24, 27).drop("y", "region")
    original = _data()["y"].to_numpy().reshape(4, -1)
    ridge = model.estimators["ridge"][1]
    expected = []
    for lead in range(3):
        promo = (np.arange(4) + 1 + lead) % 2
        mean = original[:, [-2, -4]].mean(axis=1)
        values = ridge.predict(np.column_stack([mean, promo]))
        expected.append(values)
        original = np.column_stack([original, values])
    np.testing.assert_allclose(
        model.predict(future)["prediction"], np.array(expected).T.ravel()
    )


def test_invalid_partition():
    """Disallow partition keys missing from known features."""
    options = _options()
    options.pop("known")
    with pytest.raises(ValueError, match="partition_by"):
        forecast.preprocess_polars(_data(), strategy="recursive", **options)
