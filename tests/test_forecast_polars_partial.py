# SPDX-License-Identifier: SUL-1.0
"""Independent arrival and forecast calendars in native Polars."""

import json

import numpy as np
import pytest

from falak_ml import forecast
from falak_ml.forecast import lag_transforms as lt
from falak_ml.forecast import polars_archive

pl = pytest.importorskip("polars")


def _data(start=0, stop=40, ids="abc"):
    return pl.DataFrame(
        [
            {
                "unique_id": key,
                "ds": tick,
                "y": 3.5 + tick / 7 + (tick * ord(key)) % 17,
                "region": "east" if key in "ab" else "west",
            }
            for tick in range(start, stop)
            for key in ids
        ]
    )


def _fit(**kwargs):
    return forecast.fit_polars(
        _data(), horizon=3, freq=1, lags=(1, 3), **kwargs
    )


def _compare(expected, actual):
    columns = ["origin", "model", "unique_id", "ds"]
    expected = expected.sort(columns)
    assert expected.drop("prediction").equals(actual.drop("prediction"))
    np.testing.assert_allclose(
        expected["prediction"], actual["prediction"], atol=1e-10, rtol=1e-10
    )


@pytest.mark.parametrize("strategy", ["direct", "stacked", "recursive"])
@pytest.mark.parametrize("freeze", [True, False])
def test_independent_updates(tmp_path, strategy, freeze):
    """A split, saved and rejoined stream matches independent references."""
    fitted = _fit(
        strategy=strategy,
        differences=(1,),
        scale=True,
        freeze_scale=freeze,
        keep_last_n=6 if freeze else None,
    )
    original = fitted.predict()
    stream = forecast.incremental_polars(fitted)
    first = _data(40, 42, "a")
    second = _data(40, 41, "b")
    stream.update(pl.concat([first, second]).reverse().lazy())
    assert stream.origins.rows() == [("a", 42), ("b", 41), ("c", 40)]
    _compare(original, fitted.predict())
    expected = pl.concat(
        [
            fitted.subset(["a"]).update(first).predict(),
            fitted.subset(["b"]).update(second).predict(),
            fitted.subset(["c"]).predict(),
        ]
    )
    _compare(expected, stream.predict())
    _compare(
        expected.filter(pl.col("unique_id") != "b"),
        stream.predict(ids=["c", "a"]),
    )
    with pytest.raises(ValueError, match="common origin"):
        stream.snapshot()
    path = tmp_path / "stream.falak"
    stream.save(path)
    restored = forecast.IncrementalPolars.load(path)
    _compare(expected, restored.predict())
    restored.snapshot(["b"]).update(_data(41, 42, "b"))
    assert restored.origins.equals(stream.origins)
    restored.update(pl.concat([_data(41, 42, "b"), _data(40, 42, "c")]))
    _compare(
        fitted.update(_data(40, 42)).predict(), restored.snapshot().predict()
    )
    restored.update(_data(42, 43, "c")).save(path)
    _compare(
        restored.predict(), forecast.IncrementalPolars.load(path).predict()
    )


def test_release_checks_and_atomic_failure():
    """A late release in another batch rolls back every ID in the call."""
    model = forecast.incremental_polars(_fit())
    model.update(_data(40, 41, "b"))
    before = model.predict()
    for invalid in (
        _data(41, 42, "b").with_columns(available_at=pl.lit(42)),
        _data(40, 41, "b"),
        _data(42, 43, "b"),
        _data(40, 41, "x"),
        _data(40, 41, "a"),
    ):
        rows = pl.concat(
            [
                _data(40, 41, "a").with_columns(available_at=pl.col("ds")),
                invalid,
            ],
            how="diagonal_relaxed",
        ).with_columns(pl.col("available_at").fill_null(pl.col("ds")))
        with pytest.raises(ValueError):
            model.update(rows)
        _compare(before, model.predict())


def test_lag_availability():
    """A delayed label enters forecasts only after publication."""
    fitted = forecast.fit_polars(_data(), horizon=1, freq=1, lags=(2,))
    first, second = (forecast.incremental_polars(fitted) for _ in range(2))
    rows = _data(40, 41, "b").with_columns(available_at=pl.lit(41))
    first.update(rows)
    second.update(rows.with_columns(y=0.0))
    _compare(first.predict(), second.predict())
    for state in (first, second):
        state.update(_data(41, 42, "b"))
    assert not first.predict().equals(second.predict())


def test_known_at_per_origin(tmp_path):
    """Known feature checks are per ID even after a sparse lead selection."""
    fitted = forecast.fit_polars(
        _data().with_columns(p=pl.col("ds") % 3, known_at=pl.col("ds") - 1),
        freq=1,
        horizon=[1, 3],
        lags=(1, 2),
        known=("p",),
        known_by_horizon={3: []},
    )
    stream = forecast.incremental_polars(fitted)
    stream.update(_data(40, 42, "a"))
    keys = stream.make_future_dataframe()
    assert keys.rows() == [
        ("a", 42),
        ("a", 44),
        ("b", 40),
        ("b", 42),
        ("c", 40),
        ("c", 42),
    ]
    assert stream.get_missing_future(keys.tail(5)).equals(keys.head(1))
    with pytest.raises(ValueError, match="Duplicate"):
        stream.get_missing_future(pl.concat([keys, keys]))
    values = keys.with_columns(p=pl.col("ds") % 3, known_at=pl.col("ds") - 1)
    invalid = values.with_columns(known_at=pl.lit(40))
    with pytest.raises(ValueError, match="strictly before"):
        stream.predict(invalid)
    with pytest.raises(ValueError, match="No forecast for series b, c"):
        stream.predict(values, ids=["a"])
    expected = stream.predict(values.lazy())
    path = tmp_path / "known.falak"
    stream.save(path)
    observed = []

    def capture(frame):
        observed.append(frame.height)
        return frame

    actual = forecast.IncrementalPolars.load(path).predict(
        values, before_predict=capture
    )
    assert sum(observed) == 6
    _compare(expected, actual)
    _compare(
        stream.predict(values.head(2), ids=["a"]),
        stream.predict(invalid.head(2), ids=["a"]),
    )


def test_pooled_groups(tmp_path):
    """Only independently pooled lag groups may advance separately."""
    fitted = _fit(
        groupby=("region",), group_lag_transforms={1: [lt.RollingMean(3)]}
    )
    stream = forecast.incremental_polars(fitted)
    with pytest.raises(ValueError, match="complete groups"):
        stream.update(_data(40, 41, "a"))
    stream.update(_data(40, 41, "ab"))
    with pytest.raises(ValueError, match="complete groups"):
        stream.predict(ids=["b"])
    with pytest.raises(ValueError, match="stay together"):
        stream.add(_data(ids="d"))
    new = _data(ids="d").with_columns(region=pl.lit("north"))
    stream.add(new)
    expected = pl.concat(
        [
            fitted.subset(["a", "b"]).update(_data(40, 41, "ab")).predict(),
            fitted.subset(["c"]).predict(),
            fitted.transfer(new).predict(),
        ]
    )
    _compare(expected, stream.predict())
    path = tmp_path / "groups.falak"
    stream.save(path)
    restored = forecast.IncrementalPolars.load(path)
    _compare(expected, restored.predict())
    with pytest.raises(ValueError):
        restored.add(new)
    with pytest.raises(ValueError):
        restored.add(_data(ids="a"))


def test_global():
    fitted = _fit(group_lag_transforms={1: [lt.RollingMean(3)]})
    stream = forecast.incremental_polars(fitted)
    with pytest.raises(ValueError, match="complete groups"):
        stream.update(_data(40, 41, "a"))
    with pytest.raises(ValueError, match="Global"):
        stream.add(_data(ids="d"))
    stream.update(_data(40, 41))
    _compare(fitted.update(_data(40, 41)).predict(), stream.predict())


def test_invalid_selections():
    with pytest.raises(TypeError, match="fitted Polars"):
        forecast.incremental_polars(None)
    stream = forecast.incremental_polars(_fit())
    for ids in ([], ["b", "b"], ["x"]):
        with pytest.raises(ValueError):
            stream.predict(ids=ids)


def test_invalid_archive(tmp_path):
    stream = forecast.incremental_polars(_fit()).update(_data(40, 41, "a"))
    path = tmp_path / "model.falak"
    stream.save(path)
    block, payload = polars_archive.read(path)
    for case in ("kind", "order", "overlap", "reserved", "parts"):
        data = polars_archive.decode(block)
        if case == "kind":
            data["kind"] = "unknown"
        elif case == "order":
            data["parts"].reverse()
        elif case == "overlap":
            data["parts"][1]["history"]["unique_id"] = ["b"] * 41
        else:
            data[case] = []
        polars_archive.write(path, json.dumps(data).encode(), payload)
        with pytest.raises(ValueError, match="Invalid incremental"):
            forecast.IncrementalPolars.load(path)


def test_native_calendar(tmp_path):
    """Preserve fractional-second UTC ticks and unequal history lengths."""
    data = _data(stop=43).with_columns(
        ds=(pl.col("ds") * 3_600_000_000_000 + 1_707_892_100_000_000_123).cast(
            pl.Datetime("ns", "UTC")
        )
    )
    train = data.head(120).slice(1)
    fitted = forecast.fit_polars(train, horizon=2, freq="1h", lags=(1,))
    stream = forecast.incremental_polars(fitted)
    updates = data.tail(9)
    stream.update(updates.filter(pl.col("unique_id") == "a"))
    path = tmp_path / "model.falak"
    stream.save(path)
    restored = forecast.IncrementalPolars.load(path)
    assert restored.origins.equals(stream.origins)
    assert all(
        value % 1000 == 123
        for value in restored.origins["origin"].cast(pl.Int64)
    )
    _compare(stream.predict(), restored.predict())
    restored.update(updates.filter(pl.col("unique_id") != "a"))
    _compare(fitted.update(updates).predict(), restored.predict())
