# SPDX-License-Identifier: SUL-1.0
"""Check lag tables for series that start or end on different dates."""

import operator

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast import _lag_panel, panel
from falak_ml.forecast import lag_transforms as lt
from falak_ml.forecast.lag_group import grouped_lag_features
from falak_ml.forecast.lags import lag_features
from falak_ml.forecast.partitioned import partitioned_lag_features

_SPANS = {"s1": (0, 30), "s10": (4, 30), "s2": (17, 30), "z": (28, 30)}
_REQUEST = {
    1: [
        lt.RollingStd(4),
        lt.SeasonalRollingMean(3, 3),
        lt.RollingMean(5, min_samples=2),
        lt.ExpandingStd(),
        lt.RollingQuantile(0.3, 4),
        lt.Combine(
            lt.RollingMax(3), lt.Offset(lt.RollingMax(3), 2), operator.sub
        ),
    ]
}


def _panel(spans=None, late=True):
    """Daily rows in random order, some of them published late."""
    rng = np.random.default_rng(8)
    dates = pd.date_range("2024-02-01", periods=32)
    parts = []
    for name, (start, stop) in (spans or _SPANS).items():
        part = pd.DataFrame({"unique_id": name, "ds": dates[start:stop]})
        part["y"] = rng.normal(size=len(part)) + 10 * len(parts)
        part["store"] = "north" if name in ("s1", "s2") else "south"
        part["offer"] = rng.integers(0, 2, len(part))
        part["known_at"] = dates[0] - pd.Timedelta(1, unit="D")
        parts.append(part)
    data = pd.concat(parts, ignore_index=True)
    delay = rng.choice([0, 0, 0, 0, 1, 3, 40], len(data)) if late else 0
    data["available_at"] = data["ds"] + pd.to_timedelta(delay, unit="D")
    return data.sample(frac=1, random_state=4)


@pytest.mark.parametrize("threads", [1, 2])
@pytest.mark.parametrize("origin", [None, "2024-02-20", "2024-02-05"])
@pytest.mark.parametrize(
    "stops", [(30, 30, 30, 30), (30, 9, 24, 30), (12, 30, 18, 29)]
)
def test_each_series_matches_its_own_table(stops, origin, threads):
    """A table for many series holds what each series gets alone."""
    spans = {
        name: (start, stop)
        for (name, (start, _)), stop in zip(_SPANS.items(), stops)
    }
    data = _panel(spans)
    options = dict(
        lags=(1, 9),
        lag_transforms=_REQUEST,
        rolling=(3,),
        expanding=True,
        ewm=0.4,
        seasonal=[(2, 3)],
        num_threads=threads,
    )
    joint = lag_features(data, origin=origin, **options)
    alone = []
    for name in sorted(spans):
        rows = data[data["unique_id"] == name]
        table = lag_features(rows, **options)
        if origin is not None:
            table = table[table["ds"] <= origin]
        alone.append(table)
    pd.testing.assert_frame_equal(
        joint, pd.concat(alone, ignore_index=True), rtol=1e-12
    )


def _slow(data, row, pick, count, minimum, statistic, reduce=None):
    """Evaluates one rolling window from the rows it covers."""
    ages = (row.ds - data["ds"]).dt.days
    window = data[pick & (ages >= 1) & (ages <= count)]
    if (window["available_at"] >= row.ds).any():
        return np.nan
    values = window["y"]
    if reduce:
        values = window.groupby("ds")["y"].agg(reduce)
    return statistic(values) if len(values) >= minimum else np.nan


@pytest.mark.parametrize("reduce", [None, "sum", "count"])
@pytest.mark.parametrize("groupby", [["store"], []])
def test_groups_pool_the_members_that_have_started(groupby, reduce):
    data = _panel()
    table = grouped_lag_features(
        data,
        groupby=groupby,
        time_agg=reduce,
        lag_transforms={
            1: [
                lt.RollingStd(4),
                lt.RollingQuantile(0.3, 6, 3),
                lt.RollingMean(2),
                lt.ExpandingMax(),
            ]
        },
    )
    assert len(table) == len(data) + 4
    stores = dict(zip(data["unique_id"], data["store"]))
    for row in table.itertuples():
        pick = (data["store"] == stores[row.unique_id]) | (not groupby)
        expected = [
            _slow(data, row, pick, 4, 4, pd.Series.std, reduce),
            _slow(data, row, pick, 6, 3, lambda y: y.quantile(0.3), reduce),
            _slow(data, row, pick, 2, 2, pd.Series.mean, reduce),
            _slow(data, row, pick, 99, 1, pd.Series.max, reduce),
        ]
        np.testing.assert_allclose(row[3:], expected, atol=1e-10)
    early = grouped_lag_features(
        data,
        groupby=groupby,
        time_agg=reduce,
        lag_transforms={1: [lt.RollingMean(2)]},
        origin="2024-02-10",
    )
    assert set(early["unique_id"]) == {"s1", "s10"}
    np.testing.assert_allclose(
        early.iloc[:, 2], table[table["ds"] <= "2024-02-10"].iloc[:, 4]
    )


@pytest.mark.parametrize("groupby", [None, ["store"]])
def test_partitions_accept_different_starts(groupby):
    data = _panel()
    table = partitioned_lag_features(
        data,
        partition_by=["offer"],
        groupby=groupby,
        lag_transforms={1: [lt.RollingMean(6, 2), lt.RollingMin(3, 1)]},
    )
    rows = data.set_index(["unique_id", "ds"])
    for row in table.itertuples():
        own = rows.loc[(row.unique_id, row.ds)]
        same = "store" if groupby else "unique_id"
        label = own["store"] if groupby else row.unique_id
        pick = (data["offer"] == own["offer"]) & (data[same] == label)
        expected = [
            _slow(data, row, pick, 6, 2, pd.Series.mean),
            _slow(data, row, pick, 3, 1, pd.Series.min),
        ]
        np.testing.assert_allclose(row[3:], expected, atol=1e-10)


@pytest.mark.parametrize("split", [False, True])
def test_a_label_that_arrives_too_late_leaves_no_trace(split):
    """Not even in the last digits of later windows."""
    spans = {"a": (6, 30), "b": (0, 30), "c": (3, 30)}
    data = _panel(spans, late=False).assign(store="one", offer=1)
    hidden = (data["unique_id"] == "b") & (data["ds"] == "2024-02-12")
    data.loc[hidden, "available_at"] = pd.Timestamp("2024-02-20")
    request = {1: [lt.RollingMean(3), lt.RollingStd(3), lt.RollingSum(3)]}

    def features(frame):
        if split:
            return partitioned_lag_features(
                frame, partition_by=["offer"], lag_transforms=request
            )
        return grouped_lag_features(
            frame, groupby=["store"], lag_transforms=request
        )

    before = features(data)
    data.loc[hidden, "y"] = 1e15
    pd.testing.assert_frame_equal(before, features(data), check_exact=True)


def test_a_change_stays_inside_its_series_and_its_group():
    data = _panel(late=False)
    changed = data.assign(y=data["y"].where(data["unique_id"] != "s10", 1e9))
    request = {1: [lt.RollingMean(2), lt.ExpandingStd()]}

    def moved(features, **options):
        before = features(data, lag_transforms=request, **options)
        after = features(changed, lag_transforms=request, **options)
        same = before.eq(after) | (before.isna() & after.isna())
        return set(before.loc[~same.all(axis=1), "unique_id"])

    assert moved(lag_features) == {"s10"}
    assert moved(grouped_lag_features, groupby=["store"]) == {"s10", "z"}


def test_groups_need_one_last_date_and_series_need_every_value():
    request = {1: [lt.RollingMean(2)]}
    data = _panel({"a": (0, 20), "b": (0, 30)}, late=False)
    with pytest.raises(ValueError, match="No row for a on 2024-02-21"):
        grouped_lag_features(data, lag_transforms=request)
    with pytest.raises(ValueError, match="No row for a on 2024-02-21"):
        partitioned_lag_features(
            data, partition_by=["offer"], lag_transforms=request
        )
    with pytest.raises(ValueError, match="origin"):
        lag_features(data, origin="2024-03-20")
    with pytest.raises(ValueError, match="Expected 2024-02-11 after"):
        lag_features(data[~(data["ds"] == "2024-02-11")])
    hole = (data["unique_id"] == "a") & (data["ds"] == "2024-02-11")
    with pytest.raises(ValueError, match="a has no row at 2024-02-11"):
        lag_features(data[~hole])
    early = data.assign(available_at=data["available_at"].mask(hole, "2024"))
    with pytest.raises(ValueError, match="available_at cannot precede"):
        lag_features(early.astype({"available_at": "datetime64[ns]"}))
    with pytest.raises(ValueError, match="Duplicate"):
        lag_features(pd.concat([data, data[hole]]))
    blank = (data["unique_id"] == "a") & (data["ds"] == "2024-02-20")
    data.loc[blank, "y"] = np.nan
    with pytest.raises(ValueError, match="a has no y at 2024-02-20"):
        lag_features(data)


def test_many_last_dates_need_one_look_at_the_calendar(monkeypatch):
    """Stores that close on their own days stay as cheap as one panel."""
    data = _panel({f"s{i:02d}": (i % 5, 10 + i) for i in range(20)})
    calls = []
    prepare = panel.prepare

    def count(*args, **options):
        calls.append(len(args[0]))
        return prepare(*args, **options)

    monkeypatch.setattr(panel, "prepare", count)
    table = lag_features(data, lags=(1,))
    assert calls == [len(data)]
    assert len(table) == len(data) + 20


@pytest.mark.parametrize("late", [True, False])
@pytest.mark.parametrize("origin", [None, "2024-02-24"])
def test_series_can_have_no_date_in_common(origin, late):
    """No row falls between the end of one store and the start of others."""
    data = _panel({"a": (0, 8), "b": (20, 30), "c": (22, 26)})
    if not late:
        data = data.drop(columns="available_at")
    options = {"lags": (1, 3), "rolling": (4,)}
    joint = lag_features(data, origin=origin, **options)
    alone = [
        lag_features(data[data["unique_id"] == name], **options)
        for name in "abc"
    ]
    expected = pd.concat(alone)
    if origin:
        expected = expected[expected["ds"] <= origin]
    pd.testing.assert_frame_equal(joint, expected.reset_index(drop=True))


def test_short_series_do_not_take_the_space_of_a_long_one():
    spans = {f"new{i}": (31, 32) for i in range(50)}
    batch = panel.prepare(
        _panel({"old": (0, 32), **spans}, late=False),
        allow_unequal_starts=True,
    )
    dates = batch.dates.append(pd.DatetimeIndex([batch.next_date]))
    blocks = list(_lag_panel.blocks(batch, dates))
    assert sum(block.values.size for block in blocks) == 33 + 50 * 2
    assert sum(block.inside.sum() for block in blocks) == 33 + 50 * 2
