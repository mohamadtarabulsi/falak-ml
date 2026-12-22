# SPDX-License-Identifier: SUL-1.0
"""Exercises labeled selection, publication alignment and scenario merges."""

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast.components import Components


def _paths():
    dates = pd.date_range("2025-02-03", periods=4)
    return Components.from_array(
        np.arange(24).reshape(4, 2, 3),
        dates=dates,
        components=["b", "a"],
        available_at=np.column_stack([dates, dates + np.timedelta64(3, "h")]),
        static=pd.DataFrame(
            {"shop": [100, 101], "city": ["x", "y"]}, index=["a", "b"]
        ),
    )


def _same(actual, expected):
    assert actual.components == expected.components
    pd.testing.assert_frame_equal(actual.to_frame(), expected.to_frame())
    np.testing.assert_array_equal(actual.to_array(), expected.to_array())


def test_selection_keeps_time_labels_attributes_and_joint_draws():
    data = _paths()
    selected = data.select(
        start="2025-02-03T19:00:00-05:00",
        end="2025-02-05",
        components=("a", "b"),
        samples=(i for i in [2, 0]),
    )
    np.testing.assert_array_equal(
        selected.to_array(),
        [[[11, 9], [8, 6]], [[17, 15], [14, 12]]],
    )
    assert selected.to_frame()["sample"].tolist() == [0, 1] * 4
    assert selected.static["city"].tolist() == ["x", "y"]
    pd.testing.assert_frame_equal(
        selected.available_at, data.available_at.iloc[1:3, ::-1]
    )
    assert selected.dates.equals(data.dates[1:3])


@pytest.mark.parametrize(
    "kwargs",
    [
        {"start": "2025-02-07"},
        {"end": "2023-09-01"},
        {"start": "2025-02-06", "end": "2025-02-04"},
        {"components": "ab"},
        {"components": []},
        {"components": ["a", "a"]},
        {"components": ["missing"]},
        {"samples": {1, 2}},
        {"samples": [1, 1]},
        {"samples": [False]},
        {"samples": [1.0]},
        {"samples": [3]},
        {"samples": [-1]},
        {"samples": []},
    ],
)
def test_selection_rejects_ambiguous_or_empty_input(kwargs):
    with pytest.raises(ValueError):
        _paths().select(**kwargs)


def test_time_split_and_rejoin_aligns_by_series_id():
    data = _paths()
    past, future = data.split_before("2025-02-04T16:00Z")
    assert past.dates.equals(data.dates[:2])
    assert future.dates.equals(data.dates[2:])
    assert data.split_before(data.dates[2])[1].dates.equals(future.dates)
    reverse = future.select(components=["a", "b"])
    _same(Components.concat(iter([past, reverse])), data)
    with pytest.raises(ValueError, match="nonempty"):
        data.split_before(data.dates[0])
    with pytest.raises(ValueError, match="nonempty"):
        data.split_before("2025-02-07")


def test_join_reconstructs_disjoint_components_and_samples():
    data = _paths()
    parts = [data.select(components=[label]) for label in data.components]
    _same(Components.concat(parts, axis="component"), data)
    head = data.select(samples=[0])
    tail = data.select(components=["a", "b"], samples=[1, 2])
    _same(Components.concat([head, tail], axis="sample"), data)
    _same(Components.concat([data]), data)
    plain = Components.from_wide(data.to_wide())
    _same(Components.concat(plain.split_before(plain.dates[-1])), plain)


def test_alignment_intersects_noncontiguous_dates_without_loss_of_labels():
    data = _paths()
    other = Components.from_wide(
        pd.DataFrame(
            {"a": [30, 40], "c": [20, 50], "b": [10, 60]},
            index=data.dates[[0, 2]],
        )
    )
    left, right = data.align(other)
    assert left.components == right.components == ("b", "a")
    assert left.dates.equals(right.dates)
    assert left.shape == (2, 2, 3)
    assert right.shape == (2, 2, 1)
    np.testing.assert_array_equal(left.to_array(), data.to_array()[[0, 2]])
    np.testing.assert_array_equal(
        right.to_array()[:, :, 0], [[10, 30], [60, 40]]
    )
    pd.testing.assert_frame_equal(
        left.available_at, data.available_at.iloc[[0, 2]]
    )
    pd.testing.assert_frame_equal(left.static, data.static)
    _same(data.align(other, on="time")[1], other)
    _same(data.align(other, on="component")[0], data)


def test_alignment_requires_shared_labels_only_on_selected_axes():
    data = _paths()
    first, last = data.split_before(data.dates[1])
    with pytest.raises(ValueError, match="No shared"):
        first.align(last)
    _same(first.align(last, on="component")[1], last)
    a, b = [data.select(components=[name]) for name in data.components]
    with pytest.raises(ValueError, match="No shared"):
        a.align(b)
    _same(a.align(b, on="time")[0], a)
    with pytest.raises(ValueError):
        data.align(data, on="sample")
    with pytest.raises(ValueError):
        data.align(data.to_frame())


def test_alignment_of_many_series_keeps_what_all_share():
    """The result matches an intersection of plain sets, in left order."""
    days = pd.date_range("2025-01-01", periods=20)
    names = ["c", "b", "a"]
    whole = Components(
        np.arange(60).reshape(20, 3), dates=days, components=names
    )
    parts = [
        whole.select(end=days[15]),
        whole.select(components=["a", "b"]),
        Components(np.ones((10, 3)), dates=days[::2], components=names) * 5,
        whole.select(start=days[3], components=["a", "c", "b"]),
    ]
    aligned = parts[0].align(*parts[1:])
    assert len(aligned) == 4
    for part, result in zip(parts, aligned):
        assert result.components == ("b", "a")
        assert result.dates.equals(days[4:16:2])
        wide = part.to_wide().loc[days[4:16:2], ["b", "a"]]
        pd.testing.assert_frame_equal(
            result.to_wide(), wide, check_freq=False, check_names=False
        )
    far = whole.shift(100)
    with pytest.raises(ValueError, match="No shared dates"):
        whole.align(whole, far)
    with pytest.raises(ValueError, match="Expected Components"):
        whole.align(whole, "a")


def test_rename_and_drop_keep_releases_attributes_and_draws():
    data = _paths()
    names = data.components
    renamed = data.rename({names[1]: "new"})
    assert renamed.components == (names[0], "new", *names[2:])
    assert renamed != data
    assert renamed.rename({"new": names[1]}) == data
    _same(
        renamed.select(components=["new"]).rename({"new": names[1]}),
        data.select(components=[names[1]]),
    )
    swapped = data.rename({names[0]: names[1], names[1]: names[0]})
    np.testing.assert_array_equal(swapped.to_array(), data.to_array())
    assert swapped.components[:2] == names[1::-1]
    _same(data.drop([names[0]]), data.select(components=names[1:]))
    for call, message in (
        (lambda: data.rename({"nope": "x"}), "nope"),
        (lambda: data.rename({names[0]: names[1]}), "distinct"),
        (lambda: data.rename("x"), "new names"),
        (lambda: data.drop(["nope"]), "nope"),
        (lambda: data.drop(names), "one or more"),
        (lambda: data.drop(names[0]), "sequence"),
    ):
        with pytest.raises(ValueError, match=message):
            call()


def test_rename_accepts_the_integer_labels_that_the_input_accepts():
    data = Components.from_array(
        np.arange(6).reshape(3, 2),
        dates=pd.date_range("2025-02-03", periods=3),
        components=[1, 2],
    )
    renamed = data.rename({1: 10})
    assert renamed.components == ("10", "2")
    _same(renamed.rename({10: 1}), data)


def test_value_operations_preserve_releases_and_fixed_attributes():
    data = _paths()
    original = np.arange(0, 24, 3).reshape(4, 2)
    for result, delta in (
        (data.mean(), 1),
        (data.quantile(0.25), 0.5),
        (data.quantile(0), 0),
        (data.quantile(1), 2),
    ):
        np.testing.assert_array_equal(
            result.to_array()[:, :, 0], original + delta
        )
        pd.testing.assert_frame_equal(result.static, data.static)
        pd.testing.assert_frame_equal(result.available_at, data.available_at)
    changed = data.with_values(-data.to_array())
    np.testing.assert_array_equal(changed.to_array(), -data.to_array())
    pd.testing.assert_frame_equal(changed.static, data.static)
    pd.testing.assert_frame_equal(changed.available_at, data.available_at)
    with pytest.raises(ValueError, match="shape"):
        data.with_values(original)
    for bad in (False, np.nan, -1, 1.1, "1"):
        with pytest.raises(ValueError):
            data.quantile(bad)


def test_join_rejects_axis_mismatches_and_overlap():
    data = _paths()
    for items, axis in [
        ([], "time"),
        (None, "time"),
        ([data, 3], "time"),
        ([data], "bad_axis"),
        ([data, data], "time"),
        ([data, data], "component"),
        ([data, data.select(components=["a"])], "sample"),
        ([data, data.select(samples=[1])], "component"),
        ([data, data.select(start=data.dates[2])], "sample"),
        ([data, Components.from_wide(data.to_wide())], "sample"),
    ]:
        with pytest.raises(ValueError):
            Components.concat(items, axis=axis)


def test_join_rejects_incompatible_releases_and_attributes():
    data = _paths()

    def replace(static, lag=0):
        return Components.from_wide(
            data.to_wide(),
            available_at=data.available_at + np.timedelta64(lag, "h"),
            static=static,
        )

    with pytest.raises(ValueError, match="releases"):
        Components.concat([data, replace(data.static, 1)], axis="sample")
    with pytest.raises(ValueError, match="static"):
        Components.concat([data, replace(None)], axis="sample")
    with pytest.raises(ValueError, match="static"):
        Components.concat(
            [data, replace(data.static.assign(shop=1))], axis="sample"
        )
    floating = replace(data.static.astype({"shop": "float64"}))
    with pytest.raises(ValueError, match="types"):
        Components.concat(
            [data.select(components=["b"]), floating.select(components=["a"])],
            axis="component",
        )
