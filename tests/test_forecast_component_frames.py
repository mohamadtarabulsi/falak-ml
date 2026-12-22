# SPDX-License-Identifier: SUL-1.0
"""Interchange contracts for observed values, draws and fixed attributes."""

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast.components import Components


def _paths():
    dates = pd.date_range("2025-02-03", periods=4)
    return Components.from_array(
        np.arange(24).reshape(4, 2, 3),
        dates=dates,
        components=["002", "001"],
        available_at=np.column_stack([dates, dates + np.timedelta64(3, "h")]),
        static=pd.DataFrame(
            {"shop": [100, 101], "city": ["x", "y"], "open": [True, False]},
            index=["001", "002"],
        ),
    )


def test_round_trip_wide_reorders_draws_and_releases_by_label():
    data = _paths()
    wide = data.to_wide()
    assert wide.columns.names == ["unique_id", "sample"]
    np.testing.assert_array_equal(wide["001", 1], [4, 10, 16, 22])
    rebuilt = Components.from_wide(
        wide.iloc[:, [2, 3, 1, 4, 5, 0]],
        available_at=data.available_at.iloc[::-1, ::-1],
        static=data.static.iloc[::-1],
    )
    pd.testing.assert_frame_equal(rebuilt.to_frame(), data.to_frame())
    assert rebuilt.static.loc["002", "shop"] == 101
    assert rebuilt.static.loc["001", "city"] == "x"
    assert rebuilt.available_at.loc["2025-02-04", "001"].hour == 3


def test_series_named_unnamed_and_nullable_wide_values():
    days = pd.date_range("2025-02-03", periods=3, tz="Asia/Tokyo")
    prices = pd.Series([20, 23, 26], index=days, dtype="Int64")
    single = Components.from_wide(prices)
    assert single.components == ("series",)
    assert single.dates[0] == pd.Timestamp("2025-02-02 15:00:00")
    assert single.available_at is None
    assert single.static is None
    assert single.to_wide().columns.tolist() == ["series"]
    data = Components.from_wide(
        prices.rename(42),
        available_at=pd.Series(days, index=days, name=42),
        static=pd.DataFrame({"code": [123]}, index=[42]),
    )
    assert data.components == ("42",)
    assert data.available_at["42"].tolist() == data.dates.tolist()
    assert data.select(components=[42]).static.iloc[0, 0] == 123


@pytest.mark.parametrize("multi_index", [True, False])
def test_long_round_trip_preserves_order_and_attributes(multi_index):
    data = _paths()
    restored = Components.from_frame(
        data.to_frame(multi_index=multi_index).sample(frac=1, random_state=4)
    )
    pd.testing.assert_frame_equal(restored.to_frame(), data.to_frame())
    external = data.to_frame().rename(columns={"y": "volume"})
    external.attrs.clear()
    extra = external.assign(unused="irrelevant")
    assert Components.from_frame(extra, value="volume").static is None
    captured = Components.from_frame(
        extra, value="volume", static=["shop", "city", "open"]
    )
    assert captured.components == ("001", "002")
    pd.testing.assert_frame_equal(
        captured.select(components=data.components).to_frame(), data.to_frame()
    )


def test_xarray_round_trip_includes_static_coordinates():
    pytest.importorskip("xarray")
    data = _paths()
    array = data.to_xarray().transpose("sample", "component", "time")
    assert array.coords["city"].dims == ("component",)
    assert array.coords["city"].values.tolist() == ["y", "x"]
    restored = Components.from_xarray(array)
    pd.testing.assert_frame_equal(restored.to_frame(), data.to_frame())
    with pytest.raises(ValueError, match="static coordinates"):
        Components.from_xarray(array.drop_vars("shop"))


def test_forecast_rows_never_include_target_releases_or_attributes():
    data = _paths()
    samples = data.to_samples(origin=data.dates[0], model="sample")
    assert not {"available_at", "shop", "city", "open"}.intersection(samples)
    restored = Components.from_samples(samples)
    assert restored.static is None
    assert restored.available_at is None
    assert restored.components == data.components
    np.testing.assert_array_equal(restored.to_array(), data.to_array())


def test_metadata_and_interchange_frames_are_independent_copies():
    data = _paths()
    wide = data.to_wide()
    releases = data.available_at
    static = data.static
    restored = Components.from_wide(wide, available_at=releases, static=static)
    wide.iloc[0, 0] = -1
    releases.iloc[0, 0] = pd.NaT
    static.iloc[0, 0] = -1
    pd.testing.assert_frame_equal(restored.to_frame(), _paths().to_frame())
    pd.testing.assert_frame_equal(data.to_frame(), _paths().to_frame())


def test_static_columns_require_complete_constant_data():
    data = _paths().to_frame().rename(columns={"y": "volume"})
    for names in ["shop", ["ds"], ["shop", "shop"], ["volume"], ["unknown"]]:
        with pytest.raises(ValueError):
            Components.from_frame(data, static=names, value="volume")
    data.loc[3, "shop"] = 999
    with pytest.raises(ValueError, match="constant"):
        Components.from_frame(data, value="volume", static=["shop"])


def test_static_table_rejects_ambiguous_ids_and_invalid_values():
    data = _paths()
    valid = data.static
    for bad in [
        "city",
        pd.DataFrame(),
        valid.iloc[:1],
        valid.set_axis(["002", "002"]),
        valid.set_index(["city", "shop"]),
        valid.rename(columns={"shop": "component"}),
        valid.assign(x=[np.inf, 0]),
        valid.assign(x=[None, "ok"]),
        valid.assign(x=[1, "x"]),
    ]:
        with pytest.raises(ValueError):
            Components.from_wide(data.to_wide(), static=bad)


def test_wide_grid_rejects_missing_draws_and_unlabeled_releases():
    data = _paths()
    values = data.to_wide()
    for bad in [
        data.to_frame(multi_index=True),
        pd.DataFrame(),
        values.iloc[:, :-1],
        values.iloc[::-1],
        values.drop(columns=1, level="sample"),
        values.iloc[[0, 0, 1]],
        values.iloc[:, [1, 1]],
        values.set_axis(
            pd.MultiIndex.from_product([["id"], [1], range(6)]), axis=1
        ),
    ]:
        with pytest.raises(ValueError):
            Components.from_wide(bad)
    for bad in [
        data.available_at.iloc[1:],
        data.available_at.iloc[:, :1],
        values,
    ]:
        with pytest.raises(ValueError):
            Components.from_wide(values, available_at=bad)


def test_wide_numeric_checks_before_common_dtype_conversion():
    for invalid in [np.nan, np.inf, 2**53 + 1, "8", False]:
        data = pd.DataFrame(
            {"a": [invalid], "b": [0.5]}, index=[pd.Timestamp("2025-02-03")]
        )
        with pytest.raises(ValueError):
            Components.from_wide(data)


def test_xarray_optional_for_tabular_operations(monkeypatch):
    def unavailable(name):
        assert name == "xarray"
        raise ImportError("unavailable")

    data = _paths()
    with monkeypatch.context() as context:
        context.setattr("importlib.import_module", unavailable)
        with pytest.raises(ImportError, match="Install xarray"):
            data.to_xarray()
        assert data.to_wide().shape == (4, 6)


def test_printing_describes_the_grid():
    """A notebook cell shows the dates, names and extras of an object."""
    assert repr(_paths()) == (
        "Components(4 dates from 2025-02-03 to 2025-02-06; "
        "2 components: 002, 001; 3 samples; release times; "
        "attributes: shop, city, open)"
    )
    hourly = Components(
        np.ones((2, 6)),
        dates=pd.date_range("2025-02-03 23:00", periods=2, freq="h"),
        components=range(6),
    )
    assert repr(hourly) == (
        "Components(2 dates from 2025-02-03 23:00:00 to 2025-02-04 00:00:00; "
        "6 components: 0, 1, 2, 3, 4, ...)"
    )
    single = hourly.select(end="2025-02-03 23:00", components=["5"])
    assert repr(single).startswith("Components(1 date from 2025-02-03 23:00")
    assert repr(single).endswith("; 1 component: 5)")


def test_errors_name_the_first_bad_cell():
    """A user can find the row to fix without searching the table."""
    wide = _paths().mean().to_wide()
    blank = wide.astype(float)
    blank.iloc[[1, 3], 1] = np.nan
    long = _paths().to_frame()
    for call, message in (
        (lambda: Components.from_wide(blank), "001 has 2 missing .*2025-02-04"),
        (
            lambda: Components.from_wide(pd.concat([wide, wide[1:2]])),
            "date 2025-02-04 00:00:00 appears more",
        ),
        (
            lambda: Components.from_wide(wide.set_axis(["a", "a"], axis=1)),
            "column a appears more",
        ),
        (
            lambda: Components.from_frame(long.drop(index=[9, 10, 11])),
            "001 has no row for 1 of 4 dates, the first is 2025-02-04",
        ),
        (
            lambda: Components.from_frame(long.drop(index=9)),
            "001 misses some of the sample numbers",
        ),
        (
            lambda: Components.from_frame(pd.concat([long, long[7:8]])),
            "002 has more than one row for 2025-02-04",
        ),
        (lambda: _paths() + _paths()[1:], r'align\(right, on="time"\)'),
        (lambda: _paths().resample("M", "sum"), "'ME'"),
    ):
        with pytest.raises(ValueError, match=message):
            call()
