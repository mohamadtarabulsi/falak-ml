# SPDX-License-Identifier: SUL-1.0
"""Exercises UTC panel validation and point-in-time training boundaries."""

import decimal
import pathlib

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast import _panel_numbers, panel


def _days(size: int = 6) -> pd.DatetimeIndex:
    """Returns the period starts in a daily panel."""
    return pd.date_range("2024-02-26", periods=size)


def _rows() -> pd.DataFrame:
    """Returns two shuffled series with an unselected, leaky column."""
    return pd.DataFrame(
        {
            "unique_id": np.repeat([2, 1], 6),
            "ds": np.tile(_days(), 2),
            "y": np.arange(12, dtype=float),
            "promo": np.tile([0, 0, 1, 0, 1, 1], 2),
            "known_at": "2024-01-01",
            "target_copy": np.arange(12),
        }
    ).sample(frac=1, random_state=42)


@pytest.mark.parametrize("freq", ["D", "2h", "W-SUN", "MS", "B", "15min"])
def test_calendar_and_default_publication(freq: str) -> None:
    """Releases fall within their own period even at variable intervals."""
    dates = pd.date_range("2024-02-01", periods=6, freq=freq)
    values = pd.DataFrame({"ds": dates[:3], "y": range(3)})
    data = panel.prepare(values, freq=freq)
    assert data.freq == freq
    assert not data.known
    assert data.frame.columns.tolist() == [
        "unique_id",
        "ds",
        "y",
        "available_at",
    ]
    assert data.frame["y"].dtype == float
    assert data.frame["unique_id"].tolist() == ["series"] * 3
    assert data.dates.equals(dates[:3])
    assert data.next_date == dates[3]
    released = pd.DatetimeIndex(data.frame["available_at"])
    assert released.equals(dates[1:4] - pd.Timedelta(1, "ns"))
    history, future = data.window(data.next_date, np.int64(3))
    assert history["y"].tolist() == [0, 1, 2]
    assert future["ds"].tolist() == list(dates[3:])


def test_utc_csv_and_future_suffix(tmp_path: pathlib.Path) -> None:
    """Preserves ID spelling, converts local timestamps and accepts blank y."""
    source = tmp_path / "series.csv"
    source.write_text(
        "\ufeffunique_id,ds,y,available_at,event,known_at\n"
        "NA,2024-02-26,4,2024-02-26T00:00Z,1,2024-02-24\n"
        "001,2024-02-25T19:00-05:00,2,2024-02-26,2,2024-02-24\n"
        "001,2024-02-26T19:00-05:00,,,3,2024-02-26T18:59-05:00\n"
        "NA,2024-02-27,,,10,2024-02-25\n",
        encoding="utf-8",
    )
    data = panel.prepare(source, known=["event"])
    assert data.dates.tolist() == [_days()[0]]
    assert data.known == ("event",)
    assert data.frame["unique_id"].tolist() == ["001", "NA"]
    for field in ["ds", "available_at", "known_at"]:
        assert data.frame[field].dtype == np.dtype("datetime64[ns]")
    history, future = data.window(pd.Timestamp("2024-02-26 19:00-05:00"), 1)
    assert history["y"].tolist() == [2.0, 4.0]
    assert history["event"].tolist() == [2.0, 1.0]
    assert future["event"].tolist() == [3.0, 10.0]
    assert future["ds"].tolist() == [_days()[1]] * 2
    with pytest.raises(ValueError, match="Missing known"):
        data.window(data.next_date, 2)


def test_common_cutoff_and_bridge() -> None:
    """An isolated late label blocks subsequent rows in every series."""
    rows = _rows()
    rows["available_at"] = rows["ds"]
    origin = _days()[5]
    rows.loc[2, "available_at"] = origin
    data = panel.prepare(rows)
    history, future = data.window(origin, 2, max_history=1)
    assert history.columns.tolist() == ["unique_id", "ds", "y"]
    assert history["unique_id"].tolist() == ["1", "2"]
    assert history["ds"].tolist() == [_days()[1]] * 2
    assert history["y"].tolist() == [7.0, 1.0]
    assert future.columns.tolist() == ["unique_id", "ds"]
    assert future["unique_id"].tolist() == ["1"] * 5 + ["2"] * 5
    assert future["ds"].tolist() == list(_days(7)[2:]) * 2
    after, _ = data.window(data.next_date, 1)
    assert len(after) == 12


def test_known_features_across_bridge_and_unlabeled_periods() -> None:
    """All series stay aligned across a label delay and the end of history."""
    rows = _rows()
    rows["available_at"] = rows["ds"] + pd.Timedelta(1, unit="D")
    rows.loc[[5, 11], "y"] = np.nan
    rows["holiday"] = rows["ds"].dt.day_of_week == 6
    rows["holiday"] = rows["holiday"].astype(int)
    data = panel.prepare(rows, known=("promo", "holiday"))
    history, future = data.window(_days()[4], 2)
    assert history.columns.tolist() == [
        "unique_id",
        "ds",
        "y",
        "promo",
        "holiday",
    ]
    assert history["ds"].tolist() == list(_days()[:3]) * 2
    assert future.columns.tolist() == ["unique_id", "ds", "promo", "holiday"]
    assert future["ds"].tolist() == list(_days()[3:]) * 2
    assert future["promo"].tolist() == [0, 1, 1] * 2
    assert future["unique_id"].tolist() == ["1"] * 3 + ["2"] * 3


@pytest.mark.parametrize("row", [0, 2, 4, 5])
def test_covariates_checked_at_origin(row: int) -> None:
    """Checks late releases in retained history, bridge and scored rows."""
    rows = _rows()
    rows["available_at"] = rows["ds"]
    rows.loc[2, "available_at"] = _days()[4]
    rows.loc[row, "known_at"] = _days()[4].isoformat()
    data = panel.prepare(rows, known=["promo"])
    with pytest.raises(ValueError, match="known_at"):
        data.window(_days()[4], 2)
    if row == 0:
        history, _ = data.window(_days()[4], 2, max_history=1)
        assert history["ds"].tolist() == [_days()[1]] * 2


def test_no_future_target_dependency_or_mutable_aliases() -> None:
    """Changes to held-out labels, inputs and returned rows stay isolated."""
    rows = _rows()
    rows.index = [0] * len(rows)
    rows.attrs["future"] = "do not pass to models"
    frozen = rows.copy()
    data = panel.prepare(rows, known=["promo"])
    pd.testing.assert_frame_equal(rows, frozen)
    origin = _days()[3]
    rows.loc[rows["ds"] >= origin, "y"] = 1234567.0
    changed = panel.prepare(rows, known=["promo"])
    expected = changed.window(origin, 2)
    rows.loc[:, "y"] = 999.0
    released, future = data.window(origin, 2, include_releases=True)
    assert set(released.attrs) == {"forecast_releases", "forecast_known_at"}
    assert max(released.attrs["forecast_releases"]) < origin
    assert not future.attrs
    observations = data.frame
    observations.loc[:, "y"] = 777.0
    for view, baseline in zip(data.window(origin, 2), expected, strict=True):
        pd.testing.assert_frame_equal(view, baseline)
        assert not view.attrs
        view.loc[:, "promo"] = -1.0
    for view, baseline in zip(data.window(origin, 2), expected, strict=True):
        pd.testing.assert_frame_equal(view, baseline)


@pytest.mark.parametrize(
    "text",
    [
        "",
        "ds,ds,y\n2024-01-01,2024-01-02,1\n",
        "ds,y\n2024-01-01\n",
        "ds,y\n2024-01-01,1,extra\n",
        'ds,y\n2024-01-01,"1\n',
    ],
)
def test_malformed_csv(tmp_path: pathlib.Path, text: str) -> None:
    """Rejects ambiguous inputs before pandas can guess an index or ID."""
    source = tmp_path / "invalid.csv"
    source.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError):
        panel.prepare(str(source))


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("ds", None),
        ("ds", pd.NaT),
        ("ds", 20240226),
        ("ds", "today"),
        ("ds", "2024-02-31"),
        ("y", float("inf")),
        ("y", True),
        ("y", 1 + 2j),
        ("y", "missing"),
        ("y", "NaN"),
        ("y", None),
        ("unique_id", ""),
        ("unique_id", " x"),
        ("unique_id", True),
        ("unique_id", None),
        ("available_at", "2024-02-25"),
        ("available_at", ""),
        ("known_at", ""),
        ("promo", None),
        ("promo", "-inf"),
    ],
)
def test_invalid_values(field: str, value: object) -> None:
    """Invalid values cannot turn into timestamps or implicit observations."""
    row = {"ds": "2024-02-26", "y": 2, "promo": 1, "known_at": "2024-02-25"}
    row[field] = value
    with pytest.raises(ValueError, match=field):
        panel.prepare(pd.DataFrame([row]), known=["promo"])


@pytest.mark.parametrize(
    "known", ["promo", None, ["y"], ["bridge"], ["x", "x"], [5]]
)
def test_invalid_known(known: object) -> None:
    """Validates feature names before selecting columns."""
    with pytest.raises(ValueError, match="known"):
        panel.prepare(_rows(), known=known)


@pytest.mark.parametrize("field", ["ds", "y", "known_at", "promo"])
def test_missing_columns(field: str) -> None:
    """Requires both targets and the selected feature's publication clock."""
    with pytest.raises(ValueError, match=field):
        panel.prepare(_rows().drop(columns=field), known=["promo"])


def test_other_column_names() -> None:
    """Names the table's own columns and the tool that renames them."""
    table = _rows().rename(columns={"ds": "Date", "y": "Sold"})
    with pytest.raises(ValueError, match="'Date'.*'Sold'.*forecast.clean_da"):
        panel.prepare(table)


def test_invalid_panels() -> None:
    """Rejects duplicate observations, holes and partial future periods."""
    rows = _rows()
    with pytest.raises(ValueError, match="DataFrame"):
        panel.prepare([])
    with pytest.raises(ValueError, match="Duplicate"):
        panel.prepare(pd.concat([rows, rows.loc[[0]]]))
    with pytest.raises(ValueError, match="dense"):
        panel.prepare(rows.drop(index=0))
    with pytest.raises(ValueError, match="dense"):
        panel.prepare(rows.drop(index=[2, 8]))
    rows.loc[5, "y"] = np.nan
    with pytest.raises(ValueError, match="prefix"):
        panel.prepare(rows)
    rows.loc[[5, 2, 8], "y"] = np.nan
    with pytest.raises(ValueError, match="prefix"):
        panel.prepare(rows)
    rows["unique_id"] = rows["unique_id"].astype(object)
    rows.loc[3, "unique_id"] = "2"
    with pytest.raises(ValueError, match="unique_id"):
        panel.prepare(rows)


@pytest.mark.parametrize("freq", [None, "", "0D", "-1D", "bad", "MS"])
def test_invalid_calendar(freq: object) -> None:
    """Rejects invalid offsets and misaligned period starts."""
    with pytest.raises(ValueError, match="freq"):
        panel.prepare(_rows(), freq=freq)


@pytest.mark.parametrize("size", [0, -1, 1.5, True, np.timedelta64(1, "D")])
def test_invalid_counts(size: object) -> None:
    """History and horizon must count whole positive periods."""
    data = panel.prepare(_rows())
    with pytest.raises(ValueError, match="horizon"):
        data.window(data.next_date, size)
    with pytest.raises(ValueError, match="max_history"):
        data.window(data.next_date, 1, max_history=size)


def test_invalid_origins_and_no_history() -> None:
    """A forecast cannot start arbitrarily or with an unresolved first row."""
    rows = _rows()
    rows["available_at"] = rows["ds"]
    rows.loc[0, "available_at"] = _days()[-1]
    data = panel.prepare(rows)
    for origin in [
        "2024-02-28",
        pd.NaT,
        _days(8)[7],
        _days()[1].replace(hour=1),
    ]:
        with pytest.raises(ValueError, match="origin"):
            data.window(origin, 1)
    for origin in data.dates:
        with pytest.raises(ValueError, match="published history"):
            data.window(origin, 1)


def test_categorical_ids_and_blank_suffix() -> None:
    """Supports categorical string IDs and blank y in a mixed-type column."""
    rows = pd.DataFrame(
        {
            "ds": list(_days(2)) * 2,
            "unique_id": pd.Categorical(["NA", "NA", "001", "001"]),
            "y": [4, "", 5, ""],
        }
    )
    data = panel.prepare(rows)
    assert data.frame["unique_id"].tolist() == ["001", "NA"]
    assert data.frame["y"].tolist() == [5, 4]
    assert data.next_date == _days()[1]


def test_decimal_csv_precision(tmp_path: pathlib.Path) -> None:
    """Reads fixed and exponential notation through the same float parser."""
    source = tmp_path / "decimals.csv"
    source.write_text(
        "ds,y,x,known_at\n"
        "2024-01-01,0.00000000000000001,-0.00000000000000001,2023-12-31\n"
        "2024-01-02,1e-17,5e-324,2023-12-31\n"
        "2024-01-03,9007199254740994,0,2023-12-31\n",
        encoding="utf-8",
    )
    frame = panel.prepare(source, known=["x"]).frame
    assert frame["y"].tolist() == [1e-17, 1e-17, 2**53 + 2]
    assert frame["x"].tolist() == [-1e-17, 5e-324, 0.0]


def test_typed_integers_need_no_look_at_each_zero(monkeypatch) -> None:
    """A flag that is mostly zero costs no Python call per row."""
    seen = []

    def count(*values, **options):
        rows = list(zip(*values, **options))
        seen.extend(rows)
        return rows

    monkeypatch.setattr(_panel_numbers, "zip", count, raising=False)
    rows = pd.DataFrame(
        {"ds": _days(50), "y": 0, "x": 0, "known_at": "2024-01-01"}
    )
    rows.loc[7, "x"] = 2**53
    assert panel.prepare(rows, known=["x"]).frame["x"].sum() == 2**53
    assert seen == [(2**53, 2**53)]


@pytest.mark.parametrize(
    "values",
    [
        [2**53, 2**53 + 1],
        [-(2**53 + 1), 0],
        pd.Series([2**64 - 1, 0], dtype="UInt64"),
        [decimal.Decimal("9007199254740993"), decimal.Decimal(0)],
        ["9007199254740993", "0"],
        ["9.007199254740993e15", "0"],
        ["-1e-324", "0"],
        ["1e-999999999999999999999999999999", "0"],
    ],
)
@pytest.mark.parametrize("field", ["x", "y"])
def test_lossy_numeric_conversion(field: str, values: object) -> None:
    """Rejects merged integers and nonzero inputs that round to zero."""
    rows = pd.DataFrame(
        {"ds": _days(2), "y": 1, "x": 1, "known_at": "2024-01-01"}
    )
    rows[field] = values
    with pytest.raises(ValueError, match=rf"^{field} (loses precision|out)"):
        panel.prepare(rows, known=["x"])


@pytest.mark.parametrize("freq", ["h", "MS", "W-MON"])
def test_random_delays_match_period_scan(freq: str) -> None:
    """Compares shuffled panels with an independent period-by-period scan."""
    random = np.random.default_rng(113)
    periods = 14
    dates = pd.date_range("2024-01-01", periods=periods + 6, freq=freq)
    ids = ["a", "b", "c"]
    rows = []
    releases = []
    for index, day in enumerate(dates[:periods]):
        delays = random.integers(0, 5, size=len(ids))
        releases.append(dates[index + max(delays)])
        for key, delay in zip(ids, delays, strict=True):
            rows.append((key, day, index, dates[index + delay]))
    frame = pd.DataFrame(rows, columns=["unique_id", "ds", "y", "available_at"])
    data = panel.prepare(frame.sample(frac=1, random_state=123), freq=freq)
    for index in range(5, periods + 1):
        origin = dates[index]
        cutoff = next(
            (i for i, release in enumerate(releases) if release >= origin),
            periods,
        )
        history, future = data.window(origin, 3, max_history=4)
        expected = list(range(max(0, cutoff - 4), cutoff))
        for key in ids:
            assert (
                history.loc[history["unique_id"] == key, "y"].tolist()
                == expected
            )
            grid = future.loc[future["unique_id"] == key, "ds"]
            assert grid.tolist() == list(dates[cutoff : index + 3])


@pytest.mark.parametrize("zone", [None, "America/New_York", "Asia/Kathmandu"])
def test_typed_calendar_in_utc(zone: str | None) -> None:
    """UTC hours stay distinct across a repeated local daylight saving hour."""
    utc = pd.date_range(
        "2024-11-03 04:00", periods=5, freq="h", tz="UTC", unit="ns"
    )
    dates = utc.tz_convert(zone).as_unit("us")
    source = pd.DataFrame({"ds": dates, "y": range(5)})
    actual = panel.prepare(source, freq="h").frame["ds"]
    expected = pd.Series(utc.tz_localize(None), name="ds")
    pd.testing.assert_series_equal(actual, expected)
    source.loc[2, "ds"] = pd.NaT
    with pytest.raises(ValueError, match="complete ISO timestamps"):
        panel.prepare(source, freq="h")
