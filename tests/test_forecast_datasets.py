# SPDX-License-Identifier: SUL-1.0
"""Exercises dataset loading with synthetic CSV and archive responses."""

import dataclasses
import hashlib
import io
import urllib.request
import zipfile

import pandas as pd
import pytest

from falak_ml.forecast import datasets, run, seasonal


def _zip(member, csv):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("other.csv", "unrelated,fields\n")
        archive.writestr(member, csv)
    return buffer.getvalue()


def _source(monkeypatch, names, csv, *, periods=2, missing=0):
    """Pins a small fake response and counts downloads across named views."""
    item = datasets.CATALOG[names[0]]
    payload = _zip(item.member, csv) if item.member else csv.encode()
    for name in names:
        record = dataclasses.replace(
            datasets.CATALOG[name],
            periods=periods,
            missing=missing,
            size=len(payload),
            sha256=hashlib.sha256(payload).hexdigest(),
        )
        monkeypatch.setitem(datasets.CATALOG, name, record)
    downloads = []

    def respond(url, timeout):
        assert url == item.url
        assert timeout > 0
        downloads.append(url)
        return io.BytesIO(payload)

    monkeypatch.setattr(urllib.request, "urlopen", respond)
    return downloads


def test_catalog_is_fresh_and_consistent():
    """Verifies discovery, metadata and aligned definitions of shared files."""
    catalog = datasets.list_datasets().set_index("name")
    assert catalog.index.is_unique and catalog.index.is_monotonic_increasing
    assert catalog.sha256.str.fullmatch("[0-9a-f]{64}").all()
    assert catalog.source.str.startswith("https://").all()
    assert catalog.url.str.startswith("https://").all()
    assert catalog.license.str.len().min() > 0
    assert catalog.credit.str.len().min() > 0
    assert (catalog["size"] > 0).all()
    assert (catalog.series * catalog.periods == catalog.rows).all()
    assert catalog.groupby("url").sha256.nunique().max() == 1
    assert catalog.loc["bike_riders", "rows"] == 1462
    assert catalog.loc["house_temperatures", "series"] == 9
    assert catalog.loc["beijing_pm25", "missing"] == 2067
    catalog.loc["nile", "start"] = "1970-01-01"
    fresh = datasets.list_datasets().set_index("name")
    assert fresh.loc["nile", "start"] == "1871-01-01"


@pytest.mark.parametrize(
    "name,year,next_year,first,second",
    [
        ("air_passengers", "1949", "1949.08333333", "1949-01-01", "1949-02-01"),
        (
            "australia_population",
            "1971.25",
            "1971.5",
            "1971-04-01",
            "1971-07-01",
        ),
        ("nile", "1871", "1872", "1871-01-01", "1872-01-01"),
    ],
)
def test_fractional_calendar(monkeypatch, name, year, next_year, first, second):
    """Respects the start phase, even when the first quarter is April."""
    csv = f"time,value\n{year},0.00000000000000001\n{next_year},-2\n"
    _source(monkeypatch, [name], csv)
    panel = datasets.load_dataset(name)
    assert list(panel) == ["unique_id", "ds", "y"]
    assert panel.unique_id.tolist() == [name, name]
    assert panel.ds.tolist() == [pd.Timestamp(first), pd.Timestamp(second)]
    assert panel.y.tolist() == [1e-17, -2.0]


def test_panels_share_archive_without_sharing_mutable_state(
    monkeypatch, tmp_path
):
    """Loads both rider categories from the same bytes as total rentals."""
    csv = (
        "dteday,cnt,casual,registered\n"
        "2011-01-01,6,2,4\n"
        "2011-01-02,10,7,3\n"
    )
    downloads = _source(monkeypatch, ["bike_sharing", "bike_riders"], csv)
    cache = tmp_path / "data"
    totals = datasets.load_dataset("bike_sharing", cache_dir=str(cache))
    totals.loc[0, "y"] = 999.0
    fresh = datasets.load_dataset("bike_sharing", cache_dir=cache)
    panel = datasets.load_dataset("bike_riders", cache_dir=cache, offline=True)
    assert len(downloads) == 1
    assert len(list(cache.iterdir())) == 1
    assert list(cache.glob("*.zip"))
    assert panel.unique_id.tolist() == ["casual"] * 2 + ["registered"] * 2
    assert panel.y.tolist() == [2.0, 7.0, 4.0, 3.0]
    assert panel.groupby("ds").y.sum().tolist() == fresh.y.tolist() == [6, 10]


def test_hourly_gaps_are_preserved(monkeypatch):
    """Keeps missing measurements on the original clock."""
    csv = "year,month,day,hour,pm2.5\n2010,1,1,0,NA\n2010,1,1,1,0\n"
    _source(monkeypatch, ["beijing_pm25"], csv, missing=1)
    panel = datasets.load_dataset("beijing_pm25")
    assert panel.ds.tolist() == list(pd.date_range("2010", periods=2, freq="h"))
    assert pd.isna(panel.y.iloc[0])
    assert panel.y.iloc[1] == 0.0


def test_ten_minute_panel_runs_end_to_end(monkeypatch):
    """Uses the catalog cadence directly in a real forecast."""
    dates = pd.date_range("2016-01-11 17:00", periods=18, freq="10min")
    csv = "date,Appliances\n" + "".join(
        f"{date},{i}\n" for i, date in enumerate(dates)
    )
    _source(monkeypatch, ["appliances"], csv, periods=len(dates))
    panel = datasets.load_dataset("appliances")
    freq = datasets.list_datasets().set_index("name").at["appliances", "freq"]
    result = run(
        panel,
        {"repeat": seasonal(2)},
        freq=freq,
        horizon=2,
        windows=3,
        ensemble=False,
    )
    future = result.future[result.future.model == "repeat"]
    assert future.ds.tolist() == list(
        pd.date_range("2016-01-11 20:00", periods=2, freq="10min")
    )
    assert future.prediction.tolist() == [16.0, 17.0]


@pytest.mark.parametrize(
    "name", ["../nile", "https://example.org/file", "", [], None]
)
def test_arbitrary_sources_are_rejected(name):
    with pytest.raises(ValueError, match="Unknown dataset"):
        datasets.load_dataset(name)


def test_offline_options(tmp_path):
    with pytest.raises(ValueError, match="boolean"):
        datasets.load_dataset("nile", offline="false")
    with pytest.raises(ValueError, match="requires cache_dir"):
        datasets.load_dataset("nile", offline=True)
    with pytest.raises(FileNotFoundError):
        datasets.load_dataset("nile", cache_dir=tmp_path, offline=True)


@pytest.mark.parametrize("corrupt", [b"too short", b"X" * 33, b"x" * 100])
def test_corrupt_download_is_not_cached(monkeypatch, tmp_path, corrupt):
    """Refuses both changed content and incorrect payload lengths."""
    _source(monkeypatch, ["nile"], "time,value\n1871,10000\n1872,20000\n")
    monkeypatch.setattr(
        urllib.request, "urlopen", lambda *a, **kw: io.BytesIO(corrupt)
    )
    with pytest.raises(ValueError, match="SHA-256"):
        datasets.load_dataset("nile", cache_dir=tmp_path)
    assert not list(tmp_path.iterdir())


def test_corrupt_cache_fails_without_implicit_redownload(monkeypatch, tmp_path):
    csv = "time,value\n1871,4\n1872,8\n"
    downloads = _source(monkeypatch, ["nile"], csv)
    datasets.load_dataset("nile", cache_dir=tmp_path)
    file = next(tmp_path.glob("*.csv"))
    file.write_bytes(csv.replace("1872,8", "1872,9").encode())
    for offline in [True, False]:
        with pytest.raises(ValueError, match="SHA-256"):
            datasets.load_dataset("nile", cache_dir=tmp_path, offline=offline)
    assert len(downloads) == 1


@pytest.mark.parametrize(
    "rows,error",
    [
        ("1871,1", "periods"),
        ("1871,3\n1871,5", "calendar"),
        ("1871,2\n1872.1,4", "calendar"),
        ("1871,3\n1872,NA", "target"),
        ("1871,inf\n1872,0", "target"),
    ],
)
def test_unexpected_source_data(monkeypatch, tmp_path, rows, error):
    _source(monkeypatch, ["nile"], "time,value\n" + rows)
    with pytest.raises(ValueError, match=error):
        datasets.load_dataset("nile", cache_dir=tmp_path)
    assert not list(tmp_path.iterdir())


def test_decompression_limit(monkeypatch):
    _source(monkeypatch, ["appliances"], " " * (16 * 1024 * 1024 + 1))
    with pytest.raises(ValueError, match="extraction limit"):
        datasets.load_dataset("appliances")


def test_large_panels_have_independent_calendars():
    catalog = datasets.list_datasets().set_index("name")
    assert catalog.loc["traffic", "series"] == 862
    assert catalog.loc["electricity", "rows"] == 51894720
    assert catalog.loc["weather", "missing_dates"] == 9
    assert catalog.loc["ilinet", "missing_dates"] == 4
    assert catalog.loc["energy", "series"] == 28


def test_electricity_decimal_and_interior_zeros(monkeypatch, tmp_path):
    csv = (
        '"";"MT_001";"MT_002";"MT_003"\n'
        '"2011-01-01 00:15:00";0;2,5;0\n'
        '"2011-01-01 00:30:00";1,5;0;0\n'
        '"2011-01-01 00:45:00";0;3;0\n'
        '"2011-01-01 01:00:00";0;0;0\n'
    )
    downloads = _source(monkeypatch, ["electricity"], csv, periods=4)
    targets = ["MT_002", "MT_001"]
    raw = datasets.load_dataset(
        "electricity", targets=targets, cache_dir=tmp_path
    )
    assert raw.y.tolist() == [2.5, 0, 3, 0, 0, 1.5, 0, 0]
    trimmed = datasets.load_dataset(
        "electricity",
        targets=targets,
        cache_dir=tmp_path,
        offline=True,
        active_only=True,
    )
    assert trimmed.y.tolist() == [2.5, 0, 3, 1.5]
    assert trimmed.unique_id.tolist() == ["MT_002"] * 3 + ["MT_001"]
    assert trimmed.ds.iat[-1] == pd.Timestamp("2011-01-01 00:30")
    with pytest.raises(ValueError, match="MT_003"):
        datasets.load_dataset(
            "electricity",
            targets=["MT_003"],
            cache_dir=tmp_path,
            active_only=True,
        )
    assert len(downloads) == 1


def test_keep_absent_source_dates_and_original_units(monkeypatch):
    csv = "Date Time,T (degC)\n01.01.2020 00:10:00,5\n01.01.2020 01:50:00,-1\n"
    _source(monkeypatch, ["weather"], csv, periods=11, missing=189)
    data = datasets.load_dataset("weather", targets=["T (degC)"])
    assert data.ds.tolist() == list(
        pd.date_range("2020-01-01 00:10", periods=11, freq="10min")
    )
    assert data.y.isna().sum() == 9
    assert data.y.dropna().tolist() == [5, -1]
    assert data.unique_id.unique().tolist() == ["T (degC)"]


@pytest.mark.parametrize("end", ["00:10:00", "00:19:00", "02:00:00"])
def test_reject_unexpected_dates_in_incomplete_calendars(monkeypatch, end):
    csv = f"Date Time,T (degC)\n01.01.2020 00:10:00,5\n01.01.2020 {end},-1\n"
    _source(monkeypatch, ["weather"], csv, periods=11)
    with pytest.raises(ValueError, match="calendar"):
        datasets.load_dataset("weather", targets=["T (degC)"])


@pytest.mark.parametrize(
    "targets", ["0", [], ["0", "0"], ["0", 1], ["862"], {"0"}]
)
def test_target_validation_before_download(targets, tmp_path):
    with pytest.raises(ValueError, match="targets"):
        datasets.load_dataset(
            "traffic", cache_dir=tmp_path, offline=True, targets=targets
        )


@pytest.mark.parametrize("option", [True, 1, "yes"])
def test_active_range_options_only_for_electricity(option):
    with pytest.raises(ValueError, match="active_only"):
        datasets.load_dataset("weather", active_only=option)


def test_select_single_signal_from_existing_archive(monkeypatch):
    csv = "dteday,casual,registered,cnt\n2011-01-01,1,2,3\n2011-01-02,3,4,7\n"
    _source(monkeypatch, ["bike_riders", "bike_sharing"], csv)
    first = datasets.load_dataset("bike_riders", targets=("registered",))
    assert first.y.tolist() == [2, 4]
    assert first.unique_id.tolist() == ["registered", "registered"]
    totals = datasets.load_dataset("bike_sharing", targets=("cnt",))
    assert totals.unique_id.tolist() == ["bike_sharing", "bike_sharing"]


@pytest.mark.parametrize(
    "name,first,second",
    [
        ("heart_rate", "1970-01-01", "1970-01-01 00:00:00.500"),
        ("gas_rate_co2", "1970-01-01", "1970-01-01 00:00:09"),
        ("exchange_rate", "1970-01-01", "1970-01-02"),
        ("australian_tourism", "1998-01-01", "1998-04-01"),
        ("taylor", "2000-06-05", "2000-06-05 00:30:00"),
    ],
)
def test_implicit_calendar_respects_series_units(
    monkeypatch, name, first, second
):
    item = datasets.CATALOG[name]
    assert (item.calendar == "relative") == first.startswith("1970")
    assert (item.calendar == "documented") == (not first.startswith("1970"))
    col = item.targets[-1]
    _source(monkeypatch, [name], f"unused,{col}\n0,1\n0,2\n")
    frame = datasets.load_dataset(name, targets=[col])
    assert frame.ds.tolist() == [pd.Timestamp(first), pd.Timestamp(second)]
    assert frame.y.tolist() == [1, 2]


def test_reverse_delivery_keeps_dates_and_values_paired(monkeypatch):
    gas = "Week,Gasoline\n02/15/1991,12\n02/8/1991,32\n"
    _source(monkeypatch, ["us_gasoline"], gas)
    frame = datasets.load_dataset("us_gasoline")
    assert frame.ds.tolist() == list(
        pd.date_range("1991-02-08", periods=2, freq="W-FRI")
    )
    assert frame.y.tolist() == [32, 12]


def test_classic_series_retain_gaps(monkeypatch):
    name = "monthly_milk_incomplete"
    csv = "Month,Pounds per cow\n1962-01,589\n1962-03,609\n"
    _source(monkeypatch, [name], csv, periods=3, missing=1)
    record = dataclasses.replace(datasets.CATALOG[name], missing_dates=1)
    monkeypatch.setitem(datasets.CATALOG, name, record)
    milk = datasets.load_dataset(name)
    assert milk.ds.tolist() == list(
        pd.date_range("1962-01-01", periods=3, freq="MS")
    )
    assert milk.y.isna().tolist() == [False, True, False]
    assert milk.y.dropna().tolist() == [589, 609]
