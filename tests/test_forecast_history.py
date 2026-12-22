# SPDX-License-Identifier: SUL-1.0
"""Training panel preparation and release preservation."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast.history import prepare_history


def _data(count=120, freq="D"):
    return pd.DataFrame(
        {
            "ds": pd.date_range("2025-01-01", periods=count, freq=freq),
            "y": np.arange(count, dtype=float),
        }
    )


def test_prepared_data_fits(tmp_path):
    frame = _data()
    path = tmp_path / "train.csv"
    frame.to_csv(path, index=False)
    result = prepare_history(path)
    assert result.freq == "D"
    assert result.data["unique_id"].unique().tolist() == ["series"]
    assert result.data.available_at.iloc[-1] == pd.Timestamp(
        "2025-04-30 23:59:59.999999999"
    )
    model = forecast.Predictor(horizon=2, freq=result.freq).fit(result.data)
    assert len(model.predict()) == 2


def test_selection_report_and_covariate_alignment():
    frame = _data(7)
    raw = pd.concat(
        [
            frame.assign(unique_id=11),
            frame.iloc[1:].assign(unique_id=21),
            frame.iloc[5:].assign(unique_id=12),
            frame.assign(unique_id=13, y=np.nan),
        ]
    )
    raw.loc[raw.unique_id.eq(21) & raw.y.eq(1), "y"] = np.nan
    raw["price"] = raw.unique_id * 100 + raw.y
    raw["known_at"] = raw.ds - pd.Timedelta(days=10)
    source = raw.sample(frac=1, random_state=9)
    original = source.copy()
    ready = prepare_history(source, trim_leading=True, min_history=4)
    pd.testing.assert_frame_equal(source, original)
    assert ready.report.values.tolist() == [
        ["11", 7, 0, 7, 7, "kept"],
        ["12", 2, 0, 2, 0, "too_short"],
        ["13", 7, 7, 0, 0, "empty"],
        ["21", 6, 1, 5, 5, "kept"],
    ]
    data = ready.data
    np.testing.assert_equal(
        data.price.to_numpy(),
        (data.unique_id.astype(int) * 100 + data.y).to_numpy(),
    )
    assert (data.ds - data.known_at == pd.Timedelta(days=10)).all()


def test_aggregate_periods_then_filter_by_size():
    frame = _data(48, "h")
    frame["available_at"] = frame.ds
    frame.loc[0, "available_at"] = pd.Timestamp("2025-01-04")
    source = pd.concat(
        [frame.assign(unique_id="a"), frame.iloc[24:].assign(unique_id="b")]
    )
    daily = prepare_history(source, to="D", method="mean", min_history=2)
    assert daily.freq == "D"
    assert daily.data.y.tolist() == [11.5, 35.5]
    assert daily.data.available_at.tolist() == [
        pd.Timestamp("2025-01-04"),
        pd.Timestamp("2025-01-02 23:00"),
    ]
    assert daily.report.values.tolist() == [
        ["a", 48, 0, 2, 2, "kept"],
        ["b", 24, 0, 1, 0, "too_short"],
    ]


def test_timestamps_normalized_to_utc():
    data = _data(5)
    data["ds"] = data.ds.dt.tz_localize("Asia/Tokyo")
    data["available_at"] = data.ds + pd.Timedelta(hours=1)
    ready = prepare_history(data)
    assert ready.data.ds.iloc[0] == pd.Timestamp("2024-12-31 15:00")
    assert ready.data.available_at.iloc[0] == pd.Timestamp("2024-12-31 16:00")


def test_short_series_needs_explicit_calendar():
    frame = _data(2)
    with pytest.raises(ValueError, match="infer"):
        prepare_history(frame)
    assert len(prepare_history(frame, freq="D").data) == 2


@pytest.mark.parametrize(
    "options",
    [
        {"min_history": 0},
        {"min_history": True},
        {"min_history": 99},
        {"trim_leading": "yes"},
        {"method": "mean"},
        {"to": "D", "method": "median"},
        {"to": "D", "method": []},
        {"freq": "D"},
    ],
)
def test_invalid_options(options):
    with pytest.raises(ValueError):
        prepare_history(_data(24, "h"), **options)


def test_incomplete_bins_and_unsafe_feature_aggregation():
    with pytest.raises(ValueError):
        prepare_history(_data(23, "h"), to="D")
    with pytest.raises(ValueError, match="target-only"):
        prepare_history(_data(24, "h").assign(price=2), to="D")


@pytest.mark.parametrize("row", [1, 5])
def test_no_imputation_or_future(row):
    data = _data(6)
    data.loc[row, "y"] = np.nan
    with pytest.raises(ValueError, match="complete"):
        prepare_history(data, trim_leading=True)


def test_no_silent_selection_or_duplicates():
    data = _data(6)
    with pytest.raises(ValueError, match="complete"):
        prepare_history(data.assign(y=np.nan))
    with pytest.raises(ValueError, match="No series"):
        prepare_history(data.assign(y=np.nan), trim_leading=True)
    with pytest.raises(ValueError, match="Duplicate"):
        prepare_history(pd.concat([data, data.iloc[:1]]))
    with pytest.raises(ValueError):
        prepare_history(
            data.assign(available_at=data.ds - pd.Timedelta(days=1))
        )


def test_check_all_retained_calendars():
    data = _data(6)
    for truncated in (data.iloc[:-1], data.drop(3)):
        source = pd.concat(
            [data.assign(unique_id="x"), truncated.assign(unique_id="y")]
        )
        with pytest.raises(ValueError):
            prepare_history(source)
