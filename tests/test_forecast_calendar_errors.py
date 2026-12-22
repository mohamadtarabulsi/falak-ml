# SPDX-License-Identifier: SUL-1.0
"""Checks that rejected calendars name the problem and the way forward."""

import pandas as pd
import pytest

from falak_ml import forecast


def _history(freq="D", periods=60):
    """Two complete series on one calendar."""
    dates = pd.date_range("2025-01-01", periods=periods, freq=freq)
    return pd.concat(
        [
            pd.DataFrame(
                {"unique_id": key, "ds": dates, "y": range(len(dates))}
            )
            for key in ("east", "west")
        ],
        ignore_index=True,
    )


def _message(data, windows=3):
    with pytest.raises(ValueError) as error:
        forecast.Predictor(7).fit(data, windows=windows)
    return str(error.value)


@pytest.mark.parametrize("freq", ["h", "15min", "B", "MS"])
def test_suggests_the_calendar_in_the_data(freq):
    """The suggested frequency also has to work when passed back."""
    data = _history(freq)
    message = _message(data)
    assert "for east" in message
    assert f'Pass freq="{freq}"' in message
    fitted = forecast.Predictor(7, freq=freq).fit(data, windows=3)
    assert len(fitted.predict()) == 14


def test_names_the_first_missing_date():
    data = _history().drop(index=[75, 80])
    message = _message(data)
    assert "for west. No row for 2025-01-16" in message
    assert "forecast.prepare_gaps" in message
    gaps = forecast.inspect_gaps(data, freq="D")
    assert gaps["ds"].min() == pd.Timestamp("2025-01-16")


def test_names_the_first_blank_target():
    data = _history().astype({"y": float})
    data.loc[[70, 8], "y"] = None
    message = _message(data)
    assert "east has no y at 2025-01-09" in message
    assert "forecast.prepare_gaps" in message


def test_points_different_end_dates_to_a_staggered_fit():
    data = _history().iloc[:-5]
    message = _message(data)
    assert "west ends at 2025-02-24" in message
    assert "east at 2025-03-01" in message
    fitted = forecast.StaggeredPredictor(forecast.Predictor(7)).fit(
        data, windows=3
    )
    assert len(fitted.predict()) == 14


def test_names_the_shortest_series_and_the_rows_it_needs():
    data = _history()
    # Three windows of seven steps leave one row to train on at 22.
    short = data[(data.unique_id == "east") | (data.ds >= "2025-02-09")]
    message = _message(short)
    assert "west has 21 rows and validation needs 22" in message
