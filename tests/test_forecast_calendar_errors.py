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
    assert "forecast.prepare_gaps, which drops the rows before" in message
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


def _twice():
    """One date of the second series appears again with another value."""
    data = _history().assign(available_at=lambda rows: rows.ds)
    again = data.iloc[[70]].assign(
        y=500, available_at=pd.Timestamp("2025-01-20")
    )
    return pd.concat([data, again], ignore_index=True)


@pytest.mark.parametrize(
    "call",
    [
        lambda data: forecast.Predictor(7).fit(data, windows=3),
        lambda data: forecast.StaggeredPredictor(forecast.Predictor(7)).fit(
            data, windows=3
        ),
        lambda data: forecast.fit_regression(data, horizon=7),
        lambda data: forecast.future_frame(data, 7),
        forecast.prepare,
        forecast.time_features,
        lambda data: forecast.auto_forecast(
            data, horizon=7, windows=2, holdout=7
        ),
        lambda data: forecast.fit_static_encoder(data, numeric=["size"]),
        lambda data: forecast.inspect_gaps(data, freq="D"),
        lambda data: forecast.Predictor(7, max_gap=2).fit(data, windows=3),
    ],
)
def test_a_repeated_date_is_not_reported_as_a_gap(call):
    """Adding rows can't fix a table with too many of them."""
    with pytest.raises(ValueError) as error:
        call(_twice())
    message = str(error.value)
    assert "2 rows for west on 2025-01-11" in message
    assert "Keep one row per date" in message
    assert "gap" not in message


@pytest.mark.parametrize(
    "call",
    [
        lambda data: forecast.fit_regression(data, horizon=3),
        lambda data: forecast.Predictor(3).fit(data, windows=2),
        lambda data: forecast.StaggeredPredictor(forecast.Predictor(3)).fit(
            data, windows=2
        ),
    ],
)
def test_late_values_point_to_delayed_forecasts(call):
    """A normal reporting delay has functions of its own."""
    data = _history()
    late = data.assign(available_at=data["ds"] + pd.Timedelta(33, "h"))
    with pytest.raises(ValueError, match="ds <= available_at") as error:
        call(late)
    message = str(error.value)
    assert "east has y for 2025-03-01 00:00:00" in message
    assert "available_at 2025-03-02 09:00:00" in message
    assert "forecast starts at 2025-03-02 00:00:00" in message
    assert "forecast.fit_delayed" in message
    fitted = forecast.fit_delayed(late, origin="2025-03-02", horizon=3)
    assert len(fitted.predict()) == 6
    early = data["ds"].mask(data["ds"] == "2025-01-05", pd.Timestamp(0))
    with pytest.raises(ValueError, match="ds <= available_at") as error:
        call(data.assign(available_at=early))
    assert "east has y for 2025-01-05 00:00:00" in str(error.value)


@pytest.mark.parametrize("name", ["predict", "run", "backtest"])
def test_different_first_dates_name_predictor(name):
    """The advice appears only if other first dates are all that is wrong."""
    dates = pd.date_range("2025-01-01", periods=40)
    whole = pd.DataFrame({"unique_id": "a", "ds": dates, "y": range(40)})
    late = whole.iloc[10:].assign(unique_id="b")
    call = getattr(forecast, name)
    options = {} if name == "predict" else {"windows": 2}
    advice = "forecast.Predictor takes series that start on different dates"

    def refusal(second):
        data = pd.concat([whole, second])
        with pytest.raises(ValueError, match="same dense calendar") as caught:
            call(data, {"n": forecast.model("naive")}, horizon=2, **options)
        return str(caught.value)

    assert advice in refusal(late)
    assert "Predictor" not in refusal(late.drop(index=20))
    data = pd.concat([whole, late])
    taken = forecast.Predictor(2).fit(data).predict()
    assert set(taken["unique_id"]) == {"a", "b"}
