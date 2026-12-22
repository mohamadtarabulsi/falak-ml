# SPDX-License-Identifier: SUL-1.0
"""Features that use later data are found, and safe ones are not."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast import lag_transforms as lt


def _panel(days=90, stores=("a", "b")):
    rng = np.random.default_rng(4)
    dates = pd.date_range("2025-01-01", periods=days)
    return pd.concat(
        pd.DataFrame(
            {
                "unique_id": store,
                "ds": dates,
                "y": rng.poisson(20, days),
                "price": rng.uniform(1, 3, days),
                "promo": rng.random(days) < 0.3,
                "mood": rng.choice(["calm", "busy", None], days),
                "region": "north" if store == "a" else "south",
                "known_at": dates - pd.Timedelta(30, "D"),
            }
        )
        for store in stores
    )


def _each(column, change):
    """Applies a change to one column within each series."""
    return lambda frame: (
        frame.groupby("unique_id")[column].transform(change).rename("made")
    )


@pytest.mark.parametrize(
    "function,ahead",
    [
        (_each("y", lambda y: y.shift(-1)), 1),
        (_each("y", lambda y: y.shift(-7)), 7),
        (_each("y", lambda y: y.rolling(5, center=True).mean()), 2),
        (_each("y", lambda y: y.rolling(3).mean()), 0),
        (_each("y", lambda y: y / 10), 0),
        (_each("price", lambda price: price.shift(-2)), 2),
        (_each("promo", lambda promo: promo.shift(-3)), 3),
        (_each("mood", lambda mood: mood.shift(-1)), 1),
        # The mean of the whole history reaches back to the first date. The
        # last cutoff is row 84 of 90.
        (_each("price", lambda price: price - price.mean()), 85),
        (_each("y", lambda y: y.shift().fillna(y.max())), 85),
    ],
)
def test_finds_how_far_a_feature_looks_ahead(function, ahead):
    found = forecast.check_features(function, _panel())
    assert found["feature"].tolist() == ["made"]
    assert found["periods_ahead"].tolist() == [ahead]
    assert found["rows"].iat[0] >= 1


def test_names_an_affected_row_of_the_series_that_leaks():
    def build(frame):
        later = frame.groupby("unique_id")["y"].shift(-1)
        lag = frame.groupby("unique_id")["y"].shift(1)
        mixed = lag.where(frame["unique_id"] == "a", later)
        return frame[["unique_id", "ds"]].assign(lag=lag, mixed=mixed)

    data = _panel()
    # Neither the order of the rows nor of the result matters.
    found = forecast.check_features(
        lambda frame: build(frame.sort_values(["unique_id", "ds"])).sample(
            frac=1, random_state=1
        ),
        data.sample(frac=1, random_state=2),
    )
    assert found["feature"].tolist() == ["mixed"]
    assert found["unique_id"].tolist() == ["b"]
    # Five cutoffs each move the row on their own date and the one before.
    dates = data["ds"].drop_duplicates().sort_values().tolist()
    cuts = [int(share * 89) for share in (0.4, 0.53, 0.67, 0.81, 0.95)]
    near = {dates[cut - back] for cut in cuts for back in (0, 1)}
    assert found["rows"].iat[0] == len(near) == 10
    assert found["ds"].iat[0] in near


def test_known_inputs_may_look_ahead():
    def build(frame):
        return _each("price", lambda price: price.shift(-1))(frame)

    assert forecast.check_features(build, _panel(), known=["price"]).empty
    assert len(forecast.check_features(build, _panel())) == 1


@pytest.mark.parametrize(
    "function",
    [
        lambda frame: forecast.lag_features(
            frame[["unique_id", "ds", "y"]],
            rolling=(7, 14),
            expanding=True,
            ewm=0.3,
            seasonal=((7, 3),),
            quantiles=(0.5,),
        ),
        lambda frame: forecast.lag_features(
            frame[["unique_id", "ds", "y"]],
            lags=(),
            lag_transforms={1: [lt.RollingMean(7), lt.ExpandingStd()]},
        ),
        lambda frame: forecast.grouped_lag_features(
            frame[["unique_id", "ds", "y", "region"]],
            groupby=["region"],
            time_agg="sum",
            lag_transforms={1: [lt.RollingMean(7)], 7: [lt.Lag(1)]},
        ),
        lambda frame: forecast.lookup_lag_features(
            frame[["unique_id", "ds", "y", "known_at"]].assign(
                day=frame["ds"].dt.day_of_week
            ),
            by=["day"],
            lags=(1, 2),
        ),
        lambda frame: forecast.time_features(
            frame[["unique_id", "ds", "y"]], features=["weekday", "month"]
        ).frame,
        # The day before an event is known once the schedule is published.
        lambda frame: forecast.event_features(
            frame[["unique_id", "ds", "y"]],
            {"sale": ["2025-02-03", "2025-02-20"]},
            known_at="2024-12-01",
            offsets=(-1, 0),
        ).frame,
        lambda frame: forecast.transform_exog(
            frame[["unique_id", "ds", "price"]], rolling=(7,), expanding=True
        ),
        _each("y", lambda y: y.shift(1).rolling(7).mean()),
        _each("y", lambda y: y.shift(1).ewm(alpha=0.2).mean()),
        _each("price", lambda price: price.rolling(7).std()),
        _each("mood", lambda mood: mood.ffill()),
        # The later values cancel out, except for rounding.
        _each("price", lambda price: price.sum() - price[::-1].cumsum()),
    ],
)
def test_no_alarm_for_features_of_the_past(function):
    # Large negative values would show rounding as a moved row.
    data = _panel(60).assign(y=lambda frame: frame["y"] - 1e6)
    found = forecast.check_features(function, data)
    assert found.empty, found


def test_accepts_plain_tables_and_never_changes_them():
    data = _panel(40, ("a",)).drop(columns="unique_id")
    before = data.copy()

    def build(frame):
        frame["y"] = frame["y"].shift(-1)
        return frame[["y"]].to_numpy()

    found = forecast.check_features(build, data)
    assert found["feature"].tolist() == ["feature_0"]
    pd.testing.assert_frame_equal(data, before)
    steps = data.assign(ds=np.arange(40))
    shifted = forecast.check_features(lambda f: f["price"].shift(-1), steps)
    assert shifted["periods_ahead"].tolist() == [1]
    # An input that is replaced may use its own date, not a later one.
    assert forecast.check_features(lambda f: f["y"].clip(5), data).empty


def test_says_what_to_do_about_wrong_input():
    data = _panel(40)
    generator = np.random.default_rng()
    cases = [
        (lambda f: f["y"], data.drop(columns="ds"), "Add a ds column"),
        (lambda f: f["y"], data[data["ds"] < "2025-01-10"], "at least 10"),
        (lambda f: f["y"], pd.concat([data, data]), "one row per date"),
        (
            lambda f: pd.Series(generator.random(len(f)), name="noise"),
            data,
            "random seed",
        ),
        (lambda f: f["y"].set_axis(range(100, 180)), data, "keep the index"),
        (
            lambda f: pd.concat([f, f]),
            data,
            "a series and date twice",
        ),
    ]
    for function, table, message in cases:
        with pytest.raises(ValueError, match=message):
            forecast.check_features(function, table)
    with pytest.raises(TypeError, match="DataFrame or a column"):
        forecast.check_features(lambda f: 3, data)
    with pytest.raises(ValueError, match="known must list"):
        forecast.check_features(lambda f: f["y"], data, known="price")
