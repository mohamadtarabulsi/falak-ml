# SPDX-License-Identifier: SUL-1.0
"""Checks daily forecasts against calendar dates and publication cutoffs."""

from collections import abc
import csv
import datetime
import decimal
import io
import math

import numpy as np
import pytest

from falak_ml import forecasting
from falak_ml import training
from falak_ml.cv import lookahead


def _day(index: int) -> datetime.date:
    """Returns a calendar date in January 2024."""
    return datetime.date(2024, 1, index)


def _midnight(index: int) -> datetime.datetime:
    """Returns a January decision time."""
    return datetime.datetime(2024, 1, index, tzinfo=datetime.UTC)


def _rows(size: int) -> list[dict[str, object]]:
    """Makes daily targets equal to the day of the month."""
    return [{"ds": _day(i), "y": i} for i in range(1, size + 1)]


def test_daily_csv_defaults() -> None:
    """The first weekly lag is available on Monday the eighth."""
    source = io.StringIO(
        "ds,y\n"
        + "".join(f"2024-01-{i:02d},{i}\n" for i in reversed(range(1, 10)))
    )
    result = forecasting.daily_series(csv.DictReader(source))
    data = result.data
    assert result.horizon == 1
    assert result.series_ids == ("series", "series")
    assert result.target_dates == (_day(8), _day(9))
    assert data.target == "y"
    assert data.features == ("lag_1", "lag_7", "weekday_sin", "weekday_cos")
    assert data.decision_times == (_midnight(8), _midnight(9))
    tick = datetime.timedelta(microseconds=1)
    assert data.available_at == (_midnight(8) - tick, _midnight(9) - tick)
    assert data.label_ends == (_midnight(9) - tick, _midnight(10) - tick)
    np.testing.assert_allclose(
        data.x,
        [[7, 1, 0, 1], [8, 2, math.sin(math.tau / 7), math.cos(math.tau / 7)]],
    )
    np.testing.assert_array_equal(data.y, [8, 9])


def test_seven_day_horizon_across_leap_day() -> None:
    """Lags count back from the decision, weekdays describe the target."""
    start = datetime.date(2024, 2, 20)
    rows = [
        {"ds": start + datetime.timedelta(days=i), "y": decimal.Decimal(i)}
        for i in range(14)
    ]
    rows[-1]["available_at"] = "2024-03-05T02:30:00+02:30"
    result = forecasting.daily_series(
        reversed(rows), lags=[7, np.int64(1)], horizon=np.int32(7)
    )
    data = result.data
    assert result.horizon == 7
    assert data.decision_times == (
        datetime.datetime(2024, 2, 27, tzinfo=datetime.UTC),
    )
    assert result.target_dates == (datetime.date(2024, 3, 4),)
    assert data.label_ends == (
        datetime.datetime(2024, 3, 5, tzinfo=datetime.UTC),
    )
    assert data.features[:2] == ("lag_7", "lag_1")
    np.testing.assert_array_equal(data.x, [[0, 6, 0, 1]])
    np.testing.assert_array_equal(data.y, [13])


@pytest.mark.parametrize("keys", [("AA", "Z"), (np.int64(2), 10)])
def test_unbalanced_panel_isolates_histories(
    keys: tuple[str | int, str | int],
) -> None:
    """Different series may start and end on different days."""
    left, right = keys
    rows = [
        {"ds": _day(i), "y": i * 10, "unique_id": right} for i in [4, 1, 3, 2]
    ] + [{"ds": _day(i), "y": i, "unique_id": left} for i in [5, 3, 2, 4]]
    result = forecasting.daily_series(rows, lags=[1, 2])
    assert result.series_ids == (right, left, right, left)
    assert result.target_dates == (_day(3), _day(4), _day(4), _day(5))
    assert result.data.decision_times == (
        _midnight(3),
        _midnight(4),
        _midnight(4),
        _midnight(5),
    )
    np.testing.assert_array_equal(
        result.data.x[:, :2], [[20, 10], [3, 2], [30, 20], [4, 3]]
    )
    np.testing.assert_array_equal(result.data.y, [30, 4, 40, 5])


def test_availability_uses_latest_selected_publication() -> None:
    """An older lag can arrive last and unselected lags do not count."""
    rows = _rows(5)
    late = _midnight(4) + datetime.timedelta(hours=22)
    rows[0]["available_at"] = late
    rows[3]["available_at"] = _midnight(7)
    rows[4]["available_at"] = _midnight(6)
    data = forecasting.daily_series(rows, lags=(2, 4)).data
    assert data.available_at == (late,)
    assert data.label_ends == (_midnight(6),)
    np.testing.assert_array_equal(data.x[:, :2], [[3, 1]])


@pytest.mark.parametrize(
    "publication", [_midnight(8), "2024-01-07T23:30-01:00", _midnight(9)]
)
def test_rejects_late_lags_even_in_long_horizon(
    publication: datetime.datetime | str,
) -> None:
    """Availability must precede the decision, even for a later target."""
    rows = _rows(15)
    rows[0]["available_at"] = publication
    with pytest.raises(lookahead.LookaheadError, match="lag_7.*2024-01-08"):
        forecasting.daily_series(rows, horizon=7)


def test_future_revisions_cannot_change_past_features() -> None:
    """The changed value enters the matrix only after publication."""
    rows = _rows(22)
    before = forecasting.daily_series(rows, horizon=3).data
    rows[12]["y"] = np.float64(-123.5)
    after = forecasting.daily_series(rows, horizon=3).data
    # January 13 is the target on January 11 and first used on January 14.
    np.testing.assert_array_equal(before.x[:6], after.x[:6])
    assert after.decision_times[3] == _midnight(11)
    assert after.y[3] == -123.5
    assert after.decision_times[6] == _midnight(14)
    assert after.x[6, 0] == after.x[-1, 1] == -123.5


def test_training_purges_unresolved_labels_across_the_panel() -> None:
    """The first fit uses only labels observed before its first test day."""
    rows = [
        {"ds": _day(i), "y": i * i + offset, "unique_id": offset}
        for i in range(1, 31)
        for offset in [20, 0]
    ]
    result = forecasting.daily_series(rows, lags=[1], horizon=3)
    evaluation = training.evaluate(
        result.data, task="regression", train_days=10, test_days=5
    )
    # Decisions start Jan 2. Jan 12 is the first test, so only targets for
    # Jan 4 through Jan 11 have resolved. Each day contributes two values.
    expected = np.median([i * i + k for i in range(4, 12) for k in (0, 20)])
    first, second = evaluation.predictions[:2]
    assert first.decision_time == second.decision_time == _midnight(12)
    assert (first.row, second.row) == (20, 21)
    assert first.reference == second.reference == expected
    assert (first.actual, second.actual) == (14 * 14, 14 * 14 + 20)
    assert math.isfinite(evaluation.score)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"ds": "2024-01-32"}, "ds"),
        ({"ds": "2024-W01-1"}, "ds"),
        ({"ds": "20240101"}, "ds"),
        ({"ds": _midnight(1)}, "ds"),
        ({"ds": None}, "ds"),
        ({"y": 2**53 + 1}, "Invalid y"),
        ({"y": True}, "Invalid y"),
        ({"y": "nan"}, "Invalid y"),
        ({"y": float("inf")}, "numeric y"),
        ({"y": np.nan}, "numeric y"),
        ({"y": None}, "numeric y"),
        ({"y": 1j}, "numeric y"),
        ({"unique_id": ""}, "unique_id"),
        ({"unique_id": "  "}, "unique_id"),
        ({"unique_id": "asset "}, "unique_id"),
        ({"unique_id": 0.5}, "unique_id"),
        ({"unique_id": True}, "unique_id"),
        ({"unique_id": np.timedelta64(1, "D")}, "unique_id"),
        ({"unique_id": None}, "unique_id"),
        ({"unique_id": "series"}, "inconsistent unique_id"),
        ({"available_at": None}, "available_at"),
        ({"available_at": ""}, "available_at"),
        ({"available_at": "2024-01-01T12:00"}, "available_at"),
        ({"available_at": datetime.datetime(2024, 1, 1)}, "available_at"),
        ({"available_at": "2024-01-01T01:00+02:00"}, "precedes"),
        ({"forecast": 1}, "unexpected"),
    ],
)
def test_invalid_cell(change: dict[str, object], message: str) -> None:
    """Reject ambiguous rows even when they only provide lag history."""
    rows = _rows(8)
    rows[0].update(change)
    with pytest.raises(ValueError, match=message):
        forecasting.daily_series(rows)


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        ({}, "iterable"),
        ([], "at least one"),
        (["bad"], "mapping"),
        ([{"ds": _day(1)}], r"ds and y, not \['ds'\]"),
        ([{"y": 0}], r"ds and y, not \['y'\]"),
        ([{"Date": _day(1), "Sold": 0}], r"not \['Date', 'Sold'\]\. Rename"),
        ([{**_rows(1)[0], "Store": 1, "Note": ""}], "column Note, Store. Keep"),
        ([{**_rows(1)[0], None: ["5"]}], "column without a name. Keep"),
        (_rows(8) + _rows(1), "Duplicate"),
        (_rows(9)[:2] + _rows(9)[3:], "Gap"),
        (_rows(7), "Insufficient"),
        (
            [{"unique_id": 1, **r} for r in _rows(8)]
            + [{"unique_id": "1", **r} for r in _rows(8)],
            "inconsistent",
        ),
        (
            [{"unique_id": 1, **r} for r in _rows(8)]
            + [{"unique_id": 2, **r} for r in _rows(7)],
            "Insufficient",
        ),
    ],
)
def test_invalid_panel(
    rows: abc.Iterable[abc.Mapping[str, object]], message: str
) -> None:
    """Every series must be complete, identifiable and long enough."""
    with pytest.raises(ValueError, match=message):
        forecasting.daily_series(rows)


@pytest.mark.parametrize(
    "lags", [None, [], [1, 1], [1, -1], [0], [True], [1.0], [2.5], {1}, "7"]
)
def test_invalid_lags(lags: abc.Sequence[int]) -> None:
    """The feature order must be unambiguous and strictly historical."""
    with pytest.raises(ValueError, match="lag"):
        forecasting.daily_series(_rows(8), lags=lags)


@pytest.mark.parametrize(
    "horizon", [None, 0, -1, 2.5, False, "7", np.timedelta64(1, "ns")]
)
def test_invalid_horizon(horizon: int) -> None:
    """A forecast must predict a positive count of calendar days ahead."""
    with pytest.raises(ValueError, match="horizon"):
        forecasting.daily_series(_rows(8), horizon=horizon)


def test_ewm_uses_decision_lags_and_complete_history() -> None:
    """The longest transform sets the first decision, not the target date."""
    result = forecasting.daily_series(
        reversed(_rows(8)), lags=[2], horizon=2, ewm={3: 0.5, 1: 0.25}
    )
    data = result.data
    assert result.target_dates == tuple(_day(i) for i in range(5, 9))
    assert data.features == (
        "lag_2",
        "ewm_lag_3_alpha_0.5",
        "ewm_lag_1_alpha_0.25",
        "weekday_sin",
        "weekday_cos",
    )
    np.testing.assert_array_equal(
        data.x[:, :3],
        [
            [2, 1, 1.6875],
            [3, 1.5, 2.265625],
            [4, 2.25, 2.94921875],
            [5, 3.125, 3.7119140625],
        ],
    )
    np.testing.assert_array_equal(data.y, [5, 6, 7, 8])
    assert data.available_at == tuple(
        _midnight(i) - datetime.timedelta(microseconds=1) for i in range(4, 8)
    )


def test_ewm_separates_series_with_staggered_starts() -> None:
    """Each series has a separate seed and consumes only its own past."""
    rows = [dict(r, unique_id="a") for r in _rows(5)] + [
        {"ds": _day(i), "y": 100 * i, "unique_id": "b"} for i in range(2, 7)
    ]
    result = forecasting.daily_series(reversed(rows), lags=[1], ewm={1: 0.5})
    assert result.series_ids == ("a", "a", "b", "a", "b", "a", "b", "b")
    np.testing.assert_array_equal(
        result.data.x[:, 1], [1, 1.5, 200, 2.25, 250, 3.125, 325, 412.5]
    )


def test_ewm_checks_publication_of_every_contributor() -> None:
    """An old observation can arrive later than all the selected raw lags."""
    rows = _rows(5)
    rows[1]["available_at"] = _midnight(4)
    with pytest.raises(lookahead.LookaheadError, match="ewm_lag_1"):
        forecasting.daily_series(rows, lags=[3], ewm={1: 0.5})
    # With unit weight there is no dependence on the late second row.
    data = forecasting.daily_series(rows, lags=[3], ewm={1: 1}).data
    np.testing.assert_array_equal(data.x[:, 1], [3, 4])
    assert data.available_at[0] == _midnight(4) - datetime.timedelta(
        microseconds=1
    )


def test_ewm_retains_latest_publication_in_warmup() -> None:
    """The publication of an older value can determine row availability."""
    rows = _rows(5)
    delayed = _midnight(4) + datetime.timedelta(hours=10)
    rows[1]["available_at"] = delayed
    data = forecasting.daily_series(rows, lags=[4], ewm={2: 0.5}).data
    assert data.available_at == (delayed,)
    np.testing.assert_array_equal(data.x[:, :2], [[1, 2.25]])


def test_ewm_never_consumes_an_unavailable_update() -> None:
    """Check each update in addition to the observations used for seeding."""
    rows = _rows(6)
    rows[3]["available_at"] = _midnight(5)
    with pytest.raises(lookahead.LookaheadError, match="2024-01-05"):
        forecasting.daily_series(rows, lags=[3], ewm={1: 0.2})


def test_ewm_requires_sufficient_history() -> None:
    """A long smoothing lag can exceed the available rows."""
    with pytest.raises(ValueError, match="Insufficient"):
        forecasting.daily_series(_rows(8), ewm={8: 0.25})


@pytest.mark.parametrize(
    "ewm",
    [
        [(2, 0.5)],
        {0: 0.5},
        {-1: 0.5},
        {1.5: 0.5},
        {True: 0.5},
        {1: True},
        {1: "0.5"},
        {1: 0},
        {1: -0.5},
        {1: 1.01},
        {1: np.nan},
        {1: np.inf},
    ],
)
def test_invalid_ewm(ewm: abc.Mapping[int, float]) -> None:
    """Only historical lags and finite positive weights up to one are valid."""
    with pytest.raises(ValueError, match="ewm"):
        forecasting.daily_series(_rows(8), ewm=ewm)
