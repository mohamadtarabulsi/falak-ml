# SPDX-License-Identifier: SUL-1.0
"""Checks trailing features and their publication times."""

import pytest

from falak_ml import dataset
from falak_ml import features
from falak_ml.cv import lookahead
from tests import feature_data


@pytest.fixture(name="source")
def source_csv(tmp_path):
    """Returns a series whose earliest observation was published last."""
    path = tmp_path / "input.csv"
    feature_data.write(
        path,
        [
            ("09:00Z", "09:55+01:00", "A", 1),
            ("10:00Z", "07:15Z", "A", 3),
            ("11:00Z", "07:30Z", "A", 6),
        ],
    )
    return path


def test_trailing_window_updates_availability(source, tmp_path):
    """An older row can determine availability until it leaves the window."""
    output = tmp_path / "out.csv"
    count = features.add_rolling_feature(
        source,
        output,
        column="signal",
        name="change",
        window=2,
        transform=lambda values: values[1] - values[0],
    )
    assert count == 2
    rows = feature_data.read(output)
    original = feature_data.read(source)
    assert list(rows[0]) == [*original[0], "change"]
    assert rows == [
        dict(
            original[1], available_at="2025-02-01T08:55:00+00:00", change="2.0"
        ),
        dict(
            original[2], available_at="2025-02-01T07:30:00+00:00", change="3.0"
        ),
    ]


def test_interleaved_series_have_independent_history(tmp_path):
    """Ties across groups share neither values nor availability times."""
    path = tmp_path / "input.csv"
    output = tmp_path / "out.csv"
    feature_data.write(
        path,
        [
            ("09:00Z", "08:55Z", "A", 1),
            ("09:00Z", "08:00Z", "B", 30),
            ("10:00Z", "07:00Z", "B", 40),
            ("10:00Z", "09:30Z", "A", 2),
            ("10:00Z", "09:40Z", "C", 90),
        ],
    )
    features.add_rolling_feature(
        path,
        output,
        column="signal",
        name="total",
        window=2,
        transform=sum,
        group_by="series",
    )
    rows = feature_data.read(output)
    assert [(row["series"], float(row["total"])) for row in rows] == [
        ("B", 70),
        ("A", 3),
    ]
    assert [row["available_at"] for row in rows] == [
        "2025-02-01T08:00:00+00:00",
        "2025-02-01T09:30:00+00:00",
    ]


def test_future_values_cannot_change_earlier_features(source, tmp_path):
    """A change in the last observation leaves the preceding output intact."""
    first = tmp_path / "first.csv"
    second = tmp_path / "second.csv"
    options = dict(column="signal", name="total", window=2, transform=sum)
    features.add_rolling_feature(source, first, **options)
    with source.open("a", encoding="utf-8") as stream:
        stream.write("2025-02-01T12:00Z,2025-02-01T11:59Z,A,1e9,late\n")
    features.add_rolling_feature(source, second, **options)
    assert feature_data.read(first) == feature_data.read(second)[:-1]


@pytest.mark.parametrize("last", ["10:00+01:00", "08:59Z"])
def test_decisions_strictly_increase_per_series(tmp_path, last):
    """An intervening series cannot hide a tied or reversed UTC timestamp."""
    path = tmp_path / "input.csv"
    feature_data.write(
        path,
        [
            ("09:00Z", "08:00Z", "A", 1),
            ("09:00Z", "08:00Z", "B", 20),
            (last, "08:00Z", "A", 2),
        ],
    )
    with pytest.raises(ValueError, match="decision_time"):
        features.add_rolling_feature(
            path,
            tmp_path / "out.csv",
            column="signal",
            name="total",
            window=2,
            transform=sum,
            group_by="series",
        )


@pytest.mark.parametrize("published", ["10:00+01:00", "09:01Z"])
def test_warm_up_inputs_must_precede_their_decisions(tmp_path, published):
    """Data published by the second decision can still be late for the first."""
    path = tmp_path / "input.csv"
    feature_data.write(
        path, [("09:00Z", published, "A", 1), ("10:00Z", "09:30Z", "A", 2)]
    )
    with pytest.raises(lookahead.LookaheadError, match="available_at"):
        features.add_rolling_feature(
            path,
            tmp_path / "out.csv",
            column="signal",
            name="total",
            window=2,
            transform=sum,
        )


@pytest.mark.parametrize(
    "invalid",
    [
        {"window": 0},
        {"window": True},
        {"window": 4},
        {"name": "note"},
        {"name": " "},
        {"name": "bad\nname"},
        {"column": "absent"},
        {"group_by": "missing"},
        {"transform": lambda _: float("inf")},
        {"transform": lambda _: 2**53 + 1},
        {"transform": lambda _: 10**500},
    ],
)
def test_invalid_feature_does_not_publish(source, tmp_path, invalid):
    """Bad settings and nonfinite results must leave no output behind."""
    output = tmp_path / "out.csv"
    options = dict(column="signal", name="total", window=2, transform=sum)
    with pytest.raises(ValueError):
        features.add_rolling_feature(source, output, **(options | invalid))
    assert list(tmp_path.iterdir()) == [source]


@pytest.mark.parametrize(
    "series,value",
    [(" ", "9"), ("A ", "9"), (" A", "9"), ("A\u200b", "9"), ("A", "NaN")],
)
def test_bad_final_input_rolls_back_output(source, tmp_path, series, value):
    """A failure after writing two rows discards the whole pending file."""
    with source.open("a", encoding="utf-8") as stream:
        stream.write(
            f"2025-02-01T12:00Z,2025-02-01T11:00Z,{series},{value},x\n"
        )
    with pytest.raises(ValueError, match="5"):
        features.add_rolling_feature(
            source,
            tmp_path / "out.csv",
            column="signal",
            name="total",
            window=2,
            transform=sum,
            group_by="series",
        )
    assert list(tmp_path.iterdir()) == [source]


def test_existing_file_is_never_replaced(source):
    """Using the same path twice cannot destroy the source observations."""
    before = source.read_bytes()
    with pytest.raises(FileExistsError):
        features.add_rolling_feature(
            source,
            source,
            column="signal",
            name="total",
            window=2,
            transform=sum,
        )
    assert source.read_bytes() == before


def test_one_row_window_round_trips_large_features(source, tmp_path):
    """A large integer-valued float must retain its exact decimal digits."""
    output = tmp_path / "out.csv"
    features.add_rolling_feature(
        source,
        output,
        column="signal",
        name="scaled",
        window=1,
        transform=lambda values: 1e100 * values[0],
    )
    data = dataset.read_csv(output, features=["scaled"], target=None)
    assert data.x[:, 0].tolist() == [factor * 1e100 for factor in (1, 3, 6)]


def test_grouped_history_matches_continuous_windows(tmp_path):
    """Each series carries its own values and publication times across files."""
    history = tmp_path / "history.csv"
    source = tmp_path / "source.csv"
    past = [
        ("09:00Z", "08:55Z", "A", 1),
        ("10:00Z", "07:45Z", "A", 2),
        ("11:00Z", "10:50Z", "B", 30),
    ]
    later = [
        ("10:30Z", "07:15Z", "A", 3),
        ("12:00Z", "08:00Z", "B", 40),
        ("13:00Z", "12:00Z", "A", 4),
    ]
    feature_data.write(history, past)
    feature_data.write(source, later)
    combined = tmp_path / "combined.csv"
    feature_data.write(combined, past + later)
    output = tmp_path / "out.csv"
    reference = tmp_path / "all.csv"
    settings = dict(
        column="signal",
        name="total",
        window=2,
        transform=sum,
        group_by="series",
    )
    features.add_rolling_feature(combined, reference, **settings)
    written = features.add_rolling_feature(
        source, output, history=history, **settings
    )
    assert written == len(later)
    assert feature_data.read(output) == feature_data.read(reference)[-written:]


@pytest.mark.parametrize("other", ["B", "C"])
def test_short_or_missing_group_history_aborts_output(tmp_path, other):
    """A new group cannot silently lose its first requested predictions."""
    history = tmp_path / "history.csv"
    source = tmp_path / "source.csv"
    output = tmp_path / "out.csv"
    feature_data.write(
        history,
        [
            ("08:00Z", "07:00Z", "A", 1),
            ("09:00Z", "08:00Z", "A", 2),
            ("09:00Z", "08:00Z", "B", 3),
        ],
    )
    feature_data.write(
        source,
        [("10:00Z", "09:00Z", "A", 4), ("10:00Z", "09:00Z", other, 5)],
    )
    with pytest.raises(ValueError, match=f"history.*{other}"):
        features.add_rolling_feature(
            source,
            output,
            history=history,
            column="signal",
            name="total",
            window=3,
            group_by="series",
            transform=sum,
        )
    assert not output.exists()


@pytest.mark.parametrize(
    "last,problem",
    [
        (("10:00+01:00", "07:00Z", "A", 2), "decision_time"),
        (("09:30Z", "07:00Z", "A", 2), "decision_time"),
        (("07:30Z", "07:00Z", "A", 2), "decision_time"),
        (("08:30Z", "08:30Z", "A", 2), "available_at"),
        (("08:30Z", "08:00Z", " ", 2), "empty group"),
        (("08:30Z", "08:00Z", "A", "NaN"), "finite"),
    ],
)
def test_history_must_be_valid_and_strictly_earlier(
    source, tmp_path, last, problem
):
    """Rejects malformed or out-of-order inputs even outside the output."""
    history = tmp_path / "history.csv"
    output = tmp_path / "out.csv"
    feature_data.write(history, [("08:00Z", "07:00Z", "A", 1), last])
    with pytest.raises(ValueError, match=problem):
        features.add_rolling_feature(
            source,
            output,
            history=history,
            column="signal",
            name="total",
            window=2,
            group_by="series",
            transform=sum,
        )
    assert not output.exists()


def test_group_output_must_stay_in_utc_order(tmp_path):
    """Each series advances, but the second output precedes the first in UTC."""
    path = tmp_path / "in.csv"
    feature_data.write(
        path,
        [
            ("09:00Z", "08:00Z", "A", 1),
            ("10:00Z", "08:00Z", "A", 2),
            ("09:00Z", "08:00Z", "B", 3),
            ("11:30+02:00", "08:00Z", "B", 4),
        ],
    )
    output = tmp_path / "out.csv"
    with pytest.raises(ValueError, match="chronological order across groups"):
        features.add_rolling_feature(
            path,
            output,
            column="signal",
            name="total",
            group_by="series",
            window=2,
            transform=sum,
        )
    assert not output.exists()
