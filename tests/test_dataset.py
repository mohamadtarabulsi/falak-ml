# SPDX-License-Identifier: SUL-1.0
"""Checks CSV structure, row alignment and timing at model input boundaries."""

import datetime
import pathlib

import numpy as np
import pytest

from falak_ml import dataset
from falak_ml.cv import lookahead

_HEADER = "decision_time,available_at,label_end,signal,target\n"
_ROW = "2025-01-01T09:00Z,2025-01-01T08:59Z,2025-01-02T09:00Z,0.25,1\n"


def test_regression_with_tied_decisions(tmp_path: pathlib.Path) -> None:
    """Preserves input order when two offsets represent the same instant.

    Args:
        tmp_path: Directory for a BOM-prefixed file with a custom target.
    """
    path = tmp_path / "training.csv"
    path.write_text(
        "decision_time,available_at,label_end,a,b,return,note\n"
        "2025-01-02T00:30+02:00,2025-01-01T22:29:59.999999000Z,"
        '2025-01-01T22:30Z,1,.2,-2.5,"first, event"\n'
        "2025-01-01 22:30Z,2025-01-01T16:00-0600,"
        "2025-01-02T01:30+02:00,3,-4e-1,0.125,second\n",
        encoding="utf-8-sig",
    )
    data = dataset.read_csv(str(path), features=["b", "a"], target="return")
    decision = datetime.datetime(2025, 1, 1, 22, 30, tzinfo=datetime.UTC)
    assert data.decision_times == (decision, decision)
    assert data.available_at == (
        decision - datetime.timedelta(microseconds=1),
        decision - datetime.timedelta(minutes=30),
    )
    assert data.label_ends == (decision, decision + datetime.timedelta(hours=1))
    for times in (data.decision_times, data.available_at, data.label_ends):
        assert all(time.tzinfo is datetime.UTC for time in times)
    assert data.features == ("b", "a")
    assert data.target == "return"
    np.testing.assert_array_equal(data.x, [[0.2, 1], [-0.4, 3]], strict=True)
    np.testing.assert_array_equal(data.y, [-2.5, 0.125], strict=True)


def test_single_observation(tmp_path: pathlib.Path) -> None:
    """Keeps both feature dimensions and a vector of default targets.

    Args:
        tmp_path: Directory for one labeled observation.
    """
    path = tmp_path / "event.csv"
    path.write_text(_HEADER + _ROW, encoding="utf-8")
    data = dataset.read_csv(path, features=("signal",))
    assert data.target == "target"
    np.testing.assert_array_equal(data.x, [[0.25]], strict=True)
    np.testing.assert_array_equal(data.y, [1.0], strict=True)


@pytest.mark.parametrize("extras", [("", ""), (",label_end,target", ",?,?")])
def test_inference(tmp_path: pathlib.Path, extras: tuple[str, str]) -> None:
    """Inference never depends on outcome columns or their contents.

    Args:
        tmp_path: Directory for an unlabeled observation.
        extras: Optional unobserved outcome columns and placeholder values.
    """
    path = tmp_path / "live.csv"
    header, values = extras
    path.write_text(
        f"decision_time,available_at,signal{header}\n"
        f"2025-01-01T09:00Z,2025-01-01T08:59Z,2.5{values}\n",
        encoding="utf-8",
    )
    data = dataset.read_csv(path, features=["signal"], target=None)
    assert data.target is None and data.y is None
    assert isinstance(data.label_ends, tuple) and not data.label_ends
    assert data.available_at[0] < data.decision_times[0]
    np.testing.assert_array_equal(data.x, [[2.5]], strict=True)


@pytest.mark.parametrize("target", ["target", None])
@pytest.mark.parametrize("known", ["10:00+01:00", "08:00:00.000001-01:00"])
def test_late_publication(
    tmp_path: pathlib.Path, target: str | None, known: str
) -> None:
    """Availability must strictly precede prediction in either reading mode.

    Args:
        tmp_path: Directory for a file with one late input.
        target: Training or inference mode.
        known: Publication at the decision or one microsecond later.
    """
    path = tmp_path / "late.csv"
    path.write_text(
        _HEADER + _ROW + _ROW.replace("08:59Z", known), encoding="utf-8"
    )
    with pytest.raises(lookahead.LookaheadError, match="line 3: available_at"):
        dataset.read_csv(path, features=["signal"], target=target)


@pytest.mark.parametrize(
    ("old", "new", "field"),
    [
        ("09:00Z,", "09:59+0100,", "decision_time.*chronological"),
        ("01-02T09:00Z", "01-01T08:59:59.999999Z", "label_end"),
        ("08:59Z", "08:59", "available_at"),
        ("01-02T09:00Z", "01-02T09:00:00.0000001Z", "label_end"),
        ("0.25", "nan", "signal"),
        ("0.25", "", "signal"),
        (",1\n", ",1.00000000000000001\n", "target"),
        (",1\n", ",-1e-400\n", "target"),
        (",1\n", ",inf\n", "target"),
    ],
)
def test_bad_cell(
    tmp_path: pathlib.Path, old: str, new: str, field: str
) -> None:
    """Reports the offending field and line instead of dropping the row.

    Args:
        tmp_path: Directory for two records.
        old: Original text in the second record.
        new: Replacement that violates a row constraint.
        field: Expected field or chronology error.
    """
    path = tmp_path / "bad.csv"
    path.write_text(
        _HEADER + _ROW + _ROW.replace(old, new, 1), encoding="utf-8"
    )
    with pytest.raises(ValueError, match=f"CSV line 3: {field}"):
        dataset.read_csv(path, features=["signal"])


@pytest.mark.parametrize(
    "text",
    [
        "2025-01-01",
        "2025-01-01T12:34:56",
        "2025-02-29T00:00Z",
        "2025-01-01T00:00+24:00",
        "2025-01-01T00:00+01:60",
        "2025-01-01T00:00-00:00:00.1",
        "2025-01-01T00:00:00.1234567Z",
        "0001-01-01T00:00+01:00",
        "9999-12-31T23:59-01:00",
    ],
)
def test_invalid_time(text: str) -> None:
    """Rejects invalid or lossy timestamps before comparing instants.

    Args:
        text: Timestamp missing an instant representable in UTC.
    """
    with pytest.raises(ValueError):
        dataset.parse_time(text)


@pytest.mark.parametrize("text", ["1e300", "-1.7976931348623157e308", "5e-324"])
def test_float_boundaries(text: str) -> None:
    """Accepts round-trippable scientific notation across the float range.

    Args:
        text: Decimal representation of a finite binary64 value.
    """
    assert dataset.number(text) == float(text)


@pytest.mark.parametrize(
    "text",
    [
        "1_000",
        "1e400",
        "1e999999999999999999999",
        "9007199254740993",
        "1000000000000000100",
        "0.99999999999999999",
    ],
)
def test_unsafe_number(text: str) -> None:
    """Prevents float conversion from concealing invalid or changed labels.

    Args:
        text: Malformed, overflowing or integer-altering input.
    """
    with pytest.raises(ValueError):
        dataset.number(text)


@pytest.mark.parametrize(
    ("features", "target"),
    [
        ([], None),
        ("signal", "target"),
        (["signal", "signal"], None),
        (["signal"], "signal"),
        (["signal"], "decision_time"),
        (["available_at"], "target"),
        (["label_end"], None),
        (["signal"], ""),
        (["unknown"], None),
    ],
)
def test_invalid_selection(
    tmp_path: pathlib.Path, features: list[str] | str, target: str | None
) -> None:
    """Rejects unavailable, repeated and ambiguous column roles.

    Args:
        tmp_path: Directory for a valid source file.
        features: Proposed input selection.
        target: Proposed outcome column.
    """
    path = tmp_path / "schema.csv"
    path.write_text(_HEADER + _ROW, encoding="utf-8")
    with pytest.raises(ValueError):
        dataset.read_csv(path, features=features, target=target)


def test_multiline_fields(tmp_path: pathlib.Path) -> None:
    """Counts physical lines and preserves quoted fields and extra columns.

    Args:
        tmp_path: Directory for a CSV with embedded delimiters and newlines.
    """
    path = tmp_path / "notes.csv"
    path.write_bytes(b'a,b\r\n1,"left,\r\nright"\r\n2,"a ""quote"""\r\n')
    assert list(dataset.iter_rows(path, required=["a"])) == [
        (3, {"a": "1", "b": "left,\r\nright"}),
        (4, {"a": "2", "b": 'a "quote"'}),
    ]


@pytest.mark.parametrize(
    ("content", "message"),
    [
        (b"", "header"),
        (b"a,b\n", "no data rows"),
        (b"a,b,b\n1,2,3\n", "line 1: Duplicate"),
        (b"a,\n1,2\n", "line 1: Column names"),
        (b"a, b\n1,2\n", "line 1: Column names"),
        (b"b,c\n1,2\n", "Missing columns: a"),
        (b"a,b\n1\n", "line 2: expected 2 columns"),
        (b"a,b\n1,2,3\n", "line 2: expected 2 columns"),
        (b'a,b\n1,"unterminated\n', "line 2:"),
        (b'a,b\n1,"end"junk\n', "line 2:"),
        (b"a,b\n1,2\n3,\xff\n", "line 3: invalid UTF-8"),
        (b"a,b\n1,\x00\n", "line 2: invalid UTF-8 or NUL"),
    ],
)
def test_invalid_csv(
    tmp_path: pathlib.Path, content: bytes, message: str
) -> None:
    """Structural errors count even in columns excluded from the model.

    Args:
        tmp_path: Directory for the malformed input.
        content: File bytes.
        message: Expected error or line number.
    """
    path = tmp_path / "malformed.csv"
    path.write_bytes(content)
    with pytest.raises(ValueError, match=message):
        list(dataset.iter_rows(path, required=["a"]))
