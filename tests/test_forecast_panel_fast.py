# SPDX-License-Identifier: SUL-1.0
"""Check ordered and arbitrary input against the same panel contract."""

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast import panel
from falak_ml.forecast import prepare


def _rows(count, dates):
    rng = np.random.default_rng(6)
    frame = pd.DataFrame(
        {
            "ds": np.tile(dates, count),
            "unique_id": np.repeat(
                [f"s{i:03d}" for i in range(count)], len(dates)
            ),
        }
    )
    frame["available_at"] = frame.ds + pd.to_timedelta(
        rng.integers(0, 5, len(frame)), unit="h"
    )
    frame["known_at"] = frame.ds - pd.Timedelta(14, "D")
    frame["price"] = rng.uniform(0, 10, len(frame))
    frame["y"] = rng.normal(size=len(frame))
    return frame


@pytest.mark.parametrize("freq", ["D", "3h", "W-THU", "MS"])
def test_order_and_permutation_agree(freq):
    """Test alignment on leap days, whole weeks and uneven month lengths."""
    rng = np.random.default_rng(13)
    for count in (1, 2, 9, 31):
        dates = pd.date_range(
            "2024-02-01", periods=rng.integers(30, 64), freq=freq, unit="ns"
        )
        frame = _rows(count, dates)
        frame.loc[frame.ds >= dates[-4], "y"] = np.nan
        ordered = prepare(frame, freq=freq, known=["price"])
        shuffled = prepare(
            frame.sample(frac=1, random_state=3), freq=freq, known=["price"]
        )
        pd.testing.assert_frame_equal(ordered.frame, shuffled.frame)
        pd.testing.assert_index_equal(ordered.dates, dates[:-4])
        assert ordered.next_date == shuffled.next_date == dates[-4]


@pytest.mark.parametrize(
    "column, change",
    [
        ("ds", pd.Timestamp("2024-01-04")),
        ("ds", pd.Timestamp("2024-01-31")),
        ("unique_id", "other"),
        ("y", np.nan),
        ("available_at", pd.Timestamp("2023-12-31")),
    ],
)
def test_invalid_ordered_panel(column, change):
    """No ordered block may bypass calendar, label or release validation."""
    frame = _rows(3, pd.date_range("2024", periods=7))
    frame.loc[8, column] = change
    with pytest.raises(ValueError):
        prepare(frame)
    with pytest.raises(ValueError):
        prepare(frame.sample(frac=1, random_state=7))


@pytest.mark.parametrize("kind", [object, "string"])
def test_repeated_text_dates_are_read_once(kind, monkeypatch):
    """Each date repeats in every series, and known_at in every row."""
    dates = pd.date_range("2024-01-01", periods=40)
    frame = _rows(5, dates).assign(known_at="2023-12-01")
    text = frame.astype({"ds": str, "known_at": str}).astype(
        {"ds": kind, "known_at": kind}
    )
    seen = []
    match = panel.re.match

    def count(pattern, value):
        if value.startswith("202"):  # pandas also matches its format name.
            seen.append(value)
        return match(pattern, value)

    monkeypatch.setattr(panel.re, "match", count)
    found = prepare(text, known=["price"])
    assert sorted(seen) == ["2023-12-01", *dates.strftime("%Y-%m-%d")]
    pd.testing.assert_frame_equal(
        found.frame, prepare(frame, known=["price"]).frame
    )
    frame.loc[7, "known_at"] = "soon"
    with pytest.raises(ValueError, match="known_at requires complete ISO"):
        prepare(frame, known=["price"])
