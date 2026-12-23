# SPDX-License-Identifier: SUL-1.0
"""Tests the warning about one value far above all others of its series."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast

_DAY = np.arange(730)


def _table(**series):
    """Returns daily rows, where each series starts on the same date."""
    parts = [
        pd.DataFrame(
            {
                "unique_id": name,
                "ds": pd.date_range(
                    "2024-01-01", periods=len(values), unit="ns"
                ),
                "y": values,
            }
        )
        for name, values in series.items()
    ]
    return pd.concat(parts, ignore_index=True)


def _week(level):
    """Repeats the days of a week, whose largest value is the level."""
    return level * (1 - 0.1 * (_DAY[:200] % 7))


def _with(values, place, size):
    """Replaces one value."""
    return np.where(np.arange(len(values)) == place, size, values)


def test_lone_value_is_reported_and_kept():
    """A slip of the keyboard stands far above every other value."""
    data = _table(
        a=[7.0],
        first=_with(_week(300.0), 137, 1204.0),
        below=_with(_week(300.0), 3, 1196.0),
        last=_with(_week(0.5), 199, 8.0),
    )
    clean = forecast.clean_data(data)
    pd.testing.assert_frame_equal(
        clean.data, data.sort_values(["unique_id", "ds"], ignore_index=True)
    )
    found = clean.findings
    assert found["unique_id"].tolist() == ["first", "last"]
    assert found["finding"].tolist() == [
        "1,204 on 2024-05-17 is more than 4 times any other value. Blank it "
        "if it is a mistake",
        "8 on 2024-07-18 is more than 4 times any other value. Blank it if it "
        "is a mistake",
    ]
    # A slip with a finding of its own is not listed twice.
    far = _table(a=_with(_week(300.0), 137, 300_000.0))
    findings = forecast.clean_data(far, fix="none").findings["finding"]
    assert len(findings) == 1 and "any other" not in findings[0]


_FLAT = 100 + 10 * np.sin(2 * np.pi * _DAY / 7)
_PEAKS = {
    "every year": np.where(_DAY % 365 == 350, 20 * _FLAT, _FLAT),
    "a weekend": np.where(np.isin(_DAY, [350, 351]), 20 * _FLAT, _FLAT),
    "mostly zero": _with(np.random.default_rng(0).random(730) < 0.3, 9, 50),
    "below zero": _with(_FLAT - 95, 9, 100),
    "nine rows": _with(_FLAT[:9], 5, 2_000),
}


@pytest.mark.parametrize("name", _PEAKS)
def test_peaks_with_company_are_not_reported(name):
    """Holidays, promotions and rare sales are not slips."""
    clean = forecast.clean_data(_table(a=_PEAKS[name]))
    assert not clean.findings["finding"].str.contains("any other").any()
