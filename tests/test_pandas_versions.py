# SPDX-License-Identifier: SUL-1.0
"""Checks what pandas 3 changed without raising an error.

The package must give the same answer with pandas 2 and pandas 3, so the
expected values here hold for both.
"""

# The changes surface in helpers that several public functions share.
# pylint: disable=protected-access

import warnings

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.checks import _score_checks
from falak_ml.forecast import _frequencies
from falak_ml.forecast import _messy_text
from falak_ml.forecast import _ragged
from falak_ml.forecast import _text_style
from falak_ml.forecast import _trial_settings
from falak_ml.forecast import _tuning_study
from falak_ml.forecast import published
from falak_ml.forecast import scoring
from falak_ml.survival import _reading
from falak_ml.tables import _columns

_DAYS = pd.date_range("2024-01-01", periods=4, unit="ns")


def _table():
    """One column of every type that a data file can bring."""
    return pd.DataFrame(
        {
            "shop": ["north", "south", None],
            "ds": pd.to_datetime(["2024-01-01", "2024-01-02", None]),
            "zone": pd.to_datetime(["2024-01-01", None, None], utc=True),
            "units": [1.0, np.nan, 3.0],
            "open": [True, False, True],
        }
    )


@pytest.mark.parametrize("freq", ["D", "24h", "1440min"])
def test_a_day_keeps_a_constant_length_however_it_is_written(freq):
    assert _frequencies.daily(freq)
    assert isinstance(_frequencies.rule(freq), _frequencies.FIXED)


@pytest.mark.parametrize("freq", ["2D", "h", "B", "W-SUN", "MS"])
def test_other_periods_are_not_a_day(freq):
    assert not _frequencies.daily(freq)


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("H", "h"),
        ("15T", "15min"),
        ("1D12H", "36h"),
        ("M", "ME"),
        ("Q-MAR", "QE-MAR"),
        ("AS-JUL", "YS-JUL"),
    ],
)
def test_a_model_saved_with_an_old_frequency_name_still_opens(old, new):
    with pytest.warns(FutureWarning, match="pandas 3 reads"):
        offset = _frequencies.rule(old)
    assert offset == pd.tseries.frequencies.to_offset(new)


@pytest.mark.parametrize("freq", ["D", "W-MON", "QS-APR", "2h", "-1h"])
def test_current_frequency_names_give_no_warning(freq):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        offset = _frequencies.rule(freq)
    assert offset == pd.tseries.frequencies.to_offset(freq)


def test_calendar_columns_use_names_that_pandas_keeps():
    sales = pd.DataFrame({"ds": _DAYS, "y": 1.0})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = forecast.time_features(
            sales, features=("weekday", "dayofyear"), encoding="continuous"
        )
    assert result.frame["time_dayofyear"].is_monotonic_increasing


def test_an_unknown_label_gets_no_code_and_no_warning():
    labels = pd.Series(["south", "north", "east"])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        codes = _ragged.coded(labels, ["north", "south"])
    assert codes.tolist() == [1, 0, -1]
    assert codes.dtype == np.int8


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        (["a", None], ["a", "None"]),
        (["a", np.nan], ["a", "nan"]),
        (pd.Series([1, None], dtype="Int64"), ["1", "<NA>"]),
        (pd.to_datetime(["2024-01-01", None]), ["2024-01-01", "NaT"]),
        (pd.Categorical(["a", None]), ["a", "nan"]),
    ],
)
def test_a_missing_value_is_written_out(values, expected):
    text = _messy_text.written(
        pd.Series(values, dtype=getattr(values, "dtype", object))
    )
    assert text.tolist() == expected


def test_rows_of_another_version_are_the_same_rows():
    text = "string[python]"  # Every version has it, unlike str.
    new = pd.DataFrame({"unique_id": ["a", "b"], "ds": _DAYS[:2]})
    new = new.astype({"unique_id": text}).set_axis(
        pd.Index(["unique_id", "ds"], dtype=text), axis=1
    )
    old = pd.DataFrame(
        {"unique_id": pd.Series(["a", "b"], dtype=object), "ds": _DAYS[:2]}
    ).set_axis(pd.Index(["unique_id", "ds"], dtype=object), axis=1)
    assert _messy_text.same_rows(old, new)
    assert not _messy_text.same_rows(old, new.assign(unique_id=["a", "c"]))
    assert not _messy_text.same_rows(old.astype("category"), new)


def test_dates_get_one_type_wherever_they_come_from():
    pytest.importorskip("pyarrow")
    days = pd.Series(_DAYS)
    for kind in ("datetime64[s]", "datetime64[us]", "timestamp[us][pyarrow]"):
        dates, note = _messy_text.dates(days.astype(kind))
        assert (dates.dtype, note) == (days.dtype, None)
        assert dates.equals(days)


def test_years_that_only_pandas_3_can_hold_are_no_dates():
    """Postal codes such as 01067 would become dates in the year 1067."""
    codes = pd.Series(["01067", "01069", "0205-03-01", "2025-03-01"])
    assert _columns.read_dates(codes).isna().tolist() == [True] * 3 + [False]


def test_rows_without_a_value_stay_in_their_own_group():
    bins = _score_checks._binned(pd.Series([1.0, 2.0, 3.0, 4.0, np.nan]))
    assert bins.groupby(bins).size().sum() == 5


def test_a_missing_reason_can_mean_that_it_happened():
    reasons = pd.Series(["moved", None, "price"], dtype=object)
    assert _reading.flags(reasons, "None").tolist() == [False, True, False]


def test_figures_match_series_whose_name_is_missing():
    rows = pd.DataFrame({"unique_id": ["a", None], "ds": _DAYS[1], "y": 1.0})
    figures = pd.DataFrame(
        {"unique_id": ["a", None], "ds": _DAYS[0], "price": [2.0, 3.0]}
    ).assign(published_at=_DAYS[0])
    result = published.join_published(rows, figures, horizon=1)
    assert result["price"].tolist() == [2, 3]


def test_groups_come_in_the_order_of_each_key():
    rows = pd.DataFrame(
        {"model": ["b", "a", "a", "b"], "unique_id": ["x", "y", "x", "y"]}
    )
    groups = scoring.positions(rows, ("model", "unique_id"))
    assert list(groups) == [("b", "x"), ("b", "y"), ("a", "x"), ("a", "y")]
    assert [places.tolist() for places in groups.values()] == [
        [0],
        [3],
        [2],
        [1],
    ]


def test_equally_common_labels_stay_in_the_order_of_the_rows():
    # Twenty are enough for the order of value_counts to depend on pandas.
    labels = [
        f"shop {place}" for place in np.random.default_rng(0).permutation(20)
    ]
    counts = _columns.common(pd.Series([*labels, labels[7]]))
    assert counts.index.tolist() == [labels[7], *labels[:7], *labels[8:]]


def test_a_trial_log_recognizes_its_data_after_an_upgrade():
    # Written with pandas 2.3.
    table = _table()
    assert _trial_settings.frame(table).startswith("690dcf50258891bd")
    assert _trial_settings.frame(table["ds"]).startswith("d60a58aee2c685dd")
    assert _trial_settings.frame(table["shop"]).startswith("4c5de490aeca8753")


def test_a_stored_search_recognizes_its_data_after_an_upgrade():
    # Written with pandas 2.3.
    rows = pd.DataFrame({"unique_id": ["a", "b"], "ds": _DAYS[:2], "y": 1.0})
    signature = _tuning_study._signature(rows, (), None)
    assert signature.startswith("807b86cc21400918")


@pytest.mark.parametrize("first", [False, True])
def test_after_a_year_comes_the_month(first):
    """pandas 3 reads the first of them as October 12 with dayfirst=True."""
    text = pd.Series(
        ["2025-12-10", "13/11/2025", "2025/12/10 08:30", None], [3, 3, 5, 7]
    )
    found = _text_style.to_dates(text, first)
    assert found.index.tolist() == [3, 3, 5, 7] and found.isna().iat[3]
    days = found.dt.strftime("%m-%d").tolist()[:3]
    assert days == ["12-10", "11-13", "12-10"]
    assert _text_style.to_dates(text[1:2], first).dt.day.item() == 13
