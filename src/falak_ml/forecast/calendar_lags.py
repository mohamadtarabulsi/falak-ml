# SPDX-License-Identifier: SUL-1.0 AND Apache-2.0
# Copyright 2018-2019 Amazon.com, Inc. or its affiliates. All Rights Reserved.
# Adapted from AutoGluon utils/datetime/{base,lags,seasonality}.py and GluonTS.
# Changes: use exact cycle arithmetic, cap all lags, validate forward offsets,
# and share the subsecond and sixty-unit neighborhoods.
"""Suggest regression lags and baseline periods from a pandas frequency."""

from fractions import Fraction
import numbers

import numpy as np

from falak_ml.forecast import _frequencies
from falak_ml.forecast import _validation

_MAJOR = {
    # sub-daily
    "H": "h",
    "BH": "bh",
    "cbh": "bh",
    "CBH": "bh",
    "T": "min",
    "S": "s",
    "L": "ms",
    "U": "us",
    "N": "ns",
    # business day
    "C": "B",
    # month
    "M": "ME",
    "BM": "ME",
    "BME": "ME",
    "CBM": "ME",
    "CBME": "ME",
    "MS": "ME",
    "BMS": "ME",
    "CBMS": "ME",
    # semi-month
    "SM": "SME",
    "SMS": "SME",
    # quarter
    "Q": "QE",
    "BQ": "QE",
    "BQE": "QE",
    "QS": "QE",
    "BQS": "QE",
    # annual
    "A": "YE",
    "Y": "YE",
    "BA": "YE",
    "BY": "YE",
    "BYE": "YE",
    "AS": "YE",
    "YS": "YE",
    "BAS": "YE",
    "BYS": "YE",
}


_PERIODS = {
    "YE": 1,
    "QE": 4,
    "ME": 12,
    "SME": 24,
    "W": 1,
    "D": 7,
    "B": 5,
    "bh": 9,
    "h": 24,
    "min": 60 * 24,
    "s": 1,
    "ms": 1,
    "us": 1,
    "ns": 1,
}


_SUBSECOND = {"s": 1, "ms": 1000, "us": 1000000, "ns": 1000000000}


def offset(freq: str) -> tuple[str, int]:
    """Return a normalized frequency name and its positive multiplier."""
    if not isinstance(freq, str) or not freq.strip():
        raise ValueError("freq must be a nonempty pandas frequency string")
    try:
        rule = _frequencies.rule(freq)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"invalid frequency {freq!r}") from exc
    if rule is None or rule.n <= 0:
        raise ValueError("freq must be a forward frequency")
    if isinstance(rule, _frequencies.Timeline):
        return rule.grid
    base_freq = rule.rule_code.split("-")[0]
    name = _MAJOR.get(base_freq, base_freq)
    if name not in _PERIODS:
        raise ValueError(f"unsupported frequency {freq!r}")
    return name, rule.n


def seasonal_period(freq: str) -> int:
    """Suggest the length of a complete reference cycle in observations.

    Minutes and hours use a day, daily series use a week, and monthly or
    quarterly series use a year. A weekly or subminute grid defaults to one,
    as does a step that does not divide its reference cycle exactly.
    """
    rule = _frequencies.rule(freq)
    if isinstance(rule, _frequencies.Timeline):
        return rule.season
    name, multiple = offset(freq)
    period, remainder = divmod(_PERIODS[name], multiple)
    return period if not remainder else 1


def season(freq: str) -> int:
    """Returns the steps in one cycle, or 1 for frequencies without one."""
    try:
        return seasonal_period(freq)
    except ValueError:
        # The panel supports more offset types than the period dictionary.
        return 1


def _near(middle: int, delta: int) -> range:
    return range(middle - delta, middle + delta + 1)


def _sixty(multiple, num_cycles=3):

    return [_near(k * 60 // multiple, 2) for k in range(1, num_cycles + 1)]


def _hour(multiple, num_cycles=7):

    return [_near(k * 24 // multiple, 1) for k in range(1, num_cycles + 1)]


def _business_hour(multiple, num_cycles=7):
    return [_near(k * 9 // multiple, 1) for k in range(1, num_cycles + 1)]


def _day(multiple, num_cycles=4, days_in_week=7, days_in_month=30):

    return [
        _near(k * days_in_week // multiple, 1) for k in range(1, num_cycles + 1)
    ] + [_near(days_in_month // multiple, 1)]


def _week(multiple, num_cycles=3):

    return [_near(k * 52 // multiple, 1) for k in range(1, num_cycles + 1)] + [
        [4 // multiple, 8 // multiple, 12 // multiple]
    ]


def _month(multiple, num_cycles=3):

    return [_near(k * 12 // multiple, 1) for k in range(1, num_cycles + 1)]


def _quarter(multiple, num_cycles=3):
    return [_near(k * 4 // multiple, 1) for k in range(1, num_cycles + 1)]


def _semi_month(multiple, num_cycles=3):

    return [_near(k * 24 // multiple, 1) for k in range(1, num_cycles + 1)]


def _cycles(name: str, multiple: Fraction) -> list:
    if name == "YE":
        return []
    if name == "QE":
        return _quarter(multiple)
    if name == "ME":
        return _month(multiple)
    if name == "SME":
        return _semi_month(multiple)
    if name == "W":
        return _week(multiple)
    if name == "D":
        return _day(multiple) + _week(multiple / 7)
    if name == "B":
        return _day(multiple, days_in_week=5, days_in_month=22) + _week(
            multiple / 5
        )
    if name == "h":
        return (
            _hour(multiple) + _day(multiple / 24) + _week(multiple / (24 * 7))
        )
    # business hour
    if name == "bh":
        return (
            _business_hour(multiple)
            + _day(multiple / 9)
            + _week(multiple / (9 * 7))
        )
    # minutes
    if name == "min":
        return (
            _sixty(multiple)
            + _hour(multiple / 60)
            + _day(multiple / (60 * 24))
            + _week(multiple / (60 * 24 * 7))
        )
    # second

    seconds = multiple / _SUBSECOND[name]
    return _sixty(seconds) + _sixty(seconds / 60) + _hour(seconds / 3600)


def calendar_lags(
    freq: str,
    *,
    lag_ub: int = 1200,
    num_lags: int | None = None,
    num_default_lags: int = 7,
) -> tuple[int, ...]:
    """Propose sorted positive lags for an equally spaced regression.

    Args:
        freq: Forward pandas frequency, for example "15min", "h" or "MS".
        lag_ub: Inclusive maximum for both recent and seasonal lags.
        num_lags: Optional maximum count, retaining the shortest lags.
        num_default_lags: Number of consecutive recent lags. Set to zero
            to return seasonal neighborhoods alone, which can be empty.

    Returns:
        Unique lag offsets in observations. The training history needs to
        extend beyond the largest lag to yield regression examples.
    """
    name, multiple = offset(freq)
    limit = _validation.positive(lag_ub, "lag_ub")
    if num_lags is not None:
        num_lags = _validation.positive(num_lags, "num_lags")
    if (
        not isinstance(num_default_lags, numbers.Integral)
        or isinstance(num_default_lags, (bool, np.timedelta64))
        or num_default_lags < 0
    ):
        raise ValueError("num_default_lags must be a nonnegative integer")
    recent = min(int(num_default_lags), limit)
    if num_lags is not None:
        recent = min(recent, num_lags)
    rule = _frequencies.rule(freq)
    if isinstance(rule, _frequencies.Timeline) and name == "min":
        # Bars repeat by session, since the market is closed in between.
        cycles = [_near(day * rule.season, 1) for day in (1, 2, 3, 5)]
    else:
        cycles = _cycles(name, Fraction(multiple))
    seasonal = {
        lag for group in cycles for lag in group if recent < lag <= limit
    }
    return (tuple(range(1, recent + 1)) + tuple(sorted(seasonal)))[:num_lags]
