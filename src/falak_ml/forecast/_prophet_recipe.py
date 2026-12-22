# SPDX-License-Identifier: SUL-1.0
"""Store Prophet calendars as plain JSON columns in a local recipe."""

import datetime
import numbers

import numpy as np
import pandas as pd


def _dates(values):
    """Keeps archived date strings and converts typed dates to ISO format."""
    if isinstance(values, str):
        raise ValueError("Expected a sequence of dates")
    dates = []
    for value in values:
        if not isinstance(value, (str, datetime.date, np.datetime64)):
            raise ValueError("Expected changepoint or holiday dates")
        date = pd.Timestamp(value)
        if pd.isna(date) or date.tz is not None:
            raise ValueError("Expected finite timezone-naive dates")
        dates.append(value if isinstance(value, str) else date.isoformat())
    return dates


def _holidays(table):
    """Validates the event calendar without storing a pandas index or dtype."""
    required = {"ds", "holiday"}
    windows = {"lower_window", "upper_window"}
    if not isinstance(table, pd.DataFrame) or not table.columns.is_unique:
        raise ValueError("Expected a holiday table with unique columns")
    columns = set(table)
    if (
        not required <= columns <= required | windows | {"prior_scale"}
        or columns & windows
        and not windows <= columns
    ):
        raise ValueError("Invalid holiday columns")
    values = table.to_dict(orient="list")
    values["ds"] = _dates(values["ds"])
    for label in values["holiday"]:
        if not isinstance(label, str) or not label.strip():
            raise ValueError("Expected nonempty holiday names")
    for key, sign in (("lower_window", -1), ("upper_window", 1)):
        for days in values.get(key, ()):
            if (
                isinstance(days, bool)
                or not isinstance(days, numbers.Integral)
                or days * sign < 0
            ):
                raise ValueError("Invalid holiday window")
    scales = {}
    for label, scale in zip(values["holiday"], values.get("prior_scale", ())):
        if (
            isinstance(scale, bool)
            or not isinstance(scale, numbers.Real)
            or not np.isfinite(scale)
            or scale <= 0
            or scales.setdefault(label, scale) != scale
        ):
            raise ValueError("Expected one positive prior scale per holiday")
    return values


def _calendar(settings):
    """Encodes constructor arguments that do not round-trip through JSON."""
    if settings.get("holidays") is not None:
        settings["holidays"] = _holidays(settings["holidays"])
    if settings.get("changepoints") is not None:
        settings["changepoints"] = _dates(settings["changepoints"])
    span = settings.get("changepoint_range", 0.8)
    if isinstance(span, tuple):
        span = _dates(span)
        if len(span) != 2 or pd.Timestamp(span[0]) >= pd.Timestamp(span[1]):
            raise ValueError("Expected increasing changepoint dates")
        settings["changepoint_range"] = span
    elif not isinstance(span, numbers.Real) or not 0 <= span <= 1:
        raise ValueError("Expected a changepoint fraction or date pair")


def describe(fields):
    """Extracts a point recipe, preserving any supplied holiday calendar."""
    if fields["sampling"] is not None:
        raise ValueError("Expected point forecasts")
    settings = fields["settings"].copy()
    _calendar(settings)
    allowed = {
        "growth",
        "holidays",
        "interval_width",
        "changepoints",
        "n_changepoints",
        "changepoint_range",
        "yearly_seasonality",
        "weekly_seasonality",
        "daily_seasonality",
        "seasonality_mode",
        "seasonality_prior_scale",
        "holidays_prior_scale",
        "changepoint_prior_scale",
        "mcmc_samples",
        "uncertainty_samples",
        "scaling",
        "holidays_mode",
    }
    options = dict(
        country=fields["country"],
        seed=fields["seed"],
        seasonalities=fields["seasons"],
        **settings,
    )
    if fields["terms"]:
        options["regressors"] = fields["terms"]
    if not settings.keys() <= allowed:
        raise ValueError("Unsupported provider settings for local predictor")
    return options


def restore(options):
    """Rebuilds constructor inputs after JSON decoding."""
    if isinstance(options.get("changepoint_range"), list):
        options["changepoint_range"] = tuple(options["changepoint_range"])
    holidays = options.get("holidays")
    if holidays is not None:
        if not isinstance(holidays, dict) or not all(
            isinstance(values, list) for values in holidays.values()
        ):
            raise ValueError("Expected holiday columns")
        options["holidays"] = pd.DataFrame(holidays)


def covers(settings, dates):
    """Matches the provider's two distinct training calendar requirements."""
    points = settings.get("changepoints")
    if points is not None:
        return all(
            dates.iat[0] <= pd.Timestamp(date) <= dates.iat[-1]
            for date in points
        )
    span = settings.get("changepoint_range")
    if isinstance(span, tuple):
        return dates.between(pd.Timestamp(span[0]), pd.Timestamp(span[1])).any()
    return True
