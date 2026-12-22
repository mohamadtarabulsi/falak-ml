# SPDX-License-Identifier: SUL-1.0
"""Translates horizon-specific feature names and signed lag conventions."""

from collections import abc
from typing import Any

import numpy as np

from falak_ml.forecast import _validation
from falak_ml.forecast.fitted import _training_leads

_Past = int | list[int]
_Future = tuple[int, int] | list[int]


def _names(values: abc.Sequence[str]) -> tuple[str, ...]:
    """Checks names before they become feature selections or dictionary keys."""
    if isinstance(values, (str, bytes)) or not isinstance(values, abc.Sequence):
        raise TypeError("Expected a sequence of column names")
    if any(not isinstance(c, str) or not c.strip() for c in values) or len(
        set(values)
    ) != len(values):
        raise ValueError("Expected distinct nonempty column names")
    return tuple(values)


def _match(name: str, template: str) -> int | None:
    """Matches literal text on either side of one positive lead number."""
    prefix, suffix = template.split("{h}")
    if not name.startswith(prefix) or not name.endswith(suffix):
        return None
    token = name[len(prefix) : len(name) - len(suffix)]
    if not token.isdecimal():
        return None
    if not token.isascii() or token.startswith("0"):
        raise ValueError(f"Use positive lead numbers without padding in {name}")
    return int(token)


def _restrictions(known, templates, explicit, maximum):
    """Builds the allowed leads per restricted column before dropping leads."""
    if (templates is None) == (explicit is None):
        raise ValueError(
            "Use either horizon_feature_templates or horizon_features"
        )
    allowed = {}
    if explicit is not None:
        if not isinstance(explicit, abc.Mapping):
            raise TypeError("horizon_features must map leads to column names")
        for key, names in explicit.items():
            lead = _validation.positive(key, "lead")
            if lead > maximum:
                raise ValueError("Feature lead exceeds the maximum horizon")
            for name in _names(names):
                if name not in known:
                    raise ValueError(f"Unknown feature: {name}")
                allowed.setdefault(name, set()).add(lead)
        return allowed

    for template in _names(templates):
        if template.count("{h}") != 1:
            raise ValueError("Each template must contain exactly one {h}")
        matched = False
        for name in known:
            lead = _match(name, template)
            if lead is None:
                continue
            if name in allowed and lead not in allowed[name]:
                raise ValueError(f"Conflicting lead numbers for {name}")
            allowed[name] = {lead}
            matched = True
        if not matched:
            raise ValueError(f"No known columns match template {template}")
    if not allowed:
        raise ValueError("No known columns match horizon_feature_templates")
    return allowed


def horizon_feature_plan(
    known: abc.Sequence[str],
    *,
    horizon: int | abc.Sequence[int],
    horizon_feature_templates: abc.Sequence[str] | None = None,
    horizon_features: abc.Mapping[int, abc.Sequence[str]] | None = None,
    output_chunk_shift: int = 0,
) -> dict[int, tuple[str, ...]]:
    """Expands lead restrictions into a complete known_by_horizon mapping.

    Columns absent from all restrictions remain available at every lead.
    A restricted column never becomes common when its lead is skipped.

    Args:
        known: Distinct target-date inputs, in their original feature order.
        horizon: Number of leads or increasing list of selected leads.
        horizon_feature_templates: Literal patterns such as "temperature_{h}".
            Each contains one positive, unpadded, one-based lead number.
        horizon_features: Alternative mapping from lead to restricted columns.
            A column may be listed under several leads.
        output_chunk_shift: Number of initial leads skipped for a dense block.
            A shift of two makes the first requested lead three.

    Returns:
        The selected names for each requested lead, including empty selections.
        Pass this mapping and the same known columns to a direct or stacked fit.

    Raises:
        ValueError: If selections conflict, contain invalid leads or names,
            or a template does not match.
        TypeError: If an argument has the wrong container type.
    """
    leads = _training_leads(horizon, "direct", output_chunk_shift)
    columns = _names(known)
    if not columns:
        raise ValueError("Expected at least one known column")
    allowed = _restrictions(
        columns, horizon_feature_templates, horizon_features, leads[-1]
    )
    if any(max(numbers) > leads[-1] for numbers in allowed.values()):
        raise ValueError("Feature lead exceeds the maximum configured horizon")
    return {
        lead: tuple(
            c for c in columns if c not in allowed or lead in allowed[c]
        )
        for lead in leads
    }


def _integer(value: int) -> int:
    if not isinstance(value, (int, np.integer)) or isinstance(
        value, (bool, np.timedelta64)
    ):
        raise ValueError("Expected integer lag offsets")
    return int(value)


def _offsets(spec: _Past | _Future, future: bool) -> tuple[int, ...]:
    """Expands a count, a signed list or a (past, future) span."""
    if isinstance(spec, list):
        offsets = tuple(sorted(_integer(offset) for offset in spec))
        if not offsets or len(set(offsets)) != len(offsets):
            raise ValueError("Use a nonempty list of distinct offsets")
        if not future and offsets[-1] >= 0:
            raise ValueError(
                "Target and past offsets must be strictly negative"
            )
        return offsets
    if future:
        if not isinstance(spec, tuple) or len(spec) != 2:
            raise ValueError("Expected a signed list or a (past, future) pair")
        past_count, future_count = map(_integer, spec)
        if min(past_count, future_count) < 0 or not (
            past_count or future_count
        ):
            raise ValueError("Use a nonempty span with nonnegative counts")
        return tuple(range(-past_count, future_count))
    return tuple(range(-_validation.positive(spec, "lag count"), 0))


def _components(columns, spec, *, future=False):
    """Expands component defaults and checks for missing or unused keys."""
    if not columns:
        if spec is not None:
            raise ValueError("Specify column names for each covariate group")
        return {}
    if "default_lags" in columns:
        raise ValueError("default_lags is reserved for the fallback setting")
    if isinstance(spec, abc.Mapping):
        if set(spec).difference(columns, {"default_lags"}):
            raise ValueError("Unknown lag component")
        choices = {c: spec.get(c, spec.get("default_lags")) for c in columns}
    else:
        choices = dict.fromkeys(columns, spec)
    result = {}
    for name, choice in choices.items():
        if choice is None:
            raise ValueError(f"Missing lag settings for {name}")
        result[name] = _offsets(choice, future)
    return result


def lag_options(
    lags: _Past | abc.Mapping[str, _Past],
    *,
    past: abc.Sequence[str] = (),
    future: abc.Sequence[str] = (),
    lags_past_covariates: _Past | abc.Mapping[str, _Past] | None = None,
    lags_future_covariates: _Future | abc.Mapping[str, _Future] | None = None,
) -> dict[str, Any]:
    """Converts signed input lags into native regression keyword arguments.

    Counts select consecutive observations through the last observed step.
    A future pair (p, f) selects offsets -p through f - 1. A list always
    specifies individual offsets. Per-column mappings may use default_lags.

    Args:
        lags: Target history count or negative offsets for the single target y.
        past: Names of observed covariates.
        future: Names of preannounced covariates.
        lags_past_covariates: Count or negative offsets, shared or by column.
        lags_future_covariates: Signed list or span, shared or by column.

    Returns:
        Keyword arguments for covariate_regression or, for target-only
        lags, regression. All publication checks remain with the forecaster.

    Raises:
        ValueError: If names overlap or lag choices are invalid.
        TypeError: If a group of column names is not a sequence.
    """
    observed = _names(past)
    announced = _names(future)
    if set(observed).intersection(announced):
        raise ValueError("Use disjoint past and future columns")
    target = _components(("y",), lags)["y"]
    options = {"lags": tuple(-lag for lag in target)}
    past_lags = _components(observed, lags_past_covariates)
    future_lags = _components(announced, lags_future_covariates, future=True)
    if past_lags:
        options["past_lags"] = past_lags
    if future_lags:
        options["future_lags"] = future_lags
    return options
