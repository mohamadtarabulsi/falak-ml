# SPDX-License-Identifier: SUL-1.0
"""Check Polars estimator recipes, leads and differencing options."""

from __future__ import annotations

from collections import abc
from typing import Any

import numpy as np
from sklearn import linear_model

from falak_ml.forecast import _validation

Models = abc.Mapping[str, Any]
FitOptions = abc.Mapping[str, abc.Mapping[str, Any]]


def normalize_leads(horizon: int | abc.Sequence[int]) -> abc.Sequence[int]:
    """Normalize dense counts or selected lead numbers without rounding."""
    if isinstance(horizon, (abc.Sequence, np.ndarray)):
        if isinstance(horizon, (str, bytes)) or (
            isinstance(horizon, np.ndarray) and horizon.ndim != 1
        ):
            raise ValueError("Expected a one-dimensional sequence of leads")
        leads = tuple(_validation.positive(item, "lead") for item in horizon)
        if not leads or list(leads) != sorted(set(leads)):
            raise ValueError("Expected strictly increasing positive leads")
        return leads
    return range(1, _validation.positive(horizon, "horizon") + 1)


def resolve_models(models: Models | None) -> dict[str, Any]:
    """Validate a mapping of cloneable point regressors."""
    if models is None:
        return {"ridge": linear_model.Ridge()}
    if (
        not isinstance(models, abc.Mapping)
        or not models
        or any(
            not isinstance(name, str)
            or not name.strip()
            or not callable(getattr(model, "fit", None))
            or not callable(getattr(model, "predict", None))
            for name, model in models.items()
        )
    ):
        raise ValueError(
            "models must map names to regressors, for example "
            "{'ridge': Ridge()}"
        )
    return dict(models)


def fit_options(models: Models, options: FitOptions | None) -> FitOptions:
    """Reject row data and sample weights outside the panel alignment path."""
    if options is None:
        return {}
    if not isinstance(options, abc.Mapping) or set(options) - set(models):
        raise ValueError("fit_kwargs must map model names to fit options")
    result = {}
    for name, params in options.items():
        if not isinstance(params, abc.Mapping):
            raise ValueError("fit_kwargs requires a mapping per model")
        for key, value in params.items():
            if (
                not isinstance(key, str)
                or not key.strip()
                or key.rsplit("__", 1)[-1].lower()
                in {"x", "y", "sample_weight", "eval_set"}
            ):
                raise ValueError(
                    "fit_kwargs cannot override inputs, labels or sample_weight"
                )
            if value is None or isinstance(value, (str, bool, np.bool_)):
                continue
            if not (
                isinstance(value, (float, int, np.floating, np.integer))
                and not isinstance(value, np.timedelta64)
                and (isinstance(value, int) or np.isfinite(value))
            ):
                raise ValueError("Use finite scalar fit_kwargs only")
        result[name] = dict(params)
    return result


def automatic(
    differences: int | abc.Sequence[int] | str, season_length: int | None
) -> int | None:
    """Select the first candidate lag, leaving fixed differences unchanged."""
    if isinstance(differences, str) and differences == "auto":
        if season_length is None:
            return 1
        return _validation.positive(season_length, "season_length")
    if season_length is not None:
        raise ValueError("season_length requires differences='auto'")
    return None
