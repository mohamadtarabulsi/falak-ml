# SPDX-License-Identifier: SUL-1.0
"""Settings of a model trial, fixed by the first entry of its log."""

# Read the settings of managed predictors.
# pylint: disable=protected-access

import dataclasses
import json

from falak_ml import _fingerprint
from falak_ml.forecast import _objective
from falak_ml.forecast import _row_loss
from falak_ml.forecast import _trial_settings
from falak_ml.forecast import _validation
from falak_ml.forecast import live_predictor
from falak_ml.forecast import predictor

Model = predictor.Predictor | live_predictor.LivePredictor | str


def _config(model: Model):
    """Returns the settings of a predictor, or None for a name."""
    if isinstance(model, str) and model.strip():
        return None
    if not isinstance(
        model, (predictor.Predictor, live_predictor.LivePredictor)
    ):
        raise TypeError(
            "Expected a fitted Predictor, a LivePredictor or the name of a "
            "model that runs elsewhere"
        )
    config = getattr(model, "_predictor", model)._config
    if config.start is not None:
        raise ValueError("A trial needs dates in ds, not integer steps")
    return config


def _check_match(live, candidate, configs) -> None:
    """Requires the same dates from two predictors."""
    for name in ("horizon", "freq"):
        first, second = (getattr(config, name) for config in configs)
        if first != second:
            raise ValueError(
                f"Both models need the same {name}, not {first} and {second}"
            )
    if live.origin != candidate.origin:
        raise ValueError(
            f"The live model forecasts from {live.origin} and the new one "
            f"from {candidate.origin}. Update one of them first"
        )


def _frequency(live, candidate, configs, freq) -> str:
    """Takes the calendar from a predictor, or from the user without one."""
    known = [config for config in configs if config is not None]
    if len(known) == 2:
        _check_match(live, candidate, known)
    if known and freq is not None:
        raise ValueError("freq comes from the predictor. Leave it out")
    if not known and freq is None:
        raise ValueError('Pass freq, such as "D" for daily dates')
    return known[0].freq if known else freq


def _measure(metric, config) -> _objective.Objective:
    """Uses the requested metric, or the one the live model was built for."""
    if metric is None:
        if config is not None:
            return config.objective
        metric = "mae"
    if metric in _row_loss.SCALED:
        raise ValueError(
            f"{metric} needs training history. Choose it as the metric of "
            "the live predictor instead"
        )
    return _row_loss.RowObjective(metric=metric)


def _described(objective) -> dict:
    """Describes the metric for the log. A function is known by its code."""
    if not callable(objective.metric):
        return _row_loss.encode(objective)
    settings = _row_loss.encode(dataclasses.replace(objective, metric="mae"))
    return {**settings, "metric": _trial_settings.describe(objective.metric)}


@dataclasses.dataclass(frozen=True)
class Rules:
    """What a trial promised before the first forecast.

    Attributes:
        values: The first entry of the log.
        objective: How each date is scored.
    """

    values: dict
    objective: _objective.Objective

    @classmethod
    def build(cls, live: Model, candidate: Model, options: dict) -> "Rules":
        """Checks the options of ModelTrial."""
        configs = [_config(live), _config(candidate)]
        objective = _measure(options["metric"], configs[0])
        values = {
            "kind": "rules",
            "live": live if isinstance(live, str) else "live",
            "candidate": (
                candidate if isinstance(candidate, str) else "candidate"
            ),
            "min_gain": _validation.share(options["min_gain"], "min_gain"),
            "confidence": _validation.share(
                options["confidence"], "confidence", 0.5
            ),
            "freq": _frequency(live, candidate, configs, options["freq"]),
            "replay": bool(options["replay"]),
            "metric": _described(objective),
        }
        return cls(json.loads(_fingerprint.encode(values)), objective)

    def agreed(self, stored: dict) -> "Rules":
        """Returns the rules of an existing trial.

        The seasonal scales of the first run stay in use, because a live
        model that was trained again has others.

        Raises:
            ValueError: The trial started with other rules.
        """
        values, objective = self.values, self.objective
        scales = stored["metric"].get("scales")
        if scales and "scales" in values["metric"]:
            values = dict(values, metric={**values["metric"], "scales": scales})
            objective = dataclasses.replace(objective, scales=scales)
        for name, value in values.items():
            if stored[name] != value:
                raise ValueError(
                    f"This trial started with {name}={stored[name]!r}, not "
                    f"{value!r}. Use a new file for new rules"
                )
        return Rules(values, objective)
