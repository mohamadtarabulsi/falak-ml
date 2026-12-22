# SPDX-License-Identifier: SUL-1.0
"""Build a predictor with selected recipes refreshed on its current panel."""

from collections import abc
import copy
import dataclasses

from falak_ml.forecast import _predictor_selection as selection
from falak_ml.forecast import _predictor_transfer as transfer
from falak_ml.forecast import _short_series
from falak_ml.forecast.predictor import Predictor


def _remap(mapping, labels):
    if mapping is None:
        return None
    return {labels.get(key, key): value for key, value in mapping.items()}


def _evidence(rows, labels):
    if rows is None or rows.empty:
        return rows
    return rows.assign(
        model=rows["model"].map(lambda name: labels.get(name, name))
    )


def _stages(stages, labels):
    if stages is None:
        return None
    # Prior votes refer to earlier stages by position.
    return [
        {
            **stage,
            "base_votes": _remap(stage["base_votes"], labels),
            "counts": _remap(stage["counts"], labels),
        }
        for stage in stages
    ]


def _choice(choice, labels):
    """Follows the preferred candidate to its new name."""
    if choice is None:
        return None
    name = labels.get(choice.preferred, choice.preferred)
    return dataclasses.replace(choice, preferred=name)


def refit_predictor(
    predictor: Predictor,
    *,
    models: str | abc.Sequence[str] | None = None,
    suffix: str = "_FULL",
) -> Predictor:
    """Refreshes selected candidates on the full active history in a new copy.

    Series that have reached min_history join the training when every
    candidate is refreshed. Otherwise they stay apart, because all candidates
    must follow the same series.

    Args:
        predictor: A fitted predictor, optionally updated or transferred.
        models: Candidate name, unique names or None for all. The name
            "ensemble" selects every candidate with nonzero votes.
        suffix: Nonblank suffix appended to each refreshed candidate name.

    Returns:
        An independently updatable predictor. Unselected candidates stay in
        place. Weights, validation and calibration evidence, search reports
        and fit times refer to the original fit under the remapped labels.
        Fixed pretrained recipes consume the latest context with no training.

    Raises:
        ValueError: For an unfitted predictor, invalid names or name clashes.
    """
    # pylint: disable=protected-access
    state = predictor._state
    _short_series.reject(predictor, "refit_predictor", ("missing_inputs",))
    if not isinstance(suffix, str) or not suffix.strip():
        raise ValueError("Expected a nonblank string suffix")
    requested = selection.names(state, models)
    selected = selection.select(state, requested).members
    labels = {name: name + suffix for name in selected}
    reserved = set(state.members) | set(state.failures or ()) | {"ensemble"}
    if reserved.intersection(labels.values()):
        raise ValueError("Refit suffix would collide with an existing name")
    if len(selected) == len(state.members):
        state = transfer.retrained(predictor._config, state)
        refreshed = state.members
    else:
        recipes = {name: state.recipes[name] for name in selected}
        refreshed = transfer.refit(
            predictor._config,
            dataclasses.replace(state, recipes=recipes),
            state.history,
        )
    result = copy.copy(predictor)
    result._fit = dataclasses.replace(
        state,
        members=_remap({**state.members, **refreshed}, labels),
        recipes=_remap(state.recipes, labels),
        counts=_remap(state.counts, labels),
        timings=_remap(state.timings, labels),
        validation=_evidence(state.validation, labels),
        calibration=_evidence(state.calibration, labels),
        stages=_stages(state.stages, labels),
        choice=_choice(state.choice, labels),
    )
    return result
