# SPDX-License-Identifier: SUL-1.0
"""Prepare a selected forecast blend for deployment."""

from collections import abc
import copy
import dataclasses

from falak_ml.forecast.predictor import Predictor


def compact_predictor(
    predictor: Predictor, *, keep: str | abc.Sequence[str] = ()
) -> Predictor:
    """Keeps ensemble members and any requested alternatives without refitting.

    Args:
        predictor: A fitted predictor, optionally updated or transferred.
        keep: Additional candidate name or sequence of unique names. The
            ensemble and every candidate with votes are always retained.

    Returns:
        A predictor with independent update and refit state. Its validation
        and calibration rows cover only the retained candidates and ensemble.
        Search totals describe the original fit. The full training history
        is still present, including any stored source calibration targets.

    Raises:
        ValueError: If the predictor is unfitted or keep contains an unknown
            or repeated candidate name.
    """
    # As in Predictor.transfer, share immutable fitted state until an update
    # replaces it. Copying all members could also copy unused large networks.
    # pylint: disable=protected-access
    state = predictor._state
    if isinstance(keep, str):
        keep = (keep,)
    if (
        not isinstance(keep, abc.Sequence)
        or any(
            not isinstance(name, str) or name not in state.members
            for name in keep
        )
        or len(set(keep)) != len(keep)
    ):
        raise ValueError("keep must specify unique fitted candidate names")
    selected = set(state.counts).union(keep)

    def retain(mapping):
        if mapping is None:
            return None
        return {
            name: value for name, value in mapping.items() if name in selected
        }

    def evidence(rows):
        if rows is None:
            return None
        mask = rows["model"].isin(selected | {"ensemble"})
        return rows.loc[mask].reset_index(drop=True)

    result = copy.copy(predictor)
    result._fit = dataclasses.replace(
        state,
        members=retain(state.members),
        recipes=retain(state.recipes),
        validation=evidence(state.validation),
        calibration=evidence(state.calibration),
        timings=retain(state.timings),
        stages=state.stages if selected == set(state.members) else None,
    )
    return result
