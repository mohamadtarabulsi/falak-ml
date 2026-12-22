# SPDX-License-Identifier: SUL-1.0
"""Isolate model exceptions during optional best-effort validation."""

import contextlib
import contextvars

import pandas as pd

_ACTIVE = contextvars.ContextVar("capture_estimator_errors", default=False)
_PLACE = contextvars.ContextVar("place_of_candidate", default=None)
_COLUMNS = ("model", "stage", "error", "message")
_STAGES = (
    "fit",
    "predict",
    "forecast",
    "transform",
    "refit",
    "validation",
)


class EstimatorFailure(Exception):
    """A failure at an estimator boundary, after preparing its inputs."""

    def __init__(self, stage, error):
        message = " ".join(str(error).split())[:512]
        self.details = {
            "stage": stage,
            "error": type(error).__name__,
            "message": message,
        }
        super().__init__(message)


class Unfinished(EstimatorFailure):
    """A model that was still in validation when the time was over."""

    def __init__(self, done, total):
        reason = (
            f"time_limit was over after {done} of {total} validation steps. "
            "Allow more time or exclude this model"
        )
        super().__init__("validation", TimeoutError(reason))


def call(stage, function, *args, **kwargs):
    """Tags any error raised inside a model's fit or forecast call.

    A model that handles an error of another model, such as a fallback, must
    see that error unchanged. Tagging is therefore off within the call.
    """
    if not _ACTIVE.get():
        return function(*args, **kwargs)
    token = _ACTIVE.set(False)
    try:
        return function(*args, **kwargs)
    except Exception as error:
        raise EstimatorFailure(stage, error) from error
    finally:
        _ACTIVE.reset(token)


@contextlib.contextmanager
def checking(stage):
    """Tags an error found while checking what a model returned."""
    try:
        yield
    except Exception as error:
        if not _ACTIVE.get():
            raise
        raise EstimatorFailure(stage, error) from error


def named(name, function, place=None):
    """Lets errors of a function carry the model's name and its last place.

    Args:
        name: Name of the candidate in the lineup.
        function: Validates or fits this candidate.
        place: Where the function works, until window() names a date.

    Returns:
        The function with a note on every error that it raises.
    """

    def run(*args, **kwargs):
        reached = [place]
        token = _PLACE.set(reached)
        try:
            return function(*args, **kwargs)
        except Exception as error:
            places = [f"Model {name!r}", *filter(None, reached)]
            error.add_note(", ".join(places))
            raise
        finally:
            _PLACE.reset(token)

    return run


def window(origin):
    """Records the start of the window that a candidate now forecasts."""
    reached = _PLACE.get()
    if reached is not None:
        reached[0] = f"window starting {origin}"


def capture(validate, lineup):
    """Enables tagging only in this validation context."""
    token = _ACTIVE.set(True)
    try:
        return validate(lineup)
    finally:
        _ACTIVE.reset(token)


def nobody(summary, failures):
    """Builds the error for a run without a usable candidate."""
    reasons = []
    for name, row in (failures or {}).items():
        stage, error, message = (row[key] for key in _COLUMNS[1:])
        reasons.append(f"{name!r} failed in {stage} with {error}: {message}")
    return ValueError(". ".join([summary, "; ".join(reasons)]))


def described(name, encode, recipe):
    """Writes a recipe as data, or says how else to save the model."""
    try:
        return encode(recipe)
    except ValueError as error:
        raise ValueError(
            f"Model {name!r} cannot be saved with data_only=True. Leave that "
            "out to store Python objects, and open the file with trusted=True"
        ) from error


def report(failures):
    """Returns an independent frame, including when no candidate failed."""
    rows = [dict(model=key, **row) for key, row in (failures or {}).items()]
    return pd.DataFrame(rows, columns=_COLUMNS)


def _readable(row):
    """Returns whether a saved record holds every field of a failure."""
    return (
        isinstance(row, dict)
        and set(row) == set(_COLUMNS[1:])
        and all(isinstance(value, str) for value in row.values())
        and row["stage"] in _STAGES
        and row["error"] != ""
        and len(row["message"]) <= 512
    )


def decode(data, members, compared=()):
    """Checks saved diagnostics without reconstructing exceptions.

    A model that finished the comparison can only fail afterwards.
    """
    if data is None:
        return None
    if not isinstance(data, dict) or any(
        not isinstance(name, str)
        or not name.strip()
        or name in members
        or name == "ensemble"
        or not _readable(row)
        or (name in compared and row["stage"] != "refit")
        for name, row in data.items()
    ):
        raise ValueError("Invalid failed model diagnostics")
    return data


def policy(on_error: str):
    """Allocate candidate failure records only for opt-in isolation."""
    if not isinstance(on_error, str) or on_error not in ("raise", "skip"):
        raise ValueError("on_error must be 'raise' or 'skip'")
    return {} if on_error == "skip" else None
