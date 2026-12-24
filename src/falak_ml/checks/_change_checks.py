# SPDX-License-Identifier: SUL-1.0
"""Checks whether answers move when nothing that matters has changed."""

from collections import abc
import dataclasses
import textwrap
import time
import warnings

import numpy as np
import pandas as pd

from falak_ml.checks import _case
from falak_ml.checks import _outputs
from falak_ml.checks import _registry
from falak_ml.forecast import _messy_text
from falak_ml.forecast._past_words import amount, listed, plural
from falak_ml.tables import _new_rows

_ALONE = 10
_ROUGH = 50
_NOISE = 1e-6
# Trees jump at a few exact values, so noise may move a few rows.
_JUMPS = 0.02
_VISIBLE = 0.01
_UNSEEN = "never seen before"


def asks_again(check: abc.Callable, steady: bool = True) -> abc.Callable:
    """Wraps a check that asks the model again.

    Args:
        check: Function that receives a case with a model.
        steady: Whether the check means nothing if the answers change from
            one call to the next anyway.
    """

    def run(case: _case.TableCase) -> _registry.Finding:
        """Runs the check if the model can answer it."""
        if not case.replies:
            return _registry.unknown(
                "Stored predictions can't be asked again.",
                "Pass the model itself to run this check.",
            )
        if steady and case.restless:
            return _registry.unknown(
                "The answers change from one call to the next.",
                "Set a random seed, then run this check again.",
            )
        return check(case)

    return run


def reason(error: Exception) -> str:
    """Shortens an error to its first words."""
    text = str(error).strip() or type(error).__name__
    return textwrap.shorten(text, 160, placeholder="...")


def _size(case: _case.TableCase, change: float) -> str:
    """Writes a change of a chance or a number."""
    if case.labels:
        return f"{change * 100:.2g} percentage points"
    return amount(change)


def _verdict(
    case: _case.TableCase,
    after: _outputs.Outputs,
    rows: np.ndarray,
    good: str,
    bad: str,
    next_step: str,
) -> _registry.Finding:
    """Compares new answers with the first ones for the same rows."""
    share, largest = case.moved(case.sampled.take(rows), after)
    if share == 0:
        return _registry.passed(good)
    return _registry.failed(
        f"{share:.0%} of the answers change {bad}, by up to "
        f"{_size(case, largest)}.",
        next_step,
    )


def order(case: _case.TableCase) -> _registry.Finding:
    """Shuffles rows, then columns."""
    rows = np.random.default_rng(0).permutation(len(case.sample))
    found = _verdict(
        case,
        case.ask(case.sample.iloc[rows].reset_index(drop=True)),
        rows,
        "",
        "when the rows are shuffled",
        "Look for a step that uses neighboring rows, and sort by date first.",
    )
    if found.status == _registry.FAIL:
        return found
    if case.subject.width is not None or len(case.inputs) < 2:
        return _registry.passed("Shuffled rows get the same answers.")
    turned = dataclasses.replace(case, inputs=case.inputs[::-1])
    try:
        after = turned.ask(case.sample)
    except Exception:  # pylint: disable=broad-exception-caught
        # Any library may refuse in its own way, and refusing is safe.
        return _registry.passed(
            "Shuffled rows get the same answers. The model refuses columns in "
            "another order."
        )
    return _verdict(
        case,
        after,
        np.arange(len(rows)),
        "Shuffled rows and columns get the same answers.",
        "when the columns come in another order",
        "Pick the columns by name in the training order before predicting.",
    )


def alone(case: _case.TableCase) -> _registry.Finding:
    """Asks for some rows one at a time."""
    rows = np.linspace(0, len(case.sample) - 1, _ALONE).astype(int)
    rows = np.unique(rows)
    parts = [case.ask(case.sample.iloc[[row]]).values for row in rows]
    count = plural(len(rows), "row")
    found = _verdict(
        case,
        _outputs.Outputs(np.concatenate(parts)),
        rows,
        f"{count} get the same answer alone as in a table.",
        "when a row comes alone",
        "Look for averages or scales computed from the rows being predicted. "
        "They must come from the training data.",
    )
    if found.status == _registry.FAIL and case.moments is not None:
        return _registry.unknown(
            f"{found.text} That is right if the model builds on earlier rows.",
            "The check called future shows whether it also reads later rows.",
        )
    return found


def future(case: _case.TableCase) -> _registry.Finding:
    """Hides the later half of the dates and asks again."""
    if case.moments is None:
        return _registry.unknown(
            "No date column was named.", 'Name it with time="date".'
        )
    moments = _case.as_dates(case.sample[case.settings.time]).to_numpy()
    early = np.flatnonzero(moments <= moments[(len(moments) - 1) // 2])
    if len(early) == len(moments):
        return _registry.unknown(
            "Too few dates to hide some.", "Test on more dates."
        )
    return _verdict(
        case,
        case.ask(case.sample.iloc[early]),
        early,
        "Earlier answers stay the same with and without later rows.",
        "when later rows are added",
        "Look for a step that reads rows after the date it predicts.",
    )


def _shaken(frame: pd.DataFrame, names: abc.Sequence[str]) -> pd.DataFrame:
    """Adds a millionth of the usual spread to measured numbers."""
    changed, generator = frame.copy(), np.random.default_rng(0)
    for name in names:
        values = frame[name].astype(float)
        step = _NOISE * values.std() * generator.standard_normal(len(values))
        changed[name] = values + step
    return changed


def noise(case: _case.TableCase) -> _registry.Finding:
    """Changes measured numbers by less than anyone could notice."""
    names = [
        name
        for name in case.inputs
        if pd.api.types.is_float_dtype(case.sample[name])
        and case.sample[name].std() > 0
        and (case.sample[name].dropna() % 1 != 0).any()
    ]
    if not names:
        return _registry.passed("No input is a measured number with decimals.")
    after = case.ask(_shaken(case.sample, names))
    share, largest = case.moved(case.sampled, after, _VISIBLE)
    if share <= _JUMPS:
        count = plural(len(names), "input")
        return _registry.passed(
            f"A millionth more or less in {count} moves "
            f"{share:.1%} of the answers."
        )
    return _registry.failed(
        f"{share:.0%} of the answers move visibly when inputs change by a "
        f"millionth, by up to {_size(case, largest)}.",
        "Look for exact matches with training rows, or very large weights.",
    )


def irrelevant(case: _case.TableCase) -> _registry.Finding:
    """Shuffles the values of columns that must not matter."""
    names = case.settings.irrelevant
    if not names:
        return _registry.unknown(
            "No column was named.",
            'Name columns that must not matter with irrelevant=["name"].',
        )
    used = [name for name in names if name in case.inputs]
    if not used:
        return _registry.passed(f"The model never sees {listed(names)}.")
    changed, generator = case.sample.copy(), np.random.default_rng(0)
    for name in used:
        changed[name] = generator.permutation(changed[name].array)
    return _verdict(
        case,
        case.ask(changed),
        np.arange(len(changed)),
        f"Other values in {listed(used)} leave every answer as it was.",
        f"with {listed(used)}",
        "Train without these columns, and look for others that follow them.",
    )


def repeat(case: _case.TableCase) -> _registry.Finding:
    """Asks the same question twice and looks for changes to the data."""
    given = case.sample[list(case.inputs)]
    if case.subject.width is None:
        handed = given.copy(deep=True)
        case.subject.ask(handed)
        if not (handed.shape == given.shape and handed.equals(given)):
            return _registry.failed(
                "The model changes the table that it is given.",
                "Let it work on a copy, or your data changes with each call.",
            )
    return _verdict(
        case,
        case.ask(case.sample),
        np.arange(len(given)),
        "Asked twice, it gives the same answers.",
        "from one call to the next",
        "Set a random seed, or switch off sampling and dropout.",
    )


def _odd(case: _case.TableCase, after: _outputs.Outputs) -> bool:
    """Finds answers far outside of everything the model usually says."""
    values = after.values[after.usable]
    if case.labels:
        # Blank answers are honest, but chances that don't add up are not.
        return bool(
            (np.isfinite(after.values).all(axis=1) & ~after.usable).any()
        )
    usual = case.sampled.values[case.sampled.usable]
    if len(usual) == 0 or len(values) == 0:
        return False
    room = np.ptp(usual) or max(1.0, abs(usual[0, 0]))
    return bool(
        (values < usual.min() - room).any()
        or (values > usual.max() + room).any()
    )


def _survives(
    case: _case.TableCase, names: abc.Sequence[str], value: object, what: str
) -> _registry.Finding:
    """Replaces one input at a time and looks for errors and nonsense."""
    rows = case.sample.iloc[:_ROUGH]
    broken, strange, why = [], [], ""
    for name in names:
        changed = rows.copy()
        column = changed[name]
        if pd.api.types.is_numeric_dtype(column):
            column = column.astype(float)
        else:
            column = column.astype(object)
        changed[name] = column.where(np.zeros(len(rows), dtype=bool), value)
        try:
            with warnings.catch_warnings():
                # Falak ML names the odd value, which is odd on purpose here.
                warnings.filterwarnings("ignore", _new_rows.CHECK)
                after = case.ask(changed)
        except Exception as error:  # pylint: disable=broad-exception-caught
            # Every library stops in its own way.
            broken.append(name)
            why = why or reason(error)
            continue
        if _odd(case, after):
            strange.append(name)
    if broken:
        return _registry.failed(
            f"It stops with an error for {what} in {_first(broken)}: {why}",
            "Fill or map such values in a step before the model, learned from "
            "the training data.",
        )
    if strange:
        return _registry.failed(
            f"Its answers go far outside the usual range for {what} in "
            f"{_first(strange)}.",
            "Fill or map such values before the model.",
        )
    return _registry.passed(
        f"It answers sensibly for {what} in {_first(list(names))}."
    )


def _first(names: list[str]) -> str:
    """Names at most three inputs."""
    more = [f"{len(names) - 3} more"] if len(names) > 3 else []
    return listed([*map(repr, names[:3]), *more])


def missing(case: _case.TableCase) -> _registry.Finding:
    """Empties one input at a time."""
    return _survives(case, case.inputs, np.nan, "missing values")


def categories(case: _case.TableCase) -> _registry.Finding:
    """Puts a new word into one category input at a time."""
    kept = case.sample[list(case.inputs)]
    names = [
        name
        for name in kept
        if not pd.api.types.is_numeric_dtype(kept[name])
        and not _dated(kept[name])
    ]
    if not names:
        return _registry.passed("The inputs hold no categories.")
    return _survives(case, names, _UNSEEN, "a new category")


def _dated(values: pd.Series) -> bool:
    """Tells dates from words."""
    if pd.api.types.is_datetime64_any_dtype(values):
        return True
    given = values.dropna()
    dates = pd.to_datetime(given, errors="coerce", format="mixed", utc=True)
    return len(given) > 0 and _messy_text.near(dates).notna().mean() > 0.5


def _seconds(ask: abc.Callable, frame: pd.DataFrame, times: int) -> float:
    """Returns the fastest of a few calls."""
    found = []
    for _ in range(times):
        start = time.perf_counter()
        ask(frame)
        found.append(time.perf_counter() - start)
    return min(found)


def length(seconds: float) -> str:
    """Writes a duration in a fitting unit."""
    for unit, size in (("s", 1), ("ms", 1e-3), ("µs", 1e-6)):
        if seconds >= size:
            return f"{seconds / size:.3g} {unit}"
    return "under 1 µs"


def speed(case: _case.TableCase) -> _registry.Finding:
    """Times one row alone and a row within a table."""
    single = _seconds(case.ask, case.sample.iloc[:1], 3)
    each = _seconds(case.ask, case.sample, 1) / len(case.sample)
    count = plural(len(case.sample), "row")
    finding = (
        f"One row alone takes {length(single)}, and {length(each)} in a "
        f"table of {count}"
    )
    limit = case.settings.slowest
    if single > limit:
        return _registry.failed(
            f"{finding}. The limit is {length(limit)}.",
            "Ask for many rows at once, use a smaller model or raise slowest.",
        )
    return _registry.passed(f"{finding}.")
