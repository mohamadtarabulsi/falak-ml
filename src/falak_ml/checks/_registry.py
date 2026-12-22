# SPDX-License-Identifier: SUL-1.0
"""Keeps the list of checks and lets other packages add to it."""

from collections import abc
import dataclasses
import importlib
from typing import Any

import pandas as pd

from falak_ml.forecast import _trust_checks

PASS, FAIL, UNKNOWN = (
    _trust_checks.PASS,
    _trust_checks.FAIL,
    _trust_checks.UNKNOWN,
)
CLASSES = ("binary", "multiclass")
TABLES = (*CLASSES, "regression")
FORECAST = "forecast"
# Packages that add checks for a task of the same name when imported.
OTHERS = ("survival", "recommend", "effects", "groups")


@dataclasses.dataclass(frozen=True)
class Finding:
    """What one check found.

    Attributes:
        status: pass, fail or not checked.
        text: The result in one or two sentences, with the main number.
        next_step: What to do about it. Empty for a pass.
    """

    status: str
    text: str
    next_step: str = ""


def passed(text: str) -> Finding:
    """Reports that a check found no problem."""
    return Finding(PASS, text)


def failed(text: str, next_step: str) -> Finding:
    """Reports a problem and what to do about it."""
    return Finding(FAIL, text, next_step)


def unknown(text: str, next_step: str) -> Finding:
    """Reports that a check could not decide, and what it needs."""
    return Finding(UNKNOWN, text, next_step)


@dataclasses.dataclass(frozen=True)
class _Check:
    """One entry of the list."""

    name: str
    title: str
    run: abc.Callable[[Any], Finding]
    tasks: tuple[str, ...]


# One entry per task and name, so a check can differ between tasks.
_CHECKS: dict[tuple[str, str], _Check] = {}
# Functions that build the case for models of other packages, by task.
PREPARE: dict[str, abc.Callable[..., Any]] = {}


def register(
    name: str,
    title: str,
    run: abc.Callable[[Any], Finding],
    *,
    tasks: abc.Sequence[str],
) -> None:
    """Adds a check, or replaces the one with the same name and task.

    check_model runs it for every model with one of the given tasks. A task of
    your own is a new word, such as "photos". check_model learns it from its
    task argument or from an attribute check_task on the model.

    Args:
        name: Short name that users pass in checks.
        title: What must hold, in one line, such as "Beats a trivial guess".
        run: Function that receives a Case and returns passed, failed or
            unknown. It must not change the model or the data.
        tasks: Tasks that the check applies to.
    """
    if not name or not title or not callable(run) or isinstance(tasks, str):
        raise ValueError("Expected a name, a title, a function and tasks")
    for task in tasks:
        _CHECKS[task, name] = _Check(name, title, run, tuple(tasks))


def reuse(names: abc.Sequence[str], source: str, task: str) -> None:
    """Runs checks of one task for another as well."""
    for name in names:
        item = _CHECKS[source, name]
        register(name, item.title, item.run, tasks=[task])


def load(tasks: abc.Iterable[str | None]) -> None:
    """Imports the packages that add the checks of these tasks."""
    for name in {*tasks} & {*OTHERS}:
        importlib.import_module(f"falak_ml.{name}")


def checks(task: str | None = None) -> pd.DataFrame:
    """Lists the checks to choose from.

    Args:
        task: Only list checks for binary, multiclass, regression, forecast
            or another registered task.

    Returns:
        One row per check with its name, what must hold and the tasks.
    """
    load(OTHERS if task is None else [task])
    found = [
        {
            "name": item.name,
            "what must hold": item.title,
            "tasks": ", ".join(item.tasks),
        }
        for item in dict.fromkeys(_CHECKS.values())
        if task is None or _CHECKS.get((task, item.name)) == item
    ]
    return pd.DataFrame(found, columns=["name", "what must hold", "tasks"])


def expect(model: Any, task: str, kind: str) -> None:
    """Raises an error unless a model belongs to the package of a task."""
    if getattr(model, "check_task", None) != task:
        raise ValueError(
            f"Checks for task {task!r} need a fitted {kind}, not "
            f"{type(model).__name__}. Pass one, or register checks of your "
            "own for a task with another name"
        )


def known(task: str) -> str:
    """Returns a task that has at least one check."""
    names = {name for name, _ in _CHECKS}
    if task not in names:
        raise ValueError(f"No checks for task {task!r}. Known: {sorted(names)}")
    return task


def select(names: abc.Sequence[str] | None, task: str) -> list[_Check]:
    """Returns the named checks, or all that apply to the task."""
    allowed = {
        name: item for (kind, name), item in _CHECKS.items() if kind == task
    }
    if names is None:
        return list(allowed.values())
    if isinstance(names, str):
        raise ValueError(f"Pass a list, such as checks=[{names!r}]")
    strange = [name for name in names if name not in allowed]
    if strange or not names:
        raise ValueError(
            f"No check {strange} for {task}. Choose from {list(allowed)}"
        )
    return [allowed[name] for name in names]
