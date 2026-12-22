# SPDX-License-Identifier: SUL-1.0
"""Every choice of a complete forecast, kept in a file that can be edited."""

from collections import abc
import dataclasses
import json
import os
import pathlib
import types
import typing
from typing import Any

from falak_ml.forecast import _remote

_VERSION = 1


def _said(help_text: str) -> Any:
    """Declares a setting with the sentence that explains it."""
    # Used only in the class body below.
    # pylint: disable-next=invalid-field-call
    return dataclasses.field(metadata={"help": help_text})


def _fits(value: Any, hint: Any) -> bool:
    """Tells whether a value from a file has the declared type."""
    kind, inner = typing.get_origin(hint), typing.get_args(hint)
    if kind is types.UnionType:
        return any(_fits(value, option) for option in inner)
    if kind is not None:
        if not isinstance(value, kind):
            return False
        return _all_fit(value.items() if kind is dict else value, inner)
    if isinstance(value, bool):
        return hint is bool
    return isinstance(value, (int, float) if hint is float else hint)


def _all_fit(items: abc.Iterable[Any], hints: tuple[Any, ...]) -> bool:
    """Checks the entries of a list, or the pairs of a mapping."""
    if len(hints) == 1:
        return all(_fits(item, hints[0]) for item in items)
    return all(
        all(_fits(part, hint) for part, hint in zip(pair, hints))
        for pair in items
    )


@dataclasses.dataclass(frozen=True, kw_only=True)
class Settings:
    """All choices that turn a table into a forecast.

    auto fills in every field and advanced uses them exactly as they are.
    Use dataclasses.replace to change some of them, or save the settings and
    edit the file.
    """

    horizon: int | str = _said(
        "Number of periods to forecast, or a time such as 1 month"
    )
    date: str | list[str] = _said(
        "Column with the dates, or the year, month and day columns"
    )
    target: str | list[str] = _said(
        "Column to forecast, several columns with one series each, or 'rows' "
        "for the number of rows"
    )
    series: list[str] = _said(
        "Columns that name a series, or an empty list for a single one"
    )
    freq: str | int = _said("Calendar, such as D, W-SUN, MS or h")
    combine: str | None = _said(
        "How to turn several rows of a period into one, such as sum or mean"
    )
    empty: float | None = _said(
        "Target for a period without rows when combining, or null"
    )
    stock: str | None = _said(
        "Column with the units left at the end of each period, or null"
    )
    fix: list[str] = _said("Repairs of clean_data to apply")
    known: list[str] = _said("Number columns filled in for future dates")
    past: list[str] = _said("Number columns known only up to today")
    static: list[str] = _said("Number columns that never change in a series")
    categorical: list[str] = _said("Text columns that never change in a series")
    flags: dict[str, list[str]] = _said(
        "Text columns turned into one 0 or 1 column for each listed word. With "
        "an empty word, a blank counts as no"
    )
    max_gap: int = _said("Most missing periods in a row to fill in training")
    cut_gaps: bool = _said(
        "Whether to use only the rows after a longer gap, or else stop"
    )
    keep_ended: bool = _said(
        "Whether to learn from series that stopped, or else leave them out"
    )
    skip_closed: bool = _said(
        "Whether to leave out weekdays on which a series usually has no value"
    )
    min_history: int = _said("Rows that a series needs to join training")
    metric: str = _said("Error that ranks the models")
    season: int = _said("Rows per season, such as 7 for daily data")
    preset: str | None = _said("Set of models to compare, or null")
    models: list[str] = _said("Names of more models to compare")
    weights: dict[str, float] = _said(
        "Your own mix of the models, or empty for the best one on past dates"
    )
    windows: int = _said("Past dates on which the models are compared")
    calibration_windows: int = _said("Past dates that set the ranges")
    level: float = _said("Share of outcomes that a range should hold")
    lowest: float | None = _said("Smallest value the target can take, or null")
    time_limit: float | None = _said("Seconds for comparing models, or null")
    trust: str = _said("Trust report: quick, full or none")

    def __post_init__(self) -> None:
        check(vars(self))

    def save(self, path: str | os.PathLike[str]) -> None:
        """Writes a JSON file with one line per setting.

        Args:
            path: New file. An existing one is not replaced.
        """
        body = {"version": _VERSION, **dataclasses.asdict(self)}
        with pathlib.Path(path).open("x", encoding="utf-8") as stream:
            json.dump(body, stream, indent=2)
            stream.write("\n")

    @classmethod
    @_remote.reads
    def load(
        cls, path: str | os.PathLike[str], *, sha256: str | None = None
    ) -> "Settings":
        """Reads a file written by save, with any edits made since.

        Args:
            path: JSON file.

        Raises:
            ValueError: If settings are missing or unknown.
        """
        body = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
        if not isinstance(body, dict) or body.pop("version", 1) != _VERSION:
            raise ValueError(f"{path} does not hold settings of version 1")
        return read(body)


def check(values: abc.Mapping[str, Any]) -> None:
    """Explains a value of the wrong type."""
    hints = typing.get_type_hints(Settings)
    for name, value in values.items():
        if not _fits(value, hints[name]):
            said = Settings.__dataclass_fields__[name].metadata["help"]
            raise ValueError(f"{name} cannot be {value!r}. {said}")


def missing(values: abc.Mapping[str, Any]) -> str:
    """Explains every setting that is absent or not a setting."""
    fields = {field.name: field for field in dataclasses.fields(Settings)}
    said = {name: field.metadata["help"] for name, field in fields.items()}
    lines = [
        f"  {name}: {text}" for name, text in said.items() if name not in values
    ]
    if lines:
        return "\n".join(
            ["Nothing is decided for you here. Still open:", *lines]
        )
    unknown = [name for name in values if name not in fields]
    if unknown:
        return f"Unknown settings {unknown}. Choose from {list(fields)}"
    return ""


def read(values: "Settings | abc.Mapping[str, Any]") -> Settings:
    """Checks a mapping of settings.

    Raises:
        ValueError: If settings are missing or unknown.
    """
    if isinstance(values, Settings):
        return values
    values = {k: v for k, v in values.items() if k != "version"}
    problems = missing(values)
    if problems:
        raise ValueError(problems)
    return Settings(**values)
