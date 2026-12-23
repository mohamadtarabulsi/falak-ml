# SPDX-License-Identifier: SUL-1.0
"""Scores each choice that `falak-ml FILE` makes on tables with known answers.

The tables in auto_tables.txt have the column names of well-known public
tables and made-up values. An expert's answer is written beside each column.

    python -m benchmarks.auto_choices [--wrong] [--only NAME]
    python -m benchmarks.auto_choices --held-out
"""

import argparse
import collections
from concurrent import futures
import dataclasses
import itertools
import pathlib
import re
import tempfile

import numpy as np
import pandas as pd

from falak_ml._commands import _guesses
from falak_ml._commands import _questions
from falak_ml.recommend import _events
from falak_ml.tables import _columns

TUNED = pathlib.Path(__file__).with_name("auto_tables.txt")
HELD_OUT = pathlib.Path(__file__).with_name("auto_tables_held_out.txt")
_ROWS = 600
_FREQS = {"d": "D", "w": "W-MON", "m": "MS", "h": "h"}
_PERIODS = {"d": 400, "w": 130, "m": 72, "h": 1500}
_WORDS = (
    "amber birch cedar delta ember fjord grove haven inlet jade knoll lotus "
    "maple north ocean pearl quartz river stone tulip umber valley willow"
).split()
# Kinds of question by the roles that its command has to name.
_ROLES = {
    "table": ("answer",),
    "auto": ("date", "target", "series"),
    "time": ("time", "event"),
    "effect": ("treated", "result"),
    "spend": ("channel", "sales"),
    "recommend": ("customer", "item"),
    "check": ("forecast", "actual"),
    "trial": ("actual", "live", "new"),
    "groups": (),
    "strategy": ("results",),
    "chances": ("chance", "happened"),
    "chain": (),
    "book": (),
}
_FLAGS = {
    "--target": "answer",
    "--duration": "time",
    "--event": "event",
    "--treatment": "treated",
    "--outcome": "result",
    "--sales": "sales",
    "--live": "live",
    "--new": "new",
    "--actual": "actual",
    "--chance": "chance",
}


@dataclasses.dataclass(frozen=True)
class Case:
    """A table and what an expert would do with it.

    Attributes:
        name: Name of the table.
        kinds: Questions that fit first.
        columns: Kind of values by column.
        roles: Columns by role. Those under alt are a second good answer.
    """

    name: str
    kinds: list[str]
    columns: dict[str, str]
    roles: dict[str, list[str]]


def cases(path: pathlib.Path = TUNED) -> list[Case]:
    """Reads a list of tables."""
    found = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("#"):
            continue
        name, kinds, rest = (part.strip() for part in line.split("|"))
        columns, roles = {}, collections.defaultdict(list)
        for part in rest.split():
            column, values, given = re.fullmatch(
                r"(.+):(\w+)(?:=(.+))?", part
            ).groups()
            columns[column] = values
            for role in (given or "").split(","):
                roles[role].append(column)
        found.append(Case(name, kinds.split(), columns, roles))
    return found


def _values(kind: str, count: int, rng: np.random.Generator):
    """Makes one column."""
    size = int(re.sub(r"\D", "", kind) or 0)
    if kind[0] == "c":
        words = [f"{_WORDS[i % 23]}{i // 23}" for i in range(size)]
        return rng.choice(words, count)
    if kind[0] == "i" and size:
        return rng.integers(1, size + 1, count)
    if kind[0] == "u":
        return 10_000 + rng.integers(1, size + 1, count)
    days = pd.Timestamp("2025-01-01") + pd.to_timedelta(
        rng.integers(0, 500 * 86_400, count), unit="s"
    )
    strikes = 500 + 5 * np.arange(count)
    makers = {
        "occ": lambda: [
            f"SPY260116{side}{1000 * strike:08d}"
            for strike in strikes
            for side in "CP"
        ][:count],
        "r": lambda: rng.normal(0.02, 1, count).round(4),
        "p": lambda: rng.uniform(0.02, 0.98, count).round(3),
        "q": lambda: rng.integers(2, 99, count),
        "id": lambda: 100_000 + rng.permutation(count),
        "key": lambda: [f"K{i:06d}" for i in rng.permutation(count)],
        "n": lambda: rng.lognormal(4, 0.6, count).round(2),
        "yn": lambda: rng.choice(["No", "Yes"], count, p=[0.7, 0.3]),
        "b": lambda: (rng.random(count) < 0.3).astype(int),
        "y": lambda: rng.integers(1990, 2026, count),
        "t": lambda: [" ".join(rng.choice(_WORDS, 9)) for _ in range(count)],
        "d": lambda: days.strftime("%Y-%m-%d"),
        "x": lambda: days.strftime("%Y-%m-%d %H:%M:%S"),
    }
    return makers[kind]()


def table(case: Case) -> pd.DataFrame:
    """Makes the values of a table."""
    rng = np.random.default_rng(len(case.name))
    dates = case.roles.get("date", [])
    if not dates:
        return pd.DataFrame(
            {
                name: _values(kind, _ROWS, rng)
                for name, kind in case.columns.items()
            }
        )
    kind = case.columns[dates[0]]
    days = pd.date_range(
        "2023-01-02", periods=_PERIODS[kind], freq=_FREQS[kind]
    )
    series = case.roles.get("series", [])
    codes = [range(int(case.columns[name][1:])) for name in series]
    rows = pd.MultiIndex.from_product([*codes, days]).to_frame(index=False)
    data = {}
    for name, values in case.columns.items():
        if name == dates[0]:
            data[name] = rows.iloc[:, -1].astype(str)
        elif values[0] == "s":
            place = series.index(name) if name in series else 0
            data[name] = [f"{name[:3]}_{code}" for code in rows[place]]
        else:
            data[name] = _values(values, len(rows), rng)
    frame = pd.DataFrame(data)
    # Forecasts lie near what came of them.
    for role in ("forecast", "live", "new"):
        for name in case.roles.get(role, []):
            noise = rng.normal(1, 0.1, len(frame))
            frame[name] = (frame[case.roles["actual"][0]] * noise).round(1)
    return frame


def _kind(command: tuple) -> str:
    """Names the kind of question behind a command."""
    names = {
        "time-to-event": "time",
        "check-forecasts": "check",
        "model-trial": "trial",
        "check-strategy": "strategy",
        "check-chances": "chances",
        "options": "chain",
        "order-book": "book",
        "can-predict": "auto",
    }
    if command[0] == "effect":
        return "spend" if "--spend" in command else "effect"
    return names.get(command[0], command[0])


def _picked(command: tuple) -> dict[str, list[str]]:
    """Reads the columns that a command names."""
    words = [getattr(part, "default", part) for part in command]
    found = {
        _FLAGS[flag]: [value]
        for flag, value in zip(words, words[1:])
        if flag in _FLAGS
    }
    for flag, role in (("--spend", "channel"), ("--returns", "results")):
        if flag in words:
            rest = words[words.index(flag) + 1 :]
            found[role] = list(
                itertools.takewhile(lambda word: word[:2] != "--", rest)
            )
    if command[0] == "check-chances":
        found["happened"] = found.pop("result")
    return found


def _listed(columns) -> list[str]:
    """Returns column names as a list."""
    return [columns] if isinstance(columns, str) else list(columns or [])


def picks(case: Case, frame: pd.DataFrame, questions: list) -> dict:
    """Collects the columns that Falak ML picks for the expert's question."""
    wanted = case.kinds[0]
    if wanted == "auto":
        plan, _ = _guesses.periods(frame, _columns.convert(frame))
        roles = ("date", "target", "series")
        return {role: _listed(plan.values.get(role)) for role in roles}
    if wanted == "recommend":
        try:
            found = _events.find_columns(frame, {})
        except ValueError:
            return {}
        return {role: _listed(found.get(role)) for role in _ROLES[wanted]}
    for question in questions:
        if _kind(question.command) == wanted:
            return _picked(question.command)
    return {}


def score(case: Case, folder: str) -> dict[str, tuple[bool, str]]:
    """Returns whether each choice is right, and what it was."""
    frame, path = table(case), pathlib.Path(folder, f"{case.name}.csv")
    frame.to_csv(path, index=False)
    questions = _questions.overview(path).questions
    first = _kind(questions[0].command)
    result = {"first question": (first in case.kinds, first)}
    found = picks(case, pd.read_csv(path), questions)
    for role in _ROLES[case.kinds[0]]:
        right, given = set(case.roles.get(role, [])), found.get(role, [])
        good = set(given) == right
        if role in ("answer", "target", "result") and len(given) == 1:
            good = given[0] in right | set(case.roles.get("alt", []))
        # The check of old forecasts names no columns in its command.
        if not found and first == "check":
            continue
        result[role] = (good, ", ".join(map(str, given)) or "nothing")
    return result


def main() -> None:
    """Prints the share of right choices, and the wrong ones if asked."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--wrong", action="store_true")
    group.add_argument("--held-out", action="store_true")
    options = parser.parse_args()
    listed = cases(HELD_OUT if options.held_out else TUNED)
    totals = collections.defaultdict(list)
    chosen = [c for c in listed if options.only in (None, c.name)]
    with (
        tempfile.TemporaryDirectory() as folder,
        futures.ProcessPoolExecutor() as pool,
    ):
        scores = pool.map(score, chosen, [folder] * len(chosen))
        for case, found in zip(chosen, scores):
            for role, (good, given) in found.items():
                totals[role].append(good)
                if options.wrong and not good:
                    print(f"{case.name}: {role} was {given}")
    for role, good in totals.items():
        print(f"{role:15} {sum(good):4} of {len(good)}")


if __name__ == "__main__":
    main()
