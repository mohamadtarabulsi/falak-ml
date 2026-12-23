# SPDX-License-Identifier: SUL-1.0
"""Gives an assistant every question that falak-ml FILE can answer."""

from collections import abc
import contextlib
import io
import pathlib

import pandas as pd

from falak_ml.assistant import _files
from falak_ml.assistant import _texts
from falak_ml.assistant import _words
from falak_ml.assistant import access
from falak_ml.forecast import _exact_csv

_NEXT = (
    "Choose the question that fits what the user wants and call "
    "answer_question with its number. Pass a text for each entry of ask, in "
    "that order. Ask the user if you don't know one."
)
_READ = (
    "Explain the report in plain words, with its warnings. Read the tables "
    "with open_result."
)
_TABLES = 3
_LINES = 5


def _questions(place: pathlib.Path) -> tuple[list, pd.DataFrame | None]:
    """Returns the questions that don't open a model, and the table."""
    # Reading the command line takes long, so it waits until it is needed.
    # pylint: disable-next=import-outside-toplevel
    from falak_ml._commands import _questions as menu

    found = menu.overview(place)
    # A model can run code, and settings have a tool of their own.
    questions = [
        entry
        for entry in found.questions
        if "--trusted" not in entry.command
        and entry.command[0] not in ("find", "advanced")
    ]
    return questions, found.table


def _blanks(command: abc.Iterable) -> list:
    """Returns the parts of a command that have to be filled in."""
    return [part for part in command if not isinstance(part, str)]


def _asked(blank) -> str:
    """Writes what to ask, with the best guesses."""
    usual = " or ".join(blank.likely) or blank.default
    return f"{blank.prompt} ({blank.kind}{usual and f', usually {usual}'})"


def offered(source: str) -> dict:
    """Lists what a table can answer.

    Args:
        source: Table to look at.
    """
    with _files.local(source) as place:
        found, _ = _questions(place)
    rows = []
    for number, entry in enumerate(found, 1):
        asked = [_asked(blank) for blank in _blanks(entry.command)]
        rows.append([number, _words.plain(entry.text, 200), "; ".join(asked)])
    table = pd.DataFrame(rows, columns=["question", "text", "ask"])
    return {
        "next": _NEXT,
        "from_file": {
            "file": _words.plain(source, access.LONGEST_PATH),
            "questions": _texts.table(table, len(table), longest=400),
        },
    }


def _given(blank, text: str, allowed: access.Access) -> list[str]:
    """Checks one answer. Files must lie in the allowed folders."""
    # pylint: disable-next=import-outside-toplevel
    from falak_ml._commands import start

    text = text.strip() or blank.default
    if blank.kind == "file" and text:
        text = allowed.table(text)
    # An answer must not turn into an option such as --trusted.
    found = [] if text.startswith("-") else start.match(text, blank)
    if not found:
        choices = f" Choose from {list(blank.options)}" * bool(blank.options)
        shown = repr(text or "No answer")
        raise ValueError(f"{blank.prompt} {shown} does not fit.{choices}")
    return found


def _filled(entry, answers: list[str], folders: list[str]) -> list[list[str]]:
    """Puts the answers into the parts of a command."""
    allowed, rest = access.Access(folders), list(answers)
    parts = []
    for part in entry.command:
        if isinstance(part, str):
            parts.append([part])
        else:
            given = rest.pop(0) if rest else ""
            parts.append(_given(part, given, allowed))
    if rest:
        raise ValueError(f"This question takes no more answers than {answers}")
    return parts


def _shown(folder: str) -> dict:
    """Returns the report and the first rows of some tables."""
    place = pathlib.Path(folder)
    # An order plan has a text of its own beside the report on the forecast.
    texts = [place / "orders.txt", place / "report.txt"]
    text = next(filter(pathlib.Path.exists, texts)).read_text(encoding="utf-8")
    parts = {"report": _words.lines(text)}
    tables = sorted(place.glob("*.csv"), key=lambda path: path.stat().st_size)
    for path in tables[:_TABLES]:
        with contextlib.suppress(pd.errors.EmptyDataError):
            table = _exact_csv.read(path)
            parts[path.name] = _texts.table(table, _LINES)
    return parts


def answer(
    source: str,
    question: int,
    answers: list[str],
    *,
    folders: list[str],
    folder: str,
    said: abc.Callable[..., None],
) -> dict:
    """Answers one of the questions and saves everything.

    Args:
        source: Table to use.
        question: Number from offered.
        answers: What to fill in, in the order in which it is asked.
        folders: Folders that the user allowed.
        folder: New folder for the results.
        said: Receives the current step.
    """
    # pylint: disable-next=import-outside-toplevel
    from falak_ml._commands import _decisions

    # pylint: disable-next=import-outside-toplevel
    from falak_ml._commands import start

    printed = io.StringIO()
    with _files.local(source) as place:
        found, table = _questions(place)
        if not 1 <= question <= len(found):
            raise ValueError(f"question must be from 1 to {len(found)}")
        filled = _filled(found[question - 1], answers, folders)
        command = [value for values in filled for value in values]
        rows = _decisions.chosen(found, question, filled, True, table)
        said("Working on the answer")

        def write(draft: pathlib.Path) -> None:
            with contextlib.redirect_stdout(printed):
                start.run([*command, "--output", str(draft)])
            if not (report := draft / "report.txt").exists():
                text = printed.getvalue().replace(str(draft), "this folder")
                report.write_text(text, encoding="utf-8")
            _decisions.save(draft, rows)

        done = _files.save(folder, write, said)
    files = sorted(path.name for path in pathlib.Path(done).iterdir())
    return {
        "files": files,
        "next": _READ,
        "from_file": {"folder": done, **_shown(done)},
    }


def guide(words: str) -> dict:
    """Finds the commands and guides that fit a description."""
    # pylint: disable-next=import-outside-toplevel
    from falak_ml._commands import find

    known = find.guides()
    commands = {page: name for name, (page, _) in find.QUESTIONS.items()}
    return {
        "from_file": {
            "guides": [
                {
                    "title": known[page][0],
                    "about": _words.plain(known[page][1], 300),
                    "address": f"{find.ADDRESS}{page}/",
                    "command": commands.get(page, ""),
                }
                for page in find.search(words)
            ]
        }
    }
