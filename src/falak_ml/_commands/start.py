# SPDX-License-Identifier: SUL-1.0
"""Asks what the user wants to know about a file, then answers it."""

from __future__ import annotations

import argparse
from collections import abc
import importlib
import os
import pathlib
import shlex
import subprocess
import sys
import typing

from falak_ml import _commands

if typing.TYPE_CHECKING:
    from falak_ml._commands import _asking
    from falak_ml._commands import _decisions
    from falak_ml._commands import _questions
    from falak_ml._commands import _wishes

HELP = "Say what a file can answer, and answer it (the same as falak-ml FILE)"

_ENDINGS = {"auto": "forecast", "explore": "answers"}
_MODELS = (".falak", ".joblib", ".pkl", ".onnx")
# These print their answer and write no folder.
_PRINTED = ("find",)
# Trying every column takes the place of these questions, or comes after them.
_REPLACED = ("table", "groups")
_BEFORE = ("time-to-event", "effect")
_AGAIN = "Please type one of: "
_WRONG = {
    "file": "No such file. Type its name, such as stock.csv",
    "text": "Please type an answer",
}
_SHOWN = 12


def routed(arguments: abc.Sequence[str]) -> list[str]:
    """Turns falak-ml sales.csv into falak-ml start sales.csv."""
    first = arguments[0] if arguments else ""
    is_file = not first.startswith("-") and pathlib.PurePath(first).suffix
    return ["start", *arguments] if is_file else list(arguments)


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """Declares the file, the answer known beforehand and the folder."""
    parser.add_argument("file", type=pathlib.Path, help="table or saved model")
    parser.add_argument(
        "wish",
        nargs="*",
        help='what you want to know, such as "who will leave?"',
    )
    parser.add_argument(
        "--answer",
        type=int,
        metavar="NUMBER",
        help="question to answer, without asking which one",
    )
    parser.add_argument(
        "--trusted",
        action="store_true",
        help="open a saved model without asking whether you trust its author",
    )
    parser.add_argument(
        "--ask",
        action="store_true",
        help="show the questions first instead of answering the likeliest one",
    )
    parser.add_argument(
        "--minutes",
        type=float,
        help="longest time for a forecast or for predictions (default: 5 for "
        "predictions)",
    )
    parser.add_argument(
        "--output",
        type=pathlib.Path,
        help="new folder for the results (default: named after the question)",
    )


def _names(blank: _asking.Blank) -> dict[str, str]:
    """Lists what the user can type for each option, in lower case."""
    known = {name.strip().casefold(): name for name in blank.options}
    numbers = {str(n): name for n, name in enumerate(blank.likely, 1)}
    # A column that is called 1 goes before the first guess.
    return {**numbers, **known}


def match(text: str, blank: _asking.Blank) -> list[str]:
    """Reads one answer, or returns nothing if it doesn't fit."""
    if blank.kind == "file":
        return [text] if pathlib.Path(text).is_file() else []
    if blank.kind == "text":
        return [text] if text else []
    known = _names(blank)
    several = text.split(",") if blank.kind == "names" else [text]
    names = [known.get(part.strip().casefold()) for part in several]
    return [] if None in names else names


def _offered(blank: _asking.Blank) -> str:
    """Shows the best guesses with a number and returns what to type."""
    print(f"\n{blank.prompt}")
    for number, name in enumerate(blank.likely, 1):
        print(f"  {number}  {name}")
    others = [name for name in blank.options if name not in blank.likely]
    if others:
        print("Other columns: " + ", ".join(others))
    enter = f", or press Enter for {blank.default}" if blank.default else ""
    return f"Type a number or a name{enter}:"


def _asked(blank: _asking.Blank) -> list[str]:
    """Asks until the answer fits."""
    usual = f" [{blank.default}]" if blank.default else ""
    prompt = f"{blank.prompt}{usual}"
    names = blank.options
    shown = ", ".join(names[:_SHOWN]) + ", ..." * (len(names) > _SHOWN)
    if blank.likely:
        prompt = _offered(blank)
    elif blank.kind == "column":
        print("Columns: " + ", ".join(names))
    elif blank.kind == "names":
        print(f"One or several of: {shown}")
    while True:
        text = input(f"{prompt} ").strip() or blank.default
        if found := match(text, blank):
            return found
        print(_WRONG.get(blank.kind, _AGAIN + shown))


def _number(count: int, usual: int = 1) -> int:
    """Asks for the number of a question, where 0 stands for none."""
    enter = f"for {usual}" if usual else "to stop"
    while True:
        text = input(f"\nType a number, or press Enter {enter}: ").strip()
        text = text or str(usual)
        if text.isdecimal() and min(usual, 1) <= int(text) <= count:
            return int(text)
        print(f"{_AGAIN}1 to {count}")


def _written(command: abc.Iterable[str | _asking.Blank]) -> str:
    """Writes a command to copy, with the unknown parts in capitals."""
    parts = []
    for part in command:
        if isinstance(part, str):
            parts.append(part)
        else:
            parts.append(part.default or part.kind.upper())
    # Windows knows double quotes alone.
    join = subprocess.list2cmdline if os.name == "nt" else shlex.join
    return join(["falak-ml", *parts])


def _folder(command: list[str], file: pathlib.Path) -> pathlib.Path:
    """Names a folder that doesn't exist yet."""
    ending = _ENDINGS.get(command[0], command[0])
    folder = file.with_name(f"{file.stem}-{ending}")
    count = 2
    while folder.exists():
        folder = file.with_name(f"{file.stem}-{ending}-{count}")
        count += 1
    return folder


def run(command: list[str]) -> None:
    """Runs another command of the program."""
    arguments = importlib.import_module("falak_ml._arguments")
    module = _commands.MODULES[command[0]]
    args = arguments.build_parser(None).parse_args(command)
    importlib.import_module(f"falak_ml._commands.{module}").execute(args)


def _yes(question: str) -> bool:
    """Asks something that counts as no unless the user agrees."""
    answer = input(f"{question} [y/N] ")
    return answer.strip().casefold() in ("y", "yes")


def _trusts() -> bool:
    """Asks before a file is opened that can run code."""
    print("Opening a model can run code that its author put inside.")
    return _yes("Do you trust whoever made this file?")


def _filled(question: _asking.Question, ask: bool) -> list[list[str]]:
    """Fills in the blanks, by asking or with the usual answers."""
    parts = []
    for part in question.command:
        if isinstance(part, str):
            parts.append([part])
        else:
            parts.append(_asked(part) if ask else [part.default])
    return parts


def _unknown_yet(
    command: list[str], ask: bool
) -> tuple[list[str], list[_decisions.Decision]]:
    """Leaves out columns that are only filled in after the answer.

    Args:
        command: Arguments of the table command.
        ask: Whether to ask about each one. Without that, all are left out.

    Returns:
        Options that leave the columns out, and what was decided.
    """
    log = importlib.import_module("falak_ml._commands._decisions")
    late = importlib.import_module("falak_ml._commands._late_columns")
    found, target = late.find(command)
    dropped = []
    for name, why in found.items():
        print(f"\n{name} {why}.")
        if not ask:
            print("It may only be known afterwards, so it is left out.")
        elif _yes(f"Do you already know it when you predict {target}?"):
            continue
        dropped.append(name)
    options = ["--ignore", *dropped] if dropped else []
    return options, log.late(found, dropped, ask)


def _likeliest(questions: list[_asking.Question]) -> list[int]:
    """Picks the questions to answer without asking, if any is ready.

    Nobody can tell from a table which column matters. So instead of one of
    them, every column is tried.
    """
    names = {
        number: item.command[0]
        for number, item in enumerate(questions, 1)
        if item.ready
    }
    first = next(iter(names), 0)
    every = [number for number, name in names.items() if name == "explore"]
    if every and names[first] in _REPLACED:
        return every
    return [first, *every] if names.get(first) in _BEFORE else [first][:first]


def _timed(command: list[str], minutes: float | None) -> list[str]:
    """Returns the options that limit how long a command takes."""
    if minutes is None:
        return []
    if command[0] in ("explore", "table"):
        return ["--minutes", f"{minutes:g}"]
    if command[0] == "auto":
        return ["--set", f"time_limit={60 * minutes:g}"]
    print("--minutes has no effect here, as this takes no long training.")
    return []


def _chosen(
    args: argparse.Namespace, found: _questions.Overview, number: int, ask: bool
) -> tuple[list[str], list[_decisions.Decision]]:
    """Fills in what a question still leaves open.

    Args:
        args: Parsed arguments of the command.
        found: Questions that the file can answer.
        number: Place of the chosen one, from 1.
        ask: Whether to ask, instead of using the usual answers.

    Returns:
        The command and what was decided.
    """
    log = importlib.import_module("falak_ml._commands._decisions")
    filled = _filled(found.questions[number - 1], ask)
    command = [value for values in filled for value in values]
    if "--trusted" in command and not (args.trusted or _trusts()):
        raise EOFError
    rows = log.chosen(found.questions, number, filled, ask, found.table)
    if command[0] == "table":
        options, late = _unknown_yet(command, ask=ask)
        command, rows = [*command, *options], [*rows, *late]
    return [*command, *_timed(command, args.minutes)], rows


def _answer(
    args: argparse.Namespace,
    command: list[str],
    rows: list[_decisions.Decision],
) -> None:
    """Runs a command and writes down what led to it."""
    if command[0] in _PRINTED:
        print(f"\n{_written(command)}\n")
        run(command)
        return
    folder = args.output or _folder(command, args.file)
    command = [*command, "--output", str(folder)]
    print(f"\n{_written(command)}\n")
    log = importlib.import_module("falak_ml._commands._decisions")
    if reasons := log.lines(rows):
        print("\n".join(["Decided for you:", *reasons, ""]))
    run(command)
    if folder.is_dir():
        log.save(folder, rows)
        print(f"Every decision and its reason: {folder / log.NAME}")


def _listed(found: _questions.Overview, title: str) -> None:
    """Prints the questions with their numbers."""
    print(f"\n{title}")
    for number, question in enumerate(found.questions, 1):
        print(f"  {number}  {question.text}")


def _at_once(
    args: argparse.Namespace, found: _questions.Overview, numbers: list[int]
) -> None:
    """Answers the likeliest questions without asking anything.

    Raises:
        ValueError: If none of them has an answer.
    """
    log = importlib.import_module("falak_ml._commands._decisions")
    failed = []
    print("\nTo pick a question yourself, stop with Ctrl+C and add --ask.")
    for number in numbers:
        print(f"\n{found.questions[number - 1].text}")
        command, rows = _chosen(args, found, number, False)
        try:
            _answer(args, command, log.unasked(rows))
        except ValueError as error:
            print(f"This didn't work: {error}")
            failed.append(error)
        args.output = None
    if len(failed) == len(numbers):
        raise failed[0]


def _more(args: argparse.Namespace, found: _questions.Overview) -> None:
    """Offers all questions again until the user presses Enter."""
    while True:
        _listed(found, "What else do you want to know?")
        if not (number := _number(len(found.questions), 0)):
            return
        _answer(args, *_chosen(args, found, number, True))


def _asked_for(args: argparse.Namespace, found: _questions.Overview) -> None:
    """Answers the question that the user picks, now or beforehand."""
    count = len(found.questions)
    number = args.answer or _number(count)
    if not 1 <= number <= count:
        raise ValueError(f"--answer needs a number from 1 to {count}")
    # Someone who names the question beforehand doesn't want to be asked.
    ask = not (args.answer and found.questions[number - 1].ready)
    _answer(args, *_chosen(args, found, number, ask))


def _commands_to_copy(found: _questions.Overview) -> None:
    """Shows how to get each answer where nobody can be asked."""
    print("\nThe same as commands:")
    for number, question in enumerate(found.questions, 1):
        print(f"  {number}  {_written(question.command)}")


def _meant(
    args: argparse.Namespace, reading: _wishes.Reading, names: tuple[str, ...]
) -> tuple[tuple[str, ...], _decisions.Decision]:
    """Settles which columns a wish means, and asks if that isn't sure."""
    log = importlib.import_module("falak_ml._commands._decisions")
    title, (first, *rest) = "Column to predict", reading.columns
    if args.ask or not reading.sure and sys.stdin.isatty():
        asking = importlib.import_module("falak_ml._commands._asking")
        prompt = "Which column holds what you want to know?"
        blank = asking.Blank(prompt, "column", first, names, reading.columns)
        (name,) = _asked(blank)
        others = ", ".join(n for n in reading.columns if n != name)
        return (name,), log.Decision(title, name, log.YOU, "you chose", others)
    if reading.sure:
        print(f"That is the column {first} ({reading.why}).")
    else:
        closest = ", ".join(reading.columns)
        print(f"I'm not sure which column that is. The closest: {closest}.")
    row = log.Decision(title, first, log.US, reading.why, ", ".join(rest))
    return reading.columns, row


def _wished(args: argparse.Namespace, found: _questions.Overview) -> None:
    """Answers what the user asked for in words.

    Raises:
        ValueError: If the file is no table.
    """
    if found.table is None:
        raise ValueError("Words work with a table, not with a saved model")
    wishes = importlib.import_module("falak_ml._commands._wishes")
    wish, table = " ".join(args.wish), found.table
    print(f"\nYou want to know: {wish}")
    if number := wishes.other(wish, found, sys.stdin.isatty()):
        ready = found.questions[number - 1].ready
        _answer(args, *_chosen(args, found, number, not ready))
        return
    reading = wishes.read(wish, args.file.name, table)
    columns, row = _meant(args, reading, tuple(map(str, table)))
    command = wishes.command(wish, columns, str(args.file), found)
    if command[0] == "explore" and columns[1:]:
        others = ", ".join(columns[1:])
        print(f"Trained as well, in case: {others}.")
    _answer(args, [*command, *_timed(command, args.minutes)], [row])


def _overview(args: argparse.Namespace) -> _questions.Overview:
    """Reads the file and prints what it holds."""
    if not args.file.is_file():
        raise ValueError(f"No file is named {args.file}")
    is_model = args.file.suffix.lower() in _MODELS
    # Opening a model needs the user's trust, and new rows a second file.
    args.ask = args.ask or is_model
    module = "_saved" if is_model else "_questions"
    questions = importlib.import_module(f"falak_ml._commands.{module}")
    found = questions.overview(args.file)
    print("\n".join([f"{args.file}: {found.lines[0]}", *found.lines[1:]]))
    return found


def _by_itself(
    args: argparse.Namespace, found: _questions.Overview, numbers: list[int]
) -> None:
    """Answers a wish or the likeliest questions, and then what is asked."""
    try:
        if args.wish:
            _wished(args, found)
            args.output = None
        else:
            _at_once(args, found, numbers)
        if sys.stdin.isatty():
            _more(args, found)
    except (EOFError, KeyboardInterrupt):
        print("\nFinished results stay in their folders.")


def execute(args: argparse.Namespace) -> None:
    """Describes the file, answers the likeliest question and offers more.

    Args:
        args: Parsed arguments of the command.

    Raises:
        ValueError: If the file is missing or the number doesn't exist.
    """
    found = _overview(args)
    numbers = _likeliest(found.questions)
    alone = numbers and args.answer is None and not args.ask
    if args.wish or alone:
        _by_itself(args, found, numbers)
        return
    _listed(found, "What do you want to know?")
    if args.answer is None and not sys.stdin.isatty():
        _commands_to_copy(found)
        return
    try:
        _asked_for(args, found)
    except (EOFError, KeyboardInterrupt):
        print("\nNothing was changed.")
