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

HELP = "Say what a file can answer, and answer it (the same as falak-ml FILE)"

_ENDINGS = {"auto": "forecast"}
_MODELS = (".falak", ".joblib", ".pkl", ".onnx")
# These print their answer and write no folder.
_PRINTED = ("find",)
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


def _number(count: int) -> int:
    """Asks for the number of a question."""
    while True:
        text = input("\nType a number, or press Enter for 1: ").strip() or "1"
        if text.isdecimal() and 1 <= int(text) <= count:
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


def _choose(
    args: argparse.Namespace, found: _questions.Overview
) -> tuple[list[str], list[_decisions.Decision]]:
    """Asks for whatever is still unknown.

    Returns:
        The command and what was decided.
    """
    log = importlib.import_module("falak_ml._commands._decisions")
    count = len(found.questions)
    number = args.answer or _number(count)
    if not 1 <= number <= count:
        raise ValueError(f"--answer needs a number from 1 to {count}")
    question = found.questions[number - 1]
    # Someone who names the question beforehand doesn't want to be asked.
    ask = not (args.answer and question.ready)
    filled = _filled(question, ask)
    command = [value for values in filled for value in values]
    if "--trusted" in command and not (args.trusted or _trusts()):
        raise EOFError
    rows = log.chosen(found.questions, number, filled, ask, found.table)
    if command[0] == "table":
        options, late = _unknown_yet(command, ask=args.answer is None)
        command, rows = [*command, *options], [*rows, *late]
    return command, rows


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


def execute(args: argparse.Namespace) -> None:
    """Describes the file, asks what to find out and does it.

    Without a terminal it can't ask, so it prints the commands instead.

    Args:
        args: Parsed arguments of the command.

    Raises:
        ValueError: If the file is missing or the number doesn't exist.
    """
    if not args.file.is_file():
        raise ValueError(f"No file is named {args.file}")
    is_model = args.file.suffix.lower() in _MODELS
    module = "_saved" if is_model else "_questions"
    questions = importlib.import_module(f"falak_ml._commands.{module}")
    found = questions.overview(args.file)
    print("\n".join([f"{args.file}: {found.lines[0]}", *found.lines[1:]]))
    print("\nWhat do you want to know?")
    for number, question in enumerate(found.questions, 1):
        print(f"  {number}  {question.text}")
    if args.answer is None and not sys.stdin.isatty():
        print("\nThe same as commands:")
        for number, question in enumerate(found.questions, 1):
            print(f"  {number}  {_written(question.command)}")
        return
    try:
        command, rows = _choose(args, found)
    except (EOFError, KeyboardInterrupt):
        print("\nNothing was changed.")
        return
    _answer(args, command, rows)
