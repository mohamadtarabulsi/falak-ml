# SPDX-License-Identifier: SUL-1.0
"""Asks what the user wants to know about a file, then answers it."""

from __future__ import annotations

import argparse
from collections import abc
import importlib
import pathlib
import shlex
import sys
import typing

from falak_ml import _commands

if typing.TYPE_CHECKING:
    from falak_ml._commands import _questions

HELP = "Say what a file can answer, and answer it (the same as falak-ml FILE)"

_ENDINGS = {"auto": "forecast"}
_AGAIN = "Please type one of: "


def routed(arguments: abc.Sequence[str]) -> list[str]:
    """Turns falak-ml sales.csv into falak-ml start sales.csv."""
    first = arguments[0] if arguments else ""
    is_file = not first.startswith("-") and pathlib.PurePath(first).suffix
    return ["start", *arguments] if is_file else list(arguments)


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """Declares the file, the answer known beforehand and the folder."""
    parser.add_argument("file", type=pathlib.Path, help="CSV or other table")
    parser.add_argument(
        "--answer",
        type=int,
        metavar="NUMBER",
        help="question to answer, without asking which one",
    )
    parser.add_argument(
        "--output",
        type=pathlib.Path,
        help="new folder for the results (default: named after the question)",
    )


def _match(text: str, blank: _questions.Blank, columns: list[str]) -> list[str]:
    """Reads one answer, or returns nothing if it doesn't fit."""
    if blank.kind == "file":
        return [text] if pathlib.Path(text).is_file() else []
    if blank.kind == "text":
        return [text] if text else []
    known = {name.strip().casefold(): name for name in columns}
    name = known.get(text.casefold())
    return [name] if name is not None else []


def _asked(blank: _questions.Blank, columns: list[str]) -> str:
    """Asks until the answer fits."""
    usual = f" [{blank.default}]" if blank.default else ""
    if blank.kind == "column":
        print("Columns: " + ", ".join(columns))
    while True:
        text = input(f"{blank.prompt}{usual} ").strip() or blank.default
        if found := _match(text, blank, columns):
            return found[0]
        if blank.kind == "column":
            print(_AGAIN + ", ".join(columns))
        else:
            print("No such file. Type its name, such as stock.csv")


def _number(count: int) -> int:
    """Asks for the number of a question."""
    while True:
        text = input("\nType a number, or press Enter for 1: ").strip() or "1"
        if text.isdecimal() and 1 <= int(text) <= count:
            return int(text)
        print(f"{_AGAIN}1 to {count}")


def _written(command: abc.Iterable[str | _questions.Blank]) -> str:
    """Writes a command to copy, with the unknown parts in capitals."""
    parts = []
    for part in command:
        if isinstance(part, str):
            parts.append(shlex.quote(part))
        else:
            parts.append(part.default or part.kind.upper())
    return " ".join(["falak-ml", *parts])


def _folder(command: list[str], file: pathlib.Path) -> pathlib.Path:
    """Names a folder that doesn't exist yet."""
    ending = _ENDINGS.get(command[0], command[0])
    folder = file.with_name(f"{file.stem}-{ending}")
    count = 2
    while folder.exists():
        folder = file.with_name(f"{file.stem}-{ending}-{count}")
        count += 1
    return folder


def _run(command: list[str]) -> None:
    """Runs another command of the program."""
    arguments = importlib.import_module("falak_ml._arguments")
    module = _commands.MODULES[command[0]]
    args = arguments.build_parser(None).parse_args(command)
    importlib.import_module(f"falak_ml._commands.{module}").execute(args)


def _choose(args: argparse.Namespace, found: _questions.Overview) -> list[str]:
    """Asks for whatever is still unknown and returns the command."""
    count = len(found.questions)
    number = args.answer or _number(count)
    if not 1 <= number <= count:
        raise ValueError(f"--answer needs a number from 1 to {count}")
    question = found.questions[number - 1]
    if args.answer and question.ready:
        # Someone who names the question beforehand doesn't want to be asked.
        command = [getattr(part, "default", part) for part in question.command]
    else:
        command = [
            part if isinstance(part, str) else _asked(part, found.columns)
            for part in question.command
        ]
    folder = args.output or _folder(command, args.file)
    return [*command, "--output", str(folder)]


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
    questions = importlib.import_module("falak_ml._commands._questions")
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
        command = _choose(args, found)
    except (EOFError, KeyboardInterrupt):
        print("\nNothing was changed.")
        return
    print(f"\n{_written(command)}\n")
    _run(command)
