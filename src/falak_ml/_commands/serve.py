# SPDX-License-Identifier: SUL-1.0
"""Lets an assistant such as Claude use Falak on this computer."""

import argparse
import importlib

HELP = "Let an assistant such as Claude use Falak on this computer"


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """Declares the allowed folders and how the assistant connects."""
    parser.add_argument(
        "--folder",
        nargs="+",
        action="extend",
        metavar="FOLDER",
        default=[],
        help="Folder that the assistant may use, with everything in it. "
        "Repeat for more. (default: the current folder)",
    )
    parser.add_argument(
        "--allow-web",
        action="store_true",
        help="Also read tables from https addresses and download models",
    )
    parser.add_argument(
        "--http",
        type=int,
        metavar="PORT",
        help="Wait for programs on this computer at a port instead of talking "
        "to the program that started the server",
    )


def execute(args: argparse.Namespace) -> None:
    """Runs the server until the assistant closes it.

    Args:
        args: Parsed arguments of the command.

    Raises:
        ValueError: If a folder does not exist or the extra is missing.
    """
    access = importlib.import_module("falak_ml.assistant.access")
    allowed = access.Access(args.folder, web=args.allow_web)
    try:
        server = importlib.import_module("falak_ml.assistant.server")
    except ModuleNotFoundError as error:
        if error.name not in ("mcp", "anyio", "pydantic"):
            raise
        raise ValueError(
            "Install support for assistants with "
            'python -m pip install "falak-ml[assistant]"'
        ) from error
    server.serve(allowed, args.http)
