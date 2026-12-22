# SPDX-License-Identifier: SUL-1.0
"""Recommends to each customer in a file what to see next."""

import argparse
import importlib
import pathlib

HELP = "Choose what each customer should see next"

_COLUMNS = {
    "customer": "customer, user or reader",
    "item": "product, film, article or other item",
    "time": "time of the event",
    "action": "what happened, such as viewed or bought",
    "quantity": "how many were bought",
    "rating": "stars or points",
}


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """Declares the file, its columns and the choices."""
    parser.add_argument(
        "file", type=pathlib.Path, help="table with one row per event"
    )
    parser.add_argument(
        "--output",
        type=pathlib.Path,
        help="new folder for the results (default: FILE-recommend)",
    )
    parser.add_argument(
        "--items",
        type=pathlib.Path,
        help="table with one row per item, such as its brand and price",
    )
    columns = parser.add_argument_group(
        "columns, found by their usual names unless you name them"
    )
    for name, text in _COLUMNS.items():
        columns.add_argument(f"--{name}", metavar="COLUMN", help=text)
    parser.add_argument(
        "--models", nargs="+", help="methods to compare instead of the usual"
    )
    parser.add_argument(
        "--count", type=int, default=10, help="items per customer"
    )
    parser.add_argument("--goal", help="action to recommend for")
    parser.add_argument(
        "--repeat",
        action=argparse.BooleanOptionalAction,
        help="show items a customer already bought (default: if most of the "
        "latest choices are such items)",
    )


def execute(args: argparse.Namespace) -> None:
    """Tests the methods, prints the report and saves the lists."""
    folder = args.output or args.file.with_name(f"{args.file.stem}-recommend")
    if folder.exists():
        raise ValueError(f"{folder} already exists. Choose another --output.")
    for file in (args.file, args.items):
        if file is not None and not file.exists():
            raise ValueError(f"No file is named {file}")
    recommend = importlib.import_module("falak_ml.recommend")
    model = recommend.Recommender(
        **{name: getattr(args, name) for name in _COLUMNS},
        goal=args.goal,
        repeat=args.repeat,
    )
    model.fit(args.file, args.models, items=args.items, count=args.count)
    lists, text = model.recommend(count=args.count), model.report()
    folder.mkdir(parents=True)
    (folder / "report.txt").write_text(f"{text}\n", encoding="utf-8")
    lists.to_csv(folder / "recommendations.csv", index=False)
    model.leaderboard().to_csv(folder / "leaderboard.csv", index=False)
    model.save(folder / "recommender.falak")
    print(text)
    print(f"\nLists and the model are in {folder}")
