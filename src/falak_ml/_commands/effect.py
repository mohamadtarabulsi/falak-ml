# SPDX-License-Identifier: SUL-1.0
"""Answers what an action changed, from a file and a few column names."""

import argparse
import importlib
import pathlib

HELP = "Find out what a discount, a campaign or ad spend changed"


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """Declares one group of options for each kind of question."""
    parser.add_argument("file", type=pathlib.Path, help="CSV or other table")
    parser.add_argument(
        "--output",
        type=pathlib.Path,
        help="new folder for the results (default: FILE-effect)",
    )
    rows = parser.add_argument_group("something was done to some rows")
    rows.add_argument("--treatment", help="column that says what was done")
    rows.add_argument("--outcome", help="column that may have changed")
    rows.add_argument(
        "--random",
        action="store_true",
        help="chance alone decided who was treated",
    )
    rows.add_argument(
        "--ignore",
        nargs="+",
        default=[],
        metavar="COLUMN",
        help="columns that were filled in after the treatment",
    )
    rows.add_argument(
        "--who",
        action="store_true",
        help="also rank the rows by how much the treatment changes them",
    )
    event = parser.add_argument_group(
        "something started at some places (a row per place and date)"
    )
    event.add_argument("--unit", nargs="+", help="places with the event")
    event.add_argument("--start", help="first date with the event")
    plan = parser.add_argument_group(
        "plan a test in some places (a row per place and date)"
    )
    plan.add_argument("--days", type=int, help="length of the test")
    plan.add_argument(
        "--size",
        type=float,
        help="smallest effect worth finding, such as 0.05 for 5%%",
    )
    spend = parser.add_argument_group("money was spent on channels")
    spend.add_argument("--spend", nargs="+", help="one column per channel")
    spend.add_argument("--sales", help="column with sales")
    spend.add_argument(
        "--time", help="column with the date (default: the one with dates)"
    )


def _rows(effects, args) -> tuple[str, dict]:
    """Compares treated and untreated rows."""
    roles = {name: "ignored" for name in args.ignore}
    options = dict(random=args.random, roles=roles)
    model = effects.EffectEstimator(args.treatment, args.outcome, **options)
    model.fit(args.file)
    text, tables = model.report(), {
        "leaderboard": model.leaderboard(),
        "hidden_causes": model.hidden_causes(),
        "effect.falak": model,
    }
    if args.who:
        data = importlib.import_module("falak_ml.forecast").read_data(args.file)
        who = effects.UpliftPredictor(args.treatment, args.outcome, **options)
        who.fit(data)
        text = f"{text}\n\nWho reacts most?\n{who.report()}"
        tables |= {
            "who_leaderboard": who.leaderboard(),
            "who_ranked": who.rank(data),
            "who.falak": who,
        }
    return text, tables


def _event(effects, args) -> tuple[str, dict]:
    """Compares some places with the others after a date."""
    found = effects.event_effect(args.file, args.unit, args.start)
    return found.report(), {
        "leaderboard": found.leaderboard(),
        "by_date": found.table(),
        "weights": found.weights(),
        "effect.falak": found,
    }


def _plan(effects, args) -> tuple[str, dict]:
    """Picks the places to treat in a test."""
    found = effects.plan_region_test(args.file, args.days, args.size)
    return found.report(), {"choices": found.table(), "plan.falak": found}


def _spend(effects, args) -> tuple[str, dict]:
    """Splits sales into channels and the rest."""
    found = effects.spend_effect(
        args.file, args.spend, args.sales, time=args.time
    )
    return found.report(), {
        "leaderboard": found.leaderboard(),
        "channels": found.channels(),
        "suggested_split": found.split(),
        "by_date": found.by_date(),
        "effect.falak": found,
    }


def _question(args):
    """Chooses the analysis from the options that were given."""
    asked = [
        (("treatment", "outcome"), _rows),
        (("unit", "start"), _event),
        (("days",), _plan),
        (("spend", "sales"), _spend),
    ]
    given = [
        (names, run)
        for names, run in asked
        if any(getattr(args, name) for name in names)
    ]
    if len(given) != 1:
        raise ValueError(
            "Ask one question: --treatment and --outcome, --unit and --start, "
            "--days, or --spend and --sales"
        )
    names, run = given[0]
    lacking = [name for name in names if not getattr(args, name)]
    if lacking:
        raise ValueError(f"--{names[0]} and --{names[1]} go together")
    return run


def execute(args: argparse.Namespace) -> None:
    """Runs one analysis, prints its report and saves its tables."""
    run = _question(args)
    folder = args.output or args.file.with_name(f"{args.file.stem}-effect")
    if folder.exists():
        raise ValueError(f"{folder} already exists. Choose another --output.")
    if not args.file.exists():
        raise ValueError(f"No file is named {args.file}")
    text, tables = run(importlib.import_module("falak_ml.effects"), args)
    folder.mkdir(parents=True)
    (folder / "report.txt").write_text(f"{text}\n", encoding="utf-8")
    for name, table in tables.items():
        if name.endswith(".falak"):
            table.save(folder / name)
        else:
            table.to_csv(folder / f"{name}.csv", index=False)
    print(text)
    print(f"\nTables and the model are in {folder}")
