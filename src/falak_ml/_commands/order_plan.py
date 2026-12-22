# SPDX-License-Identifier: SUL-1.0
"""Turns past sales and the stock on hand into orders, from files."""

import argparse
import importlib
import math
import pathlib

HELP = "Decide what to order today, from past sales and the stock on hand"

_PLANNING = (
    "service_level",
    "shortage_cost",
    "surplus_cost",
    "pack_size",
    "minimum_order",
    "shelf_life",
    "budget",
)


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """Declares the files and the settings that apply to all items."""
    parser.add_argument(
        "file", type=pathlib.Path, help="past sales: unique_id, ds and y"
    )
    parser.add_argument(
        "--stock",
        type=pathlib.Path,
        required=True,
        help="units left now: unique_id and on_hand. Further columns such as "
        "lead_time, pack_size or shortage_cost set one value per item",
    )
    parser.add_argument(
        "--lead-time",
        type=float,
        help="days from order to delivery (default: column lead_time)",
    )
    parser.add_argument(
        "--review-every",
        type=float,
        default=7,
        help="days until the next chance to order (default: 7)",
    )
    parser.add_argument(
        "--on-order",
        type=pathlib.Path,
        help="deliveries on their way: unique_id, ds and quantity",
    )
    parser.add_argument(
        "--stock-column",
        help="column of the sales file with the units left at the end of each "
        "period, so that days without stock don't count as zero demand",
    )
    parser.add_argument(
        "--combine",
        help="how to turn several rows of one item and period into one, such "
        "as sum for a list of single sales",
    )
    parser.add_argument(
        "--empty",
        type=float,
        help="sales of a period without any row when combining, such as 0",
    )
    for name in _PLANNING:
        words = name.split("_")
        parser.add_argument(
            "--" + "-".join(words),
            type=float,
            help=" ".join([*words, "for all items"]),
        )
    parser.add_argument(
        "--replay",
        type=int,
        help="past order dates to test the plan on, such as 26",
    )
    parser.add_argument(
        "--preset",
        default="fast",
        help="models to compare for the forecast (default: fast)",
    )
    parser.add_argument(
        "--output",
        type=pathlib.Path,
        help="new folder for the results (default: FILE-order-plan)",
    )


def _horizon(sales, stock, args) -> int:
    """Returns the periods until the delivery after the next one."""
    lead = args.lead_time
    if lead is None:
        if "lead_time" not in stock:
            raise ValueError(
                "Pass --lead-time, or add a column lead_time to the stock file"
            )
        lead = float(stock["lead_time"].max())
    gap = sales["ds"].drop_duplicates().sort_values().diff().min()
    if hasattr(gap, "total_seconds"):
        gap = gap.total_seconds() / 86400
    return max(1, math.ceil((lead + args.review_every) / gap - 1e-9))


def _clean(forecast, args):
    """Repairs the sales. Equal rows of a list of single sales all count."""
    fix = "auto"
    if args.combine == "sum":
        fix = ("codes", "typos", "units", "unfinished")
    return forecast.clean_data(
        args.file,
        combine=args.combine,
        empty=args.empty,
        stock=args.stock_column,
        fix=fix,
    )


def execute(args: argparse.Namespace) -> None:
    """Forecasts demand, plans the orders and saves both."""
    folder = args.output or args.file.with_name(f"{args.file.stem}-order-plan")
    if folder.exists():
        raise ValueError(f"{folder} already exists. Choose another --output.")
    for path in (args.file, args.stock, args.on_order):
        if path is not None and not path.exists():
            raise ValueError(f"No file is named {path}")
    forecast = importlib.import_module("falak_ml.forecast")
    clean = _clean(forecast, args)
    sales = clean.data
    if args.stock_column:
        sales = sales.drop(columns=args.stock_column)
    stock = forecast.read_data(args.stock)
    predictor = forecast.Predictor(
        _horizon(sales, stock, args),
        freq=clean.freq,
        max_gap=clean.longest_gap,
    )
    predictor.fit(sales, preset=args.preset, calibration_windows=8)
    plan = forecast.order_plan(
        predictor,
        stock,
        lead_time=args.lead_time,
        review_every=args.review_every,
        on_order=args.on_order,
        replay=args.replay,
        **{name: getattr(args, name) for name in _PLANNING},
    )
    folder.mkdir(parents=True)
    text = plan.report()
    (folder / "report.txt").write_text(f"{text}\n", encoding="utf-8")
    plan.table.to_csv(folder / "orders.csv", index=False)
    clean.changes.to_csv(folder / "changed_sales.csv", index=False)
    if plan.replay is not None:
        plan.replay.to_csv(folder / "replay.csv", index=False)
    predictor.save(folder / "forecast.falak")
    print(text)
    if len(clean.changes):
        print(
            f"{len(clean.changes):,} rows of the sales file were repaired or "
            "left out first. Each one is listed in changed_sales.csv."
        )
    print(f"\nThe orders and the forecast are in {folder}")
