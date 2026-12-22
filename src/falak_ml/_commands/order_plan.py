# SPDX-License-Identifier: SUL-1.0
"""Turns past sales and the stock on hand into orders, from files."""

import argparse
import importlib
import math

from falak_ml._commands import _automatic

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
    parser.add_argument("data", help="Past sales, as for the auto command")
    parser.add_argument(
        "--stock",
        required=True,
        help="Table with the units left now. It names the items with the same "
        "columns as the sales. Further columns such as lead_time, pack_size "
        "or unit_cost set one value per item",
    )
    parser.add_argument(
        "--lead-time",
        type=float,
        help="Days from order to delivery (default: the column lead_time)",
    )
    parser.add_argument(
        "--review-every",
        type=float,
        default=7,
        help="Days until the next chance to order (default: 7)",
    )
    parser.add_argument(
        "--on-order",
        help="Table of deliveries on their way: item, day and units",
    )
    for name in _PLANNING:
        words = name.split("_")
        parser.add_argument(
            "--" + "-".join(words),
            type=float,
            help=" ".join([words[0].capitalize(), *words[1:], "for all items"]),
        )
    parser.add_argument(
        "--replay",
        type=int,
        help="Past order dates to test the plan on, such as 26",
    )
    _automatic.add_columns(parser)
    _automatic.add_quality(parser)
    _automatic.add_arguments(parser, "order-plan")


def _periods(data, stock, args) -> int:
    """Returns the periods until the delivery after the next one."""
    lead = args.lead_time
    if lead is None:
        if "lead_time" not in stock:
            raise ValueError(
                "Pass --lead-time, or add a column lead_time to the stock file"
            )
        lead = float(stock["lead_time"].max())
    reading = importlib.import_module("falak_ml.forecast._auto_read")
    rows = reading.read(data, _automatic.columns(args))[0].data
    gap = rows["ds"].drop_duplicates().sort_values().diff().min()
    if hasattr(gap, "total_seconds"):
        gap = gap.total_seconds() / 86400
    return max(1, math.ceil((lead + args.review_every) / gap - 1e-9))


def execute(args: argparse.Namespace) -> None:
    """Forecasts demand, plans the orders and saves both.

    Args:
        args: Parsed arguments of the command.
    """
    folder = _automatic.new_folder(args, "order-plan")
    forecast = importlib.import_module("falak_ml.forecast")
    names = importlib.import_module("falak_ml.forecast._order_names")
    data = forecast.read_data(args.data)
    stock = names.plain(forecast.read_data(args.stock))
    result = _automatic.run(args, data, _periods(data, stock, args))
    plan = forecast.order_plan(
        result,
        stock,
        lead_time=args.lead_time,
        review_every=args.review_every,
        on_order=args.on_order,
        replay=args.replay,
        **{name: getattr(args, name) for name in _PLANNING},
    )
    _automatic.finish(result, folder)
    text = plan.report()
    (folder / "orders.txt").write_text(f"{text}\n", encoding="utf-8")
    plan.table.to_csv(folder / "orders.csv", index=False)
    if plan.replay is not None:
        plan.replay.to_csv(folder / "replay.csv", index=False)
    print(f"\nWhat to order\n=============\n{text}")
    print(f"\n{folder}/orders.csv has one line per item.")
