# SPDX-License-Identifier: SUL-1.0
"""Adds signal_gap to a CSV using the previous three signals as a baseline."""

import argparse
import csv
import pathlib
import statistics

from falak_ml import features
from falak_ml import schema


def signal_gap(values: tuple[float, ...]) -> float:
    """Subtracts the previous signals' mean from the current signal."""
    return values[-1] - statistics.fmean(values[:-1])


def main() -> None:
    """Writes a new CSV, keeping separate histories for grouped series."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=pathlib.Path)
    parser.add_argument("output", type=pathlib.Path)
    parser.add_argument("--group-by", help="Column identifying each series.")
    parser.add_argument(
        "--history",
        type=pathlib.Path,
        metavar="CSV",
        help="Supply at least three earlier raw rows per series to include "
        "every source row in the output.",
    )
    parser.add_argument(
        "--target",
        default="target",
        help="Outcome column to exclude from inputs.",
    )
    parser.add_argument(
        "--schema",
        type=pathlib.Path,
        metavar="JSON",
        help="Validate input metadata and record the signal_gap.v1 formula.",
    )
    args = parser.parse_args()
    try:
        spec = schema.load(args.schema) if args.schema else None
        # Change the formula ID whenever you revise the transform.
        written = features.add_rolling_feature(
            args.source,
            args.output,
            column="signal",
            name="signal_gap",
            window=4,
            transform=signal_gap,
            group_by=args.group_by,
            target=args.target,
            history=args.history,
            schema=spec,
            formula="signal_gap.v1" if spec is not None else None,
        )
    except (OSError, ValueError, csv.Error, OverflowError) as error:
        parser.error(str(error))
    unit = "row" if written == 1 else "rows"
    print(f"Wrote {written} {unit} to {args.output}.")


if __name__ == "__main__":
    main()
