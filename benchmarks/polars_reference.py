# SPDX-License-Identifier: SUL-1.0
"""Check Polars training rows before timing one-step feature preparation.

Run from the repository root with

    uv run --locked --group benchmarks --extra columnar python \
        benchmarks/polars_reference.py

See docs/polars-benchmark.md for the exact timing and release conventions.
"""

import argparse
from collections.abc import Callable
import cProfile
import importlib
import importlib.metadata
import platform
import pstats
import time

import numpy as np
import pandas as pd
import polars as pl
from sklearn.linear_model import LinearRegression

from falak_ml import forecast

_DATES = ["year", "month", "day", "weekday"]
_KEYS = ["unique_id", "ds"]


def _inputs(args: argparse.Namespace) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Supply explicit releases only when testing the delayed-label path."""
    times = pd.date_range("2021-11-01", periods=args.dates, unit="ns")
    size = args.series * args.dates
    panel = pl.DataFrame(
        {
            "unique_id": np.repeat(np.arange(args.series), args.dates),
            "ds": np.tile(times, args.series),
            "y": np.random.default_rng(31).normal(size=size),
        }
    )
    if args.delay:
        delayed = panel.with_columns(
            available_at=pl.col("ds") + pl.duration(days=args.delay)
        )
        return delayed, panel
    return panel, panel


def _check(
    args: argparse.Namespace, native: pl.DataFrame, reference: pl.DataFrame
) -> int:
    """Match public output conventions, then require exact element equality."""
    rows = args.series * (args.dates - 7 - args.delay)
    actual = native.with_columns(pl.col("unique_id").cast(pl.Int64)).sort(_KEYS)
    # The reference engine has no publication timestamps. Remove its final
    # unpublished targets using the same strict deadline as the native fit.
    expected = reference.with_columns(pl.col("weekday") - 1).sort(_KEYS)
    if args.delay:
        end = expected["ds"].max()
        expected = expected.filter(
            pl.col("ds") + pl.duration(days=args.delay) <= end
        )
    if len(actual) != rows or len(expected) != rows:
        raise AssertionError(
            f"Expected {rows} rows, got {len(actual)} and {len(expected)}"
        )
    for column in expected.columns:
        key = f"time_{column}" if column in _DATES else column
        np.testing.assert_array_equal(
            actual[key].to_numpy(),
            expected[column].to_numpy(),
            err_msg=column,
        )
    return rows


def _profile(name: str, run: Callable[[], pl.DataFrame]) -> None:
    """Display inclusive wall time in selected phases on an extra run."""
    phases = {
        "polars_input.py": ("read", "align"),
        "polars_design.py": ("_features", "_training"),
        "polars_state.py": ("state",),
        "polars_preprocess.py": ("to_frame",),
        "forecast.py": ("_validate_data",),
        "core.py": ("_fit", "_transform", "_compute_transforms"),
    }
    with cProfile.Profile() as profile:
        run()
    print(f"{name} cumulative profile in ms (nested calls overlap)")
    stats = pstats.Stats(profile)
    for (source, _, method), metrics in sorted(stats.stats.items()):
        path = source.replace("\\", "/")
        if not any(
            key in path for key in ("/falak_ml/forecast/", "/mlforecast/")
        ):
            continue
        module = path.rsplit("/", maxsplit=1)[-1]
        if method in phases.get(module, ()):
            print(f"  {module} {method} {1000 * metrics[3]:.2f}")


def _time(runs: dict[str, Callable[[], pl.DataFrame]], repeats: int) -> None:
    """Alternate first position and report medians of the full public calls."""
    timings = {key: [] for key in runs}
    for iteration in range(repeats):
        for name in list(runs)[:: -1 if iteration % 2 else 1]:
            start = time.perf_counter()
            cpu = time.process_time()
            out = runs[name]()
            timings[name].append(
                (time.perf_counter() - start, time.process_time() - cpu)
            )
            del out
    for name, measurements in timings.items():
        wall, cpu = np.median(measurements, axis=0) * 1000
        print(f"{name} median {wall:.2f} ms wall, {cpu:.2f} ms CPU")


def main() -> None:
    """Compare identical lag and calendar columns on a dense daily panel."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--series", type=int, default=250)
    parser.add_argument("--dates", type=int, default=1000)
    parser.add_argument("--repeats", type=int, default=11)
    parser.add_argument("--delay", type=int, default=0, choices=range(6))
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    if min(args.series, args.repeats) < 1 or args.dates <= 7 + args.delay:
        parser.error("Use positive series and repeats and dates > 7 + delay")
    native_panel, reference_panel = _inputs(args)
    lags = [1 + args.delay, 7]
    reference = importlib.import_module("mlforecast").MLForecast(
        models=[LinearRegression()], freq="1d", lags=lags, date_features=_DATES
    )

    def native():
        design = forecast.preprocess_polars(
            native_panel, horizon=1, lags=tuple(lags), date_features=_DATES
        )
        return design.to_frame()

    def baseline():
        return reference.preprocess(reference_panel)

    print(
        f"Python {platform.python_version()}, "
        f"Polars threads {pl.thread_pool_size()}"
    )
    for package in ("polars", "mlforecast", "numpy"):
        print(package, importlib.metadata.version(package))
    print(args)
    print("Verified rows", _check(args, native(), baseline()))
    runs = {"Falak": native, "MLForecast": baseline}
    _time(runs, args.repeats)
    if args.profile:
        for name, run in runs.items():
            _profile(name, run)


if __name__ == "__main__":
    main()
