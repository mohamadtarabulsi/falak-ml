# SPDX-License-Identifier: SUL-1.0
"""Compare panel lag transforms in separate single-threaded processes.

From the repository root on Linux or macOS, run

    uv run --locked --group benchmarks --extra forecast python \
        benchmarks/lag_reference.py

Use --quantile to include a rolling 25th percentile or --series 32 --dates 127
--repeats 1 for a smoke test. Each case transforms a fixed, sorted daily panel
including warm-up rows. All measurements exclude imports, synthetic input
generation, transform specification, serialization and correctness checks.
The first trial includes any lazy initialization inside the transformation.
Memory is the process high-water mark and its increase from before timing,
including retained allocator memory. It is not a count of allocated bytes.
Results cover feature construction only, with no training or prediction.
"""

import argparse
from collections.abc import Callable
import gc
import importlib
import importlib.metadata
import multiprocessing
import os
from pathlib import Path
import platform
import resource
import sys
import tempfile
import time
import warnings

import numpy as np
import pandas as pd

_SCOPES = ("local", "pooled", "sum")
_SPECS = (
    ("RollingMean", 28),
    ("RollingStd", 28),
    ("RollingMin", 14),
    ("RollingMax", 14),
    ("SeasonalRollingMean", 7, 4),
    ("ExpandingMean",),
    ("ExpandingStd",),
)


def _panel(
    args: argparse.Namespace, scope: str, partition: bool
) -> pd.DataFrame:
    """Use identical signed values and interleaved groups in both processes."""
    rng = np.random.default_rng(2452)
    ids = [f"id_{i:08d}" for i in range(args.series)]
    data = pd.DataFrame(
        {
            "unique_id": np.repeat(ids, args.dates),
            "ds": np.tile(
                pd.date_range("2016-01-01", periods=args.dates), args.series
            ),
            "y": rng.standard_normal(args.series * args.dates),
        }
    )
    if scope != "local":
        data["region"] = np.repeat(
            np.arange(args.series) % args.groups, args.dates
        )
    if partition:
        data["state"] = rng.integers(0, 4, len(data))
    return data


def _transform(
    data: pd.DataFrame, engine: str, scope: str, quantile: bool
) -> Callable[[], pd.DataFrame]:
    """Construct the same lag-one transforms using each engine's public API."""
    specs = list(_SPECS)
    if scope != "pooled":
        specs.append(("ExponentiallyWeightedMean", 0.25))
    if quantile:
        specs.append(("RollingQuantile", 0.25, 14))
    options = {}
    if scope != "local":
        options["groupby"] = ["region"]
        options["time_agg"] = "sum" if scope == "sum" else None
    if "state" in data:
        options["partition_by"] = ["state"]
    lags = None if options else [1, 7, 28]
    package = "mlforecast" if engine == "mlforecast" else "falak_ml.forecast"
    api = importlib.import_module(package)
    transforms = importlib.import_module(package + ".lag_transforms")
    keywords = options if engine == "mlforecast" else {}
    with warnings.catch_warnings():
        # Both engines advance decay only on observed partition timestamps.
        warnings.filterwarnings(
            "ignore", "Partitioned EWM skips timestamps", UserWarning
        )
        request = {
            1: [
                getattr(transforms, name)(*params, **keywords)
                for name, *params in specs
            ]
        }

    if engine == "mlforecast":
        ridge = importlib.import_module("sklearn.linear_model").Ridge
        static = ["region"] if "region" in data else []

        def preprocess() -> pd.DataFrame:
            model = api.MLForecast(
                models=[ridge()],
                freq="D",
                lags=lags,
                lag_transforms=request,
                num_threads=1,
            )
            return model.preprocess(data, dropna=False, static_features=static)

        return preprocess

    if "state" in data:
        data["known_at"] = pd.Timestamp("2015-01-01")
        return lambda: api.partitioned_lag_features(
            data, lag_transforms=request, **options
        )
    origin = data.ds.max()
    if options:
        return lambda: api.grouped_lag_features(
            data, origin=origin, lag_transforms=request, **options
        )
    return lambda: api.lag_features(
        data, lags=lags, origin=origin, lag_transforms=request, num_threads=1
    )


def _check(
    data: pd.DataFrame, result: pd.DataFrame, path: Path, engine: str
) -> None:
    """Check all transformed cells and missing values against the reference."""
    for key in ("ds", "unique_id"):
        np.testing.assert_array_equal(
            result[key].to_numpy(), data[key].to_numpy()
        )
    values = {
        name.replace("partby_", "partition_by_"): result[name].to_numpy()
        for name in result.columns
        if name not in data
    }
    if not values:
        raise AssertionError("No lag features returned.")
    if engine == "mlforecast":
        np.savez(path, **values)
        return
    with np.load(path, allow_pickle=False) as reference:
        if set(values) != set(reference):
            raise AssertionError(
                f"Feature mismatch: {set(values) ^ set(reference)}"
            )
        for name, actual in values.items():
            np.testing.assert_allclose(
                actual,
                reference[name],
                equal_nan=True,
                rtol=1e-9,
                atol=1e-9,
                err_msg=name,
            )
    print(f"Matched {len(values)} features on {len(data):,} rows.", flush=True)


def _peak_mib() -> float:
    """Convert process peak RSS in KiB on Linux or bytes on macOS to MiB."""
    scale = 1024**2 if sys.platform == "darwin" else 1024
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / scale


def _measure(
    args: argparse.Namespace,
    scope: str,
    partition: bool,
    engine: str,
    path: Path,
) -> None:
    """Time only the public transformation in a fresh process."""
    data = _panel(args, scope, partition)
    transform = _transform(data, engine, scope, args.quantile)
    cpu, wall = [], []
    before = _peak_mib()
    for index in range(args.repeats):
        if index:
            del result
            gc.collect()
        start = time.perf_counter()
        used = time.process_time()
        result = transform()
        cpu.append(time.process_time() - used)
        wall.append(time.perf_counter() - start)
    peak = _peak_mib()
    print(
        f"{scope:6} {str(partition):5} {engine:10} {np.median(cpu):8.3f}"
        f" {np.median(wall):8.3f} {peak:10.1f} {peak-before:10.1f}",
        flush=True,
    )
    _check(data, result, path, engine)


def main() -> None:
    """Run all six local, grouped and time-partitioned comparisons."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--series", type=int, default=256)
    parser.add_argument("--dates", type=int, default=1024)
    parser.add_argument("--groups", type=int, default=16)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--quantile", action="store_true")
    args = parser.parse_args()
    if min(args.series, args.groups, args.repeats) < 1 or args.dates < 29:
        parser.error("Use positive counts and at least 29 dates.")
    for var in ("OPENBLAS", "OMP", "MKL", "NUMEXPR"):
        os.environ[var + "_NUM_THREADS"] = "1"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
    packages = ["numpy", "pandas", "scipy", "mlforecast", "coreforecast"]
    versions = {name: importlib.metadata.version(name) for name in packages}
    print(platform.platform(), platform.python_version(), versions)
    print(vars(args))
    print("scope  split engine        CPU(s)  wall(s)  peak(MiB) delta(MiB)")
    context = multiprocessing.get_context("spawn")
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "features.npz"
        for partition in (False, True):
            for scope in _SCOPES:
                for engine in ("mlforecast", "falak"):
                    process = context.Process(
                        target=_measure,
                        args=(args, scope, partition, engine, path),
                    )
                    process.start()
                    process.join()
                    if process.exitcode:
                        raise SystemExit(f"Failed for {engine} on {scope}.")


if __name__ == "__main__":
    main()
