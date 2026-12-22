# SPDX-License-Identifier: SUL-1.0
"""Compare time and peak memory for equivalent M4 recursive ridge forecasts."""

import argparse
from collections import abc
import dataclasses
import gc
from importlib import metadata
import json
import os
import pathlib
import resource
import statistics
import subprocess
import sys
import tempfile
import time

import numpy as np
import pandas as pd

from benchmarks import m4_global

_SPLITS = {
    "Weekly": m4_global.Split("Weekly", 13, 52, "W-SUN"),
    "Hourly": m4_global.Split("Hourly", 48, 24, "h"),
}
_PACKAGES = {
    "Falak": "falak-ml",
    "MLForecast": "mlforecast",
    "Darts": "darts",
}
_THREAD_SETTINGS = {
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
}


def _peak_mib() -> float:
    """Returns the process high water mark, including imports and input."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return peak / (1024 * 1024)
    if sys.platform.startswith("linux"):
        return peak / 1024
    raise RuntimeError("Peak memory measurement supports Linux and macOS")


def check(values: np.ndarray, reference: np.ndarray) -> None:
    """Rejects invalid results even when both engines fail the same way."""
    if not np.isfinite(values).all() or not np.isfinite(reference).all():
        raise ValueError("Nonfinite forecast")
    np.testing.assert_allclose(values, reference, rtol=1e-7, atol=1e-7)


@dataclasses.dataclass(frozen=True)
class Measurement:
    """Warm timings with the maximum resident size for the full process."""

    split: str
    model: str
    version: str
    repeats: int
    wall_seconds: float
    cpu_seconds: float
    peak_mib: float


def measure(
    predict: abc.Callable[[], np.ndarray],
    shape: tuple[int, int],
    repeats: int,
) -> tuple[np.ndarray, float, float]:
    """Runs one warm-up and verifies every subsequent fit and prediction."""
    if repeats < 1:
        raise ValueError("At least one timed run is required")
    baseline = predict().copy()
    if baseline.shape != shape or not np.isfinite(baseline).all():
        raise ValueError("Invalid forecast shape or values")
    wall, cpu = [], []
    for _ in range(repeats):
        gc.collect()
        start_wall = time.perf_counter()
        start_cpu = time.process_time()
        values = predict()
        cpu.append(time.process_time() - start_cpu)
        wall.append(time.perf_counter() - start_wall)
        check(values, baseline)
    return baseline, statistics.median(wall), statistics.median(cpu)


def _worker(
    folder: pathlib.Path,
    split: m4_global.Split,
    model: str,
    repeats: int,
    destination: pathlib.Path,
) -> None:
    """Measures one implementation on a verified training split."""
    series = split.history(folder)
    data = split.standardize(series)
    methods = {
        "Falak": lambda: split.pooled(data, "recursive"),
        "MLForecast": lambda: split.mlforecast(data),
        "Darts": lambda: split.darts(data),
    }
    values, wall, cpu = measure(
        methods[model], (len(series), split.horizon), repeats
    )
    stats = Measurement(
        split.name,
        model,
        metadata.version(_PACKAGES[model]),
        repeats,
        wall,
        cpu,
        _peak_mib(),
    )
    destination.write_text(
        json.dumps(dataclasses.asdict(stats)), encoding="utf-8"
    )
    np.save(destination.with_suffix(".npy"), values, allow_pickle=False)


def compare(
    folder: pathlib.Path, split: str, repeats: int
) -> list[Measurement]:
    """Runs fresh interpreters sequentially and compares their predictions."""
    measurements = []
    reference = None
    with tempfile.TemporaryDirectory() as tmp:
        for name in _PACKAGES:
            target = pathlib.Path(tmp, name + ".json")
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "benchmarks.m4_resources",
                    str(folder),
                    "--output",
                    str(target),
                    "--repeats",
                    str(repeats),
                    "--worker",
                    split,
                    name,
                ],
                env={**os.environ, **_THREAD_SETTINGS},
                check=True,
            )
            row = Measurement(**json.loads(target.read_text(encoding="utf-8")))
            values = np.load(target.with_suffix(".npy"), allow_pickle=False)
            if reference is None:
                reference = values
            check(values, reference)
            measurements.append(row)
            print(row, flush=True)
    return measurements


def main() -> None:
    """Writes a CSV only for a complete comparison with matched forecasts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=pathlib.Path)
    parser.add_argument("--output", type=pathlib.Path, required=True)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--worker", nargs=2, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    if args.worker:
        split, model = args.worker
        _worker(args.folder, _SPLITS[split], model, args.repeats, args.output)
        return
    results = []
    for name in _SPLITS:
        results.extend(compare(args.folder, name, args.repeats))
    pd.DataFrame(results).to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
