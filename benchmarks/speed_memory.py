# SPDX-License-Identifier: SUL-1.0
"""Measure time and peak memory of training on small and large panels.

Every row of the result comes from its own process, one at a time. Install
the benchmark group first and leave the computer otherwise idle:

    python -m benchmarks.speed_memory --output speed.csv
    python -m benchmarks.speed_memory --panels daily_1k --tasks lightgbm
"""

import argparse
import contextlib
import dataclasses
import gc
import importlib
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import threading
import time

import numpy as np
import pandas as pd

_LAGS = 30
_LEVELS = (0.1, 0.5, 0.9)
_MIB = 1024


@dataclasses.dataclass(frozen=True)
class Shape:
    """Size of one synthetic panel, without its held-out last periods."""

    series: int
    periods: int
    freq: str
    season: int
    horizon: int = 14
    tasks: tuple[str, ...] = (
        "lightgbm",
        "quantiles",
        "predictor_fast",
        "predictor_medium",
    )


PANELS = {
    "everyday": Shape(6, 700, "D", 7, 28, ("automatic",)),
    "daily_1k": Shape(1_000, 730, "D", 7),
    "daily_10k": Shape(10_000, 365, "D", 7),
    "daily_100k": Shape(100_000, 100, "D", 7),
    "hourly_long": Shape(50, 20_000, "h", 24),
}


def panel(shape: Shape, seed: int = 0) -> pd.DataFrame:
    """Draws sales-like series with a level, a cycle and lasting shocks."""
    rng = np.random.default_rng(seed)
    count = shape.periods + shape.horizon
    steps = np.arange(count)
    level = rng.uniform(20, 200, (shape.series, 1))
    cycle = rng.normal(0, 0.2, (shape.series, shape.season))
    shocks = rng.normal(0, 0.05, (shape.series, count))
    for index in range(1, count):
        shocks[:, index] += 0.8 * shocks[:, index - 1]
    values = level * (1 + cycle[:, steps % shape.season] + shocks)
    ids = np.array([f"s{index:06d}" for index in range(shape.series)], object)
    dates = pd.date_range("2022-01-01", periods=count, freq=shape.freq)
    return pd.DataFrame(
        {
            "unique_id": np.repeat(ids, count),
            "ds": np.tile(dates, shape.series),
            "y": values.ravel(),
        }
    )


def _status(field: str) -> float:
    """Reads one memory figure of this process in MiB (Linux)."""
    with open("/proc/self/status", encoding="ascii") as stream:
        for line in stream:
            if line.startswith(field):
                return int(line.split()[1]) / _MIB
    raise RuntimeError(f"No {field} in /proc/self/status")


def _children(pid: str) -> list[str]:
    """Lists every process that this one started, and theirs."""
    found = []
    for path in pathlib.Path(f"/proc/{pid}/task").glob("*/children"):
        with contextlib.suppress(OSError):
            for child in path.read_text(encoding="ascii").split():
                found += [child, *_children(child)]
    return found


def _private(pid: str) -> float:
    """Reads the memory of a process without what it shares with others."""
    total = 0
    with contextlib.suppress(OSError):
        path = pathlib.Path(f"/proc/{pid}/smaps_rollup")
        for line in path.read_text(encoding="ascii").splitlines():
            if line.startswith("Private_"):
                total += int(line.split()[1])
    return total / _MIB


class _Helpers:
    """Watches the memory of other processes that a library starts."""

    def __init__(self):
        self.peak = 0.0
        self._done = threading.Event()
        self._thread = threading.Thread(target=self._watch, daemon=True)

    def _watch(self) -> None:
        while not self._done.wait(0.2):
            total = sum(map(_private, _children("self")))
            self.peak = max(self.peak, total)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *_):
        self._done.set()
        self._thread.join()


class Meter:
    """Collects wall time, processor time and memory for named phases."""

    def __init__(self):
        self.rows = []

    @contextlib.contextmanager
    def phase(self, name: str):
        """Times the enclosed block from an emptied memory high-water mark."""
        gc.collect()
        pathlib.Path("/proc/self/clear_refs").write_text("5", encoding="ascii")
        before = _status("VmRSS")
        with _Helpers() as helpers:
            cpu, wall = time.process_time(), time.perf_counter()
            yield
            seconds = time.perf_counter() - wall
            cpu = time.process_time() - cpu
        peak = _status("VmHWM")
        self.rows.append(
            {
                "phase": name,
                "seconds": seconds,
                "cpu_seconds": cpu,
                "peak_mib": peak,
                "added_mib": peak - before,
                "helpers_mib": helpers.peak,
            }
        )


def _booster(**options):
    """Gives every library the same trees on every processor."""
    lightgbm = importlib.import_module("lightgbm")
    settings = {"n_estimators": 100, "n_jobs": os.cpu_count(), "verbosity": -1}
    return lightgbm.LGBMRegressor(**settings | options)


def _quantile_boosters() -> dict:
    return {
        f"q{level}": _booster(objective="quantile", alpha=level)
        for level in _LEVELS
    }


def _falak_lags(meter, data, shape, folder):
    """Fits one recursive booster on 30 lags of the raw target."""
    forecast = importlib.import_module("falak_ml.forecast")
    recipe = forecast.regression(
        _booster(),
        lags=range(1, _LAGS + 1),
        windows=(),
        ewm=(),
        calendar=False,
        scale=False,
    )
    with meter.phase("fit"):
        fitted = forecast.fit_regression(
            data, recipe, horizon=shape.horizon, freq=shape.freq
        )
    with meter.phase("predict"):
        result = fitted.predict()
    path = folder / "falak.model"
    with meter.phase("save"):
        forecast.save_regression(fitted, path)
    with meter.phase("load"):
        forecast.load_regression(path)
    return result["prediction"]


def _mlforecast(shape, models):
    """Builds the same lag table on every processor."""
    library = importlib.import_module("mlforecast")
    return library.MLForecast(
        models=models,
        freq=shape.freq,
        lags=range(1, _LAGS + 1),
        num_threads=os.cpu_count(),
    )


def _mlforecast_lags(meter, data, shape, folder):
    engine = _mlforecast(shape, {"model": _booster()})
    with meter.phase("fit"):
        engine.fit(data)
    with meter.phase("predict"):
        result = engine.predict(shape.horizon)
    path = folder / "mlforecast"
    with meter.phase("save"):
        engine.save(path)
    with meter.phase("load"):
        type(engine).load(path)
    return result["model"]


def _darts_lags(meter, data, shape, folder):
    """Counts the conversion to Darts series as its own phase."""
    darts = importlib.import_module("darts")
    models = importlib.import_module("darts.models")
    with meter.phase("convert"):
        series = darts.TimeSeries.from_group_dataframe(
            data, "unique_id", "ds", "y", freq=shape.freq, verbose=False
        )
    model = models.LightGBMModel(
        lags=_LAGS,
        output_chunk_length=1,
        n_estimators=100,
        n_jobs=os.cpu_count(),
        verbose=-1,
        use_static_covariates=False,
    )
    with meter.phase("fit"):
        model.fit(series)
    with meter.phase("predict"):
        result = model.predict(shape.horizon, series=series)
    path = folder / "darts.pkl"
    with meter.phase("save"):
        model.save(path)
    with meter.phase("load"):
        type(model).load(path)
    return np.concatenate([item.values().ravel() for item in result])


def _falak_quantiles(meter, data, shape, folder):
    """Fits one booster per level on the shared lag table."""
    del folder
    forecast = importlib.import_module("falak_ml.forecast")
    boosters = _quantile_boosters()
    recipe = forecast.regression(
        boosters["q0.5"],
        lags=range(1, _LAGS + 1),
        windows=(),
        ewm=(),
        calendar=False,
        scale=False,
    )
    with meter.phase("fit"):
        prepared = forecast.preprocess_regression(
            data, recipe, horizon=shape.horizon, freq=shape.freq
        )
        fitted = prepared.fit_models(boosters)
    with meter.phase("predict"):
        result = {name: model.predict() for name, model in fitted.items()}
    return result["q0.5"]["prediction"]


def _mlforecast_quantiles(meter, data, shape, folder):
    del folder
    engine = _mlforecast(shape, _quantile_boosters())
    with meter.phase("fit"):
        engine.fit(data)
    with meter.phase("predict"):
        result = engine.predict(shape.horizon)
    return result["q0.5"]


def _predictor(preset):
    """Compares a preset's models on past dates and refits the blend."""

    def run(meter, data, shape, folder):
        forecast = importlib.import_module("falak_ml.forecast")
        predictor = forecast.Predictor(shape.horizon, freq=shape.freq)
        with meter.phase("fit"):
            predictor.fit(data, preset=preset, windows=1, keep="blend")
        with meter.phase("predict"):
            result = predictor.predict()
        path = folder / "predictor.model"
        with meter.phase("save"):
            predictor.save(path)
        with meter.phase("load"):
            forecast.Predictor.load(path, trusted=True)
        return result["prediction"]

    return run


def _automatic(meter, data, shape, folder):
    """Runs what falak-ml auto does with a file, without its report."""
    del folder
    autopilot = importlib.import_module("falak_ml.forecast.autopilot")
    with meter.phase("fit"):
        result = autopilot.auto(data, shape.horizon, pretrained=False)
    return result.forecast["forecast"]


JOBS = {
    "lightgbm": {
        "Falak ML": _falak_lags,
        "MLForecast": _mlforecast_lags,
        "Darts": _darts_lags,
    },
    "quantiles": {
        "Falak ML": _falak_quantiles,
        "MLForecast": _mlforecast_quantiles,
    },
    "predictor_fast": {"Falak ML": _predictor("fast")},
    "predictor_medium": {"Falak ML": _predictor("medium_quality")},
    "automatic": {"Falak ML": _automatic},
}


def _worker(name: str, task: str, library: str, output: pathlib.Path) -> None:
    """Runs one job in this process and scores it on the held-out days."""
    shape = PANELS[name]
    data = panel(shape)
    held = (
        data.groupby("unique_id").cumcount(ascending=False) < shape.horizon
    ).to_numpy()
    actual = data.loc[held, "y"].to_numpy()
    data = data[~held].reset_index(drop=True)
    meter = Meter()
    folder = output.parent
    predicted = JOBS[task][library](meter, data, shape, folder)
    error = float(np.abs(np.asarray(predicted) - actual).mean())
    rows = [
        {"panel": name, "task": task, "library": library, **row, "mae": error}
        for row in meter.rows
    ]
    output.write_text(json.dumps(rows), encoding="utf-8")


def measure(name: str, task: str, library: str, limit: float) -> list[dict]:
    """Starts a fresh interpreter, giving up after the time limit."""
    with tempfile.TemporaryDirectory() as folder:
        output = pathlib.Path(folder, "rows.json")
        command = [sys.executable, "-m", "benchmarks.speed_memory"]
        command += ["--worker", name, task, library, "--output", str(output)]
        failed = {"panel": name, "task": task, "library": library}
        try:
            subprocess.run(command, check=True, timeout=limit)
        except subprocess.TimeoutExpired:
            return [failed | {"phase": f"stopped after {limit:g} s"}]
        except subprocess.CalledProcessError as error:
            return [failed | {"phase": f"failed with code {error.returncode}"}]
        return json.loads(output.read_text(encoding="utf-8"))


def main() -> None:
    """Runs the requested jobs one after another and prints each result."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panels", nargs="+", default=list(PANELS))
    parser.add_argument("--tasks", nargs="+", choices=list(JOBS))
    parser.add_argument("--libraries", nargs="+")
    parser.add_argument("--limit", type=float, default=900)
    parser.add_argument("--output", type=pathlib.Path)
    parser.add_argument("--worker", nargs=3, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        _worker(*args.worker, args.output)
        return
    rows = []
    for name in args.panels:
        for task in args.tasks or PANELS[name].tasks:
            for library in args.libraries or JOBS[task]:
                if library not in JOBS[task]:
                    continue
                rows += measure(name, task, library, args.limit)
                table = pd.DataFrame(rows)
                print(table[table.panel == name].tail(5).to_string())
                if args.output:
                    table.to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
