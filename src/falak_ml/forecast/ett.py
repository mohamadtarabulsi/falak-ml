# SPDX-License-Identifier: SUL-1.0
"""Electricity transformer temperature benchmarks on fixed calendar splits."""

import dataclasses
import os

import pandas as pd

from falak_ml.forecast._types import Forecasters
from falak_ml.forecast import _validation
from falak_ml.forecast import datasets
from falak_ml.forecast import runner
from falak_ml.forecast._datasets import CATALOG


@dataclasses.dataclass(frozen=True)
class ETTBenchmark:
    """Contains non-overlapping, unscaled electricity transformer records.

    Attributes:
        train: The first 360 days.
        validation: The following 120 days.
        test: The next 120 days, excluding unused data after the benchmark.
        freq: Pandas frequency for the source calendar.
        past: Measured columns available with the corresponding target.
    """

    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame
    freq: str
    past: tuple[str, ...]

    def backtest(
        self,
        models: Forecasters,
        *,
        horizon: int,
        split: str = "validation",
        step: int | None = None,
        max_history: int | None = None,
    ) -> pd.DataFrame:
        """Refits at rolling origins and scores complete horizons in a split.

        Args:
            models: Named forecasters as in forecast.backtest.
            horizon: Samples per forecast, measured in source periods.
            split: "validation" or "test". Testing includes the validation
                observations in the available history.
            step: Spacing between origins. Defaults to horizon.
            max_history: Optional limit on past observations per series.

        Returns:
            A backtest table starting at the first timestamp in the split.
            Any remaining periods shorter than a full horizon are unscored.

        Raises:
            ValueError: Invalid split, step or horizon.
        """
        if not isinstance(split, str) or split not in ("validation", "test"):
            raise ValueError("Expected split='validation' or 'test'")
        horizon = _validation.positive(horizon, "horizon")
        step = horizon if step is None else _validation.positive(step, "step")
        history = [self.train]
        evaluation = self.validation
        if split == "test":
            history.append(self.validation)
            evaluation = self.test

        dates = pd.DatetimeIndex(evaluation["ds"].unique()).sort_values()
        if horizon > len(dates):
            raise ValueError("horizon exceeds split length")
        # backtest schedules from the end. Trim unused rows so that the
        # first forecast starts exactly at the split even for uneven steps.
        windows, remainder = divmod(len(dates) - horizon, step)
        stop = dates[-1 - remainder]
        history.append(evaluation[evaluation["ds"] <= stop])
        return runner.backtest(
            pd.concat(history, ignore_index=True),
            models,
            freq=self.freq,
            horizon=horizon,
            windows=windows + 1,
            step=step,
            max_history=max_history,
            past=self.past,
            level=None,
        )


def ett_benchmark(
    name: str,
    *,
    task: str = "MS",
    cache_dir: str | os.PathLike[str] | None = None,
    offline: bool = False,
) -> ETTBenchmark:
    """Loads the Informer calendar splits of an ETT-small dataset.

    Args:
        name: One of etth1, etth2, ettm1 or ettm2.
        task: "S" for oil temperature, "MS" to predict oil temperature
            with past load readings or "M" for seven target series.
        cache_dir: Optional directory of verified original files.
        offline: Read only from cache_dir.

    Returns:
        Disjoint training, validation and test data in original units. The
        six load readings in MS are observations, never known future inputs.

    Raises:
        ValueError: Unsupported task, dataset or invalid source data.
    """
    if not isinstance(name, str) or name not in (
        "etth1",
        "etth2",
        "ettm1",
        "ettm2",
    ):
        raise ValueError("Expected etth1, etth2, ettm1 or ettm2")
    if not isinstance(task, str) or task not in ("S", "MS", "M"):
        raise ValueError("Expected task='S', 'MS' or 'M'")
    panel = datasets.load_dataset(name, cache_dir=cache_dir, offline=offline)
    item = CATALOG[name]
    past = ()
    if task == "MS":
        past = tuple(label for label in item.targets if label != "OT")
        readings = panel.pivot(index="ds", columns="unique_id", values="y")
        panel = (
            readings.rename(columns={"OT": "y"})
            .rename_axis(columns=None)
            .reset_index()
            .assign(unique_id="OT")[["unique_id", "ds", "y", *past]]
        )
    elif task == "S":
        panel = panel[panel["unique_id"] == "OT"]

    start = pd.Timestamp(item.start)

    def span(first_day: int, end_day: int) -> pd.DataFrame:
        """Selects whole periods including all target channels."""
        mask = panel["ds"].between(
            start + pd.Timedelta(days=first_day),
            start + pd.Timedelta(days=end_day),
            inclusive="left",
        )
        return panel[mask].reset_index(drop=True)

    return ETTBenchmark(
        span(0, 360), span(360, 480), span(480, 600), item.freq, past
    )
