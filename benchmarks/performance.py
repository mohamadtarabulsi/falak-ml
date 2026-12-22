# SPDX-License-Identifier: SUL-1.0
"""Check walk-forward evaluation results and wall time on synthetic data."""

import pathlib
import statistics
import time

from falak_ml import dataset
from falak_ml import training

_MAX_SECONDS = 0.5
_INPUT = (
    pathlib.Path(__file__).resolve().parents[1]
    / "examples"
    / "observations.csv"
)


def main() -> None:
    """Time fresh linear fits on the same 84 observations in every trial."""
    data = dataset.read_csv(_INPUT, features=("signal", "activity"))
    samples = []
    for trial in range(6):
        start = time.perf_counter()
        result = training.evaluate(data)
        elapsed = time.perf_counter() - start
        summary = (
            result.folds,
            len(result.predictions),
            result.metric,
            f"{result.score:.6f}",
        )
        if summary != (8, 56, "Brier score", "0.213327"):
            raise SystemExit(f"Unexpected walk-forward result: {summary}")
        if trial:  # Check the warm-up evaluation but omit it from the median.
            samples.append(elapsed)
    median = statistics.median(samples)
    print(
        f"8 folds, 56 predictions, Brier score 0.213327, "
        f"median {median:.6f} s, limit {_MAX_SECONDS:.2f} s"
    )
    if median > _MAX_SECONDS:
        raise SystemExit("Walk-forward evaluation exceeded the time limit")


if __name__ == "__main__":
    main()
