# SPDX-License-Identifier: SUL-1.0
"""Evaluates a tuning rule on the fixture, then fits it for future rows."""

import pathlib

from falak_ml import comparison
from falak_ml import dataset
from falak_ml import selection
from falak_ml import training


def main() -> None:
    """Compares tuned and fixed logistic regressions on identical test rows."""
    directory = pathlib.Path(__file__).parent
    history = dataset.read_csv(
        directory / "observations.csv", features=("signal", "activity")
    )
    # Newer scikit-learn releases use alpha = 1 / C.
    if "logisticregression__alpha" in training.make_model().get_params():
        grid = {"logisticregression__alpha": [10.0, 2.0, 0.5, 0.1]}
    else:
        grid = {"logisticregression__C": [0.1, 0.5, 2.0, 10.0]}
    result = selection.nested_search(history, param_grid=grid)
    for choice in result.selections:
        print(f"Fold {choice.fold} selected {choice.parameters}")

    fixed = training.evaluate(history)
    gap = comparison.paired(result.evaluation, fixed, block_size=7)
    print(f"Tuned Brier score {gap.candidate_score:.4f}")
    print(f"Fixed Brier score {gap.benchmark_score:.4f}")
    print(f"Paired difference {gap.difference:+.4f}")
    print(f"Approximate 95% interval [{gap.lower:+.4f}, {gap.upper:+.4f}]")

    fitted, final = selection.tune_and_refit(history, param_grid=grid)
    print(f"Final fit selected {final.parameters}")
    future = dataset.read_csv(
        directory / "future.csv", features=history.features, target=None
    )
    print(f"Predicted probabilities {fitted.predict(future)}")


if __name__ == "__main__":
    main()
