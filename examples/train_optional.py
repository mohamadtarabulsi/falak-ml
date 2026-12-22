# SPDX-License-Identifier: SUL-1.0
"""Evaluates and refits one optional binary classifier on CPU.

Run with --model xgboost, lightgbm or torch. See docs/optional-models.md
for installation, input columns and the interpretation of the output.
"""

import argparse
import importlib
import json
import pathlib

import numpy as np
from numpy import typing as npt
from sklearn import base
from sklearn import pipeline
from sklearn import preprocessing
from sklearn.utils import validation

from falak_ml import dataset
from falak_ml import training

_EXAMPLES = pathlib.Path(__file__).resolve().parent
_Array = npt.NDArray[np.float64]


class TorchClassifier(base.ClassifierMixin, base.BaseEstimator):
    """Wraps a small binary network in the scikit-learn estimator interface."""

    def __init__(self, seed: int = 42, epochs: int = 50):
        self.seed = seed
        self.epochs = epochs

    def fit(self, x: _Array, y: _Array) -> "TorchClassifier":
        """Initializes fresh weights and trains on this fold alone."""
        torch = importlib.import_module("torch")
        inputs = torch.tensor(x, dtype=torch.float32, device="cpu")
        labels = torch.tensor(y, dtype=torch.float32, device="cpu")
        # Keep initialization reproducible without changing the caller's RNG.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(self.seed)
            network = torch.nn.Sequential(
                torch.nn.Linear(x.shape[1], 8, device="cpu"),
                torch.nn.ReLU(),
                torch.nn.Linear(8, 1, device="cpu"),
            )
            optimizer = torch.optim.Adam(network.parameters(), lr=0.01)
            loss = torch.nn.BCEWithLogitsLoss()
            for _ in range(self.epochs):
                optimizer.zero_grad()
                loss(network(inputs).squeeze(1), labels).backward()
                optimizer.step()
        self.network_ = network.eval()
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, x: _Array) -> _Array:
        """Returns probabilities in the same order as classes_."""
        validation.check_is_fitted(self, "network_")
        torch = importlib.import_module("torch")
        inputs = torch.tensor(x, dtype=torch.float32, device="cpu")
        with torch.inference_mode():
            logits = self.network_(inputs).squeeze(1)
            positive = torch.sigmoid(logits).numpy().astype(np.float64)
        return np.column_stack((1 - positive, positive))

    def predict(self, x: _Array) -> npt.NDArray[np.int64]:
        """Applies a fixed probability threshold for scikit-learn callers."""
        return (self.predict_proba(x)[:, 1] >= 0.5).astype(np.int64)


def make_model(name: str) -> base.BaseEstimator:
    """Loads just the selected dependency and returns a cloneable estimator."""
    if name == "xgboost":
        xgboost = importlib.import_module("xgboost")
        return xgboost.XGBClassifier(
            device="cpu",
            n_estimators=32,
            max_depth=3,
            n_jobs=1,
            random_state=42,
        )
    if name == "lightgbm":
        lightgbm = importlib.import_module("lightgbm")
        return lightgbm.LGBMClassifier(
            device_type="cpu",
            n_estimators=32,
            num_leaves=8,
            min_child_samples=4,
            n_jobs=1,
            deterministic=True,
            force_col_wise=True,
            random_state=42,
            verbosity=-1,
        )
    if name == "torch":
        # Refit the scaler alongside the network in each training window.
        return pipeline.make_pipeline(
            preprocessing.StandardScaler(), TorchClassifier()
        )
    raise ValueError(f"Unknown model {name!r}")


def main() -> None:
    """Reports pooled losses and optional forecasts as JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", choices=("xgboost", "lightgbm", "torch"), required=True
    )
    parser.add_argument("--history", type=pathlib.Path)
    parser.add_argument("--future", type=pathlib.Path)
    parser.add_argument("--features", nargs="+", default=["signal", "activity"])
    parser.add_argument("--target", default="target")
    parser.add_argument("--train-days", type=int, default=28)
    parser.add_argument("--test-days", type=int, default=7)
    parser.add_argument("--embargo-days", type=int, default=0)
    args = parser.parse_args()
    history = args.history or _EXAMPLES / "observations.csv"
    future = args.future
    if args.history is None and future is None:
        future = _EXAMPLES / "future.csv"
    try:
        data = dataset.read_csv(
            history, features=args.features, target=args.target
        )
        model = make_model(args.model)
        result = training.evaluate(
            data,
            model=model,
            train_days=args.train_days,
            test_days=args.test_days,
            embargo_days=args.embargo_days,
        )
        fitted = training.refit(data, model=model, evaluation=result)
        forecasts = []
        if future is not None:
            later = dataset.read_csv(
                future, features=args.features, target=None
            )
            probabilities = fitted.predict(later)
            forecasts = [
                {"decision_time": time.isoformat(), "probability": float(p)}
                for time, p in zip(
                    later.decision_times, probabilities, strict=True
                )
            ]
    except ModuleNotFoundError as error:
        parser.error(f"{error}. See docs/optional-models.md for installation.")
    except (ValueError, OSError) as error:
        parser.error(str(error))
    print(
        json.dumps(
            {
                "model": args.model,
                "folds": result.folds,
                "test_rows": len(result.predictions),
                "brier": result.score,
                "reference_brier": result.reference_score,
                "last_label_end": fitted.last_label_end.isoformat(),
                "forecasts": forecasts,
            },
            allow_nan=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
