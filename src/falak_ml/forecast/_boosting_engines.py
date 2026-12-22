# SPDX-License-Identifier: SUL-1.0
"""Routes training and validation matrices to native tree boosting APIs."""

import dataclasses
import importlib
import numbers
from typing import Any

import numpy as np
import pandas as pd

from falak_ml.forecast import _boosting_categories as categories
from falak_ml.forecast import _validation


@dataclasses.dataclass(frozen=True)
class Settings:
    """Uses the same search budget and validation objective for all engines."""

    engine: str
    rounds: int
    patience: int
    depth: int
    learning_rate: float
    seed: int
    codec: categories.Codec = categories.Codec()

    def __post_init__(self) -> None:
        if self.engine not in ("lightgbm", "xgboost", "catboost"):
            raise ValueError("Expected lightgbm, xgboost or catboost")
        _validation.positive(self.rounds, "rounds")
        _validation.positive(self.patience, "patience")
        if _validation.positive(self.depth, "depth") > 12:
            raise ValueError("Expected depth <= 12")
        if (
            not isinstance(self.learning_rate, numbers.Real)
            or isinstance(self.learning_rate, (bool, np.timedelta64))
            or not 0 < self.learning_rate <= 1
        ):
            raise ValueError("Expected learning_rate in (0, 1]")
        if (
            not isinstance(self.seed, (int, np.integer))
            or isinstance(self.seed, (bool, np.timedelta64))
            or not 0 <= self.seed < 2**31
        ):
            raise ValueError("Expected 0 <= seed < 2**31")


@dataclasses.dataclass(frozen=True)
class Columns:
    """Reconstitutes categorical codes from contiguous one-hot columns."""

    offset: int
    sizes: tuple[int, ...]
    engine: str

    dynamic: tuple[tuple[int, tuple[int, ...]], ...] = ()

    def with_dynamic(self, codec, schema, design, mask):
        """Freezes category order from eligible training examples only."""
        levels = []
        for pos in codec.indices(self.offset, schema):
            index = pos if pos < self.offset else pos + sum(self.sizes)
            labels = pd.unique(design[mask, index]).astype(np.int64)
            levels.append((pos, tuple(labels)))
        return dataclasses.replace(self, dynamic=tuple(levels))

    @property
    def categorical(self) -> list[str]:
        """Returns engine-safe column names independent of user labels."""
        return [f"c{i}" for i in range(len(self.sizes))] + [
            f"d{i}" for i in range(len(self.dynamic))
        ]

    def frame(self, design: np.ndarray, *, training=False) -> pd.DataFrame:
        """Uses a fixed category order, including for single-ID predictions."""
        end = self.offset + sum(self.sizes)
        numeric = np.column_stack((design[:, : self.offset], design[:, end:]))
        frame = pd.DataFrame(
            numeric, columns=[f"x{i}" for i in range(numeric.shape[1])]
        )
        start = self.offset
        for name, size in zip(self.categorical, self.sizes):
            block = design[:, start : start + size]
            codes = block.argmax(axis=1)
            if not np.array_equal(block, codes[:, None] == np.arange(size)):
                raise ValueError("Expected one-hot categorical inputs")
            if training and len(np.unique(codes)) != size:
                raise ValueError(
                    "Every category needs a positive-weight training row"
                )
            if self.engine == "catboost":
                frame[name] = codes
            else:
                frame[name] = pd.Categorical.from_codes(
                    codes, categories=np.arange(size)
                )
            start += size
        for index, (pos, levels) in enumerate(self.dynamic):
            values = frame.pop(f"x{pos}")
            codes = pd.Index(levels).get_indexer(values)
            if (codes < 0).any():
                raise ValueError(
                    "Unknown dynamic category. Each level needs a "
                    "positive-weight training row for this estimator"
                )
            if self.engine == "catboost":
                frame[f"d{index}"] = codes
            else:
                frame[f"d{index}"] = pd.Categorical.from_codes(
                    codes, categories=np.arange(len(levels))
                )
        return frame


@dataclasses.dataclass(frozen=True)
class Rows:
    """Stores one side of an explicit chronological split."""

    features: pd.DataFrame
    target: np.ndarray
    weights: np.ndarray | None

    @property
    def eval_weights(self) -> list[np.ndarray] | None:
        """Wraps weights for APIs expecting a list of validation sets."""
        return [self.weights] if self.weights is not None else None


@dataclasses.dataclass(frozen=True)
class Learner:
    """Applies a fitted booster at its selected number of iterations."""

    booster: Any
    columns: Columns
    rounds: int

    def predict(self, design: np.ndarray) -> np.ndarray:
        """Converts the Falak design into native engine inputs."""
        return self.booster.predict(self.columns.frame(design))


def fit(
    options: Settings, columns: Columns, train: Rows, valid: Rows
) -> Learner:
    """Fits one early-stopped estimator, using only validation MAE to stop."""
    try:
        library = importlib.import_module(options.engine)
    except ImportError as exc:
        raise ImportError(
            f"Install {options.engine} to use this boosting engine"
        ) from exc

    if options.engine == "catboost":
        booster = library.CatBoostRegressor(
            iterations=int(options.rounds),
            learning_rate=float(options.learning_rate),
            depth=int(options.depth),
            random_seed=int(options.seed),
            thread_count=1,
            eval_metric="MAE",
            use_best_model=True,
            allow_writing_files=False,
            verbose=False,
        )

        def pool(rows):
            return library.Pool(
                rows.features,
                label=rows.target,
                weight=rows.weights,
                cat_features=columns.categorical,
                thread_count=1,
            )

        booster.fit(
            pool(train),
            eval_set=pool(valid),
            early_stopping_rounds=int(options.patience),
        )
        best = booster.get_best_iteration() + 1
    elif options.engine == "lightgbm":

        def dataset(rows):
            return library.Dataset(
                rows.features,
                label=rows.target,
                weight=rows.weights,
                categorical_feature=columns.categorical,
            )

        booster = library.train(
            {
                "objective": "regression",
                "metric": "mae",
                "min_data_in_leaf": 2,
                "max_depth": int(options.depth),
                "num_leaves": min(31, 2 ** int(options.depth)),
                "learning_rate": float(options.learning_rate),
                "seed": int(options.seed),
                "num_threads": 1,
                "verbosity": -1,
            },
            dataset(train),
            num_boost_round=int(options.rounds),
            valid_sets=[dataset(valid)],
            callbacks=[
                library.early_stopping(int(options.patience), verbose=False)
            ],
        )
        best = booster.best_iteration
    else:
        booster = library.XGBRegressor(
            n_estimators=int(options.rounds),
            learning_rate=float(options.learning_rate),
            max_depth=int(options.depth),
            random_state=int(options.seed),
            n_jobs=1,
            tree_method="hist",
            enable_categorical=True,
            eval_metric="mae",
            early_stopping_rounds=int(options.patience),
        )
        booster.fit(
            train.features,
            train.target,
            sample_weight=train.weights,
            eval_set=[(valid.features, valid.target)],
            sample_weight_eval_set=valid.eval_weights,
            verbose=False,
        )
        best = booster.best_iteration + 1
    return Learner(booster, columns, best)
