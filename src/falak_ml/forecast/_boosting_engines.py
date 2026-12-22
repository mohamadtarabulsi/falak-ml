# SPDX-License-Identifier: SUL-1.0
"""Routes training and validation matrices to native tree boosting APIs."""

from collections import abc
import dataclasses
import numbers
import types
from typing import Any

import numpy as np
import pandas as pd

from falak_ml import _native
from falak_ml.forecast import _boosting_categories as categories
from falak_ml.forecast import _boosting_params
from falak_ml.forecast import _tree_devices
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
    devices: int | str = 1
    device: str | None = None
    params: abc.Mapping[str, Any] | None = None  # Missing in older pickles.

    def __post_init__(self) -> None:
        if self.engine not in ("lightgbm", "xgboost", "catboost"):
            raise ValueError("Expected lightgbm, xgboost or catboost")
        _tree_devices.check(self.devices, self.device)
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
        extra = _boosting_params.checked(self.engine, self.params)
        object.__setattr__(self, "params", extra)

    def placement(self, cells: int) -> dict[str, Any]:
        """Returns the engine's arguments for a table of this many cells."""
        return _tree_devices.arguments(
            self.engine, cells, self.devices, self.device
        )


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


def _catboost(
    library: types.ModuleType,
    options: Settings,
    columns: Columns,
    train: Rows,
    valid: Rows,
) -> tuple[Any, int]:
    """Fits CatBoost and returns its best number of trees."""
    place = options.placement(train.features.size)
    booster = library.CatBoostRegressor(
        iterations=int(options.rounds),
        learning_rate=float(options.learning_rate),
        depth=int(options.depth),
        random_seed=int(options.seed),
        eval_metric="MAE",
        use_best_model=True,
        allow_writing_files=False,
        verbose=False,
        **place,
    ).set_params(**options.params)
    pools = [
        library.Pool(
            rows.features,
            label=rows.target,
            weight=rows.weights,
            cat_features=columns.categorical,
            thread_count=place["thread_count"],
        )
        for rows in (train, valid)
    ]
    booster.fit(
        pools[0],
        eval_set=pools[1],
        early_stopping_rounds=int(options.patience),
    )
    return booster, booster.get_best_iteration() + 1


def _lightgbm(
    library: types.ModuleType,
    options: Settings,
    columns: Columns,
    train: Rows,
    valid: Rows,
) -> tuple[Any, int]:
    """Fits LightGBM and returns its best number of trees."""
    _boosting_params.spelled(library, options.params)
    data = [
        library.Dataset(
            rows.features,
            label=rows.target,
            weight=rows.weights,
            categorical_feature=columns.categorical,
        )
        for rows in (train, valid)
    ]
    booster = library.train(
        {
            "objective": "regression",
            "metric": "mae",
            "min_data_in_leaf": 2,
            "max_depth": int(options.depth),
            "num_leaves": min(31, 2 ** int(options.depth)),
            "learning_rate": float(options.learning_rate),
            "seed": int(options.seed),
            "verbosity": -1,
            **options.placement(train.features.size),
            **options.params,
        },
        data[0],
        num_boost_round=int(options.rounds),
        valid_sets=[data[1]],
        callbacks=[
            library.early_stopping(int(options.patience), verbose=False)
        ],
    )
    # Boosting with dropout never stops early.
    return booster, booster.best_iteration or booster.current_iteration()


def _xgboost(
    library: types.ModuleType,
    options: Settings,
    columns: Columns,
    train: Rows,
    valid: Rows,
) -> tuple[Any, int]:
    """Fits XGBoost and returns its best number of trees."""
    del columns  # The frames already mark categorical columns.
    booster = library.XGBRegressor(
        n_estimators=int(options.rounds),
        learning_rate=float(options.learning_rate),
        max_depth=int(options.depth),
        random_state=int(options.seed),
        tree_method="hist",
        enable_categorical=True,
        eval_metric="mae",
        early_stopping_rounds=int(options.patience),
        **options.placement(train.features.size),
    ).set_params(**options.params)
    booster.fit(
        train.features,
        train.target,
        sample_weight=train.weights,
        eval_set=[(valid.features, valid.target)],
        sample_weight_eval_set=valid.eval_weights,
        verbose=False,
    )
    # Forecasts come from tables in main memory, also after a GPU fit.
    booster.set_params(device="cpu")
    return booster, booster.best_iteration + 1


def fit(
    options: Settings, columns: Columns, train: Rows, valid: Rows
) -> Learner:
    """Fits one early-stopped estimator, using only validation MAE to stop."""
    library = _native.load(options.engine)
    train_engine = {
        "catboost": _catboost,
        "lightgbm": _lightgbm,
        "xgboost": _xgboost,
    }[options.engine]
    with _tree_devices.explained(options.engine):
        booster, best = train_engine(library, options, columns, train, valid)
    return Learner(booster, columns, best)
