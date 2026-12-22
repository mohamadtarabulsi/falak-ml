# SPDX-License-Identifier: SUL-1.0
"""Advances native tree learners together across folds and forecast leads."""

# This adapter consumes the same batches and state as the regression fitter.
# pylint: disable=protected-access

import dataclasses
from typing import Any

import numpy as np

from falak_ml import _native
from falak_ml.forecast import _boosting_engines as engines
from falak_ml.forecast import _boosting_params
from falak_ml.forecast import _global_design as design
from falak_ml.forecast import boosting
from falak_ml.forecast.fitted import FittedRegression, PreparedRegression


@dataclasses.dataclass
class _Tree:
    """Exposes a growing ensemble through the fitted regression interface."""

    booster: Any
    columns: engines.Columns
    matrix: Any = None
    iteration: int = 0

    def predict(self, features: np.ndarray) -> np.ndarray:
        """Evaluates the current stage using the training category order."""
        frame = self.columns.frame(features)
        if self.columns.engine == "lightgbm":
            return self.booster.predict(frame, num_threads=1)
        if self.columns.engine == "catboost":
            return self.booster.predict(
                frame, ntree_end=self.iteration, thread_count=1
            )
        return self.booster.inplace_predict(frame)

    def advance(self, iteration: int) -> None:
        """Adds a round, converting to the engine's iteration convention."""
        if self.columns.engine == "lightgbm":
            self.booster.update()
        elif self.columns.engine == "catboost":
            self.iteration = min(int(iteration), self.booster.tree_count_)
        else:
            self.booster.update(self.matrix, iteration - 1)

    def finish(self) -> None:
        """Detaches the training matrix once the stopping point is final."""
        if self.columns.engine == "lightgbm":
            self.booster.free_dataset()
        elif self.columns.engine == "xgboost":
            # Forecasts come from tables in main memory, also after a GPU fit.
            self.booster.set_param({"device": "cpu"})
        self.matrix = None


def _tree(
    train: engines.Rows, columns: engines.Columns, options: engines.Settings
) -> _Tree:
    """Creates a native booster using only the released training rows."""
    library = _native.load(options.engine)
    extra = options.params or {}
    if options.engine == "catboost":
        # Continuing a one-tree CatBoost fit resets internal state. Train
        # once and evaluate the same ensemble at each prefix, including
        # when its prior predictions become lags in a recursive forecast.
        place = options.placement(train.features.size)
        matrix = library.Pool(
            train.features,
            label=train.target,
            weight=train.weights,
            cat_features=columns.categorical,
            thread_count=place["thread_count"],
        )
        booster = library.CatBoostRegressor(
            iterations=int(options.rounds),
            learning_rate=float(options.learning_rate),
            depth=int(options.depth),
            random_seed=int(options.seed),
            use_best_model=False,
            allow_writing_files=False,
            verbose=False,
            **place,
        ).set_params(**extra)
        return _Tree(booster.fit(matrix), columns)
    params = {
        "max_depth": int(options.depth),
        "learning_rate": float(options.learning_rate),
        "seed": int(options.seed),
    }
    if options.engine == "lightgbm":
        _boosting_params.spelled(library, extra)
        params.update(
            objective="regression",
            min_data_in_leaf=2,
            num_leaves=min(31, 2 ** int(options.depth)),
            verbosity=-1,
            **options.placement(train.features.size),
        )
        params.update(extra)
        matrix = library.Dataset(
            train.features,
            label=train.target,
            weight=train.weights,
            categorical_feature=columns.categorical,
            params=params,
        )
        return _Tree(library.Booster(params=params, train_set=matrix), columns)
    place = options.placement(train.features.size)
    params.update(objective="reg:squarederror", tree_method="hist", **place)
    params.update(extra)
    matrix = library.DMatrix(
        train.features,
        label=train.target,
        weight=train.weights,
        enable_categorical=True,
        nthread=place["n_jobs"],
    )
    return _Tree(
        library.Booster(params=params, cache=[matrix]), columns, matrix
    )


def initialize(
    prepared: PreparedRegression, options: engines.Settings
) -> FittedRegression:
    """Builds one learner per direct lead or one shared learner."""
    schema = prepared._schema
    base = engines.Columns(
        prepared._groups[0].training.origins.shape[-1]
        + len(schema.past)
        + len(schema.static),
        tuple(len(levels) for _, levels in schema.vocabulary),
        options.engine,
    )
    trees = []
    counts = []
    for batch in prepared._batches():
        mask = (
            np.ones(len(batch.targets), dtype=bool)
            if batch.weights is None
            else batch.weights > 0
        )
        if not mask.any():
            raise ValueError("No positive sample_weight for training")
        columns = base.with_dynamic(options.codec, schema, batch.design, mask)
        rows = boosting._rows(batch, columns, mask, training=True)
        trees.append(_tree(rows, columns, options))
        counts.append(int(mask.sum()))
    return FittedRegression(
        prepared._model,
        options.codec.schema(schema),
        prepared._ids,
        prepared._leads,
        tuple(trees),
        tuple(counts),
        design.context(prepared._groups, prepared._model.spec),
        prepared._origin,
        prepared._reference.copy(),
    )


def advance(fitted: FittedRegression, iteration: int) -> None:
    """Updates all learners once before the next validation forecast."""
    for tree in fitted._estimators:
        tree.advance(iteration)


def refit(
    prepared: PreparedRegression, options: engines.Settings, rounds: int
) -> FittedRegression:
    """Trains on the final released window without monitoring validation."""
    fitted = initialize(prepared, dataclasses.replace(options, rounds=rounds))
    for iteration in range(1, rounds + 1):
        advance(fitted, iteration)
    for tree in fitted._estimators:
        tree.finish()
    return fitted
