# SPDX-License-Identifier: SUL-1.0
"""Ways to guess the first sales of a product from its details.

Every model gets the details of earlier launches, one row each, and their
sales by period since launch. It returns such a row of sales for each new
product. The effect of the season is taken out before and put back later.
"""

from collections import abc
import dataclasses

import numpy as np
import pandas as pd
from sklearn import base
from sklearn import compose
from sklearn import ensemble
from sklearn import impute
from sklearn import linear_model
from sklearn import model_selection
from sklearn import neighbors
from sklearn import pipeline
from sklearn import preprocessing

BLEND = "blend"
SIMPLE = ("average", "category")
# Launches of all products that count as much as those of one category.
_PRIOR = 5.0
_NEIGHBORS = 20
_LEAF = 5
# Boosted trees see the time since launch in at most this many steps.
_STEPS = 14
_CATALOG = (
    ("average", "Average of all earlier launches", True),
    ("category", "Average of launches in the same category", True),
    ("nearest", "Average of the 20 launches with the closest details", False),
    ("forest", "Launches weighted by how alike a random forest finds", True),
    ("linear", "Each detail raises or lowers sales by a percentage", True),
    ("boosted", "Boosted trees on details and time since launch", True),
    (BLEND, "Mean of the models that use all details", True),
)


def catalog() -> pd.DataFrame:
    """Lists the models that can be picked by name."""
    table = pd.DataFrame(_CATALOG, columns=["name", "description", "default"])
    table.insert(2, "extra", "forecast")
    return table


def _select(kind: str) -> compose.make_column_selector:
    return compose.make_column_selector(dtype_include=kind)


def _numeric(count: int, law: str, one: float) -> compose.ColumnTransformer:
    """Ranks numbers and gives every common category a column.

    Args:
        count: Training rows.
        law: Distribution of the ranked numbers.
        one: Value that marks a category.

    Returns:
        The transformer, not fitted yet.
    """
    numbers = pipeline.make_pipeline(
        impute.SimpleImputer(strategy="median", keep_empty_features=True),
        preprocessing.QuantileTransformer(
            n_quantiles=min(200, count),
            output_distribution=law,
            random_state=0,
        ),
    )
    categories = preprocessing.OneHotEncoder(
        handle_unknown="infrequent_if_exist",
        min_frequency=2,
        sparse_output=False,
    )
    return compose.ColumnTransformer(
        [
            ("numbers", numbers, _select("number")),
            ("categories", categories, _select("category")),
        ],
        transformer_weights={"categories": one},
    )


def _spread(total: np.ndarray, curves: np.ndarray) -> np.ndarray:
    """Spreads totals over the periods like the average launch."""
    usual = curves.mean(axis=0)
    shape = usual / usual.sum() if usual.any() else usual
    return np.maximum(total, 0)[:, None] * shape


def _average(inputs, curves, new) -> np.ndarray:
    del inputs
    return np.repeat(curves.mean(axis=0)[None], len(new), axis=0)


def _codes(values: pd.Series) -> np.ndarray:
    return values.cat.codes.to_numpy() + 1


def telling(inputs: pd.DataFrame, curves: np.ndarray) -> str | None:
    """Returns the category that says most about the sales of a launch.

    Each launch is compared with the others of its category. None means that
    no category is better than the average of all launches.
    """
    level = np.log1p(curves.sum(axis=1))
    usual = level.mean()
    found, least = None, np.mean((level - usual) ** 2)
    for name in inputs.select_dtypes("category"):
        code = _codes(inputs[name])
        others = np.bincount(code, level)[code] - level
        count = np.bincount(code)[code] - 1
        guess = (others + _PRIOR * usual) / (count + _PRIOR)
        error = np.mean((level - guess) ** 2)
        if error < least:
            found, least = name, error
    return found


def _category(inputs, curves, new) -> np.ndarray:
    """Averages the launches of one category, pulled toward all launches."""
    usual, name = curves.mean(axis=0), telling(inputs, curves)
    result = np.repeat(usual[None], len(new), axis=0)
    if name is None:
        return result
    known, asked = _codes(inputs[name]), _codes(new[name])
    for code in np.unique(asked):
        same = curves[known == code]
        result[asked == code] = (same.sum(axis=0) + _PRIOR * usual) / (
            len(same) + _PRIOR
        )
    return result


def _nearest(inputs, curves, new) -> np.ndarray:
    """Averages the launches whose details differ least (Gower distance)."""
    ranks = _numeric(len(inputs), "uniform", 0.5)
    model = neighbors.KNeighborsRegressor(
        min(_NEIGHBORS, len(inputs)), metric="manhattan"
    )
    return pipeline.make_pipeline(ranks, model).fit(inputs, curves).predict(new)


def _linear(inputs, curves, new) -> np.ndarray:
    """Fits a regression with a log link, so effects are percentages."""
    total = curves.sum(axis=1)
    if not total.any():
        return np.zeros((len(new), curves.shape[1]))
    folds = model_selection.KFold(5, shuffle=True, random_state=0)
    model = pipeline.make_pipeline(
        _numeric(len(inputs) * 4 // 5, "normal", 1.0),
        linear_model.TweedieRegressor(
            power=1.9, link="log", solver="newton-cholesky", max_iter=300
        ),
    )
    strength = {"tweedieregressor__alpha": (0.001, 0.01, 0.1, 1.0, 10.0)}
    search = model_selection.GridSearchCV(model, strength, cv=folds)
    search.fit(inputs, total / total.mean())
    return _spread(search.predict(new) * total.mean(), curves)


def _trees(inputs, curves) -> pipeline.Pipeline:
    """Grows a forest on the size of each launch."""
    codes = preprocessing.OrdinalEncoder(
        handle_unknown="use_encoded_value",
        unknown_value=-2,
        encoded_missing_value=-1,
    )
    numbers = impute.SimpleImputer(
        strategy="constant", fill_value=-1e9, keep_empty_features=True
    )
    model = pipeline.make_pipeline(
        compose.make_column_transformer(
            (numbers, _select("number")), (codes, _select("category"))
        ),
        ensemble.RandomForestRegressor(
            300, min_samples_leaf=_LEAF, max_features=0.6, random_state=0
        ),
    )
    return model.fit(inputs, np.log1p(curves.sum(axis=1)))


def _leaves(model: pipeline.Pipeline, rows: pd.DataFrame) -> np.ndarray:
    return model[-1].apply(model[:-1].transform(rows))


def _forest(inputs, curves, new) -> np.ndarray:
    """Averages launches that end up in the same leaves (DemandForest)."""
    model = _trees(inputs, curves)
    result = np.zeros((len(new), curves.shape[1]))
    trees = zip(_leaves(model, inputs).T, _leaves(model, new).T)
    for known, asked in trees:
        total = np.zeros((known.max() + 1, curves.shape[1]))
        np.add.at(total, known, curves)
        result += total[asked] / np.bincount(known)[asked][:, None]
    return result / model[-1].n_estimators


def alike(inputs, curves, new) -> np.ndarray:
    """Returns how much the forest relies on each launch, per new product."""
    model = _trees(inputs, curves)
    result = np.zeros((len(new), len(inputs)))
    trees = zip(_leaves(model, inputs).T, _leaves(model, new).T)
    for known, asked in trees:
        same = asked[:, None] == known
        result += same / same.sum(axis=1, keepdims=True)
    return result / model[-1].n_estimators


def _boosted(inputs, curves, new) -> np.ndarray:
    """Fits trees to the average sales of each stage after the launch."""
    count, length = curves.shape
    mean = curves.mean()
    if not mean > 0:
        return np.zeros((len(new), length))
    stage = np.arange(length) * min(_STEPS, length) // length
    stages = stage[-1] + 1
    values = np.stack(
        [curves[:, stage == step].mean(axis=1) for step in range(stages)], 1
    )

    def rows(table):
        long = table.iloc[np.repeat(np.arange(len(table)), stages)]
        steps = np.tile(np.arange(float(stages)), len(table))
        return long.reset_index(drop=True).assign(
            **{"stage since launch": steps}
        )

    model = ensemble.HistGradientBoostingRegressor(
        loss="poisson",
        learning_rate=0.05,
        # A leaf holds several launches, not several stages of one.
        min_samples_leaf=max(20, min(_LEAF * stages, count * stages // 10)),
        max_leaf_nodes=15,
        l2_regularization=1.0,
        categorical_features="from_dtype",
        early_stopping=False,
        random_state=0,
    )
    model.fit(rows(inputs), values.ravel() / mean)
    return model.predict(rows(new)).reshape(-1, stages)[:, stage] * mean


_MODELS = {
    "average": _average,
    "category": _category,
    "nearest": _nearest,
    "forest": _forest,
    "linear": _linear,
    "boosted": _boosted,
}


def _own(name: str, model) -> abc.Callable:
    """Wraps a model that the user passed in."""
    if isinstance(model, str):
        return _named(model)
    if not hasattr(model, "fit"):
        if callable(model):
            return model
        raise ValueError(
            f"{name!r} must be a name from new_item_models(), a scikit-learn "
            "regressor or a function"
        )

    def run(inputs, curves, new):
        fitted = base.clone(model).fit(inputs, curves.sum(axis=1))
        return _spread(np.asarray(fitted.predict(new), dtype=float), curves)

    return run


def _named(name: str) -> abc.Callable:
    if name not in _MODELS:
        raise ValueError(f"No model {name!r}. Choose from {[*_MODELS]}")
    return _MODELS[name]


def _picked(chosen) -> dict[str, abc.Callable]:
    """Resolves names and own models. None stands for the default."""
    if isinstance(chosen, abc.Mapping):
        return {name: _own(name, model) for name, model in chosen.items()}
    if chosen is None:
        chosen = [name for name, _, use in _CATALOG if use]
    elif isinstance(chosen, str):
        chosen = [chosen]
    return {name: _named(name) for name in chosen if name != BLEND}


@dataclasses.dataclass(frozen=True)
class Lineup:
    """Models to compare.

    Attributes:
        models: Function per name.
        mixed: Models whose mean is the blend. Empty without a blend.
    """

    models: dict[str, abc.Callable]
    mixed: tuple[str, ...]

    @classmethod
    def read(cls, chosen, details: bool) -> "Lineup":
        """Resolves names and own models, and adds the simple averages.

        Args:
            chosen: Names, a mapping of names to models, or None.
            details: Whether anything is known about the products.
        """
        if not details:
            return cls({"average": _average}, ())
        own = _picked(chosen)
        if BLEND in own:
            raise ValueError("The name blend is reserved")
        mixed = tuple(name for name in own if name not in SIMPLE)
        models = {name: _MODELS[name] for name in SIMPLE} | own
        return cls(models, mixed if len(mixed) > 1 else ())

    def only(self, name: str) -> "Lineup":
        """Keeps what one model needs."""
        if name == BLEND:
            chosen = {part: self.models[part] for part in self.mixed}
            return Lineup(chosen, self.mixed)
        return Lineup({name: self.models[name]}, ())

    def predict(self, inputs, curves, new) -> dict[str, np.ndarray]:
        """Trains every model and returns its sales per new product."""
        shape = (len(new), curves.shape[1])
        found = {}
        for name, model in self.models.items():
            values = np.asarray(model(inputs, curves, new), dtype=float)
            if values.shape != shape or not np.isfinite(values).all():
                raise ValueError(
                    f"{name} must return {shape[0]} rows of {shape[1]} "
                    "finite numbers"
                )
            found[name] = np.maximum(values, 0)
        if self.mixed:
            found[BLEND] = np.mean([found[name] for name in self.mixed], axis=0)
        return found
