# SPDX-License-Identifier: SUL-1.0
"""Exact inference and simulation in an observed-state classifier chain."""

import dataclasses

import numpy as np
import pandas as pd
from sklearn import linear_model
from sklearn import preprocessing

from falak_ml.forecast import _class_categories as encoding
from falak_ml.forecast import _ragged
from falak_ml.forecast import classification_design as design
from falak_ml.forecast import classifier_validation as cv
from falak_ml.forecast.classification_design import _designs


@dataclasses.dataclass(frozen=True)
class Head:
    """Affine logits after absorbing the history and calendar at fit time."""

    active: tuple[int, ...]
    names: tuple[str, ...]
    base: np.ndarray
    slopes: np.ndarray
    states: np.ndarray
    categories: _ragged.Vocabulary = ()

    def transition(self, rows: pd.DataFrame, count: int) -> np.ndarray:
        """Returns series by previous state by next state probabilities."""
        with np.errstate(over="ignore", invalid="ignore"):
            values = encoding.expand(rows, self.names, self.categories)
            scores = self.base + values @ self.slopes
            logits = scores[:, None, :] + self.states[None, :, :]
            if not np.isfinite(logits).all():
                raise ValueError("Nonfinite classification logits")
            weights = np.exp(logits - logits.max(axis=-1, keepdims=True))
        output = np.zeros((len(rows), count, count))
        output[:, :, self.active] = weights / weights.sum(
            axis=-1, keepdims=True
        )
        return output


@dataclasses.dataclass(frozen=True)
class EstimatorHead:
    """A memory-only custom classifier and its fixed-origin features."""

    names: tuple[str, ...]
    start: int
    conditional: bool
    classifier: design.Classifier
    current: np.ndarray
    name: str

    @property
    def categories(self) -> _ragged.Vocabulary:
        """Returns the fitted target-date vocabulary for this lead."""
        return self.classifier.encoder.categories

    def transition(self, rows: pd.DataFrame, count: int) -> np.ndarray:
        """Enumerates preceding states without using held-out outcomes."""
        values = self.current.copy()
        end = self.start + len(self.names)
        values[:, self.start : end] = rows[list(self.names)].to_numpy(
            dtype=float
        )
        self.classifier.encoder.restore(values)
        if self.conditional:
            values = np.repeat(values, count, axis=0)
            values[:, end : end + count] = np.tile(
                np.eye(count), (len(rows), 1)
            )
        probs = self.classifier.probabilities(values, count)
        if self.conditional:
            return probs.reshape((len(rows), count, count))
        return np.broadcast_to(probs[:, None, :], (len(rows), count, count))


@dataclasses.dataclass(frozen=True)
class Snapshot:
    """Sufficient parameters for scoring scenarios at one fixed origin."""

    classes: tuple
    ids: tuple[str, ...]
    reference: tuple[int, ...]
    dates: tuple[pd.Timestamp, ...]
    train_end: pd.Timestamp
    bridge: int
    n_train: int
    chain: bool
    heads: tuple[Head | EstimatorHead, ...]

    def grid(self) -> pd.DataFrame:
        """Rebuilds the series-major forecast grid and audit columns."""
        grid = pd.MultiIndex.from_product(
            [self.ids, self.dates], names=["unique_id", "ds"]
        ).to_frame(index=False)
        labels = np.asarray(self.classes, dtype=object)
        grid["reference"] = labels[np.repeat(self.reference, len(self.heads))]
        grid["origin"] = self.dates[0]
        grid["horizon"] = np.tile(
            np.arange(1, len(self.heads) + 1, dtype=np.int64), len(self.ids)
        )
        grid["train_end"] = self.train_end
        grid["bridge"] = self.bridge
        grid["n_train"] = self.n_train
        first = self.heads[0]
        name = first.name if isinstance(first, EstimatorHead) else "logistic"
        grid["model"] = name + ("_chain" if self.chain else "_direct")
        return grid


def _coefficients(example, regularization: float, size: int) -> tuple:
    """Folds a standardized sklearn logistic fit into unscaled logits."""
    active, labels = np.unique(example.labels, return_inverse=True)
    if len(active) == 1:
        return active, np.zeros((1, size)), np.zeros(1)
    scaler = preprocessing.StandardScaler().fit(
        example.train, sample_weight=example.weights
    )
    model = linear_model.LogisticRegression(max_iter=1000)
    # Scikit-learn 1.10 introduced alpha as the reciprocal of C.
    if "alpha" in model.get_params():
        model.set_params(alpha=1.0 / regularization)
    else:
        model.set_params(C=regularization)
    model.fit(
        scaler.transform(example.train), labels, sample_weight=example.weights
    )
    slopes = model.coef_ / scaler.scale_
    intercept = model.intercept_ - slopes @ scaler.mean_
    # Binary logistic regression returns log odds for the second class only.
    if len(active) == 2:
        slopes = np.vstack([np.zeros(size), slopes])
        intercept = np.r_[0.0, intercept]
    return active, slopes, intercept


def fit_heads(
    history: pd.DataFrame,
    future: pd.DataFrame,
    schema: _ragged.Schema,
    spec: design.Spec,
    horizon: int,
    chain: bool,
    regularization: float,
) -> tuple[Head | EstimatorHead, ...]:
    """Adds teacher-forced previous labels *only* for conditional heads."""
    count = len(spec.classes)
    previous = history.groupby("unique_id")["y"].shift(1).to_numpy()
    prefix = "_lagged_class_"
    while any(
        key.startswith(prefix)
        for key in history.columns
        if isinstance(key, str)
    ):
        prefix += "_"
    keys = [prefix + str(i) for i in range(count)]
    # Join previous outcomes to training targets before applying release,
    # weight and horizon masks. Keep all real known columns first.
    flags = pd.DataFrame(
        (previous[:, None] == np.arange(count)).astype(float),
        index=history.index,
        columns=keys,
    )
    expanded = pd.concat([history, flags], axis=1)
    expanded.attrs = history.attrs
    placeholders = pd.DataFrame(
        0.0, index=future.index, columns=[*schema.known, *keys]
    )
    planned = pd.concat([future[["unique_id", "ds"]], placeholders], axis=1)
    designs = _designs(expanded, planned, schema, spec, horizon)
    selections = dict(schema.known_by_horizon)
    start = count * len(spec.lags) + 1
    heads = []
    for lead, example in enumerate(designs, 1):
        selected = selections.get(lead, schema.known)
        names = tuple(key for key in schema.known if key in selected)
        end = start + len(names)
        conditional = chain and lead > 1
        if "custom" in spec.models:
            estimator = spec.models["custom"]
            # Remove unused state flags to match the direct classifier's
            # feature order, including random-subspace feature sampling.
            if conditional:
                # Both teacher-forced labels must precede inner validation.
                example = dataclasses.replace(
                    example,
                    released=np.maximum(
                        example.released, example.previous_released
                    ),
                )
            else:
                drop = slice(end, end + count)
                example = dataclasses.replace(
                    example,
                    train=np.delete(example.train, drop, axis=1),
                    current=np.delete(example.current, drop, axis=1),
                )
            heads.append(
                EstimatorHead(
                    names,
                    start,
                    conditional,
                    example.fit(estimator),
                    example.current,
                    type(cv.unwrap(estimator)).__name__,
                )
            )
            continue
        encoder = example.layout.fit(example.train)
        example = dataclasses.replace(
            example,
            train=encoder.matrix(example.train),
            current=encoder.matrix(example.current, placeholder=True),
        )
        end += sum(len(levels) - 1 for _, levels in encoder.categories)
        # At lead one this slot would contain an unpublished bridge label.
        if not conditional:
            example.train[:, end : end + count] = 0.0
        active, slopes, intercept = _coefficients(
            example, regularization, example.train.shape[1]
        )
        base = example.current @ slopes.T + intercept
        states = (
            slopes[:, end : end + count].T
            if conditional
            else np.zeros((1, len(active)))
        )
        if not np.isfinite(base).all() or not np.isfinite(slopes).all():
            raise ValueError("Nonfinite classification coefficients")
        heads.append(
            Head(
                tuple(map(int, active)),
                names,
                base,
                slopes[:, start:end].T,
                states,
                encoder.categories,
            )
        )
    return tuple(heads)


def marginal(
    snapshot: Snapshot, grid: pd.DataFrame, transitions: list[np.ndarray]
) -> pd.DataFrame:
    """Propagates the full distribution, including unlikely earlier states."""
    values = [transitions[0][:, 0, :]]
    for matrix in transitions[1:]:
        values.append(np.einsum("ij,ijk->ik", values[-1], matrix))
    probs = np.stack(values, axis=1).reshape(len(grid), -1)
    labels = np.asarray(snapshot.classes, dtype=object)
    grid["prediction"] = labels[probs.argmax(axis=1)]
    columns = [f"prob_{label}" for label in snapshot.classes]
    return pd.concat([grid, pd.DataFrame(probs, columns=columns)], axis=1)


def sample(
    snapshot: Snapshot,
    grid: pd.DataFrame,
    transitions: list[np.ndarray],
    num_samples: int,
    seed: int,
) -> pd.DataFrame:
    """Simulates one categorical trajectory per series and sample index."""
    random = np.random.default_rng(seed)
    indices = np.arange(len(snapshot.ids))[:, None]
    previous = np.zeros((len(indices), num_samples), dtype=int)
    draws = []
    for matrix in transitions:
        cutoff = matrix.cumsum(axis=2)[:, :, :-1]
        uniforms = random.random((*previous.shape, 1))
        previous = (uniforms >= cutoff[indices, previous]).sum(axis=2)
        draws.append(previous)
    codes = np.stack(draws, axis=1).ravel()
    output = grid.loc[grid.index.repeat(num_samples)].reset_index(drop=True)
    output["sample"] = np.tile(np.arange(num_samples), len(grid))
    output["prediction"] = np.asarray(snapshot.classes, dtype=object)[codes]
    return output


def evaluate(
    snapshot: Snapshot,
    result: pd.DataFrame,
    transitions: list[np.ndarray],
    truth: pd.DataFrame,
) -> pd.DataFrame:
    """Scores fixed path forecasts by the probability chain rule."""
    scored = result.merge(
        truth, on=["unique_id", "ds"], how="left", validate="1:1"
    )
    observed = scored.pop("y").to_numpy(dtype=int)
    scored["actual"] = np.asarray(snapshot.classes, dtype=object)[observed]
    series = np.arange(len(snapshot.ids))
    previous = np.zeros_like(series)
    likelihood = np.empty(len(scored))
    for i, matrix in enumerate(transitions):
        positions = slice(i, None, len(transitions))
        current = observed[positions]
        likelihood[positions] = matrix[series, previous, current]
        previous = current
    scored["conditional_log_loss"] = -np.log(np.maximum(likelihood, 1e-15))
    return scored
