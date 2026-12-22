# SPDX-License-Identifier: SUL-1.0
"""Predicts the answer from one column of texts, documents or photos.

A text has thousands of possible words and a photo hundreds of numbers, which
is more than most table models use well. They receive these predictions.
"""

import numpy as np
from sklearn import base
from sklearn import decomposition
from sklearn import kernel_approximation
from sklearn import linear_model
from sklearn import model_selection
from sklearn import pipeline
from sklearn import preprocessing
from sklearn.feature_extraction import text as text_features

from falak_ml.tables import _media_texts

_FOLDS = 5
_FEWEST = 2 * _FOLDS
# More rows barely change a few hundred weights.
_MOST = 20_000
_TOPICS = 200
_LANDMARKS = 500


def _sample(count: int, groups: np.ndarray | None) -> np.ndarray:
    """Picks rows to learn from, all or none of each group."""
    rng = np.random.default_rng(0)
    if count <= _MOST:
        return np.arange(count)
    if groups is None:
        return np.sort(rng.permutation(count)[:_MOST])
    sizes = np.bincount(groups)
    order = rng.permutation(len(sizes))
    enough = np.searchsorted(np.cumsum(sizes[order]), _MOST) + 1
    return np.flatnonzero(np.isin(groups, order[:enough]))


def _splits(chosen: np.ndarray, groups: np.ndarray | None) -> list:
    """Splits the chosen rows, keeping groups whole if there are several."""
    if groups is not None and len(np.unique(groups[chosen])) > 1:
        groups = groups[chosen]
        kind = model_selection.GroupKFold(min(_FOLDS, len(np.unique(groups))))
        return list(kind.split(chosen, groups=groups))
    kind = model_selection.KFold(_FOLDS, shuffle=True, random_state=1)
    return list(kind.split(chosen))


def _honest(
    model: base.BaseEstimator,
    rows: np.ndarray,
    targets: np.ndarray,
    chosen: np.ndarray,
    splits: list,
) -> np.ndarray:
    """Fits a model and predicts each row with a copy that hasn't seen it.

    Table models would trust a prediction for a row it was fit on too much.

    Args:
        model: Fitted in place on the chosen rows.
        rows: Numbers for every row.
        targets: Answers for every row.
        chosen: Rows to learn from.
        splits: Training and test positions among the chosen rows.
    """
    model.fit(rows[chosen], targets[chosen])
    found = model.predict(rows).reshape(len(rows), -1)
    found[chosen] = model_selection.cross_val_predict(
        model, rows[chosen], targets[chosen], cv=splits
    ).reshape(len(chosen), -1)
    return found


def _counted(texts: list[str], most: int):
    """Counts words that occur in three texts, or nothing without any."""
    words = text_features.TfidfVectorizer(
        min_df=3, max_features=most, sublinear_tf=True
    )
    if _media_texts.dense(" ".join(texts[:100])):
        words.set_params(analyzer="char", ngram_range=(1, 2))
    try:
        return words, words.fit_transform(texts)
    except ValueError:  # No word occurs in three rows.
        return None, None


class TopicHead:
    """Sums up which words occur together, without any answers."""

    def __init__(self, texts: list[str]):
        self._words, counts = _counted(texts, 2000)
        if self._words is not None:
            self._topics = decomposition.TruncatedSVD(
                min(16, counts.shape[1]), random_state=0
            ).fit(counts)

    def predict(self, texts: list[str]) -> np.ndarray:
        """Returns one column per topic for any rows."""
        if self._words is None:
            return np.empty((len(texts), 0))
        return self._topics.transform(self._words.transform(texts))


class WordHead:
    """Learns which words go with which answer."""

    def __init__(self):
        self._words: text_features.TfidfVectorizer | None = None
        self._weights: np.ndarray | None = None
        self._start: np.ndarray | None = None

    def learn(
        self,
        texts: list[str],
        targets: np.ndarray,
        groups: np.ndarray | None,
    ) -> np.ndarray:
        """Fits on training rows and returns honest predictions for them.

        Args:
            texts: One text per row, empty for gaps.
            targets: One column per class, or the number to predict.
            groups: Whole numbers. Rows with the same one stay together.

        Returns:
            One column per target, or none when the texts share no words.
        """
        if len(texts) < _FEWEST:
            return self.predict(texts)
        self._words, counts = _counted(texts, 20_000)
        if self._words is None:
            return self.predict(texts)
        chosen = _sample(len(texts), groups)
        topics = decomposition.TruncatedSVD(
            min(_TOPICS, len(chosen), counts.shape[1]), random_state=0
        ).fit(counts[chosen])
        model = linear_model.RidgeCV(np.logspace(-2, 4, 13))
        rows = topics.transform(counts)
        found = _honest(model, rows, targets, chosen, _splits(chosen, groups))
        # Weights per word say the same as weights per topic and are smaller.
        weights = np.atleast_2d(model.coef_) @ topics.components_
        self._weights = weights.T.astype(np.float32)
        self._start = np.atleast_1d(model.intercept_)
        return found

    def predict(self, texts: list[str]) -> np.ndarray:
        """Returns one column per target for new rows."""
        if self._weights is None:
            return np.empty((len(texts), 0))
        return self._words.transform(texts) @ self._weights + self._start


class VectorHead:
    """Learns a straight and a curved relation from pretrained vectors."""

    def __init__(self):
        self._models: list[base.BaseEstimator] = []
        self._width = 0

    def learn(
        self,
        vectors: np.ndarray,
        targets: np.ndarray,
        groups: np.ndarray | None,
    ) -> np.ndarray:
        """Fits on training rows and returns honest predictions for them.

        Args:
            vectors: One row per table row, NaN where nothing was read.
            targets: One column per class, or the number to predict.
            groups: Whole numbers. Rows with the same one stay together.

        Returns:
            Two columns per target, or none when too few rows have a vector.
        """
        known = ~np.isnan(vectors).any(axis=1)
        rows = vectors[known]
        if len(rows) < _FEWEST:
            return self.predict(vectors)
        if groups is not None:
            groups = np.unique(groups[known], return_inverse=True)[1]
        chosen = _sample(len(rows), groups)
        splits = _splits(chosen, groups)
        smallest = min(len(train) for train, _ in splits)
        curves = kernel_approximation.Nystroem(
            gamma=0.5 / rows.shape[1],
            n_components=min(_LANDMARKS, len(chosen) // 2, smallest),
            random_state=0,
        )
        self._models = [
            pipeline.make_pipeline(
                preprocessing.StandardScaler(),
                linear_model.RidgeCV(np.logspace(1, 6, 11)),
            ),
            pipeline.make_pipeline(
                preprocessing.StandardScaler(),
                curves,
                linear_model.RidgeCV(np.logspace(-4, 2, 13)),
            ),
        ]
        self._width = len(self._models) * targets.shape[1]
        found = [
            _honest(model, rows, targets[known], chosen, splits)
            for model in self._models
        ]
        return self._spread(known, np.hstack(found))

    def _spread(self, known: np.ndarray, found: np.ndarray) -> np.ndarray:
        """Puts predictions back in table order, leaving gaps missing."""
        table = np.full((len(known), self._width), np.nan)
        table[known] = found
        return table

    def predict(self, vectors: np.ndarray) -> np.ndarray:
        """Returns two columns per target for new rows."""
        known = ~np.isnan(vectors).any(axis=1)
        rows = vectors[known]
        if not self._models or len(rows) == 0:
            return self.gaps(len(vectors))
        found = [
            model.predict(rows).reshape(len(rows), -1) for model in self._models
        ]
        return self._spread(known, np.hstack(found))

    def gaps(self, count: int) -> np.ndarray:
        """Returns the columns for rows without any vector."""
        return np.full((count, self._width), np.nan)
