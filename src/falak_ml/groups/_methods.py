# SPDX-License-Identifier: SUL-1.0
"""Lists the ways to find groups and runs them behind one interface."""

from collections import abc
import dataclasses
import typing

import numpy as np
from scipy.cluster import hierarchy
from scipy.spatial import distance
from sklearn import cluster
from sklearn import decomposition
from sklearn import mixture
from sklearn import neighbors

from falak_ml.groups import _medoids
from falak_ml.groups import _scales

_NEIGHBORS = 5
_ROUNDS = 10
_SETTLED = 0.001
_MOST_AXES = 10
_LEAST = 1e-3
# Columns that fall into parts lead the first cut of the focused method.
_MOST_SAY = 3.0


class Split(typing.NamedTuple):
    """Groups of the rows a method has seen.

    Attributes:
        labels: Group of each row, or -1 for rows that fit no group.
        predict: Places new rows, or None to follow the nearest seen rows.
    """

    labels: np.ndarray
    predict: abc.Callable[[np.ndarray], np.ndarray] | None = None


# Prepares the rows once, then divides them into any number of groups.
Cut = abc.Callable[[int], Split]
Start = abc.Callable[[np.ndarray, int], Cut]


def _k_means(points: np.ndarray, seed: int) -> Cut:
    def cut(groups: int) -> Split:
        model = cluster.KMeans(groups, n_init=5, random_state=seed)
        return Split(model.fit(points).labels_, model.predict)

    return cut


def _lens(points: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Returns the directions in which the groups differ most.

    Each is scaled by the usual spread within groups, so columns that don't
    tell groups apart lose their say.
    """
    marks = np.eye(labels.max() + 1)[labels]
    centers = (marks.T @ points) / marks.sum(axis=0)[:, None]
    inner = points - centers[labels]
    spread = inner.T @ inner / len(points)
    spread += 0.05 * np.trace(spread) / len(spread) * np.eye(len(spread))
    sizes, axes = np.linalg.eigh(spread)
    turn = axes / np.sqrt(sizes)
    apart = (centers - points.mean(axis=0)) @ turn
    weights = np.sqrt(marks.sum(axis=0))[:, None]
    _, _, main = np.linalg.svd(apart * weights, full_matrices=False)
    return turn @ main[: labels.max()].T


def _focused(points: np.ndarray, seed: int) -> Cut:
    says = np.array([_scales.say(column, _MOST_SAY) for column in points.T])

    def cut(groups: int) -> Split:
        model = cluster.KMeans(groups, n_init=5, random_state=seed)
        labels = model.fit(points * says).labels_
        for _ in range(_ROUNDS):
            lens = _lens(points, labels)
            seen = points @ lens
            centers = [seen[labels == group].mean(0) for group in range(groups)]
            model = cluster.KMeans(groups, init=np.array(centers), n_init=1)
            before, labels = labels, model.fit(seen).labels_
            if np.mean(before != labels) < _SETTLED:
                break
        return Split(labels, lambda new: model.predict(new @ lens))

    return cut


def _start(
    points: np.ndarray, groups: int, shape: str, seed: int
) -> dict[str, np.ndarray]:
    """Starts a mixture from k-means on points stretched to a round crowd.

    K-means alone cuts long groups that lie side by side across the middle,
    and the mixture doesn't recover from that.
    """
    scale = np.maximum(points.std(axis=0), 1e-6)
    model = cluster.KMeans(groups, n_init=1, random_state=seed)
    marks = np.eye(groups)[model.fit(points / scale).labels_]
    sizes = np.maximum(marks.sum(axis=0), 1)
    centers = marks.T @ points / sizes[:, None]
    inner = points - marks @ centers
    spread = inner.T @ inner / len(points)
    firm = np.linalg.inv(spread + _LEAST * np.eye(len(spread)))
    return {
        "weights_init": np.full(groups, 1 / groups),
        "means_init": centers,
        "precisions_init": (
            np.array([firm] * groups) if shape == "full" else firm
        ),
    }


def _mixture(points: np.ndarray, seed: int) -> Cut:
    # Shapes in many directions need many rows and much time to learn.
    axes = min(_MOST_AXES, *points.shape)
    flat = decomposition.PCA(axes, random_state=seed).fit(points)
    seen = flat.transform(points)

    def cut(groups: int) -> Split:
        # A shape of its own for every group needs many rows per group.
        shape = "full" if len(seen) > 5 * groups * axes else "tied"
        start = _start(seen, groups, shape, seed)
        fits = [
            mixture.GaussianMixture(
                groups,
                covariance_type=shape,
                reg_covar=_LEAST,
                random_state=seed,
                **options,
            ).fit(seen)
            for options in ({}, start)
        ]
        model = max(fits, key=lambda fit: fit.lower_bound_)
        labels = model.predict(seen)
        return Split(labels, lambda new: model.predict(flat.transform(new)))

    return cut


def _ward(points: np.ndarray, seed: int) -> Cut:
    del seed
    tree = hierarchy.linkage(points, "ward")
    return lambda groups: Split(
        hierarchy.fcluster(tree, groups, "maxclust") - 1
    )


def _dense(points: np.ndarray, seed: int) -> Cut:
    del seed
    least = max(10, len(points) // 40)
    model = cluster.HDBSCAN(min_cluster_size=least, min_samples=10)
    return lambda groups: Split(model.fit_predict(points))


def _k_medoids(points: np.ndarray, seed: int) -> Cut:
    apart = distance.cdist(points, points, "cityblock")

    def cut(groups: int) -> Split:
        labels, centers = _medoids.k_medoids(apart, groups, seed)
        typical = points[centers]
        return Split(
            labels,
            lambda new: distance.cdist(new, typical, "cityblock").argmin(1),
        )

    return cut


def _spectral(points: np.ndarray, seed: int) -> Cut:
    def cut(groups: int) -> Split:
        model = cluster.SpectralClustering(
            groups, affinity="nearest_neighbors", random_state=seed
        )
        return Split(model.fit_predict(points))

    return cut


@dataclasses.dataclass(frozen=True)
class Method:
    """One way to divide rows.

    Attributes:
        start: Function that divides rows.
        text: Description for the catalog.
        default: Whether it is compared without being asked for.
        counts: Whether it can be told how many groups to find.
        curved: Whether its groups can bend around each other.
        view: What makes two rows alike: columns, or for series also the
            dtw or correlation of their shapes.
    """

    start: Start
    text: str
    default: bool = True
    counts: bool = True
    curved: bool = False
    view: str = "columns"


METHODS = {
    "k_means": Method(_k_means, "Round groups around an average"),
    "gaussian_mixture": Method(
        _mixture, "Overlapping groups of different sizes and slants"
    ),
    "focused": Method(_focused, "K-means that learns which columns matter"),
    "ward": Method(_ward, "Merges the most similar groups step by step"),
    "hdbscan": Method(
        _dense,
        "Crowded areas of any shape, leaves odd rows out",
        counts=False,
        curved=True,
    ),
    "k_medoids": Method(
        _k_medoids,
        "Groups around a typical row, by the Gower distance",
        default=False,
    ),
    "spectral": Method(
        _spectral, "Chains of neighbors, any shape", default=False, curved=True
    ),
    "correlation": Method(
        _k_means,
        "Series that rise and fall on the same dates",
        default=False,
        view="correlation",
    ),
    "dtw": Method(
        _k_means,
        "Series of the same shape, even if peaks come a little earlier",
        default=False,
        view="dtw",
    ),
}


class Fitted:
    """Groups found on some rows, able to place any other row."""

    def __init__(self, split: Split, points: np.ndarray):
        """Numbers groups from zero without holes."""
        if np.shape(split.labels) != (len(points),):
            raise ValueError(
                f"Expected one group for each of {len(points)} rows"
            )
        given = split.labels >= 0
        codes = np.unique(split.labels[given])
        self.count = len(codes)
        self.labels = np.full(len(points), -1)
        self.labels[given] = np.searchsorted(codes, split.labels[given])
        self._codes, self._predict = codes, split.predict
        if self._predict is None and self.count > 1:
            model = neighbors.KNeighborsClassifier(min(_NEIGHBORS, given.sum()))
            self._predict = model.fit(
                points[given], codes[self.labels[given]]
            ).predict

    def assign(self, points: np.ndarray) -> np.ndarray:
        """Returns the closest group of each row, never -1."""
        if self.count < 2:
            return np.zeros(len(points), dtype=int)
        found = np.asarray(self._predict(points))
        places = np.searchsorted(self._codes, found)
        return np.minimum(places, self.count - 1)
