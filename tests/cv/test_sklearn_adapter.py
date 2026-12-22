# SPDX-License-Identifier: SUL-1.0
"""Tests scikit-learn integration with reusable audited folds."""

import datetime

import numpy as np
import pytest
from scipy import sparse
from sklearn import linear_model
from sklearn import model_selection

from falak_ml.cv import disjoint
from falak_ml.cv import lookahead
from falak_ml.cv import walkforward

_DAY = datetime.timedelta(days=1)
_START = datetime.datetime(2024, 1, 1, tzinfo=datetime.UTC)
_TIMES = tuple(_START + i * _DAY for i in range(10))
_SPLITTER = walkforward.WalkForwardSplitter(
    train_window=4 * _DAY, test_window=2 * _DAY, step=2 * _DAY
)


def test_sklearn_scores_and_search_use_the_audited_folds() -> None:
    """Compares scores and parameter search with explicit native folds."""
    records = []
    splitter = walkforward.WalkForwardSplitter(
        train_window=4 * _DAY,
        test_window=2 * _DAY,
        step=2 * _DAY,
        mode="expanding",
        purge=_DAY,
        embargo=_DAY,
        evaluation_log=records.append,
    )
    ends = list(_TIMES)
    ends[2] = _TIMES[4]
    cv = splitter.as_sklearn(_TIMES, label_ends=ends)
    assert cv.get_n_splits() == 3
    assert cv.folds[0].purged_indices == (2,)
    assert cv.folds[0].embargoed_indices == (4,)
    assert cv.folds[0].test_indices == (5, 6)
    assert tuple(records) == cv.folds
    features = np.arange(10.0)[:, None]
    targets = np.arange(10.0) ** 2
    scoring = "neg_mean_absolute_error"
    expected = []
    for fold in records:
        train = list(fold.train_indices)
        test = list(fold.test_indices)
        model = linear_model.Ridge().fit(features[train], targets[train])
        expected.append(
            -np.mean(abs(model.predict(features[test]) - targets[test]))
        )
    scores = model_selection.cross_val_score(
        linear_model.Ridge(), features, targets, cv=cv, scoring=scoring
    )
    np.testing.assert_allclose(scores, expected)
    search = model_selection.GridSearchCV(
        linear_model.Ridge(),
        {"alpha": [1.0, 10.0]},
        scoring=scoring,
        cv=cv,
        refit=False,
    ).fit(features, targets)
    assert search.n_splits_ == len(expected)
    assert search.cv_results_["mean_test_score"][0] == pytest.approx(
        np.mean(expected)
    )
    assert tuple(records) == cv.folds


def test_repeated_splits_are_independent_of_mutations() -> None:
    """Checks positional arrays, sparse data and a snapshot of label times."""
    ends = list(_TIMES)
    cv = _SPLITTER.as_sklearn(_TIMES, label_ends=ends)
    ends[0] = _TIMES[-1]
    features = sparse.csr_matrix((10, 2))
    train, test = next(cv.split(X=features))
    assert train.dtype == test.dtype == np.intp
    train[:] = 9
    test[:] = 0
    other_train, other_test = next(cv.split(X=features))
    np.testing.assert_array_equal(other_train, [0, 1, 2, 3])
    np.testing.assert_array_equal(other_test, [4, 5])
    assert cv.folds[0].train_indices == (0, 1, 2, 3)


def test_combinatorial_counts_only_nonempty_folds() -> None:
    """Verifies get_n_splits reports actual rather than proposed splits."""
    times = _TIMES[:4]
    ends = [times[2], *times[1:]]
    splitter = walkforward.CombinatorialPurgedSplitter(
        n_groups=4, n_test_groups=1, embargo=_DAY
    )
    cv = splitter.as_sklearn(times, label_ends=ends)
    assert cv.get_n_splits() == len(list(cv.split(range(4)))) == 3
    assert [fold.fold_id for fold in cv.folds] == [1, 2, 3]


def test_combinatorial_preserves_position_ids() -> None:
    """Checks interleaved positions against the native split method."""
    splitter = walkforward.CombinatorialPurgedSplitter(
        n_groups=5, n_test_groups=2
    )
    positions = list("abcde" * 2)
    cv = splitter.as_sklearn(_TIMES, label_ends=_TIMES, position_ids=positions)
    assert cv.folds == tuple(
        splitter.split(_TIMES, label_ends=_TIMES, position_ids=positions)
    )
    pairs = list(cv.split(list(range(10)), groups=positions))
    assert cv.get_n_splits(groups=positions) == len(pairs) == 10
    for (train, test), fold in zip(pairs, cv.folds, strict=True):
        np.testing.assert_array_equal(train, fold.train_indices)
        np.testing.assert_array_equal(test, fold.test_indices)


@pytest.mark.parametrize("name", ["X", "y", "groups"])
def test_wrong_row_count(name: str) -> None:
    """Rejects mismatched inputs before returning a count or any folds.

    Args:
        name: Argument containing an extra row.
    """
    cv = _SPLITTER.as_sklearn(_TIMES, label_ends=_TIMES)
    data = {"X": range(10), "y": range(10), "groups": range(10)}
    data[name] = range(11)
    with pytest.raises(ValueError, match=f"{name} must have 10 rows"):
        cv.split(**data)
    with pytest.raises(ValueError, match=f"{name} must have 10 rows"):
        cv.get_n_splits(**data)


@pytest.mark.parametrize("features", [None, np.array(1), "0123456789"])
def test_missing_row_dimension(features: object) -> None:
    """Rejects features without rows.

    Args:
        features: Invalid feature input.
    """
    cv = _SPLITTER.as_sklearn(_TIMES, label_ends=_TIMES)
    with pytest.raises(ValueError, match="X must have a row dimension"):
        cv.split(features)


def test_overlapping_groups_fail_before_first_split() -> None:
    """Rejects groups spanning even the last fold before fitting starts."""
    cv = _SPLITTER.as_sklearn(_TIMES, label_ends=_TIMES)
    groups = list(range(10))
    groups[9] = groups[7]
    with pytest.raises(disjoint.PositionStraddleError):
        cv.split(range(10), groups=groups)
    with pytest.raises(disjoint.PositionStraddleError):
        cv.get_n_splits(groups=groups)


def test_group_arrays_need_one_id_per_row() -> None:
    """Rejects two-dimensional tables before interpreting IDs by position."""
    splitter = walkforward.CombinatorialPurgedSplitter(
        n_groups=2, n_test_groups=1
    )
    groups = np.ones((10, 2))
    with pytest.raises(
        ValueError, match="position_ids must be one-dimensional"
    ):
        splitter.as_sklearn(_TIMES, label_ends=_TIMES, position_ids=groups)
    cv = splitter.as_sklearn(_TIMES, label_ends=_TIMES)
    with pytest.raises(ValueError, match="groups must be one-dimensional"):
        cv.split(range(10), groups=groups)


def test_indexed_rows_must_be_in_order() -> None:
    """Checks alignment without requiring pandas in the test dependencies."""

    class Indexed(tuple):
        """Exposes a row index like a pandas Series."""

        index = tuple(range(10))

    times = Indexed(_TIMES)
    ends = Indexed(_TIMES)
    features = Indexed(range(10))
    cv = _SPLITTER.as_sklearn(times, label_ends=ends)
    assert cv.get_n_splits(features, ends) == 3
    ends.index = tuple(reversed(ends.index))
    with pytest.raises(ValueError, match="label_ends row index"):
        _SPLITTER.as_sklearn(times, label_ends=ends)
    with pytest.raises(ValueError, match="y row index"):
        cv.split(features, ends)
    with pytest.raises(ValueError, match="X row index"):
        cv.get_n_splits(ends)
    positional = _SPLITTER.as_sklearn(_TIMES, label_ends=_TIMES)
    with pytest.raises(ValueError, match="groups row index"):
        positional.split(features, groups=ends)


def test_no_admitted_folds_and_failed_audits_stop_construction() -> None:
    """Rejects empty cross-validation and honors extra admission checks."""
    with pytest.raises(ValueError, match="No nonempty folds"):
        _SPLITTER.as_sklearn(_TIMES, label_ends=[_TIMES[-1]] * 10)
    splitter = walkforward.CombinatorialPurgedSplitter(
        n_groups=2, n_test_groups=1, leakage_check_fn=lambda fold: False
    )
    with pytest.raises(lookahead.LookaheadError):
        splitter.as_sklearn(_TIMES, label_ends=_TIMES)
