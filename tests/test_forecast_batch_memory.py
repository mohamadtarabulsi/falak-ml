# SPDX-License-Identifier: SUL-1.0
"""Linear models may overwrite training rows that nobody reads again."""

import numpy as np
import pytest
from sklearn import linear_model
from sklearn import pipeline
from sklearn import preprocessing

from falak_ml.forecast import _pooled

_MODELS = {
    "ridge": linear_model.Ridge(),
    "least_squares": linear_model.LinearRegression(),
    "scaled": pipeline.make_pipeline(
        preprocessing.StandardScaler(), linear_model.Ridge()
    ),
}


def _batch(order: str, weighted: bool) -> _pooled.Batch:
    rng = np.random.default_rng(0)
    design = np.asarray(rng.normal(5, 2, (200, 4)), order=order)
    weights = rng.uniform(0.1, 2, 200) if weighted else None
    return _pooled.Batch(design, design @ np.arange(4.0), [], weights)


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("order", ["C", "F"])
@pytest.mark.parametrize("name", _MODELS)
def test_overwriting_changes_no_bit(name, order, weighted):
    """Fits agree with and without a copy, and settings stay the same."""
    model = _MODELS[name]
    batch = _batch(order, weighted)
    before = batch.design.copy()
    kept = batch.fit(model, preserve=True)
    np.testing.assert_array_equal(batch.design, before)
    used = batch.fit(model)
    np.testing.assert_array_equal(used.predict(before), kept.predict(before))
    assert repr(used.get_params()) == repr(model.get_params())


@pytest.mark.parametrize("copy", [False, True])
def test_the_setting_returns_after_a_failure(copy):
    """A fitted or failed model shows what the caller asked for."""
    learner = linear_model.Ridge(copy_X=copy)
    with pytest.raises(ValueError, match="stop"):
        with _pooled._overwriting(learner):  # pylint: disable=protected-access
            assert not learner.copy_X
            raise ValueError("stop")
    assert learner.copy_X == copy
