# SPDX-License-Identifier: SUL-1.0
"""Checks how the linear model for tables reads numbers."""

import numpy as np
import pandas as pd
from scipy import special
from scipy import stats

from falak_ml.tables import _lineup
from falak_ml.tables import _scaling


def test_equal_values_get_the_middle_of_their_ranks():
    calls = np.array([0, 0, 0, 0, 1, 1, 2, 3, 4, 90.0])[:, None]
    placed = _scaling.Ranked().fit(calls).transform(calls).ravel()
    middle = (stats.rankdata(calls.ravel()) - 0.5) / len(calls)
    np.testing.assert_allclose(placed, special.ndtri(middle))
    ends = _scaling.Ranked().fit(calls).transform([[-5.0], [1000.0]])
    np.testing.assert_allclose(ends.ravel(), [placed[0], placed[-1]])


def test_distances_stop_at_the_outer_values():
    values = np.arange(101.0)[:, None]
    values[-1] = 1e9
    scaled = _scaling.distances().fit_transform(values).ravel()
    gaps = np.diff(scaled)
    np.testing.assert_allclose(gaps[2:-3], gaps[2])
    assert scaled[-1] == scaled[-2]
    assert scaled[0] == scaled[1]


def test_linear_model_keeps_the_chance_at_a_common_lowest_count():
    rng = np.random.default_rng(3)
    calls = rng.poisson(2, 6000)
    chance = special.expit(0.45 * calls - 1)
    left = rng.uniform(size=len(calls)) < chance
    model = _lineup.models(True, "fast")["linear"]
    model.fit(pd.DataFrame({"calls": calls}), left)
    known = pd.DataFrame({"calls": [0, 1, 2, 4]})
    found = model.predict_proba(known)[:, 1]
    truth = special.expit(0.45 * known["calls"].to_numpy() - 1)
    # Falak ML 0.6.0 said 0.18 instead of 0.27 for rows without calls.
    np.testing.assert_allclose(found, truth, atol=0.035)
