# SPDX-License-Identifier: SUL-1.0
"""Checks directional forecast errors against values known at issuance."""

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast import scoring


def _predictions() -> pd.DataFrame:
    """Pairs each actual direction with all three possible forecasts."""
    reference = np.arange(-4, 5) * 10
    return pd.DataFrame(
        {
            "model": ["trend"] * 5 + ["week"] * 4,
            "horizon": [1, 1, 1, 2, 2, 1, 1, 2, 2],
            "reference": reference,
            "actual": reference + np.repeat([-1, 0, 1], 3),
            "prediction": reference + np.tile([-3, 0, 3], 3),
        },
        index=[0] * 9,
    )


def test_flat_is_distinct_and_magnitude_does_not_matter():
    assert scoring.direction_misses(_predictions()).tolist() == [
        False,
        True,
        True,
        True,
        False,
        True,
        True,
        True,
        False,
    ]


def test_misses_are_optional_and_include_all_point_forecasts():
    """Missing bounds do not remove rows from the miss rate denominator."""
    frame = _predictions().assign(lower=np.nan, upper=np.nan)
    original = scoring.scores(frame.drop(columns="reference"))
    result = scoring.scores(frame, direction=True)
    pd.testing.assert_frame_equal(original, result[original.columns])
    assert result.columns[-3:].to_list() == [
        "n_misses",
        "miss_rate",
        "direction_accuracy",
    ]
    assert result.n_misses.to_list() == [3, 3]
    assert result.miss_rate.to_list() == [3 / 5, 3 / 4]
    assert result.direction_accuracy.to_list() == [2 / 5, 1 / 4]


def test_grouped_misses_have_group_specific_denominators():
    result = scoring.scores(
        _predictions(), by="horizon", direction=True
    ).set_index(["model", "horizon"])
    assert result.n_misses.to_dict() == {
        ("trend", 1): 2,
        ("trend", 2): 1,
        ("week", 1): 2,
        ("week", 2): 1,
    }
    assert result.miss_rate.to_dict() == {
        ("trend", 1): 2 / 3,
        ("trend", 2): 0.5,
        ("week", 1): 1,
        ("week", 2): 0.5,
    }
    assert result.direction_accuracy.eq(1 - result.miss_rate).all()


def test_direction_does_not_require_representable_differences():
    frame = _predictions().assign(
        actual=1.5e308, prediction=1.6e308, reference=-1.6e308
    )
    assert scoring.scores(frame, direction=True).direction_accuracy.eq(1).all()


@pytest.mark.parametrize(
    "name", ["miss_rate", "n_misses", "direction_accuracy"]
)
def test_new_column_names_only_reserved_when_direction_is_set(name):
    frame = _predictions().assign(**{name: "batch"})
    assert scoring.scores(frame, by=name)[name].eq("batch").all()
    with pytest.raises(ValueError, match="reserved"):
        scoring.scores(frame, by=name, direction=True)


@pytest.mark.parametrize("value", [0, 1, None, "yes", np.bool_(True)])
def test_rejects_non_boolean_flags(value):
    with pytest.raises(ValueError, match="direction"):
        scoring.scores(_predictions(), direction=value)


def test_requires_reference_for_direction():
    with pytest.raises(ValueError, match="reference"):
        scoring.scores(_predictions().drop(columns="reference"), direction=True)


@pytest.mark.parametrize(
    "value", [np.inf, -np.inf, np.nan, "2", True, 2**53 + 1]
)
def test_rejects_invalid_reference_values(value):
    with pytest.raises(ValueError):
        scoring.scores(_predictions().assign(reference=value), direction=True)
