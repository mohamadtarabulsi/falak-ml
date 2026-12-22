# SPDX-License-Identifier: SUL-1.0
"""Tests for path-wise additive constraints and release handling."""

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast.sample_hierarchy import aggregate_samples
from falak_ml.forecast.sample_hierarchy import reconcile_samples

_GROUP = {"total": ["a", "b"]}


def _paths():
    """Builds anti-correlated samples with a delayed release on one series."""
    date = pd.Timestamp("2025-01-01")
    return pd.DataFrame(
        {
            "model": "x",
            "unique_id": ["a", "a", "b", "b"],
            "ds": date,
            "origin": date,
            "available_at": pd.to_datetime(
                ["2025-01-01"] * 2 + ["2025-01-03"] * 2
            ),
            "horizon": 1,
            "actual": 1.0,
            "reference": 0.5,
            "sample": [0, 1, 0, 1],
            "prediction": [1.0, -1.0, -1.0, 1.0],
        }
    )


def _incoherent():
    """Gives the parent an independent forecast three units too high."""
    rows = aggregate_samples(_paths(), _GROUP, include_members=True)
    rows.loc[rows.unique_id == "total", "prediction"] += 3
    return rows


def test_aggregate_samples():
    """Cancels opposite shocks within each path and waits for both releases."""
    rows = _paths().sample(frac=1, random_state=17)
    result = aggregate_samples(rows, _GROUP)
    assert list(result["sample"]) == [0, 1]
    assert list(result["prediction"]) == [0, 0]
    assert (result.actual == 2).all()
    assert (result.reference == 1).all()
    assert (result.available_at == pd.Timestamp("2025-01-03")).all()
    assert set(result.unique_id) == {"total"}


def test_multiple_grids():
    """Keeps origins, dates and different model draw counts separate."""
    rows = _paths().drop(columns=["available_at", "actual", "reference"])
    frames = []
    for delay in range(2):
        for lead in range(1, 3):
            for model in ["x", "y"]:
                part = rows if model == "x" else rows.iloc[::2]
                origin = rows.origin.iloc[0] + np.timedelta64(delay, "D")
                frames.append(
                    part.assign(
                        model=model,
                        origin=origin,
                        ds=origin + np.timedelta64(lead - 1, "D"),
                        horizon=lead,
                        prediction=part.prediction + lead + delay,
                    )
                )
    frame = pd.concat(frames, ignore_index=True).sample(frac=1, random_state=6)
    sums = aggregate_samples(frame, _GROUP, include_members=True)
    result = reconcile_samples(sums, _GROUP)
    totals = result[result.unique_id == "total"]
    assert len(totals) == 12
    np.testing.assert_allclose(
        totals.prediction, 2 * (totals.horizon + totals.origin.dt.day - 1)
    )
    columns = ["model", "unique_id", "sample", "origin", "horizon"]
    pd.testing.assert_frame_equal(
        result.sort_values(columns, ignore_index=True),
        sums.sort_values(columns, ignore_index=True),
        check_like=True,
    )


@pytest.mark.parametrize(
    ("method", "variances", "change"),
    [("ols", None, 1.0), ("wls", {"a": 1, "b": 1, "total": 4}, 0.5)],
)
def test_projection(method, variances, change):
    """Matches the analytical minimum of the weighted squared corrections."""
    result = reconcile_samples(
        _incoherent(), _GROUP, method=method, variances=variances
    )
    wide = result.pivot(
        index="sample", columns="unique_id", values="prediction"
    )
    np.testing.assert_allclose(wide.total, 2 * change)
    np.testing.assert_allclose(wide.a, [1 + change, -1 + change])
    np.testing.assert_allclose(wide.b, [-1 + change, 1 + change])


def test_nested():
    """Projects all constraints simultaneously, including intermediate sums."""
    rows = _incoherent()
    third = rows[rows.unique_id == "a"].assign(unique_id="c")
    parent = {"root": ["total", "c"]}
    sums = aggregate_samples(
        pd.concat([rows, third]), parent, include_members=True
    )
    result = reconcile_samples(sums, {**parent, **_GROUP})
    wide = result.pivot(
        index="sample", columns="unique_id", values="prediction"
    )
    np.testing.assert_allclose(wide.total, wide.a + wide.b)
    np.testing.assert_allclose(wide.root, wide.total + wide.c)


@pytest.mark.parametrize("field", ["actual", "reference"])
def test_history_consistency(field):
    """Fails closed on contradictory observations."""
    rows = _incoherent()
    rows.loc[rows.unique_id == "total", field] += 1.0
    with pytest.raises(ValueError, match="Incoherent"):
        reconcile_samples(rows, _GROUP)


def test_bad_inputs():
    """Rejects bad members, methods and unsafe numeric ranges."""
    rows = _paths()
    with pytest.raises(ValueError, match="Duplicate"):
        aggregate_samples(rows, {"total": ["b", "b"]})
    with pytest.raises(ValueError, match="boolean"):
        aggregate_samples(rows, _GROUP, include_members=1)
    with pytest.raises(ValueError, match="named"):
        aggregate_samples(rows.assign(unique_id=[1, 1, 2, 2]), _GROUP)
    with pytest.raises(ValueError, match="numeric range"):
        aggregate_samples(rows.assign(prediction=1.0e308), _GROUP)
    with pytest.raises(ValueError, match="Expected one of"):
        reconcile_samples(rows, _GROUP, method="unknown")
    with pytest.raises(ValueError, match="numeric scale"):
        reconcile_samples(_incoherent().assign(prediction=-1.0e308), _GROUP)
    with pytest.raises(ValueError, match="must already"):
        reconcile_samples(rows, _GROUP)
    with pytest.raises(ValueError, match="variance"):
        reconcile_samples(_incoherent(), _GROUP, method="wls")
