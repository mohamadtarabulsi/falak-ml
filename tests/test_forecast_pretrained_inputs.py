# SPDX-License-Identifier: SUL-1.0
"""Checks what pretrained models are given against their authors' own calls."""

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast import _observed
from tests import pretrained_networks

_HORIZON = 5


@pytest.fixture(
    name="family", params=("t0", "tirex2", "timesfm3"), scope="module"
)
def _family(request, tmp_path_factory):
    folder = tmp_path_factory.getbasetemp() / f"network-{request.param}"
    return pretrained_networks.build(request.param, folder)


def _sales(*lengths: int) -> pd.DataFrame:
    """Creates series that end together, with a known input."""
    rng = np.random.default_rng(3)
    days = pd.date_range("2025", periods=max(lengths) + _HORIZON)
    parts = []
    for index, length in enumerate(lengths):
        count = length + _HORIZON
        parts.append(
            pd.DataFrame(
                {
                    "unique_id": f"s{index}",
                    "ds": days[-count:],
                    "y": 5 * index + rng.normal(20, 4, count),
                    "promo": rng.integers(0, 2, count),
                    "known_at": days[0],
                }
            )
        )
    return pd.concat(parts, ignore_index=True)


def _window(data: pd.DataFrame, known=("promo",)):
    """Releases all but the last dates, as a comparison of models does."""
    panel = _observed.prepare(
        data, "D", known, (), (), (), allow_unequal_starts=True
    )
    return panel.window(panel.dates[-_HORIZON], _HORIZON)


def _expected(reference, data: pd.DataFrame, *names: str) -> np.ndarray:
    """Asks the authors' code for each series by itself."""
    results = []
    for _, rows in data.groupby("unique_id"):
        released = rows.iloc[:-_HORIZON]
        inputs = {}
        if "promo" in names:
            inputs["known"] = rows[["promo"]].to_numpy(float).T
        target = released["y"].to_numpy()
        results.append(reference(target, _HORIZON, **inputs))
    return np.concatenate(results)


@pytest.mark.parametrize("names", [(), ("promo",)])
def test_native_inputs(family, names) -> None:
    """A series is read from its own start, with its known inputs."""
    reference, factory = family
    data = _sales(50, 31, 42)
    past, future = _window(data, known=names)
    result = factory()(past, future, freq="D")
    np.testing.assert_allclose(
        result["prediction"], _expected(reference, data, *names), rtol=1e-4
    )


def test_joint_starts(family) -> None:
    """One query of several series accepts a series that starts later."""
    _, factory = family
    data = _sales(50, 31)
    past, future = _window(data, known=())
    result = factory(joint=True)(past, future, freq="D")
    assert np.isfinite(result["prediction"]).all()


@pytest.mark.parametrize("scale, level", [(1e-9, 0), (1e18, 0), (1, 1e9)])
def test_units(family, scale: float, level: float) -> None:
    """The unit of a table changes its forecasts by that unit only."""
    _, factory = family
    data = _sales(50, 50)
    past, future = _window(data)
    expected = factory()(past, future, freq="D")["prediction"]
    data["y"] = data["y"] * scale + level
    past, future = _window(data)
    result = factory()(past, future, freq="D")["prediction"]
    spread = data["y"].std()
    np.testing.assert_allclose(
        (result - level) / spread, expected * scale / spread, atol=0.01
    )
