# SPDX-License-Identifier: SUL-1.0
"""Checks what pretrained models are given against their authors' own calls."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast import _observed
from tests import pretrained_networks

_HORIZON = 5


@pytest.fixture(
    name="family",
    params=("chronos-2", "chronos-3", "t0", "tirex2", "timesfm3"),
    scope="module",
)
def _family(request, tmp_path_factory):
    folder = tmp_path_factory.getbasetemp() / f"network-{request.param}"
    return pretrained_networks.build(request.param, folder)


def _sales(*lengths: int) -> pd.DataFrame:
    """Creates series that end together, with a past and a known input."""
    rng = np.random.default_rng(3)
    days = pd.date_range("2025", periods=max(lengths) + _HORIZON)
    parts = []
    for index, length in enumerate(lengths):
        count = length + _HORIZON
        visits = rng.normal(20, 4, count)
        parts.append(
            pd.DataFrame(
                {
                    "unique_id": f"s{index}",
                    "ds": days[-count:],
                    "y": 5 * index + visits + rng.normal(size=count),
                    "visits": visits,
                    "promo": rng.integers(0, 2, count),
                    "known_at": days[0],
                }
            )
        )
    return pd.concat(parts, ignore_index=True)


def _window(data: pd.DataFrame, known=("promo",), past=("visits",), static=()):
    """Releases all but the last dates, as a comparison of models does."""
    panel = _observed.prepare(
        data, "D", known, past, static, (), allow_unequal_starts=True
    )
    return panel.window(panel.dates[-_HORIZON], _HORIZON)


def _expected(reference, data: pd.DataFrame, *names: str) -> np.ndarray:
    """Asks the authors' code for each series by itself."""
    results = []
    for _, rows in data.groupby("unique_id"):
        released = rows.iloc[:-_HORIZON]
        inputs = {}
        if "visits" in names:
            inputs["past"] = released[["visits"]].to_numpy().T
        if "promo" in names:
            inputs["known"] = rows[["promo"]].to_numpy(float).T
        target = released["y"].to_numpy()
        results.append(reference(target, _HORIZON, **inputs))
    return np.concatenate(results)


@pytest.mark.parametrize("names", [(), ("visits",), ("promo", "visits")])
def test_native_inputs(family, names) -> None:
    """A series is read from its own start, with its past and known inputs."""
    reference, factory = family
    data = _sales(50, 31, 42)
    past, future = _window(
        data,
        known=tuple(name for name in names if name == "promo"),
        past=tuple(name for name in names if name == "visits"),
    )
    result = factory(inputs=bool(names))(past, future, freq="D")
    np.testing.assert_allclose(
        result["prediction"], _expected(reference, data, *names), rtol=1e-4
    )


def test_joint_starts(family) -> None:
    """One query of several series accepts a series that starts later."""
    _, factory = family
    data = _sales(50, 31)
    past, future = _window(data, known=(), past=())
    result = factory(joint=True, inputs=False)(past, future, freq="D")
    assert np.isfinite(result["prediction"]).all()


@pytest.mark.parametrize(
    "scale, level, unit",
    [
        (1e-9, 0, 1),
        (0.01, 0, 1),
        (1e18, 0, 1),
        (1, 1e9, 1),
        (1, 0, 1e-3),
        (1, 0, 1e-9),
    ],
)
def test_units(family, scale: float, level: float, unit: float) -> None:
    """The unit of a table changes its forecasts by that unit only."""
    _, factory = family
    data = _sales(50, 50)
    past, future = _window(data)
    expected = factory()(past, future, freq="D")["prediction"]
    data["y"] = data["y"] * scale + level
    data["visits"] *= unit
    past, future = _window(data)
    result = factory()(past, future, freq="D")["prediction"]
    spread = data["y"].std()
    np.testing.assert_allclose(
        (result - level) / spread, expected * scale / spread, atol=0.01
    )


def test_unread_inputs(family) -> None:
    """A declared input that a network can't read is named in a warning."""
    _, factory = family
    data = _sales(40, 40)
    data["size"] = data["unique_id"].eq("s1") + 1.0
    past, future = _window(data, known=(), static=("size",))
    with pytest.warns(UserWarning, match="not read them: size"):
        factory()(past, future, freq="D")


def test_predictor_inputs(family) -> None:
    """Predictor passes past inputs on, in its test and in its forecast."""
    reference, factory = family
    data = _sales(50, 31).drop(columns=["known_at", "promo"])
    past = data[data["ds"] < data["ds"].unique()[-_HORIZON]]
    predictor = forecast.Predictor(_HORIZON, freq="D", past=["visits"])
    predictor.fit(past, models={"network": factory()}, windows=1)
    result = predictor.predict()
    np.testing.assert_allclose(
        result["prediction"], _expected(reference, data, "visits"), rtol=1e-4
    )


def test_saved_predictor_keeps_its_inputs(tmp_path) -> None:
    """A loaded archive passes the same inputs to the weights."""
    folder = tmp_path / "weights"
    folder.mkdir()
    reference, _ = pretrained_networks.build("t0", folder / "t0")
    data = _sales(50, 31).drop(columns=["known_at", "promo"])
    past = data[data["ds"] < data["ds"].unique()[-_HORIZON]]
    model = forecast.checkpoint_model("t0", folder / "t0")
    predictor = forecast.Predictor(_HORIZON, freq="D", past=["visits"])
    predictor.fit(past, models={"network": model}, windows=1)
    predictor.save(tmp_path / "model.falak")
    loaded = forecast.Predictor.load(
        tmp_path / "model.falak", checkpoints=[model]
    )
    np.testing.assert_allclose(
        loaded.predict()["prediction"],
        _expected(reference, data, "visits"),
        rtol=1e-4,
    )
