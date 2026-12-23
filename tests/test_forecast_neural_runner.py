# SPDX-License-Identifier: SUL-1.0
"""Mixed inputs on released regular panels across training and serving."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast as fc

pytest.importorskip("torch")

_ROLES = {
    "known": ["sale"],
    "past": ["visits"],
    "static": ["area"],
    "categorical": ["kind"],
}
_PREDICTIONS = ["unique_id", "ds", "prediction"]


def _data():
    day = np.tile(np.arange(30), 2)
    dates = pd.Timestamp("2025-01-01") + pd.to_timedelta(day, unit="D")
    group = np.repeat([0, 1], 30)
    data = pd.DataFrame(
        {
            "unique_id": np.repeat(["east", "west"], 30),
            "ds": dates,
            "available_at": dates + pd.to_timedelta(group * 3, unit="D"),
            "y": np.sin(day + group),
            "sale": (day + group) % 3,
            "known_at": pd.Timestamp("2024-12-01"),
            "area": group.astype(float) + 10,
            "kind": np.where(group, "shop", "warehouse"),
            "visits": day.astype(float) + 7 * group,
        }
    )
    data.loc[day >= 28, ["y", "visits", "area"]] = np.nan
    data.loc[day >= 28, "available_at"] = pd.NaT
    data.loc[day >= 28, "kind"] = None
    return data.sample(frac=1, random_state=11)


def _changed(data, after):
    revised = data.copy()
    mask = data.ds.dt.day > after
    revised.loc[mask & data.y.notna(), "y"] = 100
    revised.loc[mask, "visits"] = np.nan
    revised.loc[mask, "area"] = 2_000
    revised.loc[mask, "kind"] = "unreleased"
    return revised


def _net(joint):
    create = (
        fc.joint_neural if joint else lambda **kw: fc.neural("deepar", **kw)
    )
    return create(context=4, block_size=2, epochs=1)


@pytest.mark.filterwarnings("ignore:Blank past inputs")
@pytest.mark.parametrize("joint", [True, False])
def test_run(joint):
    """Backtests and forecasts mask delayed values and learn from past ones."""
    data = _data()
    models = {"net": _net(joint), "seasonal": fc.defaults()["seasonal"]}
    kwargs = dict(horizon=2, max_history=16, **_ROLES)
    evaluation = dict(windows=2, ensemble=False, select=False, level=None)
    result = fc.run(data, models, **evaluation, **kwargs)
    revised = _changed(data, 25)
    actual = fc.predict(revised, models, **kwargs)
    pd.testing.assert_frame_equal(
        actual[_PREDICTIONS], result.future[_PREDICTIONS]
    )
    early = _changed(data, 23)
    backtest = fc.backtest(
        early,
        models,
        windows=1,
        level=None,
        ensemble=False,
        select=False,
        **kwargs,
    )
    expected = result.backtest.loc[
        result.backtest.origin == backtest.origin.max()
    ]
    pd.testing.assert_frame_equal(
        backtest[_PREDICTIONS], expected[_PREDICTIONS].reset_index(drop=True)
    )
    changed = fc.predict(data.assign(visits=-data.visits), models, **kwargs)
    assert not np.allclose(changed.prediction, actual.prediction)


def test_standalone_and_runner():
    """Shuffling scheduled and observed rows preserves fitted predictions."""
    data = _data()
    train = data.loc[data.y.notna()]
    model = _net(True).fit(train, **_ROLES)
    upcoming = data.loc[data.y.isna(), ["unique_id", "ds", "sale", "known_at"]]
    expected = model.predict(train, horizon=2, future=upcoming)
    actual = fc.predict(data, {"net": model}, horizon=2, **_ROLES)
    pd.testing.assert_frame_equal(actual[_PREDICTIONS], expected[_PREDICTIONS])
    with pytest.raises(ValueError, match="history changed"):
        fc.predict(
            data.assign(visits=data.visits + 1),
            {"net": model},
            horizon=2,
            **_ROLES,
        )


@pytest.mark.filterwarnings("ignore:Blank past inputs")
@pytest.mark.parametrize("joint", [True, False])
def test_samples(joint):
    """Sample paths include the bridge but never see the true bridge inputs."""
    data = _data()
    net = _net(joint)
    if joint:
        sampler = fc.joint_neural_samples(net, num_samples=7)
    else:
        sampler = fc.neural_samples(net, num_samples=7, calibration_windows=1)
    kwargs = dict(models={"net": sampler}, horizon=2, **_ROLES)
    first = fc.probabilistic(data, **kwargs)
    assert len(first) == 2 * 2 * 7
    pd.testing.assert_frame_equal(
        first, fc.probabilistic(_changed(data, 25), **kwargs)
    )
    assert np.isfinite(
        fc.probabilistic(data, windows=1, **kwargs).prediction
    ).all()


def test_fitted_labels():
    """Transfer uses fitted levels and checks the requested roles."""
    data = _data()
    train = data.loc[data.ds.dt.day <= 16]
    model = _net(False).fit(train.assign(available_at=train.ds), **_ROLES)
    models = {"net": model}
    assert np.isfinite(
        fc.predict(data, models, horizon=2, **_ROLES).prediction
    ).all()
    with pytest.raises(ValueError, match="categor|level|label"):
        fc.predict(data.assign(kind="new"), models, horizon=2, **_ROLES)
    with pytest.raises(ValueError, match="roles"):
        fc.predict(data, models, horizon=2, **(_ROLES | {"past": []}))
    with pytest.raises(ValueError, match="matching"):
        fc.predict(data, models, horizon=2, known=["sale"])


def test_bad_roles():
    """Reject ambiguous roles, missing data and late schedules."""
    data = _data()
    for column in ["ds", "y", "sale", "kind", "foo_at", "unknown"]:
        with pytest.raises(ValueError, match="distinct|Missing|twice"):
            fc.predict(data, horizon=2, **(_ROLES | {"past": [column]}))
    late = data.assign(known_at=pd.Timestamp("2025-01-30"))
    with pytest.raises(ValueError, match="known"):
        fc.predict(late, horizon=2, **_ROLES)
