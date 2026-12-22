# SPDX-License-Identifier: SUL-1.0
"""Checks forecasts longer than a Chronos checkpoint predicts at once."""

import importlib
import pathlib
import warnings

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast import adapt, chronos, panel
from tests import test_forecast_chronos_networks as cases

_PROVIDER = pytest.importorskip("chronos")
_TORCH = importlib.import_module("torch")
_LIMIT = 8
_HORIZON = 19
_LEVELS = [0.1, 0.5, 0.9]
_JOINT = ("2", "3")


def _checkpoint(folder: pathlib.Path, family: str) -> pathlib.Path:
    """Saves a tiny network that predicts eight steps at once."""
    with _TORCH.random.fork_rng(devices=[]):
        _TORCH.default_generator.manual_seed(11)
        cases.tiny_network(family).save_pretrained(folder)
    return folder


def _panel(horizon: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Makes two weekly waves with a price that is known in advance."""
    step = np.arange(40 + _HORIZON)
    rows = pd.DataFrame(
        {
            "unique_id": np.repeat(["a", "b"], len(step)),
            "ds": np.tile(pd.date_range("2024", periods=len(step)), 2),
            "y": np.r_[np.sin(step), 5 + 2 * np.cos(step / 3)],
            "price": np.tile(np.sqrt(step), 2),
        }
    )
    days = rows.groupby("unique_id").cumcount()
    future = rows[(days >= 40) & (days < 40 + horizon)]
    return rows[days < 40], future.drop(columns="y")


def _direct(folder: pathlib.Path, family: str) -> np.ndarray:
    """Asks the provider for all steps without Falak in between."""
    history, future = _panel(_HORIZON)
    pipeline = _PROVIDER.BaseChronosPipeline.from_pretrained(folder)
    targets = history.y.to_numpy(np.float32).reshape(2, -1)[:, -24:]
    past = history.price.to_numpy(np.float32).reshape(2, -1)[:, -24:]
    known = future.price.to_numpy(np.float32).reshape(2, -1)
    options = dict(prediction_length=_HORIZON, quantile_levels=_LEVELS)
    if family not in _JOINT:
        if family == "t5":
            _TORCH.default_generator.manual_seed(5)
            options["num_samples"] = 7
        return pipeline.predict_quantiles(_TORCH.from_numpy(targets), **options)
    if family == "3":
        options["trend_differencing"] = True
    return pipeline.predict_quantiles(
        [
            {
                "target": target,
                "past_covariates": {"0": before},
                "future_covariates": {"0": after},
            }
            for target, before, after in zip(targets, past, known, strict=True)
        ],
        cross_learning=True,
        unrolled_quantiles=_LEVELS,
        **options,
    )


@pytest.mark.parametrize("family", ["t5", "bolt", "2", "3"])
def test_long_forecast(
    tmp_path: pathlib.Path, family: str, caplog: pytest.LogCaptureFixture
) -> None:
    """Equals the provider, and starts with the forecast of one round."""
    folder = _checkpoint(tmp_path, family)
    with _TORCH.random.fork_rng(devices=[]), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        expected = _direct(folder, family)[0]
    if family in _JOINT:
        expected = _TORCH.cat(expected)
    model = chronos.chronos_quantiles(
        folder,
        quantiles=_LEVELS,
        covariates=family in _JOINT,
        cross_learning=family in _JOINT,
        num_samples=7,
        seed=5,
    )
    caplog.clear()
    with pytest.warns(UserWarning) as caught:
        actual = model(*_panel(_HORIZON), freq="D")
    # Chronos-T5 logs its message instead.
    assert not caplog.messages
    # The provider's own message would say the same in other words.
    message, *others = [
        str(item.message) for item in caught if item.category is UserWarning
    ]
    assert not others
    assert message.startswith("This checkpoint predicts 8 steps at a time")
    assert "needs 19" in message
    values = actual.prediction.to_numpy().reshape(2, _HORIZON, 3)
    np.testing.assert_allclose(values, expected.numpy(), rtol=1e-5, atol=1e-6)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        short = model(*_panel(_LIMIT), freq="D")
        # A backtest repeats the call, which needs no second warning.
        model(*_panel(_HORIZON), freq="D")
    np.testing.assert_allclose(
        short.prediction, values[:, :_LIMIT].ravel(), rtol=1e-5, atol=1e-6
    )


def test_later_prices_reach_later_rounds(tmp_path: pathlib.Path) -> None:
    """A price beyond the first round moves only the steps it can reach."""
    model = chronos.chronos_model(_checkpoint(tmp_path, "2"), covariates=True)
    history, future = _panel(_HORIZON)
    changed = future.copy()
    late = changed.groupby("unique_id").cumcount() >= 2 * _LIMIT
    changed.loc[late, "price"] += 50
    with pytest.warns(UserWarning, match="8 steps"):
        before = model(history, future, freq="D")
    after = model(history, changed, freq="D")
    np.testing.assert_array_equal(
        before.prediction != after.prediction, late.to_numpy()
    )


def test_reporting_delay_counts(tmp_path: pathlib.Path) -> None:
    """A delay adds steps, and tuning still needs one round per window."""
    folder = _checkpoint(tmp_path / "base", "bolt")
    history, _ = _panel(_LIMIT)
    history = history.drop(columns="price")
    history["available_at"] = history.ds + pd.Timedelta(3, unit="D")
    plan = panel.prepare(history)
    window = plan.window(plan.next_date, 7)
    with pytest.warns(UserWarning, match="needs 10, including any reporting"):
        rows = chronos.chronos_model(folder)(*window, freq="D")
    assert (rows.ds >= plan.next_date).sum() == 14
    with pytest.raises(ValueError, match="Tune with a shorter horizon"):
        adapt.finetune_chronos(
            history, tmp_path / "fit", checkpoint=folder, horizon=7
        )
