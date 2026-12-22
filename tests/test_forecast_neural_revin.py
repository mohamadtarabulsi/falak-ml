# SPDX-License-Identifier: SUL-1.0
"""Checks context-local normalization through fitting, rollout and restore."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast

torch = pytest.importorskip("torch")
revin = pytest.importorskip("falak_ml.forecast._neural_revin")


class _Repeat(torch.nn.Module):
    """Records the normalized inputs then predicts the last two observations."""

    def forward(self, history, future):
        self.recorded = history, future
        return history[:, -2:, 0]


@pytest.mark.parametrize("affine", [True, False])
def test_context_only_and_inverse(affine):
    history = torch.tensor(
        [[[1.0, 5.0], [5.0, -1.0]], [[4.0, 3.0], [4.0, 8.0]]]
    )
    future = torch.tensor([[[-10.0], [100.0]], [[0.5], [1.0]]])
    core = _Repeat()
    network = revin.RINorm(core, affine, eps=0.25)
    if affine:
        with torch.no_grad():
            network.affine_weight.fill_(2)
            network.affine_bias.fill_(-3)
    restored = network(history, future)
    torch.testing.assert_close(restored, history[..., 0])
    context, known = core.recorded
    torch.testing.assert_close(context[..., 1], history[..., 1])
    assert known is future
    target = torch.tensor([[-2.0, 2.0], [0.0, 0.0]]) / np.sqrt(4.25)
    torch.testing.assert_close(
        context[..., 0], target * 2 - 3 if affine else target
    )


def _history():
    index = np.arange(24)
    return pd.DataFrame(
        dict(
            unique_id="store",
            ds=pd.date_range("2022-01-01", periods=len(index)),
            y=100.0 + np.sin(index / 2) + 0.2 * index,
        )
    )


def _recipe(architecture, options, **kwargs):
    return forecast.neural(
        architecture,
        context=6,
        block_size=2,
        hidden_size=4,
        epochs=2,
        use_reversible_instance_norm=options,
        **kwargs,
    )


@pytest.mark.parametrize("family", [None, "quantile"])
def test_training_and_archive(tmp_path, family):
    history = _history()
    model = _recipe("mlp", True, likelihood=family).fit(history)
    # pylint: disable-next=protected-access
    network = model._network
    if family:
        network = network.network
    assert network.affine_weight.item() != 1
    assert network.affine_bias.item() != 0
    point = model.predict(history, horizon=4)
    assert np.isfinite(point.prediction).all()
    path = tmp_path / "trained.npz"
    model.save(path)
    restored = forecast.load_neural(path)
    pd.testing.assert_frame_equal(point, restored.predict(history, horizon=4))
    if family:
        future = model.future_frame(history, horizon=4)
        quantiles = forecast.neural_quantiles(model)(history, future, freq="D")
        pd.testing.assert_frame_equal(
            quantiles,
            forecast.neural_quantiles(restored)(history, future, freq="D"),
        )
        median = quantiles.loc[quantiles["quantile"].eq(0.5)]
        np.testing.assert_allclose(median.prediction, point.prediction)


def test_transformer_reports():
    history = _history()
    options = {"affine": False, "eps": 1e-4}
    model = _recipe("tft", options).fit(history)
    assert model.recipe.use_reversible_instance_norm == (False, 1e-4)
    # pylint: disable-next=protected-access
    assert not hasattr(model._network, "affine_weight")
    assert not model.report(history, horizon=2).attention.empty
    plain = _recipe("tft", False).fit(history)
    assert not np.allclose(
        plain.predict(history, horizon=2).prediction,
        model.predict(history, horizon=2).prediction,
    )


@pytest.mark.parametrize(
    "options",
    [
        None,
        1,
        "auto",
        {"affine": 1},
        {"eps": np.nan},
        {"eps": 0},
        {"eps": True},
        {"scale": True},
    ],
)
def test_invalid_options(options):
    with pytest.raises(ValueError, match="affine|eps|use_reversible"):
        _recipe("mlp", options)


@pytest.mark.parametrize(
    "architecture, family",
    [("mlp", "gaussian"), ("deepar", None), ("wavenet", "quantile")],
)
def test_invalid_distribution(architecture, family):
    with pytest.raises(ValueError, match="use_reversible"):
        _recipe(architecture, True, likelihood=family)
