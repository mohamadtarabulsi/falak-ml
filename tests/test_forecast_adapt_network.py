# SPDX-License-Identifier: SUL-1.0
"""Checks actual parameter updates and release boundaries without downloads."""

import importlib
import json
import pathlib
import random

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast import adapt, chronos, panel, refine, runner

_PROVIDER = pytest.importorskip("chronos")
_TORCH = pytest.importorskip("torch")
_WEIGHTS = pytest.importorskip("safetensors.torch")
_ORIGIN = pd.Timestamp("2025-02-01")


@pytest.fixture(name="base")
def _base(tmp_path: pathlib.Path, monkeypatch) -> pathlib.Path:
    """Saves a real, tiny Chronos-2 network initialized from its config."""
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    core = importlib.import_module("chronos.chronos2.config")
    config = core.Chronos2CoreConfig(
        d_model=16,
        d_kv=4,
        d_ff=32,
        num_layers=1,
        num_decoder_layers=1,
        num_heads=2,
        dropout_rate=0.0,
        vocab_size=32,
        pad_token_id=0,
        eos_token_id=1,
        decoder_start_token_id=0,
        chronos_config=dict(
            context_length=24,
            input_patch_size=4,
            input_patch_stride=4,
            output_patch_size=4,
            max_output_patches=2,
            quantiles=[0.1, 0.5, 0.9],
            use_reg_token=True,
        ),
        chronos_pipeline_class="Chronos2Pipeline",
    )
    with _TORCH.random.fork_rng(devices=[]):
        _TORCH.default_generator.manual_seed(0)
        _PROVIDER.Chronos2Model(config).save_pretrained(tmp_path / "base")
    return tmp_path / "base"


def _data() -> pd.DataFrame:
    dates = pd.date_range("2025-01-01", periods=36)
    data = pd.DataFrame(
        {
            "unique_id": "a",
            "ds": dates,
            "available_at": dates,
            "y": np.sin(np.arange(len(dates))),
            "price": np.arange(len(dates)) % 5,
            "known_at": dates[0],
        }
    )
    # The last January label for series a is published exactly at origin.
    second = data.assign(unique_id="b", y=data.y + 1)
    data.loc[data.ds == "2025-01-31", "available_at"] = _ORIGIN
    return pd.concat([data, second], ignore_index=True)


def _weights(folder: pathlib.Path) -> dict:
    return _WEIGHTS.load_file(folder / "model.safetensors")


def test_update_ignores_unreleased_data(base, tmp_path) -> None:
    """Weights change, but poisoning any row beyond the cutoff has no effect."""
    data = _data()
    settings = dict(
        checkpoint=base,
        origin=_ORIGIN.tz_localize("UTC"),
        steps=2,
        batch_size=4,
        horizon=2,
        known=("price",),
        max_history=28,
    )
    original = _weights(base)
    py_state = random.getstate()
    np_state = np.random.get_state()
    torch_state = _TORCH.get_rng_state()
    path = adapt.finetune_chronos(data, tmp_path / "first", **settings)
    assert random.getstate() == py_state
    assert np.random.get_state()[0] == np_state[0]
    np.testing.assert_array_equal(np.random.get_state()[1], np_state[1])
    assert np.random.get_state()[2:] == np_state[2:]
    assert _TORCH.equal(_TORCH.get_rng_state(), torch_state)

    assert {item.name for item in path.iterdir()} == {
        "config.json",
        "model.safetensors",
        "falak_fit.json",
    }
    record = json.loads((path / "falak_fit.json").read_text(encoding="utf-8"))
    assert record["known"] == ["price"]
    assert record["origin"] == _ORIGIN.isoformat()
    assert record["history_end"] == "2025-01-30T00:00:00"
    assert record["prediction_length"] == 3
    assert record["periods"] == 28
    assert record["series"] == 2
    fitted = _weights(path)
    assert any(not _TORCH.equal(fitted[k], original[k]) for k in original)
    assert all(_TORCH.equal(v, original[k]) for k, v in _weights(base).items())

    changed = data.copy()
    changed.loc[changed.ds > "2025-01-30", ["price", "y"]] = 99999
    other = adapt.finetune_chronos(changed, tmp_path / "other", **settings)
    assert all(_TORCH.equal(v, fitted[k]) for k, v in _weights(other).items())

    plan = panel.prepare(data, known=("price",))
    history, future = plan.window(
        _ORIGIN, 2, max_history=28, include_releases=True
    )
    quantiles = chronos.chronos_quantiles(path, covariates=True)(
        history, future, freq="D"
    )
    assert len(quantiles) == 2 * 3 * 3
    forecast = adapt.finetuned_chronos_model(
        base, covariates=True, steps=2, batch_size=4
    )(history, future, freq="D")
    expected = quantiles.loc[quantiles["quantile"] == 0.5, "prediction"]
    np.testing.assert_array_equal(forecast["prediction"], expected)


def test_cutoff_and_release_guard(base, tmp_path) -> None:
    data = _data()
    plan = panel.prepare(data)
    path = adapt.finetune_chronos(
        data,
        tmp_path / "stored",
        checkpoint=base,
        origin=_ORIGIN,
        horizon=2,
        batch_size=2,
        steps=1,
    )
    predict = chronos.chronos_model(path)
    assert len(predict(*plan.window(_ORIGIN, 2), freq="D")) == 6
    earlier = _ORIGIN - pd.Timedelta(2, unit="D")
    with pytest.raises(ValueError, match="fit cutoff"):
        predict(*plan.window(earlier, 2), freq="D")
    with pytest.raises(ValueError, match="fit cutoff"):
        adapt.finetune_chronos(
            data,
            tmp_path / "earlier",
            checkpoint=path,
            origin=earlier,
            horizon=2,
        )
    # One day earlier the history is identical because of the publication
    # delay. The backtest origin itself must still be checked.
    delayed = _ORIGIN - pd.Timedelta(1, unit="D")
    with pytest.raises(ValueError, match="fit cutoff"):
        predict(*plan.window(delayed, 2), freq="D")
    with pytest.raises(ValueError, match="fit cutoff"):
        runner.run(data, {"stored": predict}, windows=3, step=2, horizon=2)


@pytest.mark.parametrize("cross", [False, True])
def test_opens_like_other_fits(base, tmp_path, cross) -> None:
    """finetuned_model restores the inference settings of a Chronos fit."""
    data = _data().assign(promo=lambda rows: (rows.y > 0.5) * 1)
    names = ("price", "promo")
    path = adapt.finetune_chronos(
        data,
        tmp_path / "fit",
        checkpoint=base,
        origin=_ORIGIN,
        horizon=2,
        batch_size=6,
        steps=1,
        known=names,
        cross_learning=cross,
        learning_rate=0.01,
    )
    window = panel.prepare(data, known=names).window(_ORIGIN, 2)
    options = dict(covariates=True, cross_learning=cross)
    pd.testing.assert_frame_equal(
        refine.finetuned_model(path)(*window, freq="D"),
        chronos.chronos_model(path, **options)(*window, freq="D"),
    )
    pd.testing.assert_frame_equal(
        refine.finetuned_quantiles(path, quantiles=(0.9, 0.1))(
            *window, freq="D"
        ),
        chronos.chronos_quantiles(path, quantiles=(0.9, 0.1), **options)(
            *window, freq="D"
        ),
    )
    swapped = panel.prepare(data, known=names[::-1]).window(_ORIGIN, 2)
    with pytest.raises(ValueError, match="training order"):
        refine.finetuned_model(path)(*swapped, freq="D")
    with pytest.raises(ValueError, match="frequency"):
        refine.finetuned_model(path)(*window, freq="h")
    with pytest.raises(ValueError, match="with finetune_chronos"):
        refine.finetune_t0(data, tmp_path / "next", horizon=2, checkpoint=path)


def test_repeated_calls_refit_from_base(base) -> None:
    plan = panel.prepare(_data())
    forecast = adapt.finetuned_chronos_model(base, steps=1, batch_size=2)
    first = forecast(*plan.window(_ORIGIN, 2), freq="D")
    forecast(*plan.window(plan.next_date, 2), freq="D")
    repeat = forecast(*plan.window(_ORIGIN, 2), freq="D")
    pd.testing.assert_frame_equal(first, repeat)


def test_training_limit_and_cleanup(base, tmp_path) -> None:
    output = tmp_path / "invalid"
    with pytest.raises(ValueError, match="prediction length of 8"):
        adapt.finetune_chronos(
            _data(), output, checkpoint=base, origin=_ORIGIN, horizon=8
        )
    assert set(tmp_path.iterdir()) == {base}


@pytest.fixture(name="three")
def _three(base, tmp_path) -> pathlib.Path:
    """Saves a small Chronos-3 checkpoint without network access."""
    config = json.loads((base / "config.json").read_text(encoding="utf-8"))
    config["chronos_pipeline_class"] = "Chronos3Pipeline"
    source = tmp_path / "chronos3"
    with _TORCH.random.fork_rng(devices=[]):
        _PROVIDER.Chronos3Model(
            _PROVIDER.Chronos3Config(**config)
        ).save_pretrained(source)
    return source


@pytest.mark.parametrize("known", [(), ("price",)])
def test_chronos_three_update(three, tmp_path, known) -> None:
    """Exercises multiple patches and reloads the fine-tuned checkpoint."""
    data = _data()
    settings = dict(
        checkpoint=three,
        horizon=5,
        origin=_ORIGIN,
        steps=2,
        batch_size=4,
        known=known,
        learning_rate=0.001,
    )
    original = _weights(three)
    path = adapt.finetune_chronos(data, tmp_path / "fit", **settings)
    fitted = _weights(path)
    assert any(not _TORCH.equal(fitted[k], original[k]) for k in original)
    assert all(_TORCH.equal(v, original[k]) for k, v in _weights(three).items())
    poisoned = data.copy()
    poisoned.loc[poisoned.ds > "2025-01-30", ["y", "price"]] = 999
    other = adapt.finetune_chronos(poisoned, tmp_path / "repeat", **settings)
    assert all(_TORCH.equal(v, fitted[k]) for k, v in _weights(other).items())

    plan = panel.prepare(data, known=known)
    window = plan.window(_ORIGIN, 5)
    before = chronos.chronos_model(three, covariates=bool(known))
    after = chronos.chronos_model(path, covariates=bool(known))
    prediction = after(*window, freq="D")
    assert len(prediction) == 12
    assert np.isfinite(prediction["prediction"]).all()
    assert not prediction.equals(before(*window, freq="D"))


def test_does_not_publish_nonfinite_fit(base, tmp_path, monkeypatch) -> None:
    """A failed optimization must leave no partial checkpoint."""
    train = _PROVIDER.Chronos2Pipeline.fit

    def divergent_fit(*args, **kwargs):
        fitted = train(*args, **kwargs)
        with _TORCH.no_grad():
            next(fitted.model.parameters()).fill_(float("nan"))
        return fitted

    monkeypatch.setattr(_PROVIDER.Chronos2Pipeline, "fit", divergent_fit)
    with pytest.raises(ValueError, match="non-finite weights"):
        adapt.finetune_chronos(
            _data(),
            tmp_path / "fit",
            checkpoint=base,
            horizon=2,
            steps=1,
            origin=_ORIGIN,
        )
    assert set(tmp_path.iterdir()) == {base}


def test_chronos_three_separates_features(three, tmp_path, monkeypatch) -> None:
    """Each training group sees its features, never its own future target."""
    data = _data()
    data["campaign"] = data.price + 100
    forward = _PROVIDER.Chronos3Model.forward
    batches = []

    def inspect(model, **kwargs):
        future = kwargs["future_covariates"]
        targets = kwargs["future_target"]
        assert kwargs["group_ids"].tolist() == [0, 0, 0, 1, 1, 1]
        assert _TORCH.isnan(future[::3]).all()
        assert _TORCH.isfinite(targets[::3]).all()
        for index in (1, 2):
            assert _TORCH.isnan(targets[index::3]).all()
        assert _TORCH.equal(future[1::3] + 100, future[2::3])
        assert _TORCH.equal(
            kwargs["context"][1::3, -1] + 100, kwargs["context"][2::3, -1]
        )
        batches.append(len(targets))
        return forward(model, **kwargs)

    monkeypatch.setattr(_PROVIDER.Chronos3Model, "forward", inspect)
    adapt.finetune_chronos(
        data,
        tmp_path / "fit",
        checkpoint=three,
        origin=_ORIGIN,
        known=("price", "campaign"),
        steps=2,
        batch_size=7,
        horizon=2,
    )
    assert batches == [6, 6]


@pytest.mark.parametrize(
    ("fixture", "network"),
    [("base", "Chronos2Model"), ("three", "Chronos3Model")],
)
def test_partial_schedule(
    request, fixture, network, tmp_path, monkeypatch
) -> None:
    """Only the last internal origin has an announced price schedule."""
    checkpoint = request.getfixturevalue(fixture)
    data = _data()
    data["price"] = data.ds.dt.day
    data["known_at"] = pd.Timestamp("2025-01-28")
    provider = getattr(_PROVIDER, network)
    forward = provider.forward
    updates = []

    def inspect(model, **kwargs):
        future = kwargs["future_covariates"]
        # The last released target is January 30. With a one-day gap
        # the last eligible origin is January 29, scoring Jan 29 and 30.
        assert kwargs["context"][1::2, -1].tolist() == [27, 27]
        assert future[1::2].tolist() == [[28, 29, 30]] * 2
        assert _TORCH.isnan(future[::2]).all()
        updates.append(len(future))
        return forward(model, **kwargs)

    options = dict(
        checkpoint=checkpoint,
        origin=_ORIGIN,
        known=("price",),
        steps=2,
        batch_size=4,
        horizon=2,
    )
    with monkeypatch.context() as patch:
        patch.setattr(provider, "forward", inspect)
        path = adapt.finetune_chronos(data, tmp_path / "fit", **options)
    assert updates == [4, 4]
    before, after = _weights(checkpoint), _weights(path)
    assert any(not _TORCH.equal(v, after[k]) for k, v in before.items())
    plan = panel.prepare(data, known=("price",))
    history, future = plan.window(_ORIGIN, 2)
    forecast = chronos.chronos_model(path, covariates=True)
    assert len(forecast(history, future, freq="D")) == 6
    with pytest.raises(ValueError, match="known_at"):
        adapt.finetuned_chronos_model(checkpoint, covariates=True)(
            history, future, freq="D"
        )
    data["known_at"] = pd.Timestamp("2025-01-29")
    with pytest.raises(ValueError, match="No eligible"):
        adapt.finetune_chronos(data, tmp_path / "late", **options)
    assert not (tmp_path / "late").exists()
