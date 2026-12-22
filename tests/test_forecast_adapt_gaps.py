# SPDX-License-Identifier: SUL-1.0
"""Fine-tunes Chronos on late starts, blank targets and filled targets."""

import importlib
import pathlib
from unittest import mock

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast import _adapt_targets
from falak_ml.forecast import _observed
from falak_ml.forecast import _shared
from falak_ml.forecast import adapt
from falak_ml.forecast import chronos
from falak_ml.forecast import panel
from tests import test_forecast_chronos_networks as cases

_PROVIDER = pytest.importorskip("chronos")
_TORCH = importlib.import_module("torch")
_WEIGHTS = importlib.import_module("safetensors.torch")


def _panel() -> pd.DataFrame:
    """One complete series, one with a gap and one that starts late."""
    dates = pd.date_range("2024-01-01", periods=30)
    parts = [
        pd.DataFrame({"unique_id": name, "ds": dates, "y": level})
        for name, level in (("full", 5.0), ("gaps", 50.0), ("late", 500.0))
    ]
    for part in parts:
        part["y"] += np.sin(np.arange(30))
    parts[1].loc[20, "y"] = np.nan
    parts[1] = parts[1].drop(index=12)
    parts[2] = parts[2].iloc[18:]
    return pd.concat(parts, ignore_index=True)


def _checkpoint(folder: pathlib.Path, family: str) -> pathlib.Path:
    with _TORCH.random.fork_rng(devices=[]):
        _TORCH.manual_seed(21)
        cases.tiny_network(family).save_pretrained(folder / family)
    return folder / family


def _weights(folder: pathlib.Path) -> dict:
    return _WEIGHTS.load_file(folder / "model.safetensors")


def test_training_cuts() -> None:
    """Needs two periods since the first target and one observed label."""
    gap = np.nan
    targets = np.array(
        [[1, 2, 3, gap, gap, 6, 7.0], [gap, gap, 3, 4, 5, 6, 7.0]]
    )
    usable = _adapt_targets.training_cuts(targets, 2, None, False)
    np.testing.assert_array_equal(
        usable, [[0, 0, 1, 0, 1, 1], [0, 0, 0, 0, 1, 1]]
    )
    joint = _adapt_targets.training_cuts(targets, 2, None, True)
    np.testing.assert_array_equal(joint, [[0, 0, 1, 0, 1, 1]])


@pytest.mark.parametrize("family", ["t5", "bolt", "2", "3"])
def test_filled_targets(tmp_path, family) -> None:
    """A replacement has no effect, however far it is from the truth."""
    source = _checkpoint(tmp_path, family)
    data = _panel().query("unique_id != 'late'").dropna()
    dense = data.pivot(index="ds", columns="unique_id", values="y")
    dense.index = dense.index.rename("ds")
    dense = dense.reindex(pd.date_range("2024-01-01", periods=30, name="ds"))
    filled = dense.isna().melt(ignore_index=False)["value"]
    model = adapt.finetuned_chronos_model(
        source, steps=2, batch_size=4, learning_rate=0.01
    )
    results = []
    for value in (0.0, 1e6):
        rows = dense.fillna(value).melt(ignore_index=False, value_name="y")
        plan = panel.prepare(rows.reset_index())
        history, future = plan.window(plan.next_date, 3)
        history.attrs["forecast_filled"] = _shared.Shared(filled)
        results.append(model(history, future, freq="D"))
    pd.testing.assert_frame_equal(results[0], results[1])


@pytest.fixture(name="batches")
def _batches(monkeypatch) -> list:
    """Collects the contexts and labels that reach a Chronos-2 network."""
    seen = []
    forward = _PROVIDER.Chronos2Model.forward

    def spy(model, **kwargs):
        seen.append((kwargs["context"], kwargs["future_target"]))
        return forward(model, **kwargs)

    monkeypatch.setattr(_PROVIDER.Chronos2Model, "forward", spy)
    return seen


@pytest.mark.parametrize("options", [{}, {"lora_rank": 1}])
def test_raw_gaps(tmp_path, batches, options) -> None:
    """The provider and our sampler both read gaps as missing values."""
    path = adapt.finetune_chronos(
        _panel(),
        tmp_path / "fit",
        checkpoint=_checkpoint(tmp_path, "2"),
        horizon=3,
        steps=6,
        batch_size=8,
        learning_rate=0.01,
        **options,
    )
    assert all(_TORCH.isfinite(v).all() for v in _weights(path).values())
    known = _panel()["y"].dropna().to_numpy(dtype=np.float32)
    levels = set()
    for context, labels in batches:
        assert labels.isfinite().any(dim=1).all()
        assert np.isin(context[context.isfinite()].numpy(), known).all()
        levels |= {int(np.log10(row.nanmean().item())) for row in context}
    assert levels == {0, 1, 2}


@pytest.mark.parametrize("name", ["full", "late"])
def test_backfill(tmp_path, monkeypatch, name) -> None:
    """Keeps Amazon's trainer if only unusable first windows lack labels."""
    trainer = mock.Mock(wraps=_adapt_targets.provider_fit)
    monkeypatch.setattr(_adapt_targets, "provider_fit", trainer)
    data = _panel().query("unique_id in ('full', @name)")
    own = data.unique_id == name
    released = data.ds + pd.Timedelta(23, "h")
    third = data.ds[own].min() + pd.Timedelta(49, "h")
    late = released.mask(own, released.clip(lower=third))
    weights = []
    for i, stamps in enumerate((released, late)):
        path = adapt.finetune_chronos(
            data.assign(available_at=stamps),
            tmp_path / str(i),
            checkpoint=_checkpoint(tmp_path, "2"),
            horizon=3,
            steps=2,
            learning_rate=0.01,
        )
        weights.append(_weights(path))
    assert trainer.call_count == 2
    for key, value in weights[0].items():
        assert _TORCH.equal(value, weights[1][key])


def test_joint_late_start(tmp_path, batches) -> None:
    """A series adds no loss at an origin before its first observation."""
    adapt.finetune_chronos(
        _panel(),
        tmp_path / "fit",
        checkpoint=_checkpoint(tmp_path, "2"),
        horizon=3,
        steps=6,
        batch_size=6,
        cross_learning=True,
    )
    empty = _TORCH.cat([context.isnan().all(dim=1) for context, _ in batches])
    unscored = _TORCH.cat([labels.isnan().all(dim=1) for _, labels in batches])
    assert 0 < empty.sum() < len(empty) / 3
    assert _TORCH.equal(empty, unscored)


def test_joint_without_history(tmp_path) -> None:
    """Refuses to share context with a series that has no history yet."""
    with pytest.raises(ValueError, match="before the origin. Remove late"):
        adapt.finetune_chronos(
            _panel(),
            tmp_path / "fit",
            checkpoint=tmp_path,
            horizon=3,
            origin=pd.Timestamp("2024-01-19"),
            batch_size=6,
            cross_learning=True,
        )


def test_validation_and_warning(tmp_path) -> None:
    """Leaves a new series out of training and still scores the others."""
    source = _checkpoint(tmp_path, "bolt")
    data = _panel()
    late = data.unique_id == "late"
    data = data[~late | (data.ds >= "2024-01-27")]
    with pytest.warns(
        UserWarning, match="history before the held-out .*: late"
    ):
        path = adapt.finetune_chronos(
            data,
            tmp_path / "fit",
            checkpoint=source,
            horizon=3,
            steps=2,
            validation_windows=2,
        )
    forecast = chronos.chronos_model(path)
    plan = panel.prepare(data[data.unique_id == "full"])
    window = plan.window(plan.next_date, 3)
    assert np.isfinite(forecast(*window, freq="D").prediction).all()


def test_inputs_without_a_plan_are_left_out(tmp_path: pathlib.Path) -> None:
    """A fit learns from known inputs only, so its forecast reads no others."""
    data = _panel().dropna()
    data = data[data["unique_id"] == "full"].reset_index(drop=True)
    data["price"] = np.arange(30.0)
    data["visits"] = np.arange(30.0) % 4
    data["known_at"] = pd.Timestamp("2023-12-01")
    model = adapt.finetuned_chronos_model(
        _checkpoint(tmp_path, "3"), steps=1, covariates=True
    )
    forecasts = []
    for past in ((), ("visits",)):
        plan = _observed.prepare(data, "D", ("price",), past, (), ())
        window = plan.window(data["ds"].iloc[27], 3, include_releases=True)
        if past:
            with pytest.warns(UserWarning, match="not read them: visits"):
                forecasts.append(model(*window, freq="D"))
        else:
            forecasts.append(model(*window, freq="D"))
    pd.testing.assert_frame_equal(forecasts[0], forecasts[1])
