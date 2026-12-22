# SPDX-License-Identifier: SUL-1.0
"""Checks held-out selection against shorter fits on real Chronos networks."""

import importlib
import json
import pathlib

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast import _checkpoint_data
from falak_ml.forecast import adapt
from falak_ml.forecast import chronos
from tests import test_forecast_chronos_networks as cases

pytest.importorskip("chronos")
_TORCH = importlib.import_module("torch")
_WEIGHTS = importlib.import_module("safetensors.torch")


def _source(path: pathlib.Path, family: str) -> pathlib.Path:
    """Saves a deterministic network in the provider's checkpoint format."""
    with _TORCH.random.fork_rng(devices=[]):
        _TORCH.manual_seed(21)
        cases.tiny_network(family).save_pretrained(path)
    return path


@pytest.mark.parametrize("family", ["2", "3", "t5", "bolt"])
@pytest.mark.parametrize("rank", [None, 2])
def test_selection(
    tmp_path: pathlib.Path, family: str, rank: int | None
) -> None:
    """Validation never becomes training data, even during grouped LoRA."""
    source = _source(tmp_path / "base", family)
    history, future = cases.example_panel()
    origin = future.ds.min()
    data = pd.concat([history, future.assign(y=-1)])
    options = dict(
        checkpoint=source,
        freq="MS",
        horizon=3,
        lora_rank=rank,
        learning_rate=0.01,
        batch_size=5 if family in ("2", "3") else 1,
    )
    if family in ("2", "3"):
        options.update(cross_learning=True, known=("price",))
        data["known_at"] = history.ds.min()
    fitted = adapt.finetune_chronos(
        data,
        tmp_path / "fit",
        origin=origin,
        steps=5,
        validation_windows=2,
        patience=1,
        min_delta=1e6,
        **options,
    )
    manifest = json.loads(
        (fitted / "falak_fit.json").read_text(encoding="utf-8")
    )
    selected = manifest["validation"]
    assert selected["origins"] == [
        "2022-10-01T00:00:00",
        "2023-01-01T00:00:00",
    ]
    assert len(selected["losses"]) == 2
    assert np.isfinite(selected["losses"]).all()
    assert selected["best_step"] == int(np.argmin(selected["losses"]))
    if selected["best_step"] == 1:
        expected = adapt.finetune_chronos(
            data,
            tmp_path / "prefix",
            origin=pd.Timestamp(selected["origins"][0]),
            steps=1,
            **options,
        )
    else:
        expected = source
    weights = _WEIGHTS.load_file(fitted / "model.safetensors")
    for key, tensor in _WEIGHTS.load_file(
        expected / "model.safetensors"
    ).items():
        _TORCH.testing.assert_close(weights[key], tensor, rtol=0, atol=0)


@pytest.mark.parametrize("gaps", [(), (3, 15, 16)])
@pytest.mark.parametrize("shared", [False, True])
def test_chronos_three_scores_its_forecast(
    tmp_path: pathlib.Path, shared: bool, gaps: tuple[int, ...]
) -> None:
    """The held-out loss describes the forecast, not the bare network."""
    source = _source(tmp_path / "base", "3")
    history, future = cases.example_panel()
    step = history.groupby("unique_id").cumcount()
    history["y"] = (step + 30 * np.sin(step * np.pi / 6)).mask(step.isin(gaps))
    data = pd.concat([history, future.assign(y=-1.0)])
    data["known_at"] = data["ds"].min()
    fitted = adapt.finetune_chronos(
        data if shared else data.drop(columns=["price", "known_at"]),
        tmp_path / "fit",
        checkpoint=source,
        freq="MS",
        horizon=3,
        origin=future["ds"].min(),
        known=("price",) if shared else (),
        cross_learning=shared,
        batch_size=4,
        steps=1,
        validation_windows=1,
    )
    record = json.loads((fitted / "falak_fit.json").read_text("utf-8"))
    grid = json.loads((source / "config.json").read_text("utf-8"))
    levels = np.array(grid["chronos_config"]["quantiles"])
    held = history.groupby("unique_id").tail(3)
    known = ("price",) if shared else ()
    plan = _checkpoint_data.prepare(data, freq="MS", known=known)
    context, ahead = plan.window(held["ds"].min(), 3)
    predict = chronos.chronos_quantiles(
        source,
        quantiles=levels.tolist(),
        covariates=shared,
        cross_learning=shared,
        batch_size=4,
    )
    rows = predict(context, ahead, freq="MS")
    forecast = rows["prediction"].to_numpy().reshape(2, 3, len(levels))
    past = history.drop(held.index)["y"].to_numpy().reshape(2, -1)[:, -24:]
    center, spread = np.nanmean(past, 1), np.nanstd(past, 1)
    actual = np.arcsinh(
        (held["y"].to_numpy().reshape(2, 3).T - center) / spread
    )
    guess = np.arcsinh((forecast.T - center) / spread)
    error = actual - guess
    loss = np.where(error > 0, levels[:, None, None], levels[:, None, None] - 1)
    expected = 2 * (error * loss).sum(0).mean()
    assert record["validation"]["losses"][0] == pytest.approx(
        expected, rel=1e-4
    )


def test_window_and_cutoff(tmp_path: pathlib.Path) -> None:
    """Checks the rolling API and rejects overlap with an earlier fit."""
    source = _source(tmp_path / "base", "bolt")
    history, future = cases.example_panel()
    forecast = adapt.finetuned_chronos_model(
        source, steps=2, validation_windows=1, patience=1
    )
    result = forecast(history, future, freq="MS")
    assert np.isfinite(result.prediction).all()
    fitted = adapt.finetune_chronos(
        history,
        tmp_path / "fit",
        checkpoint=source,
        horizon=3,
        freq="MS",
        steps=1,
    )
    with pytest.raises(ValueError, match="overlaps"):
        adapt.finetune_chronos(
            history,
            tmp_path / "bad",
            checkpoint=fitted,
            horizon=3,
            freq="MS",
            validation_windows=1,
        )
    with pytest.raises(ValueError, match="before validation"):
        adapt.finetune_chronos(
            history,
            tmp_path / "short",
            checkpoint=source,
            horizon=3,
            freq="MS",
            max_history=8,
            validation_windows=1,
        )
