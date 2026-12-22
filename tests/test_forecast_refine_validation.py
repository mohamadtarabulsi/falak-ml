# SPDX-License-Identifier: SUL-1.0
"""Exercises checkpoint selection on disjoint, released forecast windows."""

import importlib
import json
import pathlib

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast import _checkpoint_validation
from falak_ml.forecast import refine
from tests import test_forecast_refine as fixtures

FAMILIES = (
    "patchtstfm",
    "timesfm",
    "t0",
    "toto1",
    "tirex2",
    "tirex",
    "timesfm3",
    "toto",
)


def tiny_checkpoint(family: str, folder: pathlib.Path) -> tuple[dict, dict]:
    """Saves a small network and returns its options and its weights."""
    tensors = pytest.importorskip("safetensors.torch")
    if family == "tirex":
        helper = importlib.import_module("tests.test_forecast_tirex")
        network, options, _, _ = getattr(helper, "_original")(folder)
        return options, network.state_dict()
    options = {}
    if family == "timesfm3":
        helper = importlib.import_module("tests.test_forecast_timesfm3")
        source = getattr(helper, "_checkpoint").__wrapped__(folder)
        options["acknowledge_license"] = True
    elif family == "toto":
        pytest.importorskip("toto2")
        helper = importlib.import_module("tests.test_forecast_toto_network")
        getattr(helper, "_network").__wrapped__(folder)
        source = folder
    else:
        source = getattr(fixtures, "_source")(family, folder)
    options["checkpoint"] = source
    return options, tensors.load_file(source / "model.safetensors")


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("rank", [None, 1])
def test_select_held_out(
    tmp_path: pathlib.Path, family: str, rank: int | None
) -> None:
    """Matches the original weights or a fit that never saw holdout labels."""
    torch = pytest.importorskip("torch")
    tensors = pytest.importorskip("safetensors.torch")
    options, original = tiny_checkpoint(family, tmp_path)
    train = getattr(refine, f"finetune_{family}")
    data = getattr(fixtures, "_data")()
    options.update(
        horizon=4,
        context_length=8,
        batch_size=2,
        joint=family in ("toto", "toto1", "tirex2"),
        scope="full",
        lora_rank=rank,
    )
    origin = pd.Timestamp("2025-01-25")
    fit = train(
        data,
        tmp_path / "fit",
        **options,
        origin=origin,
        steps=4,
        validation_windows=2,
        patience=1,
        min_delta=1e6,
    )
    record = json.loads((fit / "falak_fit.json").read_text(encoding="utf-8"))
    selected = record["validation"]

    def days(*numbers: int) -> list[str]:
        return [f"2025-01-{day}T00:00:00" for day in numbers]

    assert selected["origins"] == days(15, 20)
    assert selected["label_starts"] == days(14, 19)
    assert selected["label_ends"] == days(18, 23)
    assert len(record["losses"]) == 1
    assert len(selected["losses"]) == 2
    assert np.isfinite(selected["losses"]).all()
    assert selected["steps"] == [0, 1]
    assert selected["best_step"] == np.argmin(selected["losses"])
    short = train(
        data,
        tmp_path / "short",
        **options,
        origin=pd.Timestamp("2025-01-15"),
        steps=1,
    )
    short_record = json.loads(
        (short / "falak_fit.json").read_text(encoding="utf-8")
    )
    np.testing.assert_allclose(record["losses"], short_record["losses"])
    selected_weights = tensors.load_file(fit / "weights/model.safetensors")
    trained = tensors.load_file(short / "weights/model.safetensors")
    if rank is not None:
        changed = {
            name
            for name, weight in trained.items()
            if not torch.equal(weight, original[name])
        }
        assert changed
        for name in changed:
            weight = trained[name]
            assert name.endswith(".weight") and weight.ndim == 2
            assert rank * sum(weight.shape) < weight.numel()
        assert short_record["trainable_parameters"] > 0
    expected = trained if selected["best_step"] else original
    for name, weight in selected_weights.items():
        torch.testing.assert_close(weight, expected[name])
    if family == "patchtstfm":
        with pytest.raises(ValueError, match="overlaps"):
            train(
                data,
                tmp_path / "invalid",
                checkpoint=fit,
                origin=origin,
                horizon=4,
                validation_windows=1,
            )


@pytest.mark.parametrize(
    "settings, message",
    [
        (dict(validation_windows=True), "validation_windows"),
        (dict(patience=1), "patience"),
        (dict(validation_windows=1, min_delta=-0.1), "min_delta"),
        (dict(validation_windows=4), "Insufficient eligible history"),
    ],
)
def test_invalid_selection(tmp_path, settings, message):
    """Rejects invalid settings before resolving external dependencies."""
    with pytest.raises(ValueError, match=message):
        refine.finetune_patchtstfm(
            getattr(fixtures, "_data")(),
            tmp_path / "invalid",
            origin=pd.Timestamp("2025-01-25"),
            horizon=4,
            **settings,
        )
    assert not (tmp_path / "invalid").exists()


def test_mask_and_nonfinite():
    """Honors per-series availability even when fitting independently."""
    dates = pd.date_range("2025", periods=23)
    history = pd.DataFrame({"ds": dates})
    future = pd.DataFrame({"ds": pd.date_range("2025-01-24", periods=5)})
    policy = _checkpoint_validation.settings(2, None, 0)
    eligible = np.ones((2, 19), dtype=bool)
    eligible[0, 18] = False
    eligible[1, 12] = False
    check = _checkpoint_validation.reserve(policy, history, future, eligible)
    assert check.cuts == (11, 17)
    # At least half of the series need targets around a held-out cut.
    lengths = np.ones((2, 19), dtype=int)
    lengths[:, 17] = 0
    lengths[1, 16] = 0
    check = _checkpoint_validation.reserve(
        policy, history, future, eligible, lengths=lengths
    )
    assert check.cuts == (11, 16)
    with pytest.raises(ValueError, match="Non-finite validation loss"):
        check.observe(float("nan"), [], 0)


def _selection(patience=None):
    policy = _checkpoint_validation.settings(1, patience, 0)
    return _checkpoint_validation.Selection(policy, (5,), [], [], [])


@pytest.mark.parametrize(
    "patience, total, expected",
    [
        (None, 4, [1, 2, 3, 4]),
        (None, 25, [3, 6, 9, 12, 15, 18, 21, 24, 25]),
        (None, 300, list(range(30, 301, 30))),
        (8, 30, sorted([8, *range(3, 31, 3)])),
        (4, 100, list(range(4, 101, 4))),
    ],
)
def test_interval(patience, total, expected) -> None:
    """Spreads ten checks over a fit and adds one where patience ends."""
    check = _selection(patience)
    steps = range(1, total + 1)
    assert [step for step in steps if check.due(step, total)] == expected


def test_patience_counts_updates() -> None:
    """Stops 15 updates after the last gain and restores the best weights."""
    torch = pytest.importorskip("torch")
    weight = torch.zeros(1)
    check = _selection(patience=15)
    losses = {0: 3.0, 10: 2.0, 20: 2.5}
    for step in range(100):
        weight.fill_(step)
        due = step == 0 or check.due(step, 100)
        if due and check.observe(losses.get(step, 2.0), [weight], step):
            break
    check.restore([weight])
    assert weight.item() == check.best_step == 10
    record = check.record()
    assert record["steps"] == [0, 10, 20, 25]
    assert record["losses"] == [3.0, 2.0, 2.5, 2.0]
