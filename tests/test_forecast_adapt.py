# SPDX-License-Identifier: SUL-1.0
"""Checks fine-tuning boundaries before any downloads or model imports."""

import pathlib
from types import SimpleNamespace

import pandas as pd
import pytest

from falak_ml.forecast import _chronos_source, adapt


def _data() -> pd.DataFrame:
    return pd.DataFrame(
        {"ds": pd.date_range("2025-01-01", periods=6), "y": range(6)}
    )


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        (
            {"checkpoint": "amazon/chronos-bolt-tiny", "covariates": True},
            "Chronos-2",
        ),
        (
            {"checkpoint": "amazon/chronos-bolt-tiny", "cross_learning": True},
            "Chronos-2",
        ),
        ({"cross_learning": 1}, "cross_learning"),
        ({"steps": False}, "steps"),
        ({"batch_size": 0}, "batch_size"),
        ({"learning_rate": -1}, "learning_rate"),
        ({"learning_rate": True}, "learning_rate"),
        ({"learning_rate": float("inf")}, "learning_rate"),
        ({"seed": 2**32}, "seed"),
        ({"device": "tpu"}, "device"),
        ({"covariates": 1}, "covariates"),
    ],
)
def test_rejects_settings(settings, message) -> None:
    with pytest.raises(ValueError, match=message):
        adapt.finetuned_chronos_model(**settings)


@pytest.mark.parametrize("setting", ["covariates", "cross_learning"])
def test_every_joint_checkpoint_accepts_features(setting) -> None:
    """The rule follows the family, whatever size the ID names."""
    for checkpoint in _chronos_source.REVISIONS:
        options = {"checkpoint": checkpoint, setting: True}
        if "/chronos-t5" in checkpoint or "/chronos-bolt" in checkpoint:
            with pytest.raises(ValueError, match="Chronos-2 or Chronos-3"):
                adapt.finetuned_chronos_model(**options)
        else:
            assert callable(adapt.finetuned_chronos_model(**options))


def test_short_history_and_output(tmp_path: pathlib.Path) -> None:
    with pytest.raises(FileExistsError, match="new checkpoint"):
        adapt.finetune_chronos(_data(), tmp_path, horizon=2)
    with pytest.raises(ValueError, match="at least twice"):
        adapt.finetune_chronos(_data(), tmp_path / "fit", horizon=4)


def test_covariate_guards(tmp_path: pathlib.Path) -> None:
    data = _data()
    data["price"] = data["y"] + 1
    data["known_at"] = pd.Timestamp("2025-01-04")
    with pytest.raises(ValueError, match="known_at"):
        adapt.finetune_chronos(
            data,
            tmp_path / "fit",
            origin=pd.Timestamp("2025-01-04"),
            horizon=1,
            known=("price",),
        )
    with pytest.raises(ValueError, match="Expected known"):
        adapt.finetuned_chronos_model(covariates=True)(
            _data().assign(unique_id="1"),
            pd.DataFrame(
                {"unique_id": ["1"], "ds": [pd.Timestamp("2025-01-07")]}
            ),
            freq="D",
        )


def test_missing_device(monkeypatch, tmp_path: pathlib.Path) -> None:
    torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False))
    monkeypatch.setattr(_chronos_source, "dependencies", lambda: (None, torch))
    with pytest.raises(ValueError, match="CUDA is unavailable"):
        adapt.finetune_chronos(
            _data(), tmp_path / "fit", horizon=1, device="cuda"
        )


def test_cross_learning_group_size(tmp_path: pathlib.Path) -> None:
    """Reject a partial attention group before resolving any weights."""
    data = _data()
    options = dict(horizon=2, cross_learning=True, origin=data.ds.iloc[-2])
    with pytest.raises(ValueError, match="at least two series"):
        adapt.finetune_chronos(data, tmp_path / "fit", **options)
    paired = pd.concat([data.assign(unique_id=key) for key in ("a", "b")])
    paired = paired.assign(price=1.0, known_at=data.ds.min())
    with pytest.raises(ValueError, match="batch_size >= 4"):
        adapt.finetune_chronos(
            paired, tmp_path / "fit", known=("price",), batch_size=3, **options
        )
    paired.loc[paired.unique_id == "a", "known_at"] = data.ds.iloc[-3]
    with pytest.raises(ValueError, match="No eligible"):
        adapt.finetune_chronos(
            paired, tmp_path / "fit", known=("price",), batch_size=4, **options
        )
