# SPDX-License-Identifier: SUL-1.0
"""Checks TiRex 2 covariate training with real network gradients."""

import dataclasses
import importlib
import json
import pathlib

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast import _refine_heads
from falak_ml.forecast import panel
from falak_ml.forecast import refine

_HELPERS = importlib.import_module("tests.test_forecast_refine")
_ORIGIN = pd.Timestamp("2025-01-25")
_KNOWN = ("price", "promotion")


def _data() -> pd.DataFrame:
    data = getattr(_HELPERS, "_data")()
    data["price"] = np.arange(len(data))
    data["promotion"] = np.cos(data.price / 7)
    data["known_at"] = data.ds - pd.Timedelta(5, "D")
    return data


@pytest.mark.parametrize("joint", [False, True])
def test_tirex2_fit(tmp_path: pathlib.Path, monkeypatch, joint: bool) -> None:
    """Every channel follows one date slice, also at masked internal origins."""
    source = getattr(_HELPERS, "_source")("tirex2", tmp_path)
    data = _data()
    # Only the final historical cut can use prices announced on January 19.
    # The first forecast target is January 19, the scored origin January 20.
    data.loc[data.ds.dt.day == 1, "known_at"] = pd.Timestamp("2025-01-19")
    options = dict(
        origin=_ORIGIN,
        horizon=4,
        steps=2,
        batch_size=3,
        context_length=12,
        known=_KNOWN,
        joint=joint,
    )
    load = _refine_heads.load
    samples = []

    def checked_load(*args, **kwargs):
        head = load(*args, **kwargs)

        def loss(x, y, features):
            price = features[..., 0, :].numpy()
            target = np.concatenate((x.numpy(), y.numpy()), axis=-1)
            assert price.shape == ((3, 2, 17) if joint else (3, 17))
            assert (price[..., 0] // 2 == 6).all()
            np.testing.assert_allclose(target, np.sin(price / 10), atol=1e-6)
            np.testing.assert_allclose(
                features[..., 1, :].numpy(), np.cos(price / 7), atol=1e-6
            )
            samples.append(price)
            return head.loss(x, y, features)

        return dataclasses.replace(head, loss=loss)

    with monkeypatch.context() as patch:
        patch.setattr(_refine_heads, "load", checked_load)
        fit = refine.finetune_tirex2(
            data, tmp_path / "fit", checkpoint=source, **options
        )
    assert len(samples) == 2
    path = fit / "falak_fit.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    assert record["known"] == list(_KNOWN)
    assert np.isfinite(record["losses"]).all()
    predict = refine.finetuned_model(fit)
    history, future = panel.prepare(data, known=_KNOWN).window(_ORIGIN, 4)
    result = predict(history, future, freq="D")
    changed = predict(history, future.assign(price=-25), freq="D")
    assert not result.prediction.equals(changed.prediction)
    with pytest.raises(ValueError, match="same known"):
        predict(history, future.drop(columns="price"), freq="D")
    options["known"] = tuple(reversed(_KNOWN))
    with pytest.raises(ValueError, match="same known"):
        refine.finetune_tirex2(
            data, tmp_path / "again", checkpoint=fit, **options
        )
    record["known"] = ["price", "price"]
    path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid known"):
        refine.finetuned_model(fit)


def test_feature_failures(tmp_path: pathlib.Path) -> None:
    """Rejects unavailable, overflowing or unsupported covariates."""
    data = _data()
    path = tmp_path / "fit"
    options = dict(known=_KNOWN, origin=_ORIGIN, horizon=4)
    with pytest.raises(ValueError, match="Only TiRex 2"):
        refine.finetune_toto1(data, path, **options)
    late = data.assign(known_at=pd.Timestamp("2025-01-24"))
    with pytest.raises(ValueError, match="No eligible"):
        refine.finetune_tirex2(late, path, **options)
    source = getattr(_HELPERS, "_source")("tirex2", tmp_path)
    with pytest.raises(ValueError, match="float32"):
        refine.finetune_tirex2(
            data.assign(price=1e50), path, checkpoint=source, **options
        )
    assert not path.exists()
