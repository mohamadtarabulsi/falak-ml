# SPDX-License-Identifier: SUL-1.0
"""Check fixed per-series scale through validation and deployment."""

import json

import numpy as np
import pytest
from sklearn.dummy import DummyRegressor

from falak_ml.forecast import polars_archive
from falak_ml.forecast.polars_cv import polars_cv
from falak_ml.forecast.polars_persistence import load_polars
from falak_ml.forecast.polars_run import fit_polars, polars_run

pl = pytest.importorskip("polars")


def _data(start, stop, offset=0, name="A"):
    return pl.DataFrame(
        {
            "unique_id": [name] * (stop - start),
            "ds": range(start, stop),
            "y": range(start + offset, stop + offset),
        }
    )


def _fixed(value=0.0):
    return {"constant": DummyRegressor(strategy="constant", constant=value)}


@pytest.mark.parametrize(
    "scale, center, spread",
    [
        (True, 4.5, np.sqrt(8.25)),
        ("standard", 4.5, np.sqrt(8.25)),
        ("robust", 4.5, 4.5),
        ("minmax", 0.0, 9.0),
        ("mean_abs", 0.0, 4.5),
    ],
)
def test_scale_at_fit(scale, center, spread):
    """Apply the original center and spread when new values shift sharply."""
    fitted = fit_polars(
        _data(0, 10),
        _fixed(1),
        freq=1,
        horizon=1,
        lags=(1,),
        scale=scale,
        freeze_scale=True,
    )
    stats = fitted.frozen_scale
    assert stats.row(0)[1:] == pytest.approx((center, spread))
    assert fitted.predict()["prediction"][0] == pytest.approx(center + spread)
    stats[0, "center"] = 900.0
    fitted.update(_data(10, 11, offset=500))
    assert fitted.predict()["prediction"][0] == pytest.approx(center + spread)


def test_refit_is_only_reset():
    """The label released at origin 10 must wait until the next fit at 12."""
    data = _data(0, 14).with_columns(
        available_at=pl.when(pl.col("ds") == 9).then(10).otherwise(pl.col("ds"))
    )
    options = dict(
        models=_fixed(),
        horizon=1,
        freq=1,
        windows=4,
        lags=(2,),
        refit=2,
        scale=True,
    )
    expected = [4, 4, 5.5, 5.5]
    result = polars_run(data, freeze_scale=True, **options)
    assert result.backtest["prediction"].to_list() == expected
    assert result.future["prediction"].to_list() == [6.5]
    assert result.fitted.frozen_scale["center"].to_list() == [6.5]
    frozen = polars_cv(data, freeze_scale=True, **options)
    assert frozen["prediction"].to_list() == expected
    adaptive = polars_cv(data, **options)
    assert adaptive["prediction"].to_list() == [4, 5, 5.5, 6]


def test_differences_use_new_anchor():
    """Hold the training increment fixed and invert from the latest value."""
    fitted = fit_polars(
        _data(0, 10),
        _fixed(),
        horizon=3,
        freq=1,
        lags=(1,),
        scale="robust",
        differences=1,
        freeze_scale=True,
    )
    assert fitted.frozen_scale.rows() == [("A", 1.0, 1.0)]
    fitted.update(_data(10, 11, offset=200))
    assert fitted.predict()["prediction"].to_list() == [211, 212, 213]


@pytest.mark.parametrize("strategy", ["recursive", "stacked", "direct"])
def test_manual_scale_and_archive_replay(tmp_path, strategy):
    """Match hand-scaled lags even after every training row has expired."""
    training = _data(0, 20)
    shifted = _data(20, 34, offset=30)
    options = dict(
        freq=1, horizon=3, max_history=12, lags=(1, 3), strategy=strategy
    )
    actual = fit_polars(training, freeze_scale=True, scale="minmax", **options)
    assert actual.frozen_scale.rows() == [("A", 8.0, 11.0)]
    scaled = (pl.col("y") - 8.0) / 11.0
    reference = fit_polars(training.with_columns(y=scaled), **options)
    expected = reference.update(shifted.with_columns(y=scaled)).predict()
    actual.update(shifted)
    np.testing.assert_allclose(
        actual.predict()["prediction"], expected["prediction"] * 11 + 8
    )
    path = tmp_path / "weights.falak"
    actual.save(path)
    loaded = load_polars(path)
    resumed = fit_polars(
        training, freeze_scale=True, scale="minmax", **options
    ).resume(actual.checkpoint())
    for current in (loaded, resumed):
        assert current.frozen_scale.equals(actual.frozen_scale)
        np.testing.assert_allclose(
            current.predict()["prediction"], actual.predict()["prediction"]
        )
    more = _data(34, 37, offset=100)
    np.testing.assert_allclose(
        loaded.update(more).predict()["prediction"],
        actual.update(more).predict()["prediction"],
    )


def test_subset_and_transfer(tmp_path):
    """Subset by ID and initialize once for new series without old scales."""
    training = pl.concat([_data(2, 14, 100, "B"), _data(0, 14)])
    fitted = fit_polars(
        training,
        horizon=2,
        freq=1,
        lags=(1,),
        scale=True,
        freeze_scale=True,
    )
    selected = fitted.subset(["B"])
    assert selected.frozen_scale["center"].to_list() == [107.5]
    selected.update(_data(14, 16, 50, "B"))
    assert selected.frozen_scale["center"].to_list() == [107.5]
    transferred = selected.transfer(_data(0, 16, 1000, "C"))
    assert transferred.frozen_scale["center"].to_list() == [1007.5]
    transferred.update(_data(16, 18, 70, "C"))
    path = tmp_path / "transfer.falak"
    transferred.save(path)
    restored = load_polars(path)
    assert restored.frozen_scale["unique_id"].to_list() == ["C"]
    assert restored.frozen_scale["center"].to_list() == [1007.5]
    np.testing.assert_allclose(
        transferred.predict()["prediction"], restored.predict()["prediction"]
    )
    assert fitted.frozen_scale["center"].to_list() == [6.5, 107.5]


def test_adaptive_archives_unchanged(tmp_path):
    """Adaptive models retain the existing archive schema."""
    path = tmp_path / "old.falak"
    fitted = fit_polars(_data(0, 14), horizon=1, freq=1, scale=True)
    fitted.save(path)
    block, _ = polars_archive.read(path)
    metadata = json.loads(block)
    assert metadata["kind"] == "polars-v1"
    assert "scales" not in metadata
    assert load_polars(path).frozen_scale is None


@pytest.mark.parametrize(
    "field, value",
    [
        ("unique_id", ["unknown"]),
        ("spread", [0.0]),
        ("spread", [-1.0]),
        ("center", [True]),
        ("center", [1.0, 2.0]),
        ("extra", [1.0]),
        ("scale", False),
    ],
)
def test_reject_malformed_scales(tmp_path, field, value):
    """Reject forged statistics even with a recomputed file checksum."""
    path = tmp_path / "invalid.falak"
    fit_polars(
        _data(0, 14), horizon=1, freq=1, scale=True, freeze_scale=True
    ).save(path)
    block, payload = polars_archive.read(path)
    metadata = json.loads(block)
    if field == "scale":
        metadata["plan"]["targets"][field] = value
    else:
        metadata["scales"][field] = value
    polars_archive.write(path, json.dumps(metadata).encode("ascii"), payload)
    with pytest.raises(ValueError, match="archive"):
        load_polars(path)


@pytest.mark.parametrize(
    "freeze, scale", [(True, False), (1, True), ("no", True)]
)
def test_validate_flags(freeze, scale):
    """Require an explicit transform and a boolean control."""
    with pytest.raises(ValueError, match="freeze_scale"):
        fit_polars(
            _data(0, 14),
            horizon=1,
            freq=1,
            scale=scale,
            freeze_scale=freeze,
        )
