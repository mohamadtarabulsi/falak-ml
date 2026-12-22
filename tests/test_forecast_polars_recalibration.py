# SPDX-License-Identifier: SUL-1.0
"""Cross-check signed intervals against hand-ranked held-out forecasts."""

import json

import numpy as np
import pytest

from falak_ml import forecast
from falak_ml.forecast import polars_archive

pl = pytest.importorskip("polars")

_KEYS = ["unique_id", "ds"]


def _rows(start=0, end=48, names="a"):
    return pl.DataFrame(
        [
            {
                "unique_id": name,
                "ds": t,
                "y": float(t % 5 + t // 3) * (20 if name == "c" else 1),
            }
            for name in names
            for t in range(start, end)
        ]
    )


@pytest.mark.parametrize("strategy", ["direct", "recursive", "stacked"])
def test_transfer_matches_frozen_predictor(strategy):
    """Forecast new IDs window by window, freezing scales at first issuance."""
    config = dict(
        freq=1, horizon=2, scale=True, freeze_scale=True, strategy=strategy
    )
    source = forecast.calibrate_polars(_rows(), windows=4, level=0.6, **config)
    before = source.predict()
    target = source.transfer(_rows(10, 56, "bc").lazy())
    reference = forecast.fit_polars(_rows(), **config).transfer(
        _rows(10, 48, "bc")
    )
    for start in range(48, 56, 2):
        observations = _rows(start, start + 2, "bc")
        expected = reference.predict().join(observations, on=_KEYS).sort(_KEYS)
        errors = target.errors.filter(origin=start).sort(_KEYS)
        np.testing.assert_allclose(
            errors["signed_error"],
            expected["y"] - expected["prediction"],
            atol=1e-10,
        )
        reference.update(observations)
    predicted = target.predict()
    np.testing.assert_allclose(
        predicted["prediction"], reference.predict()["prediction"], atol=1e-10
    )
    for row in predicted.iter_rows(named=True):
        scores = target.errors.filter(
            unique_id=row["unique_id"], horizon=row["horizon"]
        )["signed_error"]
        assert len(scores) == row["n_calibration"] == 4
        assert row["lower"] == pytest.approx(row["prediction"] + scores.min())
        assert row["upper"] == pytest.approx(row["prediction"] + scores.max())
    wider = target.predict(level=0.61)
    assert wider["lower"].null_count() == wider["upper"].null_count() == 4
    assert not source.asymmetric and before.equals(source.predict())


def test_release_aware_cv():
    """Use only scores published strictly before each forecast."""
    data = _rows().with_columns(
        available_at=pl.when(pl.col("ds") == 42)
        .then(46)
        .when(pl.col("ds") == 47)
        .then(48)
        .otherwise(pl.col("ds"))
    )
    config = dict(
        horizon=2,
        freq=1,
        windows=12,
        level=0.6,
        calibration_window=9,
        lags=[8],
        asymmetric=True,
    )
    model = forecast.calibrate_polars(data, **config)
    run = forecast.polars_run(data, **config)
    cv = forecast.polars_cv(data, **config)
    assert cv.select(run.backtest.columns).equals(run.backtest)
    assert model.predict().select(run.future.columns).equals(run.future)
    for row in cv.iter_rows(named=True):
        prior = (
            cv.filter(
                pl.col("available_at") < row["origin"],
                horizon=row["horizon"],
            )
            .sort("available_at", "origin")
            .tail(9)
        )
        errors = sorted(prior["y"] - prior["prediction"])
        assert row["n_calibration"] == len(errors)
        rank = (len(errors) + 1) // 5
        if rank:
            assert row["lower"] == pytest.approx(
                row["prediction"] + errors[rank - 1]
            )
            assert row["upper"] == pytest.approx(
                row["prediction"] + errors[-rank]
            )
        else:
            assert row["lower"] is row["upper"] is None


def test_same_side_bounds():
    """A known level shift need not leave the point inside the interval."""
    model = forecast.calibrate_polars(
        _rows().with_columns(y=pl.lit(0.0)),
        windows=4,
        freq=1,
        horizon=2,
        level=0.6,
    )
    history = _rows(10, 56, "b").with_columns(y=pl.lit(10.0))
    signed = model.transfer(history).predict()
    centered = model.transfer(history, asymmetric=False).predict()
    assert signed["prediction"].to_list() == [0.0, 0.0]
    assert (
        signed["lower"].to_list() == signed["upper"].to_list() == [10.0, 10.0]
    )
    assert centered["lower"].to_list() == [-10.0, -10.0]
    assert centered["upper"].to_list() == [10.0, 10.0]


def test_reload_partial_update_and_reject_tampering(tmp_path):
    """Keep local errors and reserved IDs across updates and reloads."""
    source = forecast.calibrate_polars(_rows(), windows=4, freq=1, horizon=2)
    local = source.transfer(_rows(10, 56, "bc"))
    before = local.errors
    local.update(_rows(56, 58, "b"))
    path = tmp_path / "model.falak"
    local.save(path)
    restored = forecast.CalibratedPolars.load(path)
    assert restored.asymmetric and restored.errors.equals(before)
    assert restored.predict(level=0.6).equals(local.predict(level=0.6))
    for name in "abc":
        with pytest.raises(ValueError, match="new series IDs"):
            restored.transfer(_rows(20, 66, name))
    raw, payload = polars_archive.read(path)
    for value in ("bad", 1e12):
        data = json.loads(raw)
        data["calibration"]["errors"]["signed_error"][0] = value
        polars_archive.write(path, json.dumps(data).encode("ascii"), payload)
        with pytest.raises(ValueError, match="Invalid calibrated Polars"):
            forecast.CalibratedPolars.load(path)


def test_reject_invalid_transfer():
    """Enforce forward time, complete histories and disjoint windows."""
    source = forecast.calibrate_polars(_rows(), windows=4, freq=1, horizon=2)
    history = _rows(10, 56, "b")
    for invalid in (
        dict(windows=1),
        dict(windows=True),
        dict(windows=50),
        dict(step=1),
        dict(asymmetric="yes"),
    ):
        with pytest.raises(ValueError):
            source.transfer(history, **invalid)
    with pytest.raises(ValueError):
        source.transfer(history.head(-1))
    with pytest.raises(ValueError):
        source.transfer(history.with_columns(y=pl.lit(None, pl.Float64)))
    with pytest.raises(ValueError, match="asymmetric"):
        forecast.polars_cv(
            _rows(), windows=4, horizon=2, freq=1, asymmetric=True
        )
    with pytest.raises(ValueError, match="asymmetric"):
        forecast.calibrate_polars(
            _rows(), windows=4, horizon=2, freq=1, asymmetric=1
        )


def test_transfer_known_features():
    """Reject future plans that were unavailable at local calibration."""

    def features(frame):
        return frame.with_columns(
            promo=pl.col("ds") % 4, known_at=pl.col("ds") - 4
        )

    model = forecast.calibrate_polars(
        features(_rows()), freq=1, horizon=2, windows=4, known=["promo"]
    )
    good = features(_rows(10, 56, "b"))
    future = features(_rows(56, 58, "b")).drop("y")
    assert (
        model.transfer(good).predict(future, level=0.6)["lower"].null_count()
        == 0
    )
    late = good.with_columns(
        known_at=pl.when(pl.col("ds") == 49)
        .then(48)
        .otherwise(pl.col("known_at"))
    )
    with pytest.raises(ValueError, match="known_at"):
        model.transfer(late)
