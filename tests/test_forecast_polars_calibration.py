# SPDX-License-Identifier: SUL-1.0
"""Time-safe intervals for reusable Polars models."""

import json

import numpy as np
import pytest

from falak_ml import forecast
from falak_ml.forecast import polars_archive

pl = pytest.importorskip("polars")


def _rows(start=0, end=56, names="ab"):
    return pl.DataFrame(
        [
            {
                "unique_id": name,
                "ds": tick,
                "y": (1.0 if name == "a" else 70.0)
                * (tick / 3 + tick % 5 + tick % 7),
            }
            for name in names
            for tick in range(start, end)
        ]
    )


@pytest.mark.parametrize("refit", [True, 2])
def test_reference_parity(refit):
    """Reproduce the rolling estimate and check each order statistic."""
    data = _rows()
    config = dict(
        horizon=[1, 3],
        freq=1,
        windows=6,
        refit=refit,
        level=0.6,
        calibration_window=4,
    )
    result = forecast.calibrate_polars(data.lazy(), **config)
    expected = forecast.polars_run(data, **config)
    actual = result.predict()
    assert actual.select(expected.future.columns).equals(expected.future)
    assert result.errors.height == 16
    for row in actual.iter_rows(named=True):
        history = expected.backtest.filter(
            unique_id=row["unique_id"], horizon=row["horizon"]
        ).tail(4)
        radius = sorted(abs(history["prediction"] - history["y"]))[2]
        assert row["lower"] == pytest.approx(row["prediction"] - radius)
        assert row["upper"] == pytest.approx(row["prediction"] + radius)
        assert row["n_calibration"] == 4


def test_frozen_forecast():
    """A single fit ends before the earliest window, including any gaps."""
    options = dict(horizon=2, freq=1, scale=True, freeze_scale=True)
    fitted = forecast.calibrate_polars(
        _rows(), windows=5, step=3, refit=False, **options
    )
    assert fitted.errors["origin"].unique().sort().to_list() == [
        42,
        45,
        48,
        51,
        54,
    ]
    reference = forecast.fit_polars(_rows(end=42), **options)
    reference.update(_rows(42))
    expected = reference.predict()
    np.testing.assert_allclose(
        fitted.predict()["prediction"], expected["prediction"]
    )
    changed = _rows().with_columns(y=pl.col("y") + (pl.col("ds") == 42) * 1000)
    # Change an early calibration label outside the final lag window.
    alternate = forecast.calibrate_polars(
        changed, windows=5, step=3, refit=False, **options
    )
    np.testing.assert_allclose(
        alternate.predict()["prediction"], expected["prediction"]
    )


def test_release_order_and_cutoff():
    """Rank recent errors by release, excluding labels published at issuance."""
    data = _rows(names="a").with_columns(
        available_at=pl.when(pl.col("ds") == 50)
        .then(55)
        .when(pl.col("ds") == 54)
        .then(56)
        .otherwise(pl.col("ds"))
    )
    fitted = forecast.calibrate_polars(
        data,
        horizon=2,
        freq=1,
        windows=5,
        calibration_window=1,
        lags=[8],
        level=0.5,
    )
    assert fitted.errors["ds"].to_list() == [50, 55]
    assert fitted.predict()["n_calibration"].to_list() == [1, 1]
    assert fitted.predict()["lower"].null_count() == 0
    assert fitted.predict(level=0.51)["lower"].null_count() == 2


def test_unavailable_tail(tmp_path):
    """Unreleased labels cannot appear in a saved calibration sample."""
    data = _rows().with_columns(
        available_at=pl.when(pl.col("ds") >= 50)
        .then(56)
        .otherwise(pl.col("ds"))
    )
    model = forecast.calibrate_polars(
        data, freq=1, horizon=2, windows=3, lags=[8], calibration_window=4
    )
    assert model.errors.is_empty()
    model.save(tmp_path / "missing.falak")
    result = model.load(tmp_path / "missing.falak").predict()
    assert result["n_calibration"].to_list() == [0] * 4
    assert result["lower"].null_count() == result["upper"].null_count() == 4


def test_update_reload(tmp_path):
    """Advancing one ID preserves fitted radii and independent origins."""
    model = forecast.calibrate_polars(
        _rows(),
        horizon=[1, 3],
        windows=4,
        freq=1,
        level=np.float32(0.8),
        strategy="recursive",
        differences=1,
        keep_last_n=12,
    )
    before = model.errors
    assert model.update(_rows(56, 58, "a")) is model
    forecasts = model.predict(horizon=[1, 2, 3, 6], ids=["a"])
    assert forecasts["n_calibration"].to_list() == [4, 0, 4, 0]
    assert forecasts["lower"].is_null().to_list() == [False, True] * 2
    assert forecasts["origin"].to_list() == [58] * 4
    assert model.predict(ids=["b"])["origin"].to_list() == [56] * 2
    path = tmp_path / "forecast.falak"
    model.save(path)
    restored = forecast.CalibratedPolars.load(path)
    assert before.equals(restored.errors)
    assert model.origins.equals(restored.origins)
    assert model.predict().equals(restored.predict())
    restored.update(_rows(56, 58, "b"))
    model.update(_rows(56, 58, "b"))
    assert restored.predict().equals(model.predict())


def test_datetime_and_known(tmp_path):
    """Subselect sparse future features on a saved daily calendar."""
    data = (
        _rows(end=59)
        .with_columns(
            promo=pl.col("ds") % 4,
            known_at=pl.col("ds") - 7,
            y=pl.when(pl.col("ds") < 56).then(pl.col("y")),
        )
        .with_columns(
            ((pl.col("ds", "known_at") * 86400000000000) + 1).cast(
                pl.Datetime("ns")
            )
        )
    )
    fitted = forecast.calibrate_polars(
        data,
        windows=4,
        horizon=[1, 3],
        known=["promo"],
        known_by_horizon={3: []},
        level=0.75,
    )
    path = tmp_path / "dates.falak"
    fitted.save(path)
    loaded = fitted.load(path)
    assert fitted.errors.equals(loaded.errors)
    assert loaded.errors["ds"].cast(pl.Int64)[0] % 1000 == 1
    keys = loaded.make_future_dataframe(ids=["a"], horizon=[1])
    assert keys.height == 1
    assert loaded.get_missing_future(keys, ids=["a"], horizon=[1]).is_empty()
    actual = loaded.predict(ids=["a"], horizon=[3])
    assert actual.equals(fitted.predict(ids=["a"], horizon=[3]))
    with pytest.raises(ValueError, match="fitted leads"):
        fitted.predict(horizon=[2])


@pytest.mark.parametrize(
    "invalid",
    [
        {"step": 1},
        {"windows": 0},
        {"level": None},
        {"level": 1.0},
        {"level": True},
        {"calibration_window": -2},
    ],
)
def test_invalid_settings(invalid):
    """Avoid overlapping windows, bad levels and empty intervals."""
    config = {"freq": 1, "horizon": 2, "windows": 3, **invalid}
    with pytest.raises(ValueError):
        forecast.calibrate_polars(_rows(), **config)


def test_bad_archives(tmp_path):
    """Reject malformed schedules, duplicate observations and late releases."""
    path = tmp_path / "bad.falak"
    model = forecast.calibrate_polars(_rows(), freq=1, windows=4, horizon=2)
    model.save(path)
    raw, payload = polars_archive.read(path)
    schedule = "Invalid calibration schedule"
    evidence = "Invalid calibration evidence"
    for field, value, reason in (
        ("version", "future", "version or level"),
        ("step", 1, schedule),
        ("step", 2.0, "Expected integer calibration schedule"),
        ("windows", 0, schedule),
        ("cutoff", 10**6, schedule),
        ("absolute_error", -0.5, evidence),
        ("absolute_error", 1, evidence),
        ("unique_id", "other", evidence),
        ("model", "blend", evidence),
        ("horizon", 0, evidence),
        ("horizon", True, evidence),
        ("ds", 0, evidence),
        ("origin", 0, evidence),
        ("available_at", 56, evidence),
        ("duplicate", None, "Duplicate or excess"),
        ("shorter", None, "Unequal calibration column lengths"),
    ):
        data = json.loads(raw)
        settings = data["calibration"]
        if field == "duplicate":
            for values in settings["errors"].values():
                values.append(values[0])
        elif field == "shorter":
            settings["errors"]["ds"].pop()
        elif field in settings:
            settings[field] = value
        else:
            settings["errors"][field][0] = value
        polars_archive.write(path, json.dumps(data).encode("ascii"), payload)
        with pytest.raises(ValueError, match=f"Polars archive: .*{reason}"):
            model.load(path)
