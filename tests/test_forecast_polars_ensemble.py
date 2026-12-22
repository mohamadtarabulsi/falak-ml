# SPDX-License-Identifier: SUL-1.0
"""Run frozen Polars ensembles after independent updates and restores."""

import json

import pandas as pd
import pytest
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge

from falak_ml import forecast
from falak_ml.forecast import polars_archive

pl = pytest.importorskip("polars")
testing = pytest.importorskip("polars.testing")


def _sales():
    return pl.DataFrame(
        dict(
            unique_id=["a"] * 40 + ["b"] * 40,
            ds=list(range(40)) * 2,
            y=list(range(80)),
        )
    )


def _run(data=None, model=None, **kwargs):
    if model is None:
        model = ExtraTreesRegressor(n_estimators=4, random_state=7)
    return forecast.polars_run(
        (_sales() if data is None else data).lazy(),
        {"ridge": Ridge(), "trees": model},
        freq=kwargs.pop("freq", 1),
        horizon=[1, 3],
        windows=kwargs.pop("windows", 4),
        step=1,
        **kwargs,
    )


@pytest.fixture(name="run", scope="module")
def _fit():
    return _run()


@pytest.mark.parametrize(
    "by", [(), ("unique_id",), ("horizon",), ("horizon", "unique_id")]
)
def test_roundtrip(run, by, tmp_path):
    """Each deployment has an independent copy of the retained histories."""
    result = run.blend(by=by)
    model = result.deploy()
    testing.assert_frame_equal(model.predict(), result.future)
    incoming = pl.DataFrame({"unique_id": ["a"], "ds": [40], "y": [17]})
    assert model.update(incoming.lazy()) is model
    assert model.origins.rows() == [("a", 41), ("b", 40)]
    assert result.deploy().origins.rows() == [("a", 40), ("b", 40)]
    testing.assert_frame_equal(
        result.apply(run.fitted.predict()), result.future
    )

    path = tmp_path / "ensemble.falak"
    model.save(path)
    restored = forecast.PolarsRun.load_blend(path)
    testing.assert_frame_equal(restored.origins, model.origins)
    testing.assert_frame_equal(restored.predict(), model.predict())
    assert restored.predict(ids=["a"], horizon=[3])["ds"].to_list() == [43]

    more = incoming.with_columns(unique_id=pl.lit("b"), y=pl.lit(212))
    model.update(more)
    restored.update(more)
    testing.assert_frame_equal(restored.predict(), model.predict())
    assert restored.origins.rows() == [("a", 41), ("b", 41)]
    restored.save(path)
    testing.assert_frame_equal(
        forecast.PolarsRun.load_blend(path).predict(), model.predict()
    )


def test_future_covariates_and_hooks(tmp_path):
    """Future keys and availability checks follow each series' own origin."""
    data = _sales().with_columns(p=pl.col("ds") % 3, known_at=pl.col("ds") - 3)
    future = (
        data.select("unique_id")
        .unique()
        .join(pl.DataFrame({"ds": [40, 41, 42]}), how="cross")
        .with_columns(p=pl.col("ds") % 3, known_at=pl.lit(39))
    )
    history = pl.concat([data, future], how="diagonal_relaxed")
    result = _run(history, known=("p",)).blend()
    path = tmp_path / "ensemble.falak"
    result.deploy().save(path)
    restored = forecast.PolarsRun.load_blend(path)
    restored.update(pl.DataFrame({"unique_id": ["a"], "ds": [40], "y": [17]}))
    keys = restored.make_future_dataframe()
    assert keys.rows() == [("a", 41), ("a", 43), ("b", 40), ("b", 42)]
    assert restored.get_missing_future(keys.tail(3)).equals(keys.head(1))
    values = keys.with_columns(p=pl.col("ds") % 3, known_at=pl.lit(39))
    with pytest.raises(ValueError, match="known_at"):
        restored.predict(values.with_columns(known_at=pl.lit(40)))

    def zero(rows):
        return rows.with_columns(prediction=pl.lit(0.0))

    assert restored.predict(values, after_predict=zero)["prediction"].sum() == 0


def test_unsupported_estimator_preserves_previous_file(run, tmp_path):
    """No partial replacement when an estimator has no portable form."""
    path = tmp_path / "ensemble.falak"
    original = run.blend().deploy()
    original.save(path)
    nonportable = _run(model=DummyRegressor()).blend().deploy()
    with pytest.raises(ValueError, match="Unsupported estimator"):
        nonportable.save(path, data_only=True)
    testing.assert_frame_equal(
        forecast.PolarsRun.load_blend(path).predict(), original.predict()
    )


@pytest.mark.parametrize(
    "invalid",
    [
        {"version": "v100"},
        {"names": ["trees", "ridge"]},
        {"by": ["origin"]},
        {"cutoff": 41},
        {"cutoff": True},
        {"counts": []},
        {"counts": [[["a", 1], [2, 1]]] * 4},
        {"key": ["other", 1]},
        {"key": ["a", True]},
        {"weights": [0, 0]},
        {"weights": [1, -1]},
        {"weights": [1.5, 2]},
        {"weights": [2**63, 0]},
        {"weights": [1]},
    ],
)
def test_reject_corrupt_ensemble(run, tmp_path, invalid):
    """Check group membership, complete coverage and integer count vectors."""
    path = tmp_path / "invalid.falak"
    run.blend().deploy().save(path)
    block, payload = polars_archive.read(path)
    data = polars_archive.decode(block)
    settings = data["blend"]
    if "weights" in invalid:
        settings["counts"][0][1] = invalid["weights"]
    elif "key" in invalid:
        settings["counts"][0][0] = invalid["key"]
    else:
        settings.update(invalid)
    polars_archive.write(path, json.dumps(data).encode("ascii"), payload)
    with pytest.raises(ValueError, match="Invalid Polars ensemble"):
        forecast.PolarsRun.load_blend(path)


@pytest.mark.parametrize("asymmetric", [True, False])
@pytest.mark.parametrize("settings", [{"level": 0.6}, {"levels": [0.8, 0.5]}])
def test_calibrated_blend(run, settings, asymmetric, tmp_path):
    """Deploy the blend's own rolling residuals, including sparse leads."""
    chosen = run.blend(calibration_window=3, asymmetric=asymmetric, **settings)
    model = chosen.deploy()
    testing.assert_frame_equal(model.predict(), chosen.future)
    assert chosen.future["n_calibration"].unique().to_list() == [3]
    expected = run.blend(
        asymmetric=asymmetric, levels=[0.5, 0.25], calibration_window=3
    ).future
    testing.assert_frame_equal(model.predict(levels=[0.5, 0.25]), expected)
    assert expected["lower"].is_not_null().all()
    assert expected["upper"].is_not_null().all()
    testing.assert_frame_equal(model.predict(), chosen.future)

    new = pl.DataFrame({"unique_id": ["a"], "ds": [40], "y": [3200]})
    model.update(new)
    path = tmp_path / "calibrated.falak"
    model.save(path)
    restored = forecast.PolarsRun.load_blend(path)
    testing.assert_frame_equal(restored.predict(), model.predict())
    saved = restored.predict(ids=["a"], horizon=[3], level=0.5)
    assert saved["ds"].to_list() == [43]
    assert saved["n_calibration"].to_list() == [3]
    old = expected.filter(
        (pl.col("unique_id") == "a")
        & (pl.col("horizon") == 3)
        & (pl.col("level") == 0.5)
    )
    for bound in ("lower", "upper"):
        assert saved[bound][0] - saved["prediction"][0] == pytest.approx(
            old[bound][0] - old["prediction"][0]
        )


def test_calibration_arguments(run):
    """Do not invent calibration scores for point-only deployments."""
    with pytest.raises(ValueError, match="calling blend"):
        run.blend().deploy().predict(level=0.9)
    with pytest.raises(ValueError, match="either"):
        run.blend(level=0.9).deploy().predict(level=0.9, levels=[0.5])


@pytest.mark.parametrize(
    "invalid",
    [
        {"version": None},
        {"level": [0.5, 0.5]},
        {"level": None},
        {"step": 0},
        {"cutoff": 39},
        {"window": 1},
        {"errors": ("model", "ridge")},
        {"errors": ("available_at", 40)},
        {"errors": ("signed_error", 1e6)},
        {"errors": ("horizon", 2)},
    ],
)
def test_bad_calibration(run, invalid, tmp_path):
    """Validate the whole blend's evidence before forecasting."""
    path = tmp_path / "bad.falak"
    run.blend(level=0.6, asymmetric=True).deploy().save(path)
    block, payload = polars_archive.read(path)
    data = polars_archive.decode(block)
    settings = data["calibration"]
    if "errors" in invalid:
        name, value = invalid["errors"]
        settings["errors"][name][0] = value
    else:
        settings.update(invalid)
    polars_archive.write(path, json.dumps(data).encode("ascii"), payload)
    with pytest.raises(ValueError, match="Invalid Polars ensemble"):
        forecast.PolarsRun.load_blend(path)


@pytest.mark.parametrize("freq", ["2ME", "B"])
@pytest.mark.parametrize("windows", [1, 4])
def test_calendar_blend(tmp_path, freq, windows):
    """Preserve nanosecond alignment on irregular calendar frequencies."""
    dates = pd.date_range(
        "2018-01-31 01:02:03.000000009", periods=40, freq=freq
    )
    values = pl.Series("ds", dates.append(dates).to_numpy("datetime64[ns]"))
    result = _run(
        _sales().with_columns(values), freq=freq, windows=windows
    ).blend(level=0.25)
    path = tmp_path / "calendar.falak"
    result.deploy().save(path)
    restored = forecast.PolarsRun.load_blend(path)
    testing.assert_frame_equal(restored.predict(), result.future)


def test_delayed_calibration(tmp_path):
    """A residual becomes usable only after the associated target arrives."""
    run = _run(_sales().with_columns(available_at=pl.col("ds") + 2), lags=[3])
    result = run.blend(level=0.25)
    path = tmp_path / "delayed.falak"
    result.deploy().save(path)
    predictions = forecast.PolarsRun.load_blend(path).predict()
    testing.assert_frame_equal(predictions, result.future)
    counts = (
        predictions.select("horizon", "n_calibration").unique().sort("horizon")
    )
    assert counts.rows() == [(1, 4), (3, 2)]


def _new_series(stop=60):
    return pl.DataFrame(
        dict(
            unique_id=["new"] * stop,
            ds=range(stop),
            y=[(i % 3) * 10 - i for i in range(stop)],
        )
    )


@pytest.mark.parametrize("by", [(), ("horizon",)])
@pytest.mark.parametrize("asymmetric", [True, False])
def test_transfer_local_intervals(run, by, asymmetric, monkeypatch, tmp_path):
    """All interval ranks come from the new series and frozen blend."""
    result = run.blend(by=by, levels=[0.5, 0.9], asymmetric=asymmetric)
    deployed = result.deploy()
    history = _new_series()

    def unexpected_fit(*args, **kwargs):
        del args, kwargs
        pytest.fail("Transfer refitted a model")

    monkeypatch.setattr(Ridge, "fit", unexpected_fit)
    monkeypatch.setattr(ExtraTreesRegressor, "fit", unexpected_fit)
    transferred = deployed.transfer(history.lazy())
    predictions = transferred.predict()
    points = result.apply(run.fitted.transfer(history).predict())
    selected = predictions.filter(level=0.5)
    testing.assert_frame_equal(selected.select(points.columns), points)
    assert predictions.filter(level=0.9)["lower"].null_count() == 2
    errors = {1: [], 3: []}
    for origin in range(48, 60, 3):
        model = run.fitted.transfer(history.head(origin))
        for row in result.apply(model.predict()).iter_rows(named=True):
            actual = history["y"][row["ds"]]
            errors[row["horizon"]].append(actual - row["prediction"])
    for row in selected.iter_rows(named=True):
        assert row["n_calibration"] == 4
        scores = errors[row["horizon"]]
        radius = sorted(map(abs, scores))[2]
        lower = min(scores) if asymmetric else -radius
        upper = max(scores) if asymmetric else radius
        assert row["lower"] == pytest.approx(row["prediction"] + lower)
        assert row["upper"] == pytest.approx(row["prediction"] + upper)

    path = tmp_path / "new.falak"
    transferred.save(path)
    restored = forecast.PolarsRun.load_blend(path)
    testing.assert_frame_equal(restored.predict(), predictions)
    testing.assert_frame_equal(deployed.predict(), result.future)
    with pytest.raises(ValueError, match="new series IDs"):
        restored.transfer(history)
    with pytest.raises(ValueError, match="new series IDs"):
        restored.transfer(_sales())


def test_transfer_points_and_release_lag(run, tmp_path):
    """No source residuals can fill scores pending publication."""
    history = _new_series()
    result = run.blend(by=())
    transferred = result.deploy().transfer(history)
    expected = result.apply(run.fitted.transfer(history).predict())
    testing.assert_frame_equal(transferred.predict(), expected)
    path = tmp_path / "points.falak"
    transferred.save(path)
    restored = forecast.PolarsRun.load_blend(path)
    testing.assert_frame_equal(restored.predict(), expected)
    delayed = history.with_columns(
        available_at=pl.when(pl.col("ds") == 59)
        .then(60)
        .otherwise(pl.col("ds"))
    )
    calibrated = _run(lags=(2, 7)).blend(by=(), level=0.5).deploy()
    local = calibrated.transfer(delayed, windows=3, step=4)
    assert local.predict()["n_calibration"].to_list() == [3, 2]


def test_transfer_validation(run):
    """Reject unknown weights, stale origins and overlapping windows."""
    with pytest.raises(ValueError, match="pooled weights"):
        run.blend().deploy().transfer(_new_series())
    with pytest.raises(ValueError, match="level"):
        run.blend(by=()).deploy().transfer(_new_series(), windows=3)
    calibrated = run.blend(by=(), level=0.5).deploy()
    with pytest.raises(ValueError, match="calendar"):
        calibrated.transfer(_new_series(50))
    with pytest.raises(ValueError, match="two windows"):
        calibrated.transfer(_new_series(), windows=1)
    with pytest.raises(ValueError, match="step"):
        calibrated.transfer(_new_series(), step=2)
