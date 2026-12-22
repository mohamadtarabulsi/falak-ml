# SPDX-License-Identifier: SUL-1.0
"""Polars ensembles with delayed releases and frozen deployment."""

import numpy as np
import pytest
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge

from falak_ml import forecast

pl = pytest.importorskip("polars")
testing = pytest.importorskip("polars.testing")


def _history(delay=0, name="north", shift=0):
    return pl.DataFrame(
        dict(
            unique_id=[name] * 40,
            ds=range(40),
            y=range(shift, shift + 40),
            available_at=range(delay, delay + 40),
        )
    )


def _model(value):
    return DummyRegressor(strategy="constant", constant=value)


def _run(data=None, *, horizon=1, **kwargs):
    return forecast.polars_run(
        _history() if data is None else data,
        {"low": _model(36), "high": _model(48)},
        freq=1,
        horizon=horizon,
        windows=4,
        step=1,
        **kwargs,
    )


def test_learn_and_apply_without_refitting(monkeypatch):
    """The greedy search reaches the median and can reuse its last weights."""
    run = _run()

    def unexpected_fit(*args, **kwargs):
        raise AssertionError("Unexpected refit")

    monkeypatch.setattr(DummyRegressor, "fit", unexpected_fit)
    result = run.blend(ensemble_size=6)
    assert result.backtest["prediction"].to_list() == [42, 42, 42, 36]
    assert result.future["prediction"].to_list() == [38]
    low = result.weights.filter(pl.col("model") == "low")
    assert low["n_train"].to_list() == [0, 1, 2, 3, 4]
    assert low["cold_start"].to_list() == [True, True, True, False, False]
    assert low["weight"][-1] == pytest.approx(5 / 6)
    row = result.leaderboard.filter(pl.col("model") == "blend")
    assert row["mae"][0] == pytest.approx((6 + 5 + 4 + 3) / 4)
    testing.assert_frame_equal(
        result.apply(run.future.reverse()), result.future
    )
    run.fitted.update(pl.DataFrame(dict(unique_id=["north"], ds=[40], y=[41])))
    new = result.apply(run.fitted.predict())
    assert new["prediction"][0] == 38
    assert new["origin"][0] == 41


def test_release_boundary_and_independent_calibration():
    """Repeated component intervals cannot multiply available evidence."""
    run = _run(_history(delay=2).lazy(), lags=[3], levels=[0.5, 0.6])
    blended = run.blend(min_samples=1, ensemble_size=1, levels=[0.5, 0.6])
    low = blended.weights.filter(pl.col("model") == "low")
    assert low["n_train"].to_list() == [0, 0, 0, 1, 2]
    assert low["weight"].to_list() == [0.5, 0.5, 0.5, 1.0, 1.0]
    assert blended.future["level"].to_list() == [0.5, 0.6]
    assert blended.future["n_calibration"].to_list() == [2, 2]
    # Historical forecasts of 42 missed 36 and 37 by six and five.
    assert blended.future["lower"].to_list() == [30, 30]
    assert blended.future["upper"].to_list() == [42, 42]
    assert blended.leaderboard["n"].to_list() == [2, 2, 2]
    assert blended.apply(run.future).height == 1


@pytest.mark.parametrize("metric", ["mae", "smape", "rmse", "wape", "balanced"])
def test_sparse_and_excluded_leads(metric):
    """One policy governs both selection and the point leaderboard."""
    run = _run(
        horizon=[1, 3],
        horizon_weight=[2.0, 0, 0],
        metric=metric,
        levels=[0.5, 0.9],
    )
    result = run.blend(by=["unique_id", "horizon"], ensemble_size=4)
    assert result.leaderboard.height == 3
    assert result.leaderboard["n"].to_list() == [4, 4, 4]
    inactive = result.weights.filter(pl.col("horizon") == 3)
    assert inactive["cold_start"].all()
    assert inactive["n_train"].sum() == 0
    assert inactive["weight"].to_list() == [0.5] * 10
    assert result.future["prediction"][-1] == 42


def test_different_series_and_pooled_groups():
    """Separate weights select different winners for low and high series."""
    data = pl.concat([_history(), _history(name="south", shift=12)])
    run = _run(data)
    result = run.blend(ensemble_size=1)
    assert result.future["prediction"].to_list() == [36, 48]
    for by in [(), ("horizon",)]:
        shared = run.blend(by=by, ensemble_size=1)
        assert shared.future["prediction"].n_unique() == 1
        assert shared.weights["n_train"].max() == 8
        testing.assert_frame_equal(shared.apply(run.future), shared.future)


@pytest.mark.parametrize(
    "options", [dict(direction=True), dict(direction_penalty=50)]
)
def test_direction_policy_changes_weights(options):
    """Favor an upward estimate even when it overshoots actual values."""
    result = _run(**options).blend(ensemble_size=1)
    assert result.future["prediction"][0] == 48
    assert "miss_rate" in result.leaderboard.columns


def test_overlapping_origins_are_scored_after_release():
    """Check one shared group across overlapping two-step forecasts."""
    result = _run(horizon=2).blend(by=())
    low = result.weights.filter(pl.col("model") == "low")
    assert low["n_train"].to_list() == [0, 1, 3, 5, 8]


def test_zero_targets_keep_wape_cold_until_defined():
    """Avoid estimating WAPE on a zero denominator within one subgroup."""
    data = pl.concat(
        [
            _history(),
            _history(name="zero").with_columns(y=pl.lit(0, dtype=pl.Int64)),
        ]
    )
    result = _run(data, metric="wape").blend()
    assert result.weights.filter(pl.col("unique_id") == "zero")[
        "cold_start"
    ].all()


def test_timestamp_precision_and_nondefault_identifiers():
    """The deployment check preserves submicrosecond timestamp precision."""
    data = _history().with_columns(
        unique_id=pl.lit(9, dtype=pl.UInt32),
        ds=(pl.col("ds") * 86400000000000 + 1).cast(pl.Datetime("ns")),
        available_at=(pl.col("ds") * 86400000000000 + 1).cast(
            pl.Datetime("ns")
        ),
    )
    run = forecast.polars_run(
        data, {"a": _model(36), "b": _model(48)}, horizon=1, windows=4
    )
    result = run.blend()
    assert result.weights.schema["unique_id"] == run.future.schema["unique_id"]
    assert result.weights["origin"].to_physical()[-1] == 40 * 86400000000000 + 1
    testing.assert_frame_equal(result.apply(run.future), result.future)
    before = run.future.with_columns(
        origin=(pl.col("origin").cast(pl.Int64) - 1).cast(pl.Datetime("ns"))
    )
    with pytest.raises(ValueError, match="before"):
        result.apply(before)


def test_apply_rejects_invalid_forecasts():
    """Missing, stale or misaligned predictions must fail closed."""
    run = _run(horizon=2)
    blend = run.blend()
    rows = run.future
    cases = [
        (rows.head(0), "complete"),
        (rows.drop("model"), "complete"),
        (rows.filter(pl.col("model") == "low"), "all fitted"),
        (rows.slice(1), "not match"),
        (rows.with_columns(prediction=pl.lit(np.inf)), "finite"),
        (rows.with_columns(unique_id=pl.lit("unknown")), "weights"),
        (rows.with_columns(origin=pl.lit(1, dtype=pl.Int64)), "before"),
        (pl.concat([rows, rows]), "Duplicate"),
        (
            pl.concat([rows, rows.with_columns(origin=pl.col("origin") + 1)]),
            "one origin",
        ),
    ]
    for candidate, message in cases:
        with pytest.raises(ValueError, match=message):
            blend.apply(candidate)


def test_invalid_ensemble_settings():
    """Reject ambiguous groups, reserved names and invalid selection sizes."""
    run = _run()
    for bad in [
        dict(by=["unknown"]),
        dict(by="horizon"),
        dict(by=["unique_id", "unique_id"]),
        dict(min_samples=0),
        dict(ensemble_size=False),
        dict(levels=[0.0]),
    ]:
        with pytest.raises(ValueError):
            run.blend(**bad)
    for names in [("a",), ("a", "blend")]:
        other = forecast.polars_run(
            _history(),
            {name: _model(2) for name in names},
            horizon=1,
            freq=1,
            windows=2,
        )
        with pytest.raises(ValueError, match="two or more"):
            other.blend()


@pytest.mark.parametrize("level", [None, 0.5])
def test_update_before_blend(level, tmp_path):
    """A separate online fit cannot change the origin of a saved blend."""
    run = forecast.polars_run(
        _history(),
        {"low": Ridge(), "high": Ridge(alpha=100.0)},
        freq=1,
        horizon=[1, 3],
        windows=4,
        step=1,
        keep_last_n=8,
    )
    new = pl.DataFrame(
        dict(unique_id=["north"], ds=[40], y=[400], available_at=[40])
    )
    run.fitted.update(new)
    expected = run.fitted.predict()
    result = run.blend(level=level)
    model = result.deploy()
    testing.assert_frame_equal(model.predict(), result.future)
    path = tmp_path / "stable.falak"
    model.save(path)
    restored = forecast.PolarsRun.load_blend(path)
    testing.assert_frame_equal(restored.predict(), result.future)
    restored.update(new)
    assert restored.predict()["origin"].unique().to_list() == [41]
    testing.assert_frame_equal(run.fitted.predict(), expected)
    testing.assert_frame_equal(result.deploy().predict(), result.future)
