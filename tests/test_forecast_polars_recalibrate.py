# SPDX-License-Identifier: SUL-1.0
"""Fresh interval evidence from disjoint windows of new observations."""

import pytest
from sklearn.linear_model import Ridge

from falak_ml import forecast

pl = pytest.importorskip("polars")
testing = pytest.importorskip("polars.testing")


def _rows(start, stop, names="ab"):
    return pl.DataFrame(
        [
            {
                "unique_id": key,
                "ds": tick,
                "y": (1 if key == "a" else 11) * (tick + tick % 7) / 4,
            }
            for key in names
            for tick in range(start, stop)
        ]
    )


@pytest.mark.parametrize("strategy", ["recursive", "stacked", "direct"])
def test_manual_replay(strategy, tmp_path):
    """Hand-issued residuals match after burn-in and unscored gap rows."""
    options = dict(
        freq=1,
        horizon=2,
        strategy=strategy,
        windows=4,
        asymmetric=True,
        calibration_window=3,
        scale=True,
        freeze_scale=True,
        level=0.5,
    )
    source = forecast.calibrate_polars(_rows(0, 48), **options)
    before = source.predict()
    fresh = source.recalibrate(_rows(48, 61).lazy(), step=3)
    assert source.predict().equals(before)
    assert fresh.windows == 4 and fresh.step == 3
    assert fresh.errors["origin"].unique().sort().to_list() == [53, 56, 59]
    manual = forecast.calibrate_polars(_rows(0, 48), **options)
    manual.update(_rows(48, 50))
    for origin in (50, 53, 56, 59):
        actuals = _rows(origin, origin + 2)
        issued = manual.predict().join(actuals, on=["unique_id", "ds"])
        for row in issued.iter_rows(named=True):
            if origin == 50:
                continue
            error = fresh.errors.filter(
                unique_id=row["unique_id"], ds=row["ds"]
            )["signed_error"].item()
            assert error == pytest.approx(row["y"] - row["prediction"])
        manual.update(_rows(origin, min(origin + 3, 61)))
    testing.assert_frame_equal(
        fresh.predict().select("prediction"),
        manual.predict().select("prediction"),
    )
    path = tmp_path / "refresh.falak"
    fresh.save(path)
    testing.assert_frame_equal(fresh.predict(), source.load(path).predict())


def test_partial_update_and_release_order():
    """Exclude the deployment tick itself, even with staggered starts."""
    source = forecast.calibrate_polars(
        _rows(0, 48), freq=1, horizon=2, windows=3, lags=[8]
    )
    source.update(_rows(48, 50, "a"))
    rows = pl.concat([_rows(50, 56, "a"), _rows(48, 56, "b")])
    fresh = source.recalibrate(
        rows.with_columns(
            available_at=pl.when(pl.col("ds") == 54)
            .then(56)
            .otherwise(pl.col("ds"))
        )
    )
    assert source.origins.rows() == [("a", 50), ("b", 48)]
    assert fresh.origins.rows() == [("a", 56), ("b", 56)]
    assert set(fresh.errors["ds"]) == {50, 51, 52, 53, 55}
    assert fresh.errors.height == 10


def test_known_sparse_leads_and_late_failure():
    """Use only the covariates needed per lead, preserving failed inputs."""
    data = _rows(0, 60).with_columns(
        promo=pl.col("ds") % 3, known_at=pl.col("ds") - 5
    )
    source = forecast.calibrate_polars(
        data.filter(pl.col("ds") < 48),
        freq=1,
        horizon=[1, 3],
        windows=3,
        known=["promo"],
        known_by_horizon={3: []},
    )
    rows = data.filter(pl.col("ds") >= 48).with_columns(
        promo=pl.when(pl.col("ds") % 3 == 0).then(pl.col("promo"))
    )
    late = rows.with_columns(
        known_at=pl.when(pl.col("ds") == 57)
        .then(57)
        .otherwise(pl.col("known_at"))
    )
    with pytest.raises(ValueError, match="known_at|known|released"):
        source.recalibrate(late)
    assert source.origins.rows() == [("a", 48), ("b", 48)]
    fresh = source.recalibrate(rows)
    assert set(fresh.errors["ds"]) == {51, 53, 54, 56, 57, 59}
    assert fresh.make_future_dataframe(horizon=[1])["ds"].to_list() == [60, 60]


def test_reject_invalid_replays():
    """Refuse overlaps, gaps and incomplete labels before modifying state."""
    source = forecast.calibrate_polars(
        _rows(0, 48), freq=1, horizon=2, windows=4
    )
    data = _rows(48, 56)
    with pytest.raises(ValueError, match="every series"):
        source.recalibrate(_rows(48, 56, "b"))
    with pytest.raises(ValueError, match="current origin"):
        source.recalibrate(_rows(47, 56))
    with pytest.raises(ValueError, match="Too few"):
        source.recalibrate(data, windows=5)
    with pytest.raises(ValueError, match="windows"):
        source.recalibrate(data, windows=True)
    with pytest.raises(ValueError, match="step"):
        source.recalibrate(data, step=1)
    with pytest.raises(ValueError, match="complete observations"):
        source.recalibrate(
            data.with_columns(y=pl.when(pl.col("ds") < 55).then(pl.col("y")))
        )
    assert source.origins.rows() == [("a", 48), ("b", 48)]


def test_refused_rows_are_named():
    """Say which series and date stop a recalibration or a transfer."""
    source = forecast.calibrate_polars(
        _rows(0, 48), freq=1, horizon=2, windows=4
    )
    later = pl.concat([_rows(48, 56, "a"), _rows(49, 56, "b")])
    for message, rows in {
        "b has no rows": _rows(48, 56, "a"),
        "c is a new series": _rows(48, 56, "abc"),
        "b starts on 49 but its origin is 48": later,
    }.items():
        with pytest.raises(ValueError, match=f"current origin. {message}"):
            source.recalibrate(rows)
    planned = _rows(48, 58).with_columns(y=pl.when(pl.col("ds") < 56).then("y"))
    message = "y is missing for a on 56 and 3 more rows. Fill in the value, or"
    with pytest.raises(ValueError, match=f"observations. {message}"):
        source.recalibrate(planned)
    hole = _rows(48, 58).with_columns(y=pl.when(pl.col("ds") != 52).then("y"))
    with pytest.raises(ValueError, match="a on 52 and 1 more row. Fill in the"):
        source.recalibrate(hole)
    branch = planned.with_columns(unique_id="b" + pl.col("unique_id"))
    message = message.replace(" a on", " ba on")
    with pytest.raises(ValueError, match=f"history. {message}"):
        source.transfer(branch)


def test_deployed_blend(tmp_path):
    """Keep learned ID-specific weights and update both interval levels."""
    run = forecast.polars_run(
        _rows(0, 48),
        {"weak": Ridge(alpha=90), "strong": Ridge(alpha=0.01)},
        horizon=2,
        freq=1,
        windows=5,
        step=1,
    )
    rows = _rows(48, 60)
    with pytest.raises(ValueError, match="level"):
        run.blend().deploy().recalibrate(rows)
    source = run.blend(levels=[0.5, 0.6], asymmetric=True).deploy()
    fresh = source.recalibrate(rows)
    assert source.origins.rows() == [("a", 48), ("b", 48)]
    source.update(rows)
    result = fresh.predict()
    assert result["n_calibration"].to_list() == [5] * 8
    assert result["lower"].null_count() == 0
    testing.assert_frame_equal(
        result.select("prediction"), source.predict().select("prediction")
    )
    path = tmp_path / "fresh.falak"
    fresh.save(path)
    restored = forecast.PolarsRun.load_blend(path)
    testing.assert_frame_equal(result, restored.predict())
