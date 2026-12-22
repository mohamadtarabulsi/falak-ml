# SPDX-License-Identifier: SUL-1.0
"""Compare and blend Polars regressions that share categorical inputs."""

import json

import numpy as np
import pytest
from sklearn.linear_model import LinearRegression, Ridge

from falak_ml import forecast
from falak_ml.forecast import polars_archive

pl = pytest.importorskip("polars")
testing = pytest.importorskip("polars.testing")

_KEYS = ["origin", "model", "unique_id", "ds"]
_MODELS = {"ridge": Ridge(alpha=0.1), "strong": Ridge(alpha=40.0)}


def _rows(start, end, keys="ab"):
    """Let a new offer appear at step 41, inside the validation windows."""
    return pl.DataFrame(
        [
            {
                "unique_id": key,
                "ds": step,
                "known_at": -1,
                "offer": (
                    "new" if step >= 41 else "sale" if step % 2 else "full"
                ),
                "weather": step % 3,
                "store": "city" if key == "a" else "town",
                "y": step / 7 + (step % 2) * 5 - step % 3 + (key == "a"),
            }
            for key in keys
            for step in range(start, end)
        ]
    )


def _options(**changes):
    options = {
        "freq": 1,
        "horizon": (1, 3),
        "known": ("offer",),
        "known_by_horizon": {3: ()},
        "past": ("weather",),
        "static": ("store",),
        "categorical": ("offer", "weather", "store"),
        "lags": (1, 2),
    }
    options.update(changes)
    return options


def _with_plan(data, label="flash"):
    """Append the future schedule that a run with known inputs requires."""
    end = data["ds"].max() + 1
    plan = (
        data.select("unique_id")
        .unique()
        .join(pl.DataFrame({"ds": range(end, end + 3)}), how="cross")
        .with_columns(offer=pl.lit(label), known_at=pl.lit(0))
    )
    return pl.concat([data, plan], how="diagonal_relaxed")


def _plan(model, label="flash"):
    return model.make_future_dataframe().with_columns(
        offer=pl.lit(label), known_at=pl.lit(0)
    )


def _run(data=None, **kwargs):
    settings = {"windows": 6, "step": 1}
    settings.update(kwargs)
    return forecast.polars_run(
        _with_plan(_rows(0, 48)) if data is None else data,
        settings.pop("models", _MODELS),
        **_options(**settings),
    )


@pytest.fixture(name="run", scope="module")
def _shared_run():
    return _run()


@pytest.mark.parametrize("strategy", ["direct", "stacked"])
@pytest.mark.parametrize("refit", [True, False, 2])
def test_matches_categorical_validation(strategy, refit):
    """The managed comparison issues the established fold forecasts."""
    data = _rows(0, 48)
    run = _run(_with_plan(data).lazy(), refit=refit, strategy=strategy)
    folds = forecast.categorical_polars_cv(
        data,
        _MODELS,
        windows=6,
        step=1,
        refit=refit,
        **_options(strategy=strategy),
    )
    testing.assert_frame_equal(run.backtest, folds)
    scores = (
        folds.with_columns(mae=(pl.col("y") - pl.col("prediction")).abs())
        .group_by("model")
        .agg(pl.col("mae").mean())
    )
    joined = run.leaderboard.join(scores, on="model", suffix="_manual")
    np.testing.assert_allclose(joined["mae"], joined["mae_manual"])

    final = forecast.fit_categorical_polars(
        data, _MODELS, **_options(strategy=strategy)
    )
    assert run.fitted.categories == final.categories
    assert "new" in final.categories["offer"]
    testing.assert_frame_equal(run.future, final.predict(_plan(final)))


def test_matches_manual_indicators():
    """Scores, weights and bands equal a run on hand-built indicators."""
    data = _rows(0, 41)
    settings = {"direction_penalty": 2.0, "level": 0.5}
    run = _run(_with_plan(data), **settings)
    encoded = _with_plan(data).with_columns(
        *(
            (pl.col("offer") == name).cast(pl.Float64).alias(name)
            for name in ("full", "sale", "flash")
        ),
        *(
            (pl.col("weather") == code).cast(pl.Float64).alias(f"w{code}")
            for code in range(3)
        ),
        city=(pl.col("store") == "city").cast(pl.Float64),
        town=(pl.col("store") == "town").cast(pl.Float64),
        no_weather=pl.lit(0.0),
        no_store=pl.lit(0.0),
    )
    manual = _run(
        encoded,
        known=("full", "sale", "flash"),
        past=("w0", "w1", "w2", "no_weather"),
        static=("city", "town", "no_store"),
        categorical=(),
        **settings,
    )
    for name in ("backtest", "future", "leaderboard"):
        testing.assert_frame_equal(getattr(run, name), getattr(manual, name))
    ours, theirs = (r.blend(levels=[0.5, 0.6]) for r in (run, manual))
    for name in ("backtest", "future", "leaderboard", "weights"):
        testing.assert_frame_equal(getattr(ours, name), getattr(theirs, name))


def test_later_rows_cannot_change_earlier_folds():
    """Forecasts, weights and bands at an origin ignore what follows it."""
    data = _with_plan(_rows(0, 48))
    altered = data.with_columns(
        y=pl.when(pl.col("ds") >= 44)
        .then(pl.col("y") * -30)
        .otherwise(pl.col("y")),
        weather=pl.when(pl.col("ds") >= 44)
        .then(pl.lit(9))
        .otherwise(pl.col("weather")),
        offer=pl.when(pl.col("ds") >= 44)
        .then(pl.lit("surprise"))
        .otherwise(pl.col("offer")),
    )
    widths = []

    def compare(rows):
        table = {}

        def record(inputs):
            table[inputs["origin"][0]] = inputs.width
            return inputs

        run = _run(rows, windows=8, level=0.5, before_predict=record)
        widths.append(table)
        return run

    original, changed = compare(data), compare(altered)
    blends = [run.blend(level=0.5) for run in (original, changed)]
    # The design gains a column only once the new label has been published.
    for origin in range(38, 45):
        assert widths[0][origin] == widths[1][origin]
        assert widths[0][origin] == widths[0][38] + (origin >= 42)
    for origin in (45, 48):
        assert widths[1][origin] == widths[0][origin] + 2
    assert "surprise" in changed.fitted.categories["offer"]
    # Compare only targets before the first altered row.
    for before, after in (
        (original.backtest, changed.backtest),
        (blends[0].backtest, blends[1].backtest),
    ):
        early = pl.col("ds") < 44
        testing.assert_frame_equal(before.filter(early), after.filter(early))
        assert not before.equals(after)
    # Outcomes from step 44 onward first reach the weights issued at 45.
    seen = pl.col("origin") <= 44
    testing.assert_frame_equal(
        blends[0].weights.filter(seen), blends[1].weights.filter(seen)
    )
    # The third lead ignores the schedule, so later offers cannot move it.
    issued = (pl.col("origin") <= 44) & (pl.col("horizon") == 3)
    testing.assert_frame_equal(
        original.backtest.filter(issued).drop("y"),
        changed.backtest.filter(issued).drop("y"),
    )


def test_late_labels_and_history_window():
    """Only released rows inside max_history can add a category."""
    data = _rows(0, 48).with_columns(
        available_at=pl.col("ds") + 1,
        offer=pl.when(pl.col("ds") == 47)
        .then(pl.lit("late"))
        .when(pl.col("ds") < 10)
        .then(pl.lit("retired"))
        .otherwise(pl.col("offer")),
    )
    options = {"lags": (2,), "past": (), "categorical": ("offer", "store")}
    run = _run(_with_plan(data), windows=4, max_history=36, **options)
    assert run.fitted.categories["offer"] == ("full", "new", "sale")
    assert run.backtest.filter(pl.col("ds") == 47)["y"].null_count() == 4
    with pytest.raises(ValueError, match="exceeds max_categories"):
        _run(_with_plan(data), max_categories=2, **options)


def test_unscheduled_plan_and_unseen_labels(run):
    """An unknown future offer uses its indicator without joining the fit."""
    assert run.fitted.categories["offer"] == ("full", "new", "sale")
    result = run.blend()
    deployed = result.deploy()
    testing.assert_frame_equal(deployed.predict(_plan(deployed)), result.future)
    # The supplied plan stays attached until the history advances.
    testing.assert_frame_equal(deployed.predict(), result.future)
    known = deployed.predict(_plan(deployed, "sale"))
    changed = known["prediction"] != result.future["prediction"]
    assert changed.to_list() == [True, False] * 2
    encoded = deployed.make_future_dataframe().with_columns(
        _cat_offer_0=pl.lit(1.0), known_at=pl.lit(0)
    )
    with pytest.raises(ValueError, match="collision"):
        deployed.predict(encoded)
    with pytest.raises(ValueError, match="known_at"):
        deployed.predict(_plan(deployed).with_columns(known_at=pl.lit(48)))


@pytest.mark.parametrize("asymmetric", [True, False])
@pytest.mark.parametrize("by", [(), ("unique_id", "horizon")])
def test_blend_roundtrip(run, by, asymmetric, tmp_path):
    """Weights, labels and calibration survive reloads and updates."""
    chosen = run.blend(by=by, levels=[0.6, 0.5], asymmetric=asymmetric)
    model = chosen.deploy()
    testing.assert_frame_equal(model.predict(), chosen.future)
    assert chosen.future["lower"].null_count() == 0
    path = tmp_path / "offers.falak"
    model.save(path)
    restored = forecast.PolarsRun.load_blend(path)
    assert restored.categories == model.categories == run.fitted.categories
    testing.assert_frame_equal(restored.predict(), chosen.future)

    arrival = _rows(48, 49, "a").with_columns(weather=pl.lit(7))
    for copy in (model, restored):
        assert copy.update(arrival.lazy()) is copy
        assert copy.origins.rows() == [("a", 49), ("b", 48)]
    plan = _plan(model, "sale")
    assert restored.get_missing_future(plan.tail(3)).equals(
        restored.make_future_dataframe().head(1)
    )
    testing.assert_frame_equal(
        restored.predict(plan, level=0.5), model.predict(plan, level=0.5)
    )
    one = restored.predict(
        plan.filter(unique_id="a", ds=51), ids=["a"], horizon=[3]
    )
    assert one["ds"].to_list() == [51, 51]
    restored.save(path)
    testing.assert_frame_equal(
        forecast.PolarsRun.load_blend(path).predict(plan), model.predict(plan)
    )
    # The run and a later deployment keep the original forecast origin.
    testing.assert_frame_equal(chosen.deploy().predict(), chosen.future)


def test_updates_stay_separate(run, tmp_path):
    """Advancing the fitted models leaves later blends at the first cutoff."""
    source = _run()
    expected = run.blend()
    path = tmp_path / "models.falak"
    source.fitted.save(path)
    source.fitted.update(_rows(48, 49))
    testing.assert_frame_equal(source.blend().future, expected.future)
    testing.assert_frame_equal(
        source.blend().deploy().predict(), expected.future
    )
    loaded = forecast.CategoricalPolars.load(path).update(_rows(48, 49))
    plan = _plan(source.fitted, "full")
    testing.assert_frame_equal(
        expected.apply(loaded.predict(plan)),
        expected.apply(source.fitted.predict(plan)),
    )


def test_recalibrate_and_transfer(run):
    """New windows use the frozen labels, estimators and blend weights."""
    result = run.blend(by=("horizon",), level=0.5, asymmetric=True)
    deployed = result.deploy()
    data = _rows(48, 63).with_columns(offer=pl.lit("unseen"))
    fresh = deployed.recalibrate(data, windows=5)
    assert fresh.categories == deployed.categories
    assert fresh.origins["origin"].to_list() == [63, 63]
    errors = {}
    replay = result.deploy()
    for start in range(48, 63, 3):
        batch = data.filter(pl.col("ds").is_between(start, start + 2))
        keys = replay.make_future_dataframe()
        issued = replay.predict(batch.join(keys, on=["unique_id", "ds"]))
        actuals = issued.join(batch, on=["unique_id", "ds"])
        for row in actuals.iter_rows(named=True):
            key = row["unique_id"], row["horizon"]
            errors.setdefault(key, []).append(row["y"] - row["prediction"])
        replay.update(batch)
    bands = fresh.predict(_plan(fresh))
    assert bands["n_calibration"].to_list() == [5] * 4
    for row in bands.iter_rows(named=True):
        scores = errors[row["unique_id"], row["horizon"]]
        assert row["lower"] - row["prediction"] == pytest.approx(min(scores))
        assert row["upper"] - row["prediction"] == pytest.approx(max(scores))

    branch = _rows(0, 63, "c")
    moved = deployed.transfer(branch, windows=5)
    assert moved.predict(_plan(moved))["n_calibration"].to_list() == [5, 5]
    with pytest.raises(ValueError, match="Unseen static"):
        deployed.transfer(branch.with_columns(store=pl.lit("farm")))
    with pytest.raises(ValueError, match="pooled weights"):
        run.blend(level=0.5).deploy().transfer(branch)
    testing.assert_frame_equal(deployed.predict(), result.future)

    # Points need no calibration windows or historical schedule.
    points = run.blend(by=()).deploy().transfer(branch.drop("offer"))
    assert points.predict(_plan(points)).height == 2


def test_recursive_groups_weights_and_hooks():
    """Shared Polars options keep working next to a categorical past field."""
    data = _rows(0, 48).with_columns(w=pl.lit(1.0) + pl.col("ds") % 2)
    seen = []

    def record(rows):
        seen.append(rows.columns)
        return rows

    options = {
        "known": (),
        "known_by_horizon": None,
        "past": (),
        "categorical": ("store",),
        "strategy": "recursive",
        "groupby": ("region",),
        "group_lag_transforms": {
            1: [forecast.lag_transforms.RollingMean(2)],
        },
        "sample_weight": "w",
        "differences": (1,),
        "before_predict": record,
    }
    run = _run(
        data.with_columns(region=pl.lit("south")),
        models={"ridge": Ridge(), "ols": LinearRegression()},
        fitted=True,
        keep_last_n=12,
        metric="rmse",
        **options,
    )
    assert run.fitted.model.keep_last_n == 12
    assert run.fitted.fitted_values().height > 0
    assert {"_cat_store_0", "_cat_store_2"}.issubset(seen[0])
    assert "store" not in seen[0]
    blend = run.blend(by=())
    assert blend.leaderboard["model"].n_unique() == 3
    assert blend.deploy().predict().equals(blend.future)


def test_reject_mismatched_archives(run, tmp_path):
    """Check vocabulary width and keep numeric archives readable."""
    path = tmp_path / "offers.falak"
    run.blend(level=0.5).deploy().save(path)
    block, payload = polars_archive.read(path)
    for change in (
        lambda data: data["categorical"]["levels"]["offer"].pop(),
        lambda data: data["categorical"].pop("format"),
        lambda data: data.update(categorical=None),
        lambda data: data.pop("categorical") and data.pop("blend"),
    ):
        data = polars_archive.decode(block)
        change(data)
        polars_archive.write(path, json.dumps(data).encode("ascii"), payload)
        with pytest.raises(ValueError, match="Invalid Polars ensemble"):
            forecast.PolarsRun.load_blend(path)
    numeric = forecast.polars_run(
        _rows(0, 48).drop("offer", "weather", "store"),
        _MODELS,
        freq=1,
        horizon=1,
        windows=3,
        lags=(1,),
    ).blend()
    assert numeric.deploy().predict().equals(numeric.future)
    assert not hasattr(numeric.deploy(), "categories")
    numeric.deploy().save(path)
    restored = forecast.PolarsRun.load_blend(path)
    assert restored.predict().equals(numeric.future)


@pytest.mark.parametrize(
    "changes",
    [
        {"categorical": "offer"},
        {"categorical": ("price",)},
        {"categorical": ("offer", "offer")},
        {"max_categories": 0},
        {"past": ("weather", "missing"), "categorical": ("missing",)},
    ],
)
def test_invalid_categories(changes):
    """Fail before fitting when roles or limits do not match the panel."""
    with pytest.raises(ValueError, match="categor"):
        _run(**changes)
