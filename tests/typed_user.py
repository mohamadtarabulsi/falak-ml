# SPDX-License-Identifier: SUL-1.0
"""Calls the library like a strictly typed project and states each type.

test_public_types.py checks this file twice. A type checker compares the
stated types with the annotations, then a run compares them with real values.
"""

from collections import abc
import datetime
import decimal
import pathlib
import random
from typing import Any, assert_type

import numpy as np
import pandas as pd
from sklearn import linear_model  # type: ignore[import-untyped]

from falak_ml import dataset
from falak_ml import forecast
from falak_ml import leaderboard
from falak_ml import leakage
from falak_ml import tables
from falak_ml import training
from falak_ml.calibration import beta
from falak_ml.calibration import blend
from falak_ml.calibration import isotonic
from falak_ml.calibration import validation
from falak_ml.conformal import bands
from falak_ml.conformal import online_aci
from falak_ml.conformal import pipeline
from falak_ml.conformal import venn_abers
from falak_ml.cv import disjoint
from falak_ml.cv import label_block_null
from falak_ml.cv import purged_kfold
from falak_ml.cv import sample_weights
from falak_ml.cv import walkforward
from falak_ml.labels import events
from falak_ml.labels import triple_barrier
from falak_ml.lockbox import local
from falak_ml.stats import dsr_pbo
from falak_ml.stats import ess

_D = decimal.Decimal
_HOUR = datetime.timedelta(hours=1)
_START = datetime.datetime(2025, 1, 6, 9, tzinfo=datetime.timezone.utc)
_TIMES = [_START + hour * _HOUR for hour in range(12)]
_ENDS = [time + _HOUR for time in _TIMES]


def _sales() -> pd.DataFrame:
    """Makes daily sales of two stores with a weekly pattern."""
    days = np.arange(120)
    rng = np.random.default_rng(0)
    parts = [
        pd.DataFrame(
            {
                "unique_id": store,
                "ds": pd.date_range("2026-01-01", periods=len(days)),
                "y": size * (2 + np.sin(days * 2 * np.pi / 7))
                + rng.normal(size=len(days)),
            }
        )
        for store, size in (("north", 50), ("south", 80))
    ]
    return pd.concat(parts, ignore_index=True)


def _flat(
    history: pd.DataFrame, future: pd.DataFrame, *, freq: str
) -> pd.DataFrame:
    """Forecasts the mean, as a model written by a user would."""
    assert freq == "D"
    return future[["unique_id", "ds"]].assign(prediction=history["y"].mean())


def automatic(folder: pathlib.Path) -> None:
    """Goes from a file to a forecast, then repeats it with saved settings."""
    source = folder / "sales.csv"
    _sales().to_csv(source, index=False)
    rows = assert_type(forecast.read_data(source), pd.DataFrame)
    clean = assert_type(forecast.clean_data(rows), forecast.CleanData)
    assert_type(clean.data, pd.DataFrame)
    assert_type(clean.changes, pd.DataFrame)
    assert_type(clean.notes, tuple[str, ...])
    assert_type(clean.freq, str | int)
    assert_type(clean.longest_gap, int)

    quick = {"preset": None, "models": ["seasonal", "ridge"]}
    result = forecast.auto(
        str(source), "1 week", quality="fast", pretrained=False, change=quick
    )
    assert_type(result, forecast.AutoResult)
    assert_type(result.forecast, pd.DataFrame)
    assert_type(result.choices, pd.DataFrame)
    assert_type(result.predictor, forecast.Predictor)
    assert_type(result.notes, tuple[str, ...])
    assert_type(str(result), str)
    report = result.trust
    assert report is not None
    assert_type(report.table, pd.DataFrame)
    assert_type(report.failures, tuple[str, ...])
    assert_type(result.save(folder / "run"), pathlib.Path)

    settings = forecast.Settings.load(folder / "run" / "settings.json")
    assert_type(settings, forecast.Settings)
    assert_type(settings.horizon, int | str)
    settings.save(str(folder / "again.json"))
    again = forecast.advanced(rows, settings, trust="none")
    assert_type(again, forecast.AutoResult)


def predictor(folder: pathlib.Path) -> None:
    """Trains, scores, saves and updates one predictor."""
    rows = _sales()
    dates = rows["ds"]
    past, later = rows[dates < "2026-04-24"], rows[dates >= "2026-04-24"]
    model = forecast.Predictor(horizon=7, freq="D", metric="mae")
    fitted = model.fit(
        past,
        {
            "weekly": forecast.regression(lags=(1, 7)),
            "ridge": forecast.regression(linear_model.Ridge()),
        },
        windows=3,
        calibration_windows=3,
    )
    assert_type(fitted, forecast.Predictor)
    assert_type(model.leaderboard(), pd.DataFrame)
    assert_type(model.fit_summary(), pd.DataFrame)
    assert_type(model.weights, dict[str, float])
    assert_type(model.choice, forecast.Choice | None)
    assert_type(model.make_future_dataframe(), pd.DataFrame)
    assert_type(model.predict(), pd.DataFrame)
    assert_type(model.predict_intervals(level=0.5), pd.DataFrame)
    assert_type(model.evaluate(later), pd.DataFrame)
    assert_type(model.validation_predictions(), pd.DataFrame)
    assert_type(model.trust_report(later), forecast.TrustReport)
    assert_type(model.origin, pd.Timestamp)

    model.save(folder / "sales.falak")
    restored = forecast.Predictor.load(str(folder / "sales.falak"))
    assert_type(restored, forecast.Predictor)
    ahead = later[later["ds"] < "2026-04-26"]
    assert_type(restored.update(ahead), forecast.Predictor)
    with forecast.PredictorStore(folder / "sales.falak") as store:
        assert_type(store, forecast.PredictorStore)
        assert_type(store.predict(), pd.DataFrame)

    market = pd.offsets.CustomBusinessDay(holidays=["2026-01-01"])
    assert_type(forecast.Predictor(3, freq=market), forecast.Predictor)


def models(folder: pathlib.Path) -> None:
    """Compares registered models with one written by the user."""
    rows = _sales()
    assert_type(forecast.model_names(), tuple[str, ...])
    lineup = {
        "mine": _flat,
        "weekly": forecast.seasonal(7),
        "theta": forecast.model("theta"),
    }
    history, future = rows[rows["ds"] < "2026-04-01"], rows.iloc[-14:]
    keys = future[["unique_id", "ds"]].assign(ds=pd.Timestamp("2026-04-01"))
    keys = keys.drop_duplicates()
    assert_type(lineup["weekly"](history, keys, freq="D"), pd.DataFrame)

    run = forecast.run(rows, lineup, horizon=7, windows=4)
    assert_type(run, forecast.Run)
    assert_type(run.leaderboard, pd.DataFrame)
    assert_type(run.future, pd.DataFrame)
    past = forecast.backtest(rows, lineup, horizon=7, windows=4)
    assert_type(past, pd.DataFrame)
    assert_type(forecast.predict(rows, lineup, horizon=7), pd.DataFrame)
    assert_type(forecast.scores(past), pd.DataFrame)
    verdict = forecast.compare_no_change(past)
    assert_type(verdict, forecast.NoChangeReport)
    assert_type(verdict.winners, tuple[str, ...])

    tuned = forecast.tune(
        rows,
        forecast.grid(forecast.seasonal, period=[7, 14]),
        horizon=7,
        windows=2,
        holdout=1,
    )
    assert_type(tuned, forecast.TuningResult)
    assert_type(tuned.best_model, str)
    assert_type(tuned.best_params, dict[str, Any])

    recipe = forecast.regression(lags=(1, 7))
    mixed = {"ridge": recipe, "demand": forecast.demand_model()}
    past = forecast.backtest(rows, mixed, horizon=7, windows=1)
    assert_type(forecast.rank(past, by=["horizon"]), pd.DataFrame)
    fitted = forecast.fit_regression(rows, recipe, horizon=7)
    assert_type(fitted, forecast.FittedRegression)
    assert_type(fitted.predict(), pd.DataFrame)
    scaled = forecast.transform(recipe, scale=True)
    assert_type(forecast.fit_regression(rows, scaled).predict(), pd.DataFrame)
    forecast.save_regression(fitted, folder / "ridge.falak")

    series = forecast.Components.from_frame(rows[["unique_id", "ds", "y"]])
    assert_type(series, forecast.Components)
    assert_type(series + 1, forecast.Components)
    assert_type(2 * series, forecast.Components)
    assert_type(series.components, tuple[str, ...])
    system = forecast.KalmanSystem(
        transition=[[1]],
        observation=[[1]],
        process_cov=[[1]],
        observation_cov=[[4]],
        initial_mean=[50],
        initial_cov=[[9]],
    )
    assert_type(system.filter([49.5, 51.0]).log_likelihood, float)


def table(folder: pathlib.Path) -> None:
    """Predicts one column of a table without dates."""
    rng = np.random.default_rng(0)
    calls = rng.poisson(2, 200)
    left = np.where(calls + rng.normal(0, 2, 200) > 2, "yes", "no")
    rows = pd.DataFrame({"calls": calls, "left": left})
    named = {"line": linear_model.LogisticRegression()}
    model = tables.TablePredictor("left")
    fitted = model.fit(rows[["calls", "left"]], named, folds=3, n_jobs=1)
    assert_type(fitted, tables.TablePredictor)
    assert_type(model.predict(rows), "pd.Series[Any]")
    assert_type(model.predict_chances(rows), pd.DataFrame)
    assert_type(model.leaderboard(), pd.DataFrame)
    assert_type(model.importance(rows), pd.DataFrame)
    assert_type(model.report(), str)
    model.save(folder / "table.falak")
    restored = tables.TablePredictor.load(folder / "table.falak", trusted=True)
    assert_type(restored, tables.TablePredictor)


def splits(folder: pathlib.Path) -> None:
    """Splits timed rows without overlap between training and test."""
    walk = walkforward.WalkForwardSplitter(
        train_window=5 * _HOUR, test_window=2 * _HOUR, step=_HOUR, embargo=_HOUR
    )
    fold = next(walk.split(_TIMES, label_ends=_ENDS))
    assert_type(fold, purged_kfold.FoldSplit)
    assert_type(fold.train_indices, tuple[int, ...])
    column = pd.Series(_TIMES)
    reusable = walk.as_sklearn(column, label_ends=column + _HOUR)
    assert_type(reusable.folds, tuple[purged_kfold.FoldSplit, ...])
    folds = purged_kfold.purged_kfold_indices(
        signal_ats=_TIMES, label_ends=_ENDS, n_splits=3
    )
    for train, test in folds:
        # Raises on an overlap.
        disjoint.assert_disjoint(train, test)
    weights = sample_weights.compute_sample_weights(_TIMES, label_ends=_ENDS)
    assert_type(weights, list[float])
    order = label_block_null.position_block_permutation(
        ["a", "a", "b"], random.Random(0)
    )
    assert_type(order, list[int])
    claims = local.LocalClaims(folder / "claims.db")
    day = datetime.date(2025, 1, 6)
    assert_type(claims(day, day), bool)


def chances(_: pathlib.Path) -> None:
    """Calibrates probabilities and puts ranges around numbers."""
    tenth = _D("0.1")
    bins = [
        isotonic.Bin(index, tenth * (2 * index + 1), tenth * (index + 2), 50)
        for index in range(5)
    ]
    curve = assert_type(isotonic.fit(bins), isotonic.Curve)
    assert_type(curve.knots, tuple[tuple[_D, _D], ...])
    assert_type(beta.fit(bins, max_slope=5), beta.BetaMap | None)
    chosen = beta.fit_calibrator(bins, isotonic_from=500, max_slope=5)
    assert_type(chosen, beta.BetaMap | isotonic.Curve)
    shares = {"a": _D("0.5"), "b": _D("0.5")}
    assert_type(blend.combine(shares, shares), _D | None)
    test = validation.wilcoxon([_D(value) for value in range(1, 9)])
    assert_type(test, validation.SignedRank)
    assert_type(test.p_value, float)

    labels = [0, 1] * 20
    scores = [0.2 + 0.5 * label for label in labels]
    fit = bands.fit_band(scores, labels, ["all"] * len(labels))
    assert_type(fit, bands.BandFit)
    assert_type(fit.pooled, venn_abers.VennAbersCalibrator)
    state = online_aci.OnlineACI(target_coverage=_D("0.8"))
    assert_type(state.target_coverage, _D)
    assert_type(pipeline.ConformalPipeline().controller, online_aci.OnlineACI)


def evidence(_: pathlib.Path) -> None:
    """Tests returns for luck and labels prices by their barriers."""
    rng = random.Random(0)
    returns = [_D(str(round(rng.gauss(0.01, 0.02), 6))) for _ in range(60)]
    assert_type(dsr_pbo.sharpe_from_returns(returns), _D)
    assert_type(dsr_pbo.compute_dsr(returns, n_trials=5), _D)
    assert_type(dsr_pbo.minimum_track_record(returns), int | None)
    trials = [returns, returns[::-1], returns[30:] + returns[:30]]
    assert_type(dsr_pbo.compute_pbo_cscv(trials, n_blocks=4), _D)
    assert_type(ess.bh_qvalues([_D("0.01"), _D("0.2")]), list[_D])
    effective = ess.kish_ess_deff([0, 1, 1, 0], axis_keys={"day": "aabb"})
    assert_type(effective, _D)

    bar = triple_barrier.Bar(_TIMES[1], high=_D(12), low=_D(9), close=_D(11))
    barriers = triple_barrier.TripleBarrierConfig(_D("0.1"), _D("0.2"), _HOUR)
    label = triple_barrier.apply_triple_barrier(
        entry_price=_D(10),
        direction="LONG",
        entry_at=_START,
        bars=[bar],
        config=barriers,
    )
    assert_type(label, triple_barrier.BarrierLabels | None)
    prices = pd.DataFrame(
        {"unique_id": "a", "ds": pd.date_range("2026-01-01", periods=9)}
    ).assign(open=10.0, high=11.0, low=9.0, close=10.0)
    marked = events.label_events(
        prices[["unique_id", "ds"]][:3], prices, holding=2, profit=0.2, stop=0.2
    )
    assert_type(marked, pd.DataFrame)


def trained(folder: pathlib.Path) -> None:
    """Loads a file of decisions, looks for leaks and ranks two models."""
    rng = np.random.default_rng(0)
    path = folder / "decisions.csv"
    days = pd.date_range("2025-01-01", periods=60, tz="UTC")
    pd.DataFrame(
        {
            "decision_time": days.map(lambda day: day.isoformat()),
            "available_at": days.map(lambda day: (day - _HOUR).isoformat()),
            "label_end": days.map(lambda day: day.isoformat()),
            "signal": rng.normal(size=60),
            "outcome": rng.normal(size=60),
        }
    ).to_csv(path, index=False)
    data = dataset.read_csv(path, features=["signal"], target="outcome")
    assert_type(data, dataset.Dataset)
    assert_type(data.features, tuple[str, ...])
    assert_type(leakage.scan(data), tuple[leakage.Finding, ...])
    result = training.evaluate(data, task="regression")
    assert_type(result, training.Evaluation)
    entries = leaderboard.evaluate(data)
    assert_type(entries, tuple[leaderboard.Entry, ...])


def refused(rows: pd.DataFrame) -> None:
    """Holds mistakes that a type checker must find. This never runs."""
    # pylint: disable=missing-kwoa

    def swapped(rows: pd.DataFrame, freq: str) -> pd.DataFrame:
        return rows.head(int(freq))

    forecast.read_data(3)  # type: ignore[arg-type]
    forecast.auto(rows, "1 week", quality=3)  # type: ignore[arg-type]
    forecast.advanced(rows, 7)  # type: ignore[arg-type]
    forecast.Settings.load(b"settings")  # type: ignore[arg-type]
    forecast.Predictor(horizon="7")  # type: ignore[arg-type]
    forecast.Predictor(horizon=7).fitt(rows)  # type: ignore[attr-defined]
    forecast.Predictor.load(3)  # type: ignore[arg-type]
    forecast.backtest(rows, horizon=7)  # type: ignore[call-arg]
    forecast.predict(
        rows, {"swapped": swapped}, horizon=7  # type: ignore[dict-item]
    )
    forecast.seasonal(7)(rows, rows)  # type: ignore[call-arg]
    tables.TablePredictor(3)  # type: ignore[arg-type]
    dsr_pbo.compute_dsr([0.1, 0.2])  # type: ignore[list-item]


SCENARIOS: tuple[abc.Callable[[pathlib.Path], None], ...] = (
    automatic,
    predictor,
    models,
    table,
    splits,
    chances,
    evidence,
    trained,
)
