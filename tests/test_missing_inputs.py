# SPDX-License-Identifier: SUL-1.0
"""Tests for the backup model that covers missing known inputs."""

import re
import warnings
import zipfile

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast

pytest.importorskip("sklearn")

_START = pd.Timestamp("2025-04-30")
_KEYS = ["unique_id", "ds"]


def _panel(days=140, promo=8.0):
    """Returns three series that rise by a fixed amount on promo days."""
    rng = np.random.default_rng(0)
    parts = []
    for level, name in ((20, "a"), (30, "b"), (40, "c")):
        dates = pd.date_range(_START - pd.Timedelta(days - 20, "D"), None, days)
        flag = rng.integers(0, 2, days).astype(float)
        temp = rng.normal(size=days)
        parts.append(
            pd.DataFrame(
                {
                    "unique_id": name,
                    "ds": dates,
                    "promo": flag,
                    "temp": temp,
                    "known_at": dates - pd.Timedelta(30, "D"),
                    "y": level + promo * flag + temp + rng.normal(size=days),
                }
            )
        )
    return pd.concat(parts, ignore_index=True)


def _models():
    return {
        "ridge": forecast.regression(lags=(1, 2, 3)),
        "naive": forecast.seasonal(1),
    }


_ALL = _panel()
_TRAIN = _ALL[_ALL["ds"] < _START].reset_index(drop=True)


def _future(origin=_START, horizon=4):
    end = origin + pd.Timedelta(horizon, "D")
    rows = _ALL[_ALL["ds"].between(origin, end, inclusive="left")]
    return rows.drop(columns="y").reset_index(drop=True)


def _fit(known, missing="raise", **options):
    options = {"windows": 3, "calibration_windows": 4, **options}
    model = forecast.Predictor(
        4, known=known, metric="mae", missing_inputs=missing
    )
    return model.fit(_TRAIN, _models(), **options)


@pytest.fixture(name="fitted", scope="module")
def _fitted():
    """Fits the option next to the two predictors it should combine."""
    return {
        "both": _fit(["promo", "temp"], ["promo"]),
        "main": _fit(["promo", "temp"]),
        "backup": _fit(["temp"]),
        "all": _fit(["promo", "temp"], "fallback"),
        "none": _fit([]),
    }


def _same(result, expected, rows=slice(None)):
    """Compares forecasts without the column that marks the backup."""
    left = result.drop(columns="fallback", errors="ignore").loc[rows]
    pd.testing.assert_frame_equal(left, expected.loc[rows])


def test_complete_inputs_leave_every_forecast_as_it_was(fitted):
    result = fitted["both"].predict(_future())
    assert not result["fallback"].any()
    _same(result, fitted["main"].predict(_future()))
    assert "fallback" not in fitted["main"].predict(_future())


def test_a_missing_value_uses_a_model_that_never_saw_the_input(fitted):
    future = _future()
    future.loc[5, "promo"] = np.nan
    result = fitted["both"].predict(future)
    assert result.index[result["fallback"]].tolist() == [5]
    _same(result, fitted["backup"].predict(_future()), [5])
    others = [0, 1, 2, 3, 4, 8, 9, 10, 11]
    _same(result, fitted["main"].predict(_future()), others)
    # Rows 6 and 7 follow the gap in series b and know their own promo.
    history = _TRAIN[_TRAIN["unique_id"] == "b"]
    guess = future.fillna({"promo": history["promo"].mean()})
    _same(result, fitted["main"].predict(guess), [6, 7])


def _late(future, stamp):
    return future.assign(
        known_at=future["known_at"].mask(future.index == 2, stamp)
    )


@pytest.mark.parametrize(
    ("change", "lost"),
    [
        (lambda rows: rows.assign(promo=rows["promo"].astype(str)), []),
        (lambda rows: rows.drop(index=[2, 7]), [2, 7]),
        (lambda rows: rows.sample(frac=1, random_state=0).iloc[:-1], [5]),
        (lambda rows: rows.drop(columns="temp"), range(12)),
        (lambda rows: rows.iloc[:0], range(12)),
        (lambda rows: None, range(12)),
        (lambda rows: _late(rows, _START), [2]),
        (lambda rows: _late(rows, pd.NaT), [2]),
        (lambda rows: _late(rows, _START - pd.Timedelta(1, "s")), []),
        (
            lambda rows: rows.assign(
                temp=rows["temp"].astype(object).mask(rows.index == 3, "")
            ),
            [3],
        ),
    ],
)
def test_every_kind_of_missing_input_is_found(fitted, change, lost):
    result = fitted["all"].predict(change(_future()))
    lost = list(lost)
    assert result.index[result["fallback"]].tolist() == lost
    _same(result, fitted["none"].predict(), lost)
    if not lost:
        _same(result, fitted["main"].predict(_future()))


@pytest.mark.parametrize("method", ["predict_intervals", "predict_quantiles"])
def test_ranges_come_from_the_errors_of_the_model_in_use(fitted, method):
    future = _future()
    future.loc[[3, 11], "promo"] = np.nan
    result, main, backup = (
        getattr(fitted[name], method)(rows)
        for name, rows in (
            ("both", future),
            ("main", _future()),
            ("backup", _future()),
        )
    )
    lost = result["fallback"].to_numpy()
    first = result[_KEYS].apply(tuple, axis=1)
    dates = future.loc[[3, 11], _KEYS].apply(tuple, axis=1)
    np.testing.assert_array_equal(lost, first.isin(dates))
    _same(result, backup, lost)
    _same(result, main, ~lost)


def test_one_named_model_falls_back_to_its_own_counterpart(fitted):
    future = _future().assign(promo=np.nan)
    result = fitted["both"].predict(future, model="ridge")
    _same(result, fitted["backup"].predict(_future(), model="ridge"))
    with pytest.raises(ValueError, match="Unknown model: 'rigde'"):
        fitted["both"].predict(future, model="rigde")


def test_inputs_that_must_not_be_missing_still_stop_the_forecast(fitted):
    future = _future()
    future.loc[[4, 6], "temp"] = np.nan
    message = (
        r"temp requires finite numeric values.* Missing or unreadable for b on "
        r"2025-04-30 and 2025-05-02. Missing or published too late: temp in 2 "
        r"of 12 future rows. Fill in the values, or create the predictor with "
        r'missing_inputs="fallback" to forecast such rows with a second model'
    )
    for name in ("both", "main", "backup"):
        with pytest.raises(ValueError, match=message):
            fitted[name].predict(future)
        with pytest.raises(ValueError, match=message):
            fitted[name].predict_intervals(future)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda rows: None, "known features. .* promo, temp in 12 of 12"),
        (lambda rows: rows.iloc[1:], "one row per .* promo, temp in 1 of 12"),
        (lambda rows: _late(rows, _START), "before origin. .* in 1 of 12"),
        (lambda rows: rows.drop(columns="promo"), "'promo'.*: promo in 12 of"),
        (lambda rows: rows.assign(y=1), "without y$"),
        (lambda rows: rows.assign(promo="yes"), "values.*'yes'(?!.*fallback)"),
    ],
)
def test_without_a_backup_the_error_names_the_rows(fitted, change, message):
    with pytest.raises(ValueError, match=message):
        fitted["main"].predict(change(_future()))


def test_wrong_rows_are_not_mistaken_for_missing_ones(fitted):
    model, future = fitted["all"], _future()
    later = future.assign(ds=future["ds"] + pd.Timedelta(1, "D"))
    with pytest.raises(ValueError, match="row, a on 2025-05-04. make"):
        model.predict(later)
    month = future.assign(ds=future["ds"] + pd.Timedelta(30, "D"))
    with pytest.raises(ValueError, match="row, a on 2025-05-30. make"):
        model.predict(month)
    longer = pd.concat([future.iloc[1:], month])
    pd.testing.assert_frame_equal(
        model.predict(longer), model.predict(future.iloc[1:])
    )
    with pytest.raises(
        ValueError, match="repeated future row, a on 2025-04-30"
    ):
        model.predict(pd.concat([future, future.iloc[:1]]))
    with pytest.raises(ValueError, match="Missing columns: .'known_at'"):
        model.predict(future.drop(columns="known_at"))
    with pytest.raises(ValueError, match="promo requires finite numeric"):
        model.predict(future.assign(promo="yes"))


def _step(origin, days):
    end = origin + pd.Timedelta(days, "D")
    return _ALL[_ALL["ds"].between(origin, end, inclusive="left")].copy()


def test_updates_go_on_when_an_input_never_arrives():
    both, main, backup = (
        _fit(known, missing, calibration_windows=0)
        for known, missing in (
            (["promo", "temp"], ["promo"]),
            (["promo", "temp"], "raise"),
            (["temp"], "raise"),
        )
    )
    rows = _step(_START, 2)
    lost = (rows["unique_id"] == "c") & (rows["ds"] == _START)
    with pytest.warns(
        UserWarning, match="Missing promo in 1 of 6 new rows. The"
    ):
        assert both.update(rows.assign(promo=rows["promo"].mask(lost))) is both
    usual = _TRAIN.loc[_TRAIN["unique_id"] == "c", "promo"].mean()
    main.update(rows.assign(promo=rows["promo"].mask(lost, usual)))
    backup.update(rows)
    origin = _START + pd.Timedelta(2, "D")
    future = _future(origin)
    gap = future.assign(promo=future["promo"].mask(future.index == 11))
    for change in (lambda model: model, lambda model: model.refit_full()):
        result = change(both).predict(gap)
        assert result["fallback"].sum() == 1
        _same(result, change(main).predict(future), range(11))
        _same(result, change(backup).predict(future), [11])


def test_an_update_without_any_inputs_keeps_the_dates_valid():
    model = _fit(["promo", "temp"], "fallback", calibration_windows=0)
    rows = _step(_START, 2).drop(columns=["promo", "temp", "known_at"])
    with pytest.warns(UserWarning, match="Missing promo, temp in 6 of 6"):
        model.update(rows)
    origin = _START + pd.Timedelta(2, "D")
    assert model.origin == origin
    assert not model.predict(_future(origin))["fallback"].any()
    # A test forecast may start inside the gap, because the averages were known
    # before the first of its rows.
    gap = _step(origin, 8).drop(columns=["promo", "temp", "known_at"])
    with pytest.warns(UserWarning, match="Missing promo, temp in 24 of 24"):
        refreshed = forecast.refresh_predictor(model, gap, windows=2)
    assert refreshed.origin == origin + pd.Timedelta(8, "D")
    assert refreshed.predict(None)["fallback"].all()


def test_transfer_moves_both_models(fitted):
    names = {"a": "x", "b": "y", "c": "z"}
    data = _TRAIN.assign(unique_id=_TRAIN["unique_id"].map(names))
    future = _future().assign(
        unique_id=lambda rows: rows["unique_id"].map(names)
    )
    gap = future.assign(promo=future["promo"].mask(future.index < 4))
    both, main, backup = (
        fitted[name].transfer(data) for name in ("both", "main", "backup")
    )
    result = both.predict(gap)
    _same(result, backup.predict(future), range(4))
    _same(result, main.predict(future), range(4, 12))
    assert fitted["both"].predict(_future())["unique_id"].iloc[0] == "a"


def test_a_saved_predictor_keeps_its_backup(fitted, tmp_path):
    path, future = tmp_path / "model", _future()
    future.loc[0, "promo"] = np.nan
    expected = fitted["both"].predict_intervals(future)
    fitted["both"].save(path)
    opened = forecast.Predictor.load(path)
    pd.testing.assert_frame_equal(opened.predict_intervals(future), expected)
    assert str(opened.fallback_report()) == str(
        fitted["both"].fallback_report()
    )
    with forecast.PredictorStore(path) as store:
        pd.testing.assert_frame_equal(store.predict_intervals(future), expected)

    # A backup from another predictor doesn't fit these settings.
    fitted["all"].save(tmp_path / "other")
    with (
        zipfile.ZipFile(path) as one,
        zipfile.ZipFile(tmp_path / "other") as two,
        zipfile.ZipFile(tmp_path / "mixed", "w") as mixed,
    ):
        for name in one.namelist():
            source = two if name == "backup" else one
            mixed.writestr(name, source.read(name))
    with pytest.raises(ValueError, match="backup have different settings"):
        forecast.Predictor.load(tmp_path / "mixed")


def test_an_input_that_a_date_does_not_use_may_be_missing_there():
    model = forecast.Predictor(
        4,
        known=["promo", "temp"],
        known_by_horizon={3: ["temp"], 4: []},
        metric="mae",
        missing_inputs="fallback",
    )
    recipe = forecast.regression(lags=(1, 2, 3), strategy="direct")
    model.fit_single(_TRAIN, recipe)
    future = _future().assign(promo=np.nan)
    marks = model.predict(future)["fallback"].to_numpy().reshape(3, 4)
    np.testing.assert_array_equal(marks, [[True, True, False, False]] * 3)
    future = _future().assign(temp=np.nan)
    marks = model.predict(future)["fallback"].to_numpy().reshape(3, 4)
    np.testing.assert_array_equal(marks, [[True, True, True, False]] * 3)


def test_integer_steps_find_the_same_gaps():
    days = (_ALL["ds"] - _ALL["ds"].min()).dt.days
    data = _ALL.assign(ds=days, known_at=days - 30)
    train, future = data[days < 120], data[days.between(120, 123)]
    future = future.drop(columns="y").reset_index(drop=True)
    model = forecast.Predictor(
        4, freq=1, known=["promo"], metric="mae", missing_inputs="fallback"
    ).fit(train, _models(), windows=2)
    result = model.predict(future.assign(promo=future["promo"].mask(days < 0)))
    assert not result["fallback"].any()
    result = model.predict(future.drop(index=6))
    assert result.loc[result["fallback"], "ds"].tolist() == [122]
    plain = forecast.Predictor(4, freq=1, known=["promo"], metric="mae")
    plain.fit(train, _models(), windows=2)
    with pytest.raises(
        ValueError, match="row for b on 122.* 1 of 12 future rows"
    ):
        plain.predict(future.drop(index=6))


def test_a_live_predictor_marks_its_forecasts(tmp_path):
    model = _fit(["promo", "temp"], ["promo"], calibration_windows=0)
    live = forecast.LivePredictor(model)
    future = _future()
    future.loc[9, "promo"] = np.nan
    result = live.predict(future)
    assert result.index[result["fallback"]].tolist() == [9]
    # Its own weights blend the backup of each member.
    expected = sum(
        weight * model.predict(future, model=name)["prediction"]
        for name, weight in live.weights.items()
    )
    np.testing.assert_allclose(result["prediction"], expected)
    assert "fallback" not in live.forecasts
    live.update(_step(_START, 4))
    result = live.predict(_future(live.origin))
    assert not result["fallback"].any()
    live.save(tmp_path / "live")
    opened = forecast.LivePredictor.load(tmp_path / "live")
    pd.testing.assert_frame_equal(opened.forecasts, live.forecasts)


def test_the_report_measures_the_cost_of_a_missing_promo(fitted):
    """A promo adds 8 on half of the days, so guessing costs 4 each day."""
    report = fitted["both"].fallback_report()
    rows, others = (
        fitted[name].validation_predictions().query("model == 'ensemble'")
        for name in ("main", "backup")
    )
    first, second = (
        (part["prediction"] - part["actual"]).abs().groupby(part["horizon"])
        for part in (rows, others)
    )
    table = report.table.set_index("horizon")
    np.testing.assert_allclose(table["error"][1:], first.mean())
    np.testing.assert_allclose(table["backup_error"][1:], second.mean())
    main, backup = first.obj.mean(), second.obj.mean()
    assert report.extra == pytest.approx(backup / main - 1)
    assert table["extra"]["all"] == pytest.approx(backup / main - 1)
    assert 3.2 < backup < 4.8 and main < 1.3
    text = f"Without promo the error is {report.extra:.1%} higher on 3 past"
    assert text in str(report) and "rough number" in report.verdict


def test_the_report_gives_a_range_once_there_are_enough_dates():
    options = {"windows": 20, "calibration_windows": 0, "step": 4}
    report = _fit(["promo"], "fallback", **options).fallback_report()
    text = report.verdict
    low, high = re.search(
        r"The 95% range is (\d+)% to (\d+)%\.$", text
    ).groups()
    assert int(low) < 100 * report.extra < int(high) < 3 * int(low)


def test_one_series_needs_no_name():
    data = _TRAIN[_TRAIN["unique_id"] == "a"].drop(columns="unique_id")
    model = forecast.Predictor(
        4, known=["promo"], metric="mae", missing_inputs="fallback"
    ).fit(data, _models(), windows=2)
    future = _future().iloc[:4].drop(columns="unique_id")
    assert (
        model.predict(future.iloc[1:])["fallback"].tolist()
        == [True] + [False] * 3
    )
    new = _step(_START, 1).iloc[:1].drop(columns=["unique_id", "promo"])
    with pytest.warns(UserWarning, match="Missing promo in 1 of 1 new"):
        model.update(new)


def test_the_report_says_when_an_input_does_not_help():
    data = _panel(promo=0.0)
    model = forecast.Predictor(
        4, known=["promo"], metric="mae", missing_inputs="fallback"
    )
    model.fit(data, {"naive": forecast.seasonal(1)}, windows=2)
    assert (
        "promo made no difference on 2 past" in model.fallback_report().verdict
    )
    ridge = {"ridge": forecast.regression(lags=(1, 2, 3))}
    report = model.fit(data, ridge, windows=2).fallback_report()
    assert (report.extra < 0) == ("out of known" in report.verdict)


def _exact(history, future, *, freq):
    """Knows that a promo sells the day of the month, and else nothing."""
    del history, freq
    promo = future["promo"] if "promo" in future else 0.0
    return future.assign(prediction=promo * future["ds"].dt.day)


def test_the_report_copes_with_a_perfect_main_model():
    model = forecast.Predictor(
        4, known=["promo"], metric="mae", missing_inputs="fallback"
    )
    data = _TRAIN.assign(y=_TRAIN["promo"] * _TRAIN["ds"].dt.day)
    model.fit(data, {"own": _exact}, windows=2)
    report = model.fallback_report()
    assert report.verdict == "Only the model with promo made no error on 2 " + (
        "past forecast dates."
    )
    assert report.table["error"].eq(0).all() and report.extra == np.inf


def test_the_report_needs_a_backup_and_past_dates(fitted):
    with pytest.raises(ValueError, match='missing_inputs="fallback"'):
        fitted["main"].fallback_report()
    model = forecast.Predictor(4, known=["promo"], missing_inputs="fallback")
    model.fit_single(_TRAIN, forecast.regression(lags=(1, 2, 3)))
    with pytest.raises(ValueError, match="instead of fit_single"):
        model.fallback_report()


@pytest.mark.parametrize(
    ("known", "choice", "message"),
    [
        (["promo"], "fallbak", "not 'fallbak'"),
        (["promo"], ["price"], r"listed in known, not \['price'\]"),
        (["promo"], [], "listed in known"),
        ([], "fallback", "listed in known"),
    ],
)
def test_wrong_options_are_explained(known, choice, message):
    with pytest.raises(ValueError, match=message):
        forecast.Predictor(4, known=known, missing_inputs=choice)


def test_a_backup_that_cannot_be_fitted_changes_nothing():
    def needs_promo(history, future, *, freq):
        del freq
        if "promo" not in future:
            raise ValueError("where is promo")
        return future[_KEYS].assign(prediction=history["y"].mean())

    model = _fit(["promo", "temp"], ["promo"], calibration_windows=0)
    before = model.predict(_future())
    with pytest.raises(ValueError, match="without promo: .*where is promo"):
        model.fit(_TRAIN, {"needs": needs_promo}, windows=2)
    pd.testing.assert_frame_equal(model.predict(_future()), before)


def test_tools_without_a_backup_refuse_the_option(fitted):
    model = fitted["all"]
    for name, call in {
        "adapt_predictor": lambda: forecast.adapt_predictor(
            model, _TRAIN, windows=2
        ),
        "tune_predictor": lambda: forecast.tune_predictor(_TRAIN, model),
        "tune_portfolio": lambda: forecast.tune_portfolio(_TRAIN, model),
        "refit_predictor": lambda: forecast.refit_predictor(model),
        "fit_quantiles": lambda: model.fit_quantiles(_TRAIN),
        "StaggeredPredictor": lambda: forecast.StaggeredPredictor(model),
    }.items():
        text = f"{name} needs a Predictor without missing_inputs"
        with pytest.raises(ValueError, match=text):
            call()


def test_compact_predictor_keeps_the_backup(fitted):
    future = _future().assign(promo=np.nan)
    small = forecast.compact_predictor(fitted["both"])
    pd.testing.assert_frame_equal(
        small.predict(future), fitted["both"].predict(future)
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert small.update(_step(_START, 1)) is small
