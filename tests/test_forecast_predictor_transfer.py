# SPDX-License-Identifier: SUL-1.0
"""Tests transferring a selected ensemble to entirely new time series."""

import json
import zipfile

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast

pytest.importorskip("sklearn")


def _panel(prefix, n_series, n_steps):
    """Returns staggered series with a weekly promotion announced in advance."""
    tables = []
    for pos in range(n_series):
        dates = pd.date_range("2025-01-01", periods=n_steps)[pos:]
        promo = dates.day_of_week == pos
        signal = np.cos(dates.day_of_year * (pos + 1))
        tables.append(
            pd.DataFrame(
                {
                    "unique_id": f"{prefix}{pos}",
                    "ds": dates,
                    "y": 100 * pos + signal + promo * 10 + dates.day_of_year,
                    "promo": promo.astype(float),
                    "known_at": dates - pd.Timedelta(7, "D"),
                    "signal": signal,
                    "size": 1 + pos,
                    "group": ("large", "small")[pos % 2],
                    "wt": 2 + pos,
                }
            )
        )
    return pd.concat(tables, ignore_index=True)


@pytest.fixture(scope="module", name="source")
def source_predictor():
    """Selects between pooled models and keeps nine errors for each lead."""
    models = {
        "stack": forecast.regression(strategy="stacked"),
        "direct": forecast.regression(lags=(1, 3), strategy="direct"),
    }
    return forecast.Predictor(
        2,
        known=("promo",),
        static=("size",),
        categorical=("group",),
        past=("signal",),
        sample_weight="wt",
        metric="mae",
    ).fit(
        _panel("shop", 3, 46),
        models=models,
        windows=2,
        calibration_windows=3,
    )


def _observed(model, prefix="new", count=2):
    """Returns exactly the next two steps for an evaluation or an update."""
    table = _panel(prefix, count, 55)
    return table[
        table.ds.between(model.origin, model.origin + pd.Timedelta(1, "D"))
    ]


def test_transfer_ensemble_without_retraining(source):
    """Each prediction matches the underlying model with fresh lag state."""
    history = _panel("new", 2, 48)
    original = source.make_future_dataframe()
    result = source.transfer(history.iloc[::-1])
    assert result.origin == source.origin + pd.Timedelta(2, "D")
    assert source.weights == result.weights
    assert source.search_report == result.search_report
    pd.testing.assert_frame_equal(source.leaderboard(), result.leaderboard())
    pd.testing.assert_frame_equal(
        source.validation_predictions(), result.validation_predictions()
    )
    pd.testing.assert_frame_equal(
        source.calibration_predictions(), result.calibration_predictions()
    )
    observed = _observed(result)
    future = observed.drop(columns="y")
    expected = np.zeros(len(observed))
    for name, weight in source.weights.items():
        model = source.get_model(name).transfer(history)
        single = model.predict(future=future)
        np.testing.assert_array_equal(
            single.prediction, result.predict(future, model=name).prediction
        )
        expected += weight * single.prediction
    np.testing.assert_allclose(result.predict(future).prediction, expected)
    assert set(result.evaluate(observed).model) == set(source.model_names)
    pd.testing.assert_frame_equal(original, source.make_future_dataframe())


def _future(model, **kwargs):
    """Returns only the information available at forecast time."""
    return _observed(model, **kwargs).drop(columns="y")


def test_source_intervals_require_explicit_pooling(source, tmp_path):
    """A new series has no own calibration errors at transfer time."""
    history = _panel("new", 2, 46)
    result = source.transfer(history)
    future = _future(result)
    path = tmp_path / "transferred.falak"
    result.save(path)
    loaded = forecast.Predictor.load(path)
    for predictor in (result, loaded):
        with pytest.raises(ValueError, match="use_source_calibration"):
            predictor.predict_intervals(future)
        with pytest.raises(ValueError, match="use_source_calibration"):
            predictor.predict_quantiles(future)
    shared = source.transfer(history, use_source_calibration=True)
    with pytest.raises(ValueError, match="No calibration for this unique_id"):
        shared.predict_intervals(future, by=("unique_id",))
    table = shared.predict_intervals(future, by=("horizon",))
    calibration = source.calibration_predictions()
    errors = calibration[calibration.model == "ensemble"]
    residual = errors.actual - errors.prediction
    by_lead = residual.groupby(errors.horizon)
    assert (table.n_calibration == 9).all()
    np.testing.assert_allclose(
        table.lower, table.prediction + table.horizon.map(by_lead.min())
    )
    np.testing.assert_allclose(
        table.upper, table.prediction + table.horizon.map(by_lead.max())
    )


def test_archive_roundtrip_and_update(source, tmp_path):
    """Advances a restored transferred model without altering its source."""
    original = source.origin
    fresh = source.transfer(_panel("new", 2, 48), use_source_calibration=True)
    path = tmp_path / "model.falak"
    fresh.save(path)
    result = forecast.Predictor.load(path)
    assert source.weights == result.weights
    evidence = source.calibration_predictions()
    pd.testing.assert_frame_equal(evidence, result.calibration_predictions())
    observed = _observed(result)
    future = observed.drop(columns="y")
    pd.testing.assert_frame_equal(
        fresh.predict_quantiles(future), result.predict_quantiles(future)
    )
    result.update(observed)
    # An incremental update keeps the target scale at the transfer date.
    # Compare against the in-memory update, not a later transfer.
    assert fresh.origin < result.origin
    expected = fresh.update(observed)
    future = _future(result)
    pd.testing.assert_frame_equal(
        expected.predict_intervals(future), result.predict_intervals(future)
    )
    result.save(path)
    loaded = forecast.Predictor.load(path)
    pd.testing.assert_frame_equal(
        loaded.predict_intervals(future), result.predict_intervals(future)
    )
    assert source.origin == original
    with pytest.raises(ValueError, match="new series IDs"):
        loaded.transfer(_panel("shop", 1, 50))
    result.refit_full()
    loaded.update(_observed(loaded), refit=True)
    for model in (result, loaded):
        with pytest.raises(ValueError, match="new series IDs"):
            model.transfer(_panel("shop", 1, 52))
        model.save(path)
        reloaded = forecast.Predictor.load(path)
        future = _future(model)
        pd.testing.assert_frame_equal(
            model.predict(future), reloaded.predict(future)
        )


def test_repeated_transfer_resets_permission(source):
    """A decision to share errors applies only to its destination panel."""
    first = source.transfer(_panel("new", 2, 46), use_source_calibration=True)
    result = first.transfer(_panel("third", 1, 46))
    with pytest.raises(ValueError, match="use_source_calibration"):
        result.predict_intervals(_future(result, prefix="third", count=1))
    for prefix in ("shop", "new", "third"):
        with pytest.raises(ValueError, match="new series IDs"):
            result.transfer(_panel(prefix, 1, 46))


def test_transfer_without_calibration(tmp_path):
    """Source archives need no new metadata when no errors were retained."""
    source_panel = _panel("shop", 3, 46)
    model = forecast.Predictor(2).fit(
        source_panel, models={"ridge": forecast.regression()}, windows=1
    )
    history = _panel("new", 2, 46)
    with pytest.raises(ValueError, match="calibration_windows"):
        model.transfer(history, use_source_calibration=True)
    target = model.transfer(history)
    path = tmp_path / "model.falak"
    target.save(path)
    loaded = forecast.Predictor.load(path)
    pd.testing.assert_frame_equal(loaded.predict(), target.predict())


def test_transfer_guards(source):
    """Checks dating, schema, lag length and feature availability."""
    panel = _panel("new", 2, 46)
    with pytest.raises(ValueError, match="boolean"):
        source.transfer(panel, use_source_calibration="yes")
    with pytest.raises(ValueError, match="precede"):
        source.transfer(_panel("new", 2, 45))
    with pytest.raises(ValueError, match="unknown category"):
        source.transfer(panel.assign(group="other"))
    with pytest.raises(ValueError, match="available_at|released"):
        source.transfer(panel.assign(available_at=source.origin))
    with pytest.raises(ValueError, match="known_at"):
        source.transfer(panel.assign(known_at=source.origin))
    with pytest.raises(ValueError, match="wt|weight"):
        source.transfer(panel.drop(columns="wt"))
    with pytest.raises(ValueError):
        source.transfer(panel[panel.ds == panel.ds.max()])
    result = source.transfer(panel)
    with pytest.raises(ValueError, match="strictly before"):
        result.predict(_future(result).assign(known_at=result.origin))


def test_reject_corrupt_sources(source, tmp_path):
    """The archive cannot silently change or discard calibration evidence."""
    path = tmp_path / "source.falak"
    source.transfer(_panel("new", 2, 46)).save(path)
    with zipfile.ZipFile(path) as bundle:
        files = {name: bundle.read(name) for name in bundle.namelist()}
    for field, value in (
        ("use_source_calibration", 1),
        ("calibration_history", None),
        ("calibration", None),
        ("y", -9999),
        ("unique_id", "unknown"),
    ):
        metadata = json.loads(files["predictor.json"])
        if field in ("y", "unique_id"):
            table = metadata["calibration_history"]
            table["data"][0][table["columns"].index(field)] = value
        else:
            metadata[field] = value
        with zipfile.ZipFile(path, "w") as bundle:
            for name, data in files.items():
                if name == "predictor.json":
                    data = json.dumps(metadata).encode()
                bundle.writestr(name, data)
        with pytest.raises(ValueError, match="Invalid predictor archive"):
            forecast.Predictor.load(path)


def test_conflicting_transfers(source, tmp_path):
    """Rejects archives spliced from different source panels."""
    path = tmp_path / "member.falak"
    panel = _panel("new", 2, 46)
    source.transfer(panel).save(path)
    with zipfile.ZipFile(path) as bundle:
        files = {name: bundle.read(name) for name in bundle.namelist()}
    source.transfer(_panel("extra", 1, 46)).transfer(panel).save(path)
    with zipfile.ZipFile(path) as bundle:
        files["0.model"] = bundle.read("0.model")
    with zipfile.ZipFile(path, "w") as bundle:
        for name, data in files.items():
            bundle.writestr(name, data)
    with pytest.raises(ValueError, match="across members"):
        forecast.Predictor.load(path)


@pytest.mark.parametrize("transferred", [True, False])
def test_invalid_validation_ids(source, tmp_path, transferred):
    """Evidence must cover source IDs even after an ID change."""
    path = tmp_path / "predictor.falak"
    model = source.transfer(_panel("new", 2, 46)) if transferred else source
    model.save(path)
    with zipfile.ZipFile(path) as bundle:
        files = {name: bundle.read(name) for name in bundle.namelist()}
    metadata = json.loads(files["predictor.json"])
    table = metadata["validation"]
    index = table["columns"].index("unique_id")
    first = table["data"][0][index]
    for row in table["data"]:
        if row[index] == first:
            row[index] = "unrelated"
    files["predictor.json"] = json.dumps(metadata).encode()
    with zipfile.ZipFile(path, "w") as bundle:
        for name, data in files.items():
            bundle.writestr(name, data)
    with pytest.raises(ValueError, match="transfer"):
        forecast.Predictor.load(path)
