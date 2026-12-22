# SPDX-License-Identifier: SUL-1.0
"""Verify rolling calibration against manual ranks and release cutoffs."""

import copy
import json
import zipfile

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast


def _data():
    """Builds two series with unequal starts and one late observation."""
    x = np.arange(60)
    dates = pd.date_range("2024-01-01", periods=len(x))
    frame = pd.concat(
        [
            pd.DataFrame(
                {
                    "unique_id": name,
                    "ds": dates,
                    "available_at": dates,
                    "y": x + (index + 1) * np.sin(x / 3 + index),
                }
            ).iloc[index * 3 :]
            for index, name in enumerate("ab")
        ],
        ignore_index=True,
    )
    frame.loc[
        (frame.ds == dates[-13]) & (frame.unique_id == "b"), "available_at"
    ] = dates[-12]
    observed = frame.loc[frame.ds >= dates[-2]]
    return frame.drop(index=observed.index), observed


def _fit(train, **kwargs):
    return forecast.Predictor(2).fit(
        train,
        models={
            "short": forecast.regression(lags=(1, 2)),
            "long": forecast.regression(lags=(1, 7), strategy="stacked"),
        },
        windows=2,
        step=1,
        calibration_windows=5,
        **kwargs,
    )


@pytest.fixture(scope="module", name="calibrated")
def _calibrated():
    """Reuses a read-only predictor across distribution tests."""
    return _fit(_data()[0])


def test_selection_and_first_origin_are_isolated(calibrated):
    """Changing a hidden label can only change subsequent forecasts."""
    train, _ = _data()
    prior = calibrated.validation_predictions()
    held = calibrated.calibration_predictions()
    first = held.origin.min()
    assert first == pd.Timestamp("2024-02-18")
    assert prior.available_at.max() < first
    assert prior.ds.max() == pd.Timestamp("2024-02-16")
    assert held.available_at.max() < calibrated.origin
    assert held.origin.nunique() == 5
    assert not held.duplicated(["unique_id", "ds", "model"]).any()

    train.loc[train.available_at >= first, "y"] += 5000
    altered = _fit(train)
    assert calibrated.weights == altered.weights
    pd.testing.assert_frame_equal(prior, altered.validation_predictions())
    other = altered.calibration_predictions()
    mask = held.origin == first
    pd.testing.assert_series_equal(
        held.loc[mask, "prediction"], other.loc[mask, "prediction"]
    )
    assert not held.loc[~mask, "prediction"].equals(
        other.loc[~mask, "prediction"]
    )
    held["prediction"] = np.nan
    assert calibrated.calibration_predictions().prediction.notna().all()


@pytest.mark.parametrize("model", ["ensemble", "short", "long"])
def test_signed_model_ranks(calibrated, model):
    """For n=10, lower 10%, median and upper 70% use ranks 1, 6, 8."""
    held = calibrated.calibration_predictions()
    options = {"model": model, "by": ("horizon",)}
    bands = calibrated.predict_intervals(level=0.6, lower_tail=0.25, **options)
    grid = calibrated.predict_quantiles(quantiles=(0.7, 0.1, 0.5), **options)
    assert set(grid.n_calibration) == set(bands.n_calibration) == {10}
    for row in bands.itertuples():
        group = held[(held.model == model) & (held.horizon == row.horizon)]
        residuals = np.sort(group.actual - group.prediction)
        assert row.lower == pytest.approx(row.prediction + residuals[0])
        assert row.upper == pytest.approx(row.prediction + residuals[7])
        values = grid[
            (grid.unique_id == row.unique_id) & (grid.ds == row.ds)
        ].set_index("quantile")["prediction"]
        np.testing.assert_allclose(
            values.loc[[0.1, 0.5, 0.7]], row.prediction + residuals[[0, 5, 7]]
        )


@pytest.mark.parametrize(
    ("by", "size"),
    [((), 20), (("unique_id",), 10), (("horizon", "unique_id"), 5)],
)
def test_groups_and_evaluation(calibrated, by, size):
    """Evaluation joins held-out outcomes by key even on shuffled inputs."""
    _, observed = _data()
    grid = calibrated.predict_quantiles(by=by, quantiles=(0.5,))
    bands = calibrated.predict_intervals(level=0.6, by=by)
    assert set(grid.n_calibration) == set(bands.n_calibration) == {size}
    qs = calibrated.evaluate_quantiles(
        observed.iloc[::-1], by=by, quantiles=(0.5,)
    )
    diagnostics = calibrated.evaluate_intervals(
        observed.iloc[::-1], level=0.6, by=by
    )
    assert (
        set(qs.model) == set(diagnostics.model) == set(calibrated.model_names)
    )
    assert qs[qs.model == "ensemble"].n.sum() == len(observed)
    assert qs[qs.model == "ensemble"].pinball.mean() == pytest.approx(
        0.5 * np.abs(grid.prediction.to_numpy() - observed.y.to_numpy()).mean()
    )
    actual = observed.y.to_numpy()
    covered = (bands.lower <= actual) & (actual <= bands.upper)
    result = diagnostics[diagnostics.model == "ensemble"]
    assert result.coverage.mean() == pytest.approx(covered.mean())
    assert result.mean_width.mean() == pytest.approx(
        (bands.upper - bands.lower).mean()
    )


def test_evaluation_rejects_impossible_release(calibrated):
    """A realized target cannot be observed before its own timestamp."""
    _, observed = _data()
    with pytest.raises(ValueError, match="cannot precede ds. It does for a on"):
        calibrated.evaluate(observed.assign(available_at="2020-01-01"))


def test_known_publication_and_budget():
    """A selected candidate must still obey the future publication contract."""
    train, observed = _data()
    train["offer"] = train.ds.dt.day_of_week
    train["known_at"] = pd.Timestamp("2023-12-20")
    observed = observed.assign(
        offer=observed.ds.dt.day_of_week, known_at=pd.Timestamp("2024-02-21")
    )
    model = forecast.Predictor(2, known=["offer"]).fit(
        train,
        models={"ridge": forecast.regression()},
        windows=1,
        calibration_windows=3,
        patience=1,
    )
    future = observed.drop(columns="y")
    assert set(model.predict_intervals(future, by=()).n_calibration) == {12}
    assert len(model.evaluate_quantiles(observed, by=())) == 6
    future["known_at"] = model.origin
    with pytest.raises(ValueError, match="known_at|release|available"):
        model.predict_quantiles(future, by=())


def test_unsupported_tails_and_grouping(calibrated):
    """Never use selection residuals or clip a missing tail to a sample edge."""
    with pytest.raises(ValueError, match="need at least 19"):
        calibrated.predict_intervals(level=0.9, by=("horizon",))
    with pytest.raises(ValueError, match="need at least 9"):
        calibrated.predict_quantiles(by=("horizon", "unique_id"))
    assert len(calibrated.predict_intervals(level=0.9, by=())) == 4
    for by in (["horizon"], "horizon", ("ds",), ("horizon", "horizon")):
        with pytest.raises(ValueError, match="groups"):
            calibrated.predict_quantiles(by=by)
    for levels in (None, (), (0.1, 0.1), (1,)):
        with pytest.raises(ValueError, match="quantiles"):
            calibrated.predict_quantiles(quantiles=levels)
    with pytest.raises(ValueError, match="lower_tail"):
        calibrated.predict_intervals(lower_tail=1.0)


def test_unreserved_and_invalid_windows():
    train, _ = _data()
    model = forecast.Predictor(2).fit(
        train, models={"one": forecast.regression()}, windows=1
    )
    with pytest.raises(ValueError, match="calibration_windows"):
        model.predict_intervals()
    initial = model.predict()
    for invalid in (False, True, -1, 3.5, 100, np.timedelta64(1, "D")):
        with pytest.raises(ValueError, match="calibration_windows"):
            model.fit(train, calibration_windows=invalid)
        pd.testing.assert_frame_equal(initial, model.predict())


def test_archive_after_update(tmp_path, calibrated):
    """Keep the original selection and calibration samples across updates."""
    next_rows = _data()[1]
    updated = copy.deepcopy(calibrated).update(next_rows, refit=True)
    path = tmp_path / "calibrated.fv"
    updated.save(path)
    restored = forecast.Predictor.load(path)
    pd.testing.assert_frame_equal(
        restored.calibration_predictions(), calibrated.calibration_predictions()
    )
    pd.testing.assert_frame_equal(
        restored.predict_quantiles(), updated.predict_quantiles()
    )
    pd.testing.assert_frame_equal(
        restored.predict_intervals(), updated.predict_intervals()
    )


def test_reject_inconsistent_calibration_archives(tmp_path, calibrated):
    """Check history, release order, outcomes, blend and model identities."""
    path = tmp_path / "source.fv"
    calibrated.save(path)
    with zipfile.ZipFile(path) as source:
        metadata = json.loads(source.read("predictor.json"))
        entries = {name: source.read(name) for name in source.namelist()[1:]}

    def load(modified):
        target = tmp_path / "modified.fv"
        with zipfile.ZipFile(target, "w") as archive:
            archive.writestr("predictor.json", json.dumps(modified))
            for name, blob in entries.items():
                archive.writestr(name, blob)
        return forecast.Predictor.load(target)

    for section, key, value in [
        ("validation", "available_at", "2024-02-18"),
        ("calibration", "model", "extra"),
        ("calibration", "actual", 1e6),
        ("calibration", "prediction", 1e6),
    ]:
        modified = copy.deepcopy(metadata)
        table = modified[section]
        table["data"][-1][table["columns"].index(key)] = value
        with pytest.raises(ValueError, match="Invalid predictor archive"):
            load(modified)
    modified = copy.deepcopy(metadata)
    modified["config"]["horizon"] = 3
    with pytest.raises(
        ValueError, match="Predictor model and history disagree"
    ):
        load(modified)
    # Legacy archives without calibration still support all point methods.
    del metadata["calibration"]
    old = load(metadata)
    pd.testing.assert_frame_equal(old.predict(), calibrated.predict())
    with pytest.raises(ValueError, match="calibration_windows"):
        old.calibration_predictions()
