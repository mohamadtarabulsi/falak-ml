# SPDX-License-Identifier: SUL-1.0
"""Checks nominal class predictors against independent released designs."""

import functools
import json

import numpy as np
import pandas as pd
import pytest
from sklearn import ensemble

from falak_ml import forecast

_OPTIONS = dict(
    classes=(0, 1, 2),
    horizon=2,
    lags=(1,),
    calendar=False,
    categorical_known=("event",),
    categorical_past=("meter",),
    known_lags={"event": (2,)},
    past_lags={"meter": (2, 4)},
)
_PROBS = ["prob_0", "prob_1", "prob_2"]


def _data():
    rng = np.random.default_rng(48)
    dates = pd.date_range("2023-01-01", periods=96)
    return pd.DataFrame(
        {
            "ds": dates,
            "y": rng.integers(0, 3, len(dates)),
            "event": rng.choice(["east", "west", "north"], len(dates)),
            "meter": rng.choice([-3, 22], len(dates)),
            "known_at": dates - pd.Timedelta(days=4),
            "available_at": dates + pd.Timedelta(days=1),
            "w": 1 + np.arange(len(dates)) % 3,
        }
    )


def _future(fitted):
    return fitted.make_future_dataframe().assign(
        event=["west", "east"], known_at=fitted.origin - pd.Timedelta(days=1)
    )


def _forest():
    return ensemble.RandomForestClassifier(n_estimators=11, random_state=3)


def _indicators(values):
    return values[:, None] == np.unique(values)


def test_class_lags_and_plans_match_independent_design():
    data = _data()
    data.loc[::8, "known_at"] = data.ds + pd.Timedelta(days=4)
    fitted = forecast.fit_classification(
        data, estimator=_forest(), chain=False, **_OPTIONS
    )
    future = _future(fitted)
    result = fitted.predict_proba(future=future)
    labels = data.y.to_numpy()
    meter = data.meter.to_numpy()
    event = data.event.to_numpy()
    release = data.known_at.to_numpy()
    for lead in (1, 2):
        # One delayed reading separates the origin from the usable history.
        rows = np.arange(5, len(data) - lead)
        origins = data.ds.to_numpy()[rows]
        train = rows[
            (release[rows - 3] < origins) & (release[rows + lead - 1] < origins)
        ]
        targets = train + lead - 1
        all_rows = np.append(train, len(data))
        planned = np.append(event[targets], future.event.iat[lead - 1])
        inputs = np.column_stack(
            [
                np.eye(3)[labels[all_rows - 2]],
                np.ones(len(all_rows)),
                _indicators(planned),
                _indicators(meter[all_rows - 3]),
                _indicators(meter[all_rows - 5]),
                _indicators(event[all_rows - 3]),
            ]
        )
        expected = (
            _forest()
            .fit(inputs[:-1], labels[targets])
            .predict_proba(inputs[-1:])
        )
        np.testing.assert_allclose(
            result.loc[result.horizon == lead, _PROBS], expected
        )


def test_logistic_saved_vocabulary_and_scenario_guards(tmp_path):
    fitted = forecast.fit_classification(
        _data(), known_by_horizon={2: ()}, **_OPTIONS
    )
    future = _future(fitted)
    future.loc[1, "event"] = "unused"
    expected = fitted.predict_proba(future=future)
    path = tmp_path / "model.json"
    fitted.save(path)
    restored = forecast.load_classification(path)
    pd.testing.assert_frame_equal(
        restored.predict_proba(future=future), expected
    )
    with pytest.raises(ValueError, match="Unknown category"):
        restored.predict_proba(future=future.assign(event="unknown"))
    with pytest.raises(ValueError, match="known_at|published|available"):
        restored.predict_proba(future=future.assign(known_at=fitted.origin))
    metadata = json.loads(path.read_text(encoding="utf-8"))
    assert metadata["heads"][0]["categories"]["event"] == [
        "east",
        "north",
        "west",
    ]
    metadata["heads"][0]["categories"]["event"][0] = "west"
    path.write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid classifier category levels"):
        forecast.load_classification(path)


@pytest.mark.parametrize("excluded", ["late", "weight"])
def test_rejected_training_row_cannot_expand_plan_vocabulary(excluded):
    data = _data()
    data.loc[22, "event"] = "unique"
    if excluded == "late":
        data.loc[22, "known_at"] = data.ds.iat[22]
    else:
        data.loc[22, "w"] = 0
    fitted = forecast.fit_classification(
        data, sample_weight="w", estimator=_forest(), **_OPTIONS
    )
    with pytest.raises(ValueError, match="Unknown category"):
        fitted.predict_proba(future=_future(fitted).assign(event="unique"))


def test_unseen_holdout_category_is_rejected():
    data = _data()
    data.loc[94, "event"] = "unknown"
    with pytest.raises(ValueError, match="Unknown category"):
        forecast.backtest_classification(
            data, windows=1, models={"forest": _forest()}, **_OPTIONS
        )


@pytest.mark.parametrize("library", ["catboost", "lightgbm"])
def test_native_categories_weighted_stopping_and_predictions(
    library, monkeypatch
):
    module = pytest.importorskip(library)
    if library == "catboost":
        estimator = module.CatBoostClassifier(
            iterations=8,
            depth=3,
            verbose=False,
            allow_writing_files=False,
            thread_count=1,
        )
    else:
        estimator = module.LGBMClassifier(
            n_estimators=8, verbosity=-1, n_jobs=1
        )
    models = []
    original = type(estimator).fit

    @functools.wraps(original)
    def capture(model, *args, **kwargs):
        result = original(model, *args, **kwargs)
        models.append(model)
        return result

    monkeypatch.setattr(type(estimator), "fit", capture)
    classifier = forecast.validated_classifier(
        estimator, validation=10, patience=2
    )
    fitted = forecast.fit_classification(
        _data(), estimator=classifier, sample_weight="w", **_OPTIONS
    )
    assert len(models) == 2
    model = models[0]
    if library == "catboost":
        assert len(model.get_cat_feature_indices()) == 4
    else:
        assert list(map(len, model.booster_.pandas_categorical)) == [3, 2, 2, 3]
    probabilities = fitted.predict_proba(future=_future(fitted))
    np.testing.assert_allclose(probabilities[_PROBS].sum(axis=1), 1)
    assert len(fitted.validation_report()) == 2
    data = _data()
    data.loc[90, "event"] = "first_in_validation"
    with pytest.raises(ValueError, match="Unknown category"):
        forecast.fit_classification(
            data, estimator=classifier, sample_weight="w", **_OPTIONS
        )
