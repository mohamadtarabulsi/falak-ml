# SPDX-License-Identifier: SUL-1.0
"""Contract tests for frozen neural predictors and mixed ensembles."""

import dataclasses

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast import _objective
from falak_ml.forecast import _predictor_fit
from falak_ml.forecast._predictor_neural import NeuralMember


def _data(end="2025-02-01", lengths=(14, 12), ids=("east", "west")):
    rows = []
    for i, (name, count) in enumerate(zip(ids, lengths, strict=True)):
        dates = pd.date_range(end=end, periods=count)
        rows.append(
            pd.DataFrame(
                {
                    "unique_id": name,
                    "ds": dates,
                    "y": dates.day_of_year * (i + 1.0),
                    "promo": (dates.day_of_week == 1).astype(float),
                    "known_at": "2024-01-01",
                    "speed": dates.day + i,
                    "group": ("urban", "rural")[i],
                    "size": float(i + 1),
                    "weight": 1 + i,
                }
            )
        )
    return pd.concat(rows, ignore_index=True)


_CONFIG = _predictor_fit.Config(
    horizon=3,
    freq="D",
    known=("promo",),
    static=("size",),
    categorical=("group",),
    past=("speed",),
    objective=_objective.Objective(),
    sample_weight="weight",
)


@pytest.fixture(scope="module", name="member")
def _member():
    pytest.importorskip("torch")
    history = _CONFIG.normalize(_data().sample(frac=1.0, random_state=43))
    options = {
        k: v for k, v in _CONFIG.features().items() if k != "known_by_horizon"
    }
    model = forecast.neural(context=4, block_size=2, hidden_size=8, epochs=1)
    return NeuralMember(model.fit(history, **options), history, _CONFIG.horizon)


def _future(model, horizon=None):
    return model.make_future_dataframe(horizon).assign(
        promo=0.0, known_at="2024-01-01"
    )


# Verify the private contract used by the predictor archive.
# pylint: disable=protected-access
def test_predict_grid_and_reference_match_regression(member):
    member.validate()
    assert member.origin == pd.Timestamp("2025-02-02")
    assert member._ids == ("east", "west")
    assert tuple(member._leads) == (1, 2, 3)
    other = forecast.fit_regression(
        member.history,
        forecast.regression(lags=(1, 2), strategy="stacked"),
        horizon=3,
        **_CONFIG.features(),
    )
    future = _future(member)
    actual = member.predict(future=future)
    expected = other.predict(future=future)
    assert list(actual) == list(expected)
    pd.testing.assert_frame_equal(
        actual.drop(columns="prediction"), expected.drop(columns="prediction")
    )
    raw = member.network.predict(member.history, horizon=3, future=future)
    pd.testing.assert_frame_equal(actual[list(raw)], raw)
    short = member.predict(2, future=_future(member, 2))
    assert short.horizon.tolist() == [1, 2, 1, 2]
    np.testing.assert_array_equal(short.reference, [32, 32, 64, 64])


def test_predict_requires_known_future_before_origin(member):
    with pytest.raises(ValueError):
        member.predict()
    with pytest.raises(ValueError, match="known_at"):
        member.predict(future=_future(member).assign(known_at=member.origin))
    for limit in (4, True, 0):
        with pytest.raises(ValueError, match="horizon"):
            member.make_future_dataframe(limit)


def test_append_advances_context_without_refitting(member):
    extra = _CONFIG.normalize(_data("2025-02-03", (2, 2)))
    updated = member.update(extra)
    assert updated.network is member.network
    assert updated.origin == pd.Timestamp("2025-02-04")
    assert member.origin == pd.Timestamp("2025-02-02")
    future = _future(updated)
    actual = updated.predict(future=future)
    assert actual.reference.tolist() == [34, 34, 34, 68, 68, 68]
    fresh = _CONFIG.normalize(_data("2025-02-03", (16, 14)))
    raw = member.network.predict(fresh, horizon=3, future=future)
    pd.testing.assert_frame_equal(actual[list(raw)], raw)
    with pytest.raises(ValueError, match="all series"):
        updated.update(extra)
    with pytest.raises(ValueError, match="all series"):
        member.update(extra.iloc[:2])
    with pytest.raises(ValueError, match="constant"):
        member.update(extra.assign(size=1.0))
    with pytest.raises(ValueError, match="columns"):
        member.update(extra.drop(columns="weight"))
    with pytest.raises(ValueError, match="category"):
        member.update(extra.assign(group="new"))
    with pytest.raises(ValueError, match="available_at"):
        member.update(extra.assign(available_at=updated.origin))


def test_transfer_reserves_ids_and_cannot_turn_back_time(member):
    history = _CONFIG.normalize(_data(lengths=(4,), ids=("north",)))
    current = member.transfer(history)
    assert current.network is member.network
    assert current._reserved == frozenset({"east", "west"})
    prediction = current.predict(future=_future(current))
    assert prediction.unique_id.tolist() == ["north"] * 3
    replacement = current.transfer(history.assign(unique_id="south"))
    with pytest.raises(ValueError, match="disjoint"):
        replacement.transfer(member.history)
    with pytest.raises(ValueError, match="disjoint"):
        replacement.transfer(history)
    with pytest.raises(ValueError, match="context"):
        member.transfer(history.iloc[1:])
    with pytest.raises(ValueError, match="columns"):
        member.transfer(history.drop(columns="weight"))
    updated = member.update(_CONFIG.normalize(_data("2025-02-03", (2, 2))))
    with pytest.raises(ValueError, match="back"):
        updated.transfer(history)


@pytest.mark.parametrize(
    ("transform", "message"),
    [
        (lambda data: data.drop(columns="available_at"), "normalized"),
        (lambda data: data.iloc[::-1], "sorted"),
        (lambda data: data.drop(index=2), "contiguous"),
        (lambda data: data.iloc[:-1], "ending together"),
        (lambda data: data.assign(weight=-1.0), "nonnegative"),
        (lambda data: data.assign(backup=0.0), "Unexpected columns"),
        (lambda data: data.assign(known_at="2025-02-02"), "known_at"),
        (lambda data: data.assign(available_at="2025-02-02"), "available_at"),
    ],
)
def test_reject_bad_archive_history(member, transform, message):
    invalid = dataclasses.replace(member, history=transform(member.history))
    with pytest.raises(ValueError, match=message):
        invalid.validate()


def test_validate_checks_training_boundary_and_schema(member):
    for cutoff in (pd.NaT, member.origin, member.origin.tz_localize("UTC")):
        invalid = dataclasses.replace(member.network, cutoff=cutoff)
        with pytest.raises(ValueError, match="cutoff"):
            dataclasses.replace(member, network=invalid).validate()
    invalid = dataclasses.replace(member.network, known=())
    with pytest.raises(ValueError, match="schema"):
        dataclasses.replace(member, network=invalid).validate()
    with pytest.raises(ValueError, match="reserved"):
        dataclasses.replace(member, _reserved=frozenset({""})).validate()
    with pytest.raises(ValueError, match="horizon"):
        dataclasses.replace(member, horizon=0).validate()


def test_univariate_model_without_extra_inputs():
    pytest.importorskip("torch")
    config = _predictor_fit.Config(
        2, "D", (), (), (), (), _objective.Objective()
    )
    history = config.normalize(
        _data(lengths=(9,), ids=("single",))[["ds", "y"]]
    )
    model = forecast.neural(context=3, hidden_size=4, epochs=1).fit(history)
    result = NeuralMember(model, history, 2).predict()
    np.testing.assert_array_equal(result.reference, [32, 32])
    assert np.isfinite(result.prediction).all()


def test_reject_incompatible_network_output(member, monkeypatch):
    raw = member.make_future_dataframe().assign(prediction=np.inf)
    monkeypatch.setattr(type(member.network), "predict", lambda *a, **kw: raw)
    with pytest.raises(ValueError, match="finite"):
        member.predict(future=_future(member))
    raw["unique_id"] = "invalid"
    with pytest.raises(ValueError, match="grid"):
        member.predict(future=_future(member))
