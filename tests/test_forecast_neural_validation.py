# SPDX-License-Identifier: SUL-1.0
"""Release and weighting guarantees of explicit neural validation panels."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast

torch = pytest.importorskip("torch")
_ROLES = {
    "known": ["promo"],
    "static": ["size"],
    "categorical": ["region"],
    "past": ["walkins"],
}


def _panels(first=10):
    """Returns two stores with uneven history and independent weight columns."""
    dates = pd.date_range("2025-01-01", periods=13)
    step = np.arange(24)
    frame = pd.DataFrame(
        {
            "unique_id": ["a"] * 13 + ["b"] * 11,
            "ds": [*dates, *dates[2:]],
            "y": step % 7 + 2,
            "cost": step % 4,
            "priority": step + 1.0,
            "promo": step % 2,
            "known_at": pd.Timestamp("2024-12-01"),
            "size": 10 + (step > 12),
            "region": ["east"] * 13 + ["west"] * 11,
            "walkins": step * 3,
        }
    )
    frame["available_at"] = frame.ds
    frame = frame.sample(frac=1, random_state=22)
    train = frame.ds.dt.day < first
    return (
        frame[train].drop(columns="priority"),
        frame[~train].drop(columns="cost"),
    )


def _recipe(*, epochs=1, windows=2, **kwargs):
    return forecast.neural(
        "gru",
        context=3,
        hidden_size=6,
        block_size=2,
        epochs=epochs,
        validation_windows=windows,
        **kwargs,
    )


def _future(frame):
    return frame[["unique_id", "ds", "promo", "known_at"]]


@pytest.mark.parametrize("weighted", [True, False])
def test_manual_rolling_score(weighted):
    """Score against a separately trained network and two later origins."""
    train, valid = _panels()
    options = {"validation_weight": "priority"} if weighted else {}
    trained = _recipe().fit(
        train,
        sample_weight="cost",
        validation_data=valid,
        **_ROLES,
        **options,
    )
    separate = _recipe(windows=0).fit(train, sample_weight="cost", **_ROLES)
    estimates = []
    for issue in (10, 12):
        prefix = pd.concat(
            [
                train.drop(columns="cost"),
                valid[valid.ds.dt.day < issue].drop(columns="priority"),
            ]
        )
        future = valid[valid.ds.dt.day.between(issue, issue + 1)]
        estimates.append(
            separate.predict(prefix, horizon=2, future=_future(future))
        )
    joined = pd.concat(estimates).merge(
        valid, on=["unique_id", "ds"], validate="1:1"
    )
    assert len(joined) == 8
    expected = np.average(
        abs(joined.y - joined.prediction),
        weights=joined.priority if weighted else None,
    )
    assert trained.training.validation_mae == pytest.approx([expected])
    assert trained.cutoff == valid.available_at.max()
    with pytest.raises(ValueError, match="cutoff"):
        trained.predict(train, horizon=2, future=_future(future))


def test_no_validation_examples_in_optimizer_or_input_scaling():
    """A large change in the suffix can affect selection but no input fit."""
    train, valid = _panels()
    recipe = _recipe()
    options = dict(_ROLES, validation_weight="priority")
    dataset = recipe.training_dataset(train, validation_data=valid, **options)
    assert dataset.index.ds.max() == pd.Timestamp("2025-01-08")
    changed = valid.assign(
        y=valid.y * 1000, walkins=-valid.walkins, priority=1e200
    )
    model = recipe.fit_from_dataset(dataset)
    other = recipe.fit(train, validation_data=changed, **options)
    assert model.training.validation_mae != other.training.validation_mae
    assert model.training.train_loss == other.training.train_loss
    full = pd.concat(
        [train.drop(columns="cost"), valid.drop(columns="priority")]
    )
    future = _future(valid[valid.ds.dt.day >= 12])
    future = future.assign(ds=future.ds + np.timedelta64(2, "D"))
    pd.testing.assert_frame_equal(
        model.predict(full, horizon=2, future=future),
        other.predict(full, horizon=2, future=future),
        check_exact=True,
    )


def test_selection_and_checkpoint_identity(tmp_path):
    """The weighted suffix is fixed across interruption and resumption."""
    train, valid = _panels()
    path = tmp_path / "resume.npz"
    options = {"validation_weight": "priority", "checkpoint": path}
    _recipe().fit(train, validation_data=valid, **options)
    longer = _recipe(epochs=3)
    with pytest.raises(ValueError, match="Changed: values, weights"):
        longer.fit(
            train,
            validation_data=valid.assign(priority=1),
            resume=True,
            **options,
        )
    resumed = longer.fit(train, validation_data=valid, resume=True, **options)
    single = longer.fit(
        train, validation_data=valid, validation_weight="priority"
    )
    assert resumed.training == single.training
    assert resumed.training.best_epoch == (
        np.argmin(resumed.training.validation_mae) + 1
    )


def test_split_errors_and_weights():
    """Refuse implicit truncation, changing features and invalid costs."""
    train, valid = _panels()
    recipe = _recipe()
    with pytest.raises(ValueError, match="positive validation_windows"):
        _recipe(windows=0).fit(train, validation_data=valid)
    with pytest.raises(ValueError, match="validation_weight requires"):
        recipe.fit(train, validation_weight="cost")
    with pytest.raises(ValueError, match="same IDs"):
        recipe.fit(train, validation_data=valid[valid.unique_id == "a"])
    with pytest.raises(ValueError, match="common training end"):
        recipe.fit(train, validation_data=valid[valid.ds.dt.day > 10])
    with pytest.raises(ValueError, match="common training end"):
        prior = train[train.ds.dt.day == 9]
        recipe.fit(train, validation_data=pd.concat([prior, valid]))
    with pytest.raises(ValueError, match="exactly 4"):
        recipe.fit(train, validation_data=valid[valid.ds.dt.day < 13])
    with pytest.raises(ValueError, match="Static feature region"):
        recipe.fit(
            train, validation_data=valid.assign(region="north"), **_ROLES
        )
    with pytest.raises(ValueError, match="nonnegative"):
        recipe.fit(
            train,
            validation_data=valid.assign(priority=-1),
            validation_weight="priority",
        )


def test_strict_issue_and_deployment_timestamps():
    """No training release at the split or final label at deployment."""
    train, valid = _panels()
    recipe = _recipe()
    with pytest.raises(ValueError, match="available_at"):
        recipe.fit(
            train.assign(available_at=valid.ds.min()), validation_data=valid
        )
    with pytest.raises(ValueError, match="known_at"):
        recipe.fit(
            train,
            validation_data=valid.assign(known_at=valid.ds.min()),
            **_ROLES,
        )
    with pytest.raises(ValueError, match="available_at"):
        recipe.fit(
            train,
            validation_data=valid.assign(
                available_at=valid.ds.max() + np.timedelta64(1, "D")
            ),
        )


def test_unreleased_validation_inputs_are_never_observed():
    """A late first block forces recursive prediction through the gap."""
    train, valid = _panels()
    recipe = _recipe()
    gap = valid.ds.dt.day <= 11
    valid.loc[gap, "available_at"] = pd.Timestamp("2025-01-12")
    valid.loc[gap, "priority"] = 0
    options = dict(_ROLES, validation_weight="priority")
    result = recipe.fit(train, validation_data=valid, **options)
    valid.loc[gap, ["y", "walkins"]] = 123456
    changed = recipe.fit(train, validation_data=valid, **options)
    assert result.training == changed.training


def test_shift_does_not_score_its_bridge():
    """Only dates after the shift contribute to epoch selection."""
    train, valid = _panels(first=9)
    recipe = _recipe(output_chunk_shift=1)
    options = dict(_ROLES, validation_weight="priority")
    result = recipe.fit(train, validation_data=valid, **options)
    valid.loc[valid.ds.dt.day == 9, "priority"] = 1e100
    other = recipe.fit(train, validation_data=valid, **options)
    assert result.training == other.training
    valid.loc[valid.ds.dt.day != 9, "priority"] = 0
    with pytest.raises(ValueError, match="positive validation"):
        recipe.fit(train, validation_data=valid, **options)
