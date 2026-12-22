# SPDX-License-Identifier: SUL-1.0
"""End-to-end weighted multivariate fits and chronological holdouts."""

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast import joint_neural, load_joint_neural

torch = pytest.importorskip("torch")


def _frames():
    """Uses shuffled rows so positional weight alignment would fail."""
    n = 34
    data = pd.DataFrame(
        {
            "unique_id": np.repeat(["b", "a"], n),
            "ds": np.tile(pd.date_range("2020", periods=n), 2),
            "y": np.sin(np.arange(2 * n)),
            "price": np.tile(np.arange(n) % 5, 2),
            "known_at": pd.Timestamp("2019-12-01"),
        }
    ).sample(frac=1, random_state=11)
    train = data.ds < pd.Timestamp("2020-01-31")
    return data[train].copy(), data[~train].copy()


def _recipe(likelihood=None, epochs=1):
    return joint_neural(
        "gru",
        likelihood=likelihood,
        context=5,
        block_size=2,
        validation_windows=2,
        epochs=epochs,
    )


@pytest.mark.parametrize("likelihood", [None, "gaussian", "student_t"])
def test_explicit_weighted_validation(likelihood, tmp_path):
    """Every validation error is reproduced by an actual issued forecast."""
    train, holdout = _frames()
    full = pd.concat([train, holdout])
    costs = np.where(holdout.unique_id == "a", holdout.ds.dt.day, 0)
    fit = _recipe(likelihood).fit(
        train.assign(cost=train.ds.dt.day),
        known=("price",),
        sample_weight="cost",
        validation_data=holdout.assign(priority=costs),
        validation_weight="priority",
    )
    prefix = joint_neural(
        "gru",
        likelihood=likelihood,
        context=5,
        block_size=2,
        epochs=1,
    ).fit(
        train.assign(cost=train.ds.dt.day),
        known=("price",),
        sample_weight="cost",
    )
    errors = []
    for start in pd.date_range("2020-01-31", periods=2, freq="2D"):
        end = start + pd.Timedelta(2, "D")
        block = holdout[(holdout.ds >= start) & (holdout.ds < end)]
        issued = prefix.predict(
            full[full.ds < start], horizon=2, future=block.drop(columns="y")
        )
        errors.append(block.merge(issued, on=["ds", "unique_id"]))
    scored = pd.concat(errors).query("unique_id == 'a'")
    assert len(scored) == 4
    mae = np.average(
        (scored.y - scored.prediction).abs(), weights=scored.ds.dt.day
    )
    assert fit.training.validation_mae == pytest.approx([mae])
    assert fit.cutoff >= holdout.ds.max()
    path = tmp_path / "model.npz"
    fit.save(path)
    future = full.nlargest(4, "ds").drop(columns="y")
    future["ds"] += pd.Timedelta(2, "D")
    expected = prefix.predict(full, horizon=2, future=future)
    actual = load_joint_neural(path).predict(full, horizon=2, future=future)
    pd.testing.assert_frame_equal(expected, actual)


def test_resume_with_unequal_component_costs(tmp_path):
    train, holdout = _frames()
    train["cost"] = (train.unique_id == "b").astype(float)
    path = tmp_path / "last.npz"
    args = dict(validation_data=holdout, sample_weight="cost")
    _recipe().fit(train, checkpoint=path, **args)
    fit = _recipe(epochs=2)
    restored = fit.fit(train, checkpoint=path, resume=True, **args)
    uninterrupted = fit.fit(train, **args)
    history = pd.concat([train.drop(columns="cost"), holdout])
    expected = uninterrupted.predict(history, horizon=2)
    assert restored.training == uninterrupted.training
    pd.testing.assert_frame_equal(
        restored.predict(history, horizon=2), expected
    )
    train["cost"] = 1 - train.cost
    with pytest.raises(ValueError, match="checkpoint|resume"):
        _recipe(epochs=3).fit(train, checkpoint=path, resume=True, **args)
    changed = fit.fit(train, **args)
    assert not expected.equals(changed.predict(history, horizon=2))


def test_fine_tune_keeps_validation_after_parent():
    train, holdout = _frames()
    parent = joint_neural("gru", context=5, block_size=2, epochs=1).fit(
        train[train.ds.dt.day < 21]
    )
    updated = parent.fine_tune(
        train,
        new_only=True,
        sample_weight="price",
        validation_windows=2,
        validation_data=holdout.assign(cost=1),
        validation_weight="cost",
    )
    assert updated.cutoff > parent.cutoff
    assert len(updated.training.validation_mae) == 1
    assert len(updated.predict(pd.concat([train, holdout]), horizon=2)) == 4


def test_split_and_release_guards():
    train, holdout = _frames()
    fit = _recipe().fit
    with pytest.raises(ValueError, match="immediately follow"):
        fit(train, validation_data=train)
    with pytest.raises(ValueError, match="exactly"):
        fit(train, validation_data=holdout.iloc[:-1])
    with pytest.raises(ValueError, match="same IDs"):
        fit(train, validation_data=holdout[holdout.unique_id == "b"])
    with pytest.raises(ValueError, match="release|available"):
        fit(
            train.assign(available_at=holdout.ds.max()), validation_data=holdout
        )
    with pytest.raises(ValueError, match="known_at"):
        fit(
            train,
            known=("price",),
            validation_data=holdout.assign(known_at=holdout.ds),
        )
    with pytest.raises(ValueError, match="validation_windows"):
        joint_neural("gru").fit(train, validation_data=holdout)


def test_exclude_costs_for_context_and_holdout():
    train, holdout = _frames()
    fit = _recipe().fit
    with pytest.raises(ValueError, match="requires validation_data"):
        fit(train, validation_weight="price")
    with pytest.raises(ValueError, match="positive validation"):
        fit(train, validation_data=holdout.assign(w=0), validation_weight="w")
    with pytest.raises(ValueError, match="positive training"):
        fit(
            train.assign(w=(train.ds.dt.day < 5).astype(float)),
            sample_weight="w",
            validation_data=holdout,
        )
    for likelihood in ("gaussian", "student_t"):
        with pytest.raises(ValueError, match="shared weight"):
            _recipe(likelihood).fit(
                train.assign(w=np.arange(len(train))), sample_weight="w"
            )


def test_zero_cost_windows_and_scaling():
    """Only two trailing training windows carry loss, regardless of units."""
    train, holdout = _frames()
    day = train.ds.dt.day
    costs = (day > 28).astype(float)
    fit = _recipe("student_t").fit
    args = dict(sample_weight="cost", validation_data=holdout)
    result = fit(train.assign(cost=costs), **args)
    scaled = fit(train.assign(cost=costs * 1e300), **args)
    assert result.training == scaled.training
    full = pd.concat([train, holdout])
    pd.testing.assert_frame_equal(
        result.predict(full, horizon=2), scaled.predict(full, horizon=2)
    )
    with pytest.raises(ValueError, match="separate weight"):
        fit(train, sample_weight="price", known=("price",))
    with pytest.raises(ValueError, match="nonnegative"):
        fit(train.assign(cost=-1), **args)
